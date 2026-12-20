//! Квантизация int8 (симметричная, per-tensor) с калибровкой по набору данных.
//!
//! Для слоя `y = relu(x·W + b)`:
//!   * `x_q = round(x / s_x)`, `W_q = round(W / s_w)` (int8, диапазон ±127);
//!   * аккумулятор `acc = Σ x_q·W_q + b_q`, `b_q = round(b / (s_x·s_w))` (int32);
//!   * реквантизация `y_q = clamp((acc·mult + 2^(shift-1)) >> shift)`,
//!     `mult / 2^shift ≈ s_x·s_w / s_y` (множитель с фиксированной точкой);
//!   * последний слой отдаёт "сырые" int32-логиты (argmax не требует реквантизации).

use crate::data::Dataset;
use crate::frontend::FGraph;
use crate::util::{put_f32, put_u32, ByteReader};
use crate::{bail, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct QLayer {
    pub k: usize,
    pub n: usize,
    /// Веса int8 [k][n], row-major.
    pub w: Vec<i8>,
    pub bias: Vec<i32>,
    pub relu: bool,
    /// Параметры реквантизации (для последнего слоя не используются).
    pub mult: i32,
    pub shift: u8,
    /// Последний слой: выход — сырые int32.
    pub last: bool,
}

#[derive(Clone, Debug, PartialEq)]
pub struct QModel {
    pub in_dim: usize,
    pub in_scale: f32,
    pub layers: Vec<QLayer>,
}

impl QModel {
    pub fn out_dim(&self) -> usize {
        self.layers.last().map(|l| l.n).unwrap_or(0)
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut o = Vec::new();
        put_u32(&mut o, self.in_dim as u32);
        put_f32(&mut o, self.in_scale);
        put_u32(&mut o, self.layers.len() as u32);
        for l in &self.layers {
            put_u32(&mut o, l.k as u32);
            put_u32(&mut o, l.n as u32);
            o.push(l.relu as u8);
            o.push(l.last as u8);
            put_u32(&mut o, l.mult as u32);
            o.push(l.shift);
            o.extend(l.w.iter().map(|&v| v as u8));
            for b in &l.bias {
                put_u32(&mut o, *b as u32);
            }
        }
        o
    }

    pub fn from_bytes(b: &[u8]) -> Result<QModel> {
        let mut r = ByteReader::new(b);
        let in_dim = r.u32()? as usize;
        let in_scale = r.f32()?;
        let nl = r.u32()? as usize;
        let mut layers = Vec::with_capacity(nl);
        for _ in 0..nl {
            let k = r.u32()? as usize;
            let n = r.u32()? as usize;
            let relu = r.u8()? != 0;
            let last = r.u8()? != 0;
            let mult = r.i32()?;
            let shift = r.u8()?;
            let w = r.bytes(k * n)?.iter().map(|&v| v as i8).collect();
            let mut bias = Vec::with_capacity(n);
            for _ in 0..n {
                bias.push(r.i32()?);
            }
            layers.push(QLayer { k, n, w, bias, relu, mult, shift, last });
        }
        Ok(QModel { in_dim, in_scale, layers })
    }
}

/// Подобрать (mult, shift): `mult / 2^shift ≈ m`, `mult ∈ [2^30, 2^31)`.
pub fn choose_multiplier(m: f64) -> Result<(i32, u8)> {
    if !(m.is_finite() && m > 0.0) {
        bail!("requantization multiplier must be positive and finite, got {m}");
    }
    let e = m.log2().floor() as i32; // m ∈ [2^e, 2^(e+1))
    let mut shift = 30 - e;
    let mut mult = (m * 2f64.powi(shift)).round() as i64;
    if mult >= 1 << 31 {
        mult >>= 1;
        shift -= 1;
    }
    if !(1..=62).contains(&shift) {
        bail!("requantization multiplier {m:e} needs shift {shift}, outside 1..=62 (scales are too extreme)");
    }
    Ok((mult as i32, shift as u8))
}

pub fn quantize_input(scale: f32, x: &[f32]) -> Vec<i8> {
    x.iter().map(|&v| (v / scale).round().clamp(-128.0, 127.0) as i8).collect()
}

fn max_abs(v: &[f32]) -> f32 {
    v.iter().fold(0.0f32, |m, x| m.max(x.abs()))
}

fn scale_for(max: f32) -> f32 {
    max.max(1e-6) / 127.0
}

/// Квантизовать сеть; активации калибруются по `calib`.
pub fn quantize(g: &FGraph, calib: &Dataset) -> Result<QModel> {
    if calib.dim != g.in_dim {
        bail!("calibration data has dim {} but the model expects {}", calib.dim, g.in_dim);
    }
    if calib.is_empty() {
        bail!("calibration set is empty");
    }
    // 1. максимумы активаций: вход и выход каждого слоя
    let mut in_max = 0.0f32;
    let mut out_max = vec![0.0f32; g.layers.len()];
    for i in 0..calib.len() {
        let x = calib.row(i);
        in_max = in_max.max(max_abs(x));
        for (l, y) in g.forward_all(x).iter().enumerate() {
            out_max[l] = out_max[l].max(max_abs(y));
        }
    }
    // 2. слои
    let in_scale = scale_for(in_max);
    let mut s_x = in_scale as f64;
    let mut layers = Vec::new();
    for (li, l) in g.layers.iter().enumerate() {
        if (l.k as i64) * 128 * 127 >= i32::MAX as i64 {
            bail!("layer {li}: K = {} may overflow the int32 accumulator", l.k);
        }
        let s_w = scale_for(max_abs(&l.w)) as f64;
        let w: Vec<i8> = l.w.iter().map(|&v| (v as f64 / s_w).round().clamp(-127.0, 127.0) as i8).collect();
        let s_acc = s_x * s_w;
        let bias: Vec<i32> =
            l.b.iter()
                .map(|&v| (v as f64 / s_acc).round().clamp(i32::MIN as f64 / 2.0, i32::MAX as f64 / 2.0) as i32)
                .collect();
        let last = li + 1 == g.layers.len();
        let (mult, shift, s_y) = if last {
            (0, 0, s_acc)
        } else {
            let s_y = scale_for(out_max[li]) as f64;
            let (m, s) = choose_multiplier(s_acc / s_y)?;
            (m, s, s_y)
        };
        layers.push(QLayer { k: l.k, n: l.n, w, bias, relu: l.relu, mult, shift, last });
        s_x = s_y;
    }
    Ok(QModel { in_dim: g.in_dim, in_scale, layers })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn multiplier_encoding_is_accurate() {
        for &m in &[1e-6, 3.7e-4, 0.01, 0.5, 0.999, 1.0, 3.3, 250.0] {
            let (mult, shift) = choose_multiplier(m).unwrap();
            assert!(mult >= 1 << 30, "m={m}: mult={mult}");
            let approx = mult as f64 / 2f64.powi(shift as i32);
            assert!(((approx - m) / m).abs() < 1e-8, "m={m} approx={approx}");
        }
        assert!(choose_multiplier(0.0).is_err());
        assert!(choose_multiplier(f64::NAN).is_err());
        assert!(choose_multiplier(1e-30).is_err());
    }

    #[test]
    fn input_quantization_saturates() {
        assert_eq!(quantize_input(0.5, &[0.0, 0.5, 1.0, 100.0, -100.0, -0.26]), vec![0, 1, 2, 127, -128, -1]);
    }

    #[test]
    fn qmodel_serialization_roundtrip() {
        let q = QModel {
            in_dim: 3,
            in_scale: 0.25,
            layers: vec![
                QLayer {
                    k: 3,
                    n: 2,
                    w: vec![1, -2, 3, 4, -5, 6],
                    bias: vec![10, -20],
                    relu: true,
                    mult: 1 << 30,
                    shift: 31,
                    last: false,
                },
                QLayer { k: 2, n: 1, w: vec![7, -8], bias: vec![0], relu: false, mult: 0, shift: 0, last: true },
            ],
        };
        assert_eq!(QModel::from_bytes(&q.to_bytes()).unwrap(), q);
    }

    #[test]
    fn quantize_small_net() {
        use crate::frontend::FLayer;
        let g = FGraph {
            in_dim: 2,
            layers: vec![
                FLayer { k: 2, n: 2, w: vec![1.0, -1.0, 0.5, 0.5], b: vec![0.0, 0.1], relu: true },
                FLayer { k: 2, n: 1, w: vec![1.0, 1.0], b: vec![0.0], relu: false },
            ],
        };
        let calib = Dataset { dim: 2, x: vec![1.0, 0.0, 0.0, 1.0, 0.5, 0.5], y: vec![0, 0, 0] };
        let q = quantize(&g, &calib).unwrap();
        assert!((q.in_scale - 1.0 / 127.0).abs() < 1e-9);
        assert!(q.layers[1].last && !q.layers[0].last);
        assert_eq!(q.layers[0].w[0], 127); // макс |w| = 1.0 -> 127
        let bad = Dataset { dim: 3, x: vec![0.0; 3], y: vec![0] };
        assert!(quantize(&g, &bad).is_err());
    }
}
