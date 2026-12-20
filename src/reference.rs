//! Эталонный int8-инференс на CPU.
//!
//! Намеренно написан независимо от симулятора и кодогенератора: берёт только
//! квантованную модель и считает по определению (циклы, i64/i128). Именно с ним
//! сверяются результаты симулятора — они должны совпадать бит в бит.

use crate::quant::QModel;

/// Реквантизация по определению: round-half-up((acc * mult) / 2^shift), насыщение в int8.
fn requant(acc: i32, mult: i32, shift: u8) -> i8 {
    let p = acc as i128 * mult as i128 + (1i128 << (shift - 1));
    (p >> shift).clamp(-128, 127) as i8
}

/// Прямой проход квантованной сети. Возвращает int32-логиты последнего слоя.
pub fn forward_q(m: &QModel, xq: &[i8]) -> Vec<i32> {
    assert_eq!(xq.len(), m.in_dim);
    let mut cur: Vec<i32> = xq.iter().map(|&v| v as i32).collect();
    for l in &m.layers {
        let mut acc = vec![0i64; l.n];
        for (k, &xv) in cur.iter().enumerate() {
            for (j, a) in acc.iter_mut().enumerate() {
                *a += xv as i64 * l.w[k * l.n + j] as i64;
            }
        }
        let accs: Vec<i32> = acc
            .iter()
            .zip(&l.bias)
            .map(|(&a, &b)| {
                let v = (a + b as i64) as i32; // 32-битное wrap, как в аппаратном аккумуляторе
                if l.relu {
                    v.max(0)
                } else {
                    v
                }
            })
            .collect();
        if l.last {
            return accs;
        }
        cur = accs.iter().map(|&a| requant(a, l.mult, l.shift) as i32).collect();
    }
    cur
}

pub fn argmax_i32(v: &[i32]) -> usize {
    v.iter().enumerate().max_by_key(|&(i, &x)| (x, std::cmp::Reverse(i))).map(|(i, _)| i).unwrap_or(0)
}

pub fn argmax_f32(v: &[f32]) -> usize {
    let mut best = 0;
    for (i, &x) in v.iter().enumerate() {
        if x > v[best] {
            best = i;
        }
    }
    best
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::QLayer;

    #[test]
    fn requant_rounding_and_saturation() {
        // mult/2^shift = 0.5
        let (m, s) = (1 << 30, 31);
        assert_eq!(requant(10, m, s), 5);
        assert_eq!(requant(11, m, s), 6); // 5.5 -> 6 (round half up)
        assert_eq!(requant(-11, m, s), -5); // -5.5 -> -5 (half up)
        assert_eq!(requant(1000, m, s), 127);
        assert_eq!(requant(-1000, m, s), -128);
    }

    #[test]
    fn tiny_network_by_hand() {
        let m = QModel {
            in_dim: 2,
            in_scale: 1.0,
            layers: vec![
                QLayer {
                    k: 2,
                    n: 2,
                    w: vec![1, 2, 3, -4],
                    bias: vec![1, -100],
                    relu: true,
                    mult: 1 << 30,
                    shift: 30,
                    last: false,
                },
                QLayer { k: 2, n: 1, w: vec![2, 1], bias: vec![5], relu: false, mult: 0, shift: 0, last: true },
            ],
        };
        // x=[2,3]: acc=[2*1+3*3+1, 2*2+3*-4-100] = [12, -108] -> relu [12,0] -> requant(x1) -> [12,0] -> 12*2+0+5=29
        assert_eq!(forward_q(&m, &[2, 3]), vec![29]);
    }

    #[test]
    fn argmax_picks_first_maximum() {
        assert_eq!(argmax_i32(&[1, 9, 9, 3]), 1);
        assert_eq!(argmax_f32(&[0.1, 0.7, 0.7]), 1);
    }
}
