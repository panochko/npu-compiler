//! Импорт ONNX-графа в float-представление последовательной сети полносвязных слоёв.
//!
//! Поддерживаемое подмножество операций: `Gemm`, `MatMul`, `Add` (константный bias),
//! `Relu`, а также "прозрачные" `Flatten`, `Reshape`, `Identity`, `Dropout`.

use crate::onnx::{Model, Node, Tensor};
use crate::{bail, Result};

#[derive(Clone, Debug)]
pub struct FLayer {
    pub k: usize,
    pub n: usize,
    /// Веса [k][n], row-major.
    pub w: Vec<f32>,
    pub b: Vec<f32>,
    pub relu: bool,
}

#[derive(Clone, Debug)]
pub struct FGraph {
    pub in_dim: usize,
    pub layers: Vec<FLayer>,
}

impl FGraph {
    /// Прямой проход в float32; возвращает активации после каждого слоя.
    pub fn forward_all(&self, x: &[f32]) -> Vec<Vec<f32>> {
        let mut outs: Vec<Vec<f32>> = Vec::with_capacity(self.layers.len());
        for l in &self.layers {
            let input: &[f32] = outs.last().map(|v| v.as_slice()).unwrap_or(x);
            let mut y = l.b.clone();
            for (k, &xv) in input.iter().enumerate().take(l.k) {
                if xv == 0.0 {
                    continue;
                }
                let row = &l.w[k * l.n..(k + 1) * l.n];
                for (yj, wj) in y.iter_mut().zip(row) {
                    *yj += xv * wj;
                }
            }
            if l.relu {
                y.iter_mut().for_each(|v| *v = v.max(0.0));
            }
            outs.push(y);
        }
        outs
    }

    pub fn forward(&self, x: &[f32]) -> Vec<f32> {
        self.forward_all(x).pop().unwrap_or_default()
    }

    pub fn describe(&self) -> String {
        let mut s = format!("input[{}]", self.in_dim);
        for l in &self.layers {
            s.push_str(&format!(" -> dense({}x{}){}", l.k, l.n, if l.relu { "+relu" } else { "" }));
        }
        s
    }
}

fn init<'a>(m: &'a Model, name: &str) -> Option<&'a Tensor> {
    m.initializers.get(name)
}

fn transpose(w: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut t = vec![0.0; w.len()];
    for r in 0..rows {
        for c in 0..cols {
            t[c * rows + r] = w[r * cols + c];
        }
    }
    t
}

pub fn import(m: &Model) -> Result<FGraph> {
    let Some(input) = m.inputs.iter().find(|i| !m.initializers.contains_key(&i.name)) else {
        bail!("ONNX: no graph input");
    };
    let feat: Vec<i64> = match input.dims.len() {
        0 => bail!("ONNX: input has no shape"),
        1 => input.dims.clone(),
        _ => input.dims[1..].to_vec(),
    };
    if feat.iter().any(|&d| d <= 0) {
        bail!("ONNX: input feature dimensions must be static, got {:?}", input.dims);
    }
    let in_dim = feat.iter().product::<i64>() as usize;

    let mut cur = input.name.clone();
    let mut layers: Vec<FLayer> = vec![];
    let mut width = in_dim;

    for node in &m.nodes {
        let data_in = |n: &Node, idx: usize| -> Result<()> {
            if n.inputs.get(idx).map(String::as_str) != Some(cur.as_str()) {
                bail!(
                    "node '{}' ({}): expected input #{idx} to be '{}' — only a linear chain of layers is supported",
                    n.name,
                    n.op,
                    cur
                );
            }
            Ok(())
        };
        match node.op.as_str() {
            "Flatten" | "Reshape" | "Identity" | "Dropout" => {
                data_in(node, 0)?;
                cur = node.outputs[0].clone();
            }
            "Gemm" => {
                data_in(node, 0)?;
                if node.attr_i("transA", 0) != 0 {
                    bail!("Gemm '{}': transA is not supported", node.name);
                }
                let Some(w) = node.inputs.get(1).and_then(|n| init(m, n)) else {
                    bail!("Gemm '{}': weights must be a constant initializer", node.name);
                };
                if w.dims.len() != 2 {
                    bail!("Gemm '{}': weights must be 2-D", node.name);
                }
                let (r, c) = (w.dims[0] as usize, w.dims[1] as usize);
                let (k, n, mut wk) = if node.attr_i("transB", 0) != 0 {
                    (c, r, transpose(&w.data, r, c)) // W хранится как [n][k]
                } else {
                    (r, c, w.data.clone())
                };
                if k != width {
                    bail!("Gemm '{}': expects {k} inputs but previous layer produces {width}", node.name);
                }
                let alpha = node.attr_f("alpha", 1.0);
                if alpha != 1.0 {
                    wk.iter_mut().for_each(|v| *v *= alpha);
                }
                let beta = node.attr_f("beta", 1.0);
                let b = match node.inputs.get(2).filter(|s| !s.is_empty()) {
                    Some(bn) => {
                        let Some(t) = init(m, bn) else { bail!("Gemm '{}': bias must be constant", node.name) };
                        if t.data.len() != n {
                            bail!("Gemm '{}': bias has {} elements, expected {n}", node.name, t.data.len());
                        }
                        t.data.iter().map(|v| v * beta).collect()
                    }
                    None => vec![0.0; n],
                };
                layers.push(FLayer { k, n, w: wk, b, relu: false });
                width = n;
                cur = node.outputs[0].clone();
            }
            "MatMul" => {
                data_in(node, 0)?;
                let Some(w) = node.inputs.get(1).and_then(|n| init(m, n)) else {
                    bail!("MatMul '{}': right operand must be a constant initializer", node.name);
                };
                if w.dims.len() != 2 || w.dims[0] as usize != width {
                    bail!("MatMul '{}': weights {:?} do not match width {width}", node.name, w.dims);
                }
                let n = w.dims[1] as usize;
                layers.push(FLayer { k: width, n, w: w.data.clone(), b: vec![0.0; n], relu: false });
                width = n;
                cur = node.outputs[0].clone();
            }
            "Add" => {
                let (data_idx, bias) = match (init(m, &node.inputs[0]), init(m, &node.inputs[1])) {
                    (None, Some(b)) => (0, b),
                    (Some(b), None) => (1, b),
                    _ => bail!("Add '{}': exactly one operand must be a constant bias", node.name),
                };
                data_in(node, data_idx)?;
                let Some(l) = layers.last_mut() else { bail!("Add '{}' before any dense layer", node.name) };
                if l.relu {
                    bail!("Add '{}' after Relu is not supported", node.name);
                }
                if bias.data.len() != l.n {
                    bail!("Add '{}': bias has {} elements, expected {}", node.name, bias.data.len(), l.n);
                }
                l.b.iter_mut().zip(&bias.data).for_each(|(a, b)| *a += b);
                cur = node.outputs[0].clone();
            }
            "Relu" => {
                data_in(node, 0)?;
                let Some(l) = layers.last_mut() else { bail!("Relu '{}' before any dense layer", node.name) };
                if l.relu {
                    bail!("Relu '{}': double activation is not supported", node.name);
                }
                l.relu = true;
                cur = node.outputs[0].clone();
            }
            other => bail!(
                "unsupported ONNX op '{other}' (node '{}'). Supported: Gemm, MatMul, Add, Relu, Flatten, Reshape, Identity, Dropout",
                node.name
            ),
        }
    }
    if layers.is_empty() {
        bail!("ONNX: no dense layers found");
    }
    if let Some(out) = m.outputs.first() {
        if out.name != cur {
            bail!("ONNX: graph output '{}' is not produced by the layer chain (last value is '{cur}')", out.name);
        }
    }
    if layers.last().is_some_and(|l| l.relu) {
        bail!("ReLU on the final layer is not supported (the network must end with raw logits)");
    }
    Ok(FGraph { in_dim, layers })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::onnx::{parse_model, write_mlp, LayerStyle};

    type Layers = Vec<(Vec<f32>, Vec<f32>)>;

    fn mlp() -> (Layers, Vec<f32>) {
        // 3 -> 2 -> 1
        let l0 = (vec![0.5, -1.0, 2.0, 0.25, 0.0, 1.5], vec![0.1, -0.2]);
        let l1 = (vec![1.0, -2.0], vec![0.3]);
        let x = vec![1.0, 2.0, 3.0];
        (vec![l0, l1], x)
    }

    #[test]
    fn all_layer_styles_import_to_the_same_function() {
        let (layers, x) = mlp();
        // вручную: h = relu(x·W0 + b0), y = h·W1 + b1
        let h0 = 1.0 * 0.5 + 2.0 * 2.0 + 3.0 * 0.0 + 0.1;
        let h1 = -1.0 + 2.0 * 0.25 + 3.0 * 1.5 - 0.2;
        let expect = h0f(h0) * 1.0 + h0f(h1) * -2.0 + 0.3;
        for style in [LayerStyle::GemmTransB, LayerStyle::GemmPlain, LayerStyle::MatMulAdd] {
            let g = import(&parse_model(&write_mlp(3, &layers, style)).unwrap()).unwrap();
            assert_eq!(g.in_dim, 3);
            assert_eq!(g.layers.len(), 2);
            assert!(g.layers[0].relu && !g.layers[1].relu);
            let y = g.forward(&x);
            assert!((y[0] - expect).abs() < 1e-5, "{style:?}: {} vs {expect}", y[0]);
        }
    }

    fn h0f(v: f32) -> f32 {
        v.max(0.0)
    }

    #[test]
    fn rejects_unsupported_op() {
        let (layers, _) = mlp();
        let mut m = parse_model(&write_mlp(3, &layers, LayerStyle::GemmPlain)).unwrap();
        m.nodes[1].op = "Sigmoid".into();
        let e = import(&m).unwrap_err();
        assert!(e.0.contains("Sigmoid"), "{}", e.0);
    }
}
