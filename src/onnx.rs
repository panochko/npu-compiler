//! Минимальный читатель (и писатель для тестов) ONNX без внешних зависимостей.
//!
//! ONNX — это protobuf. Здесь разбирается только нужное компилятору подмножество
//! `ModelProto` / `GraphProto` / `NodeProto` / `AttributeProto` / `TensorProto`.

use crate::{bail, Result};
use std::collections::HashMap;

// ---------------------------------------------------------------- модель данных

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<i64>,
    /// Значения, приведённые к f32 (для float/int32/int64/double).
    pub data: Vec<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Attr {
    F(f32),
    I(i64),
    S(String),
    Ints(Vec<i64>),
    Floats(Vec<f32>),
    T(Tensor),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub op: String,
    pub name: String,
    pub inputs: Vec<String>,
    pub outputs: Vec<String>,
    pub attrs: HashMap<String, Attr>,
}

impl Node {
    pub fn attr_i(&self, name: &str, default: i64) -> i64 {
        match self.attrs.get(name) {
            Some(Attr::I(v)) => *v,
            _ => default,
        }
    }

    pub fn attr_f(&self, name: &str, default: f32) -> f32 {
        match self.attrs.get(name) {
            Some(Attr::F(v)) => *v,
            _ => default,
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct ValueInfo {
    pub name: String,
    /// Размерности; динамические (`dim_param`) = -1.
    pub dims: Vec<i64>,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Model {
    pub nodes: Vec<Node>,
    pub initializers: HashMap<String, Tensor>,
    pub inputs: Vec<ValueInfo>,
    pub outputs: Vec<ValueInfo>,
}

// ---------------------------------------------------------------- чтение protobuf

enum Val<'a> {
    Varint(u64),
    F32(u32),
    F64(u64),
    Bytes(&'a [u8]),
}

struct Reader<'a> {
    b: &'a [u8],
    p: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader { b, p: 0 }
    }

    fn eof(&self) -> bool {
        self.p >= self.b.len()
    }

    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        let mut shift = 0;
        loop {
            let Some(&byte) = self.b.get(self.p) else { bail!("protobuf: truncated varint") };
            self.p += 1;
            v |= ((byte & 0x7F) as u64) << shift;
            if byte & 0x80 == 0 {
                return Ok(v);
            }
            shift += 7;
            if shift > 63 {
                bail!("protobuf: varint too long");
            }
        }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if self.b.len() - self.p < n {
            bail!("protobuf: truncated field");
        }
        let s = &self.b[self.p..self.p + n];
        self.p += n;
        Ok(s)
    }

    fn field(&mut self) -> Result<(u32, Val<'a>)> {
        let tag = self.varint()?;
        let fno = (tag >> 3) as u32;
        let val = match tag & 7 {
            0 => Val::Varint(self.varint()?),
            1 => Val::F64(u64::from_le_bytes(self.take(8)?.try_into().unwrap())),
            2 => {
                let n = self.varint()? as usize;
                Val::Bytes(self.take(n)?)
            }
            5 => Val::F32(u32::from_le_bytes(self.take(4)?.try_into().unwrap())),
            w => bail!("protobuf: unsupported wire type {w}"),
        };
        Ok((fno, val))
    }
}

fn utf8(b: &[u8]) -> String {
    String::from_utf8_lossy(b).into_owned()
}

fn packed_varints(b: &[u8]) -> Result<Vec<i64>> {
    let mut r = Reader::new(b);
    let mut out = vec![];
    while !r.eof() {
        out.push(r.varint()? as i64);
    }
    Ok(out)
}

fn parse_tensor(b: &[u8]) -> Result<Tensor> {
    let mut r = Reader::new(b);
    let (mut dims, mut dtype, mut name) = (vec![], 1u64, String::new());
    let (mut raw, mut floats, mut ints) = (None::<&[u8]>, vec![], vec![]);
    let mut doubles = vec![];
    while !r.eof() {
        match r.field()? {
            (1, Val::Varint(v)) => dims.push(v as i64),
            (1, Val::Bytes(p)) => dims.extend(packed_varints(p)?),
            (2, Val::Varint(v)) => dtype = v,
            (4, Val::F32(v)) => floats.push(f32::from_bits(v)),
            (4, Val::Bytes(p)) => floats.extend(p.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
            (5, Val::Varint(v)) => ints.push(v as i32 as i64),
            (5, Val::Bytes(p)) => ints.extend(packed_varints(p)?.into_iter().map(|v| v as i32 as i64)),
            (7, Val::Varint(v)) => ints.push(v as i64),
            (7, Val::Bytes(p)) => ints.extend(packed_varints(p)?),
            (8, Val::Bytes(p)) => name = utf8(p),
            (9, Val::Bytes(p)) => raw = Some(p),
            (10, Val::F64(v)) => doubles.push(f64::from_bits(v)),
            (10, Val::Bytes(p)) => doubles.extend(p.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c))),
            _ => {}
        }
    }
    let data: Vec<f32> = match (dtype, raw) {
        (1, Some(p)) => p.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c)).collect(),
        (1, None) => floats,
        (6, Some(p)) => p.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c) as f32).collect(),
        (6, None) | (7, None) => ints.into_iter().map(|v| v as f32).collect(),
        (7, Some(p)) => p.as_chunks::<8>().0.iter().map(|c| i64::from_le_bytes(*c) as f32).collect(),
        (11, Some(p)) => p.as_chunks::<8>().0.iter().map(|c| f64::from_le_bytes(*c) as f32).collect(),
        (11, None) => doubles.into_iter().map(|v| v as f32).collect(),
        (t, _) => bail!("tensor '{name}': unsupported data_type {t} (supported: float, double, int32, int64)"),
    };
    let expect: i64 = dims.iter().product();
    if expect as usize != data.len() {
        bail!("tensor '{name}': {} values but dims {:?}", data.len(), dims);
    }
    Ok(Tensor { name, dims, data })
}

fn parse_attr(b: &[u8]) -> Result<(String, Attr)> {
    let mut r = Reader::new(b);
    let mut name = String::new();
    let (mut f, mut i, mut s, mut t) = (None, None, None, None);
    let (mut ints, mut floats) = (vec![], vec![]);
    while !r.eof() {
        match r.field()? {
            (1, Val::Bytes(p)) => name = utf8(p),
            (2, Val::F32(v)) => f = Some(f32::from_bits(v)),
            (3, Val::Varint(v)) => i = Some(v as i64),
            (4, Val::Bytes(p)) => s = Some(utf8(p)),
            (5, Val::Bytes(p)) => t = Some(parse_tensor(p)?),
            (7, Val::F32(v)) => floats.push(f32::from_bits(v)),
            (7, Val::Bytes(p)) => floats.extend(p.as_chunks::<4>().0.iter().map(|c| f32::from_le_bytes(*c))),
            (8, Val::Varint(v)) => ints.push(v as i64),
            (8, Val::Bytes(p)) => ints.extend(packed_varints(p)?),
            _ => {}
        }
    }
    let attr = if let Some(v) = f {
        Attr::F(v)
    } else if let Some(v) = i {
        Attr::I(v)
    } else if let Some(v) = s {
        Attr::S(v)
    } else if let Some(v) = t {
        Attr::T(v)
    } else if !ints.is_empty() {
        Attr::Ints(ints)
    } else {
        Attr::Floats(floats)
    };
    Ok((name, attr))
}

fn parse_node(b: &[u8]) -> Result<Node> {
    let mut r = Reader::new(b);
    let mut n = Node { op: String::new(), name: String::new(), inputs: vec![], outputs: vec![], attrs: HashMap::new() };
    while !r.eof() {
        match r.field()? {
            (1, Val::Bytes(p)) => n.inputs.push(utf8(p)),
            (2, Val::Bytes(p)) => n.outputs.push(utf8(p)),
            (3, Val::Bytes(p)) => n.name = utf8(p),
            (4, Val::Bytes(p)) => n.op = utf8(p),
            (5, Val::Bytes(p)) => {
                let (k, v) = parse_attr(p)?;
                n.attrs.insert(k, v);
            }
            _ => {}
        }
    }
    Ok(n)
}

fn parse_value_info(b: &[u8]) -> Result<ValueInfo> {
    let mut r = Reader::new(b);
    let mut vi = ValueInfo { name: String::new(), dims: vec![] };
    while !r.eof() {
        match r.field()? {
            (1, Val::Bytes(p)) => vi.name = utf8(p),
            (2, Val::Bytes(type_proto)) => {
                // TypeProto { tensor_type = 1 { elem_type = 1, shape = 2 { dim = 1 { dim_value = 1 | dim_param = 2 } } } }
                let mut tr = Reader::new(type_proto);
                while !tr.eof() {
                    if let (1, Val::Bytes(tt)) = tr.field()? {
                        let mut ttr = Reader::new(tt);
                        while !ttr.eof() {
                            if let (2, Val::Bytes(shape)) = ttr.field()? {
                                let mut sr = Reader::new(shape);
                                while !sr.eof() {
                                    if let (1, Val::Bytes(dim)) = sr.field()? {
                                        let mut dr = Reader::new(dim);
                                        let mut d = -1i64;
                                        while !dr.eof() {
                                            if let (1, Val::Varint(v)) = dr.field()? {
                                                d = v as i64;
                                            }
                                        }
                                        vi.dims.push(d);
                                    }
                                }
                            }
                        }
                    }
                }
            }
            _ => {}
        }
    }
    Ok(vi)
}

/// Разобрать `.onnx` файл (сериализованный `ModelProto`).
pub fn parse_model(bytes: &[u8]) -> Result<Model> {
    let mut r = Reader::new(bytes);
    let mut graph = None;
    while !r.eof() {
        if let (7, Val::Bytes(g)) = r.field()? {
            graph = Some(g);
        }
    }
    let Some(g) = graph else { bail!("ONNX: ModelProto has no graph") };
    let mut m = Model::default();
    let mut gr = Reader::new(g);
    while !gr.eof() {
        match gr.field()? {
            (1, Val::Bytes(p)) => m.nodes.push(parse_node(p)?),
            (5, Val::Bytes(p)) => {
                let t = parse_tensor(p)?;
                m.initializers.insert(t.name.clone(), t);
            }
            (11, Val::Bytes(p)) => m.inputs.push(parse_value_info(p)?),
            (12, Val::Bytes(p)) => m.outputs.push(parse_value_info(p)?),
            _ => {}
        }
    }
    if m.nodes.is_empty() {
        bail!("ONNX: graph has no nodes");
    }
    Ok(m)
}

pub fn load_model(path: &str) -> Result<Model> {
    parse_model(&std::fs::read(path)?)
}

// ---------------------------------------------------------------- запись protobuf (для тестов/gen-model)

#[derive(Default)]
struct Pb(Vec<u8>);

impl Pb {
    fn varint(&mut self, mut v: u64) {
        loop {
            let b = (v & 0x7F) as u8;
            v >>= 7;
            if v == 0 {
                self.0.push(b);
                return;
            }
            self.0.push(b | 0x80);
        }
    }

    fn tag(&mut self, f: u32, wt: u32) {
        self.varint((f << 3 | wt) as u64);
    }

    fn vint(&mut self, f: u32, v: i64) {
        self.tag(f, 0);
        self.varint(v as u64);
    }

    fn bytes(&mut self, f: u32, b: &[u8]) {
        self.tag(f, 2);
        self.varint(b.len() as u64);
        self.0.extend_from_slice(b);
    }

    fn string(&mut self, f: u32, s: &str) {
        self.bytes(f, s.as_bytes());
    }

    fn msg(&mut self, f: u32, m: Pb) {
        self.bytes(f, &m.0);
    }

    fn f32(&mut self, f: u32, v: f32) {
        self.tag(f, 5);
        self.0.extend_from_slice(&v.to_le_bytes());
    }
}

fn write_tensor(name: &str, dims: &[i64], data: &[f32]) -> Pb {
    let mut t = Pb::default();
    for d in dims {
        t.vint(1, *d);
    }
    t.vint(2, 1); // FLOAT
    t.string(8, name);
    let raw: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
    t.bytes(9, &raw);
    t
}

fn write_node(op: &str, name: &str, ins: &[&str], outs: &[&str], attrs: Vec<(&str, AttrVal)>) -> Pb {
    let mut n = Pb::default();
    for i in ins {
        n.string(1, i);
    }
    for o in outs {
        n.string(2, o);
    }
    n.string(3, name);
    n.string(4, op);
    for (k, v) in attrs {
        let mut a = Pb::default();
        a.string(1, k);
        match v {
            AttrVal::I(i) => {
                a.vint(3, i);
                a.vint(20, 2);
            }
            AttrVal::F(f) => {
                a.f32(2, f);
                a.vint(20, 1);
            }
        }
        n.msg(5, a);
    }
    n
}

enum AttrVal {
    I(i64),
    F(f32),
}

fn write_value_info(name: &str, dims: &[Option<i64>]) -> Pb {
    let mut shape = Pb::default();
    for d in dims {
        let mut dim = Pb::default();
        match d {
            Some(v) => dim.vint(1, *v),
            None => dim.string(2, "N"),
        }
        shape.msg(1, dim);
    }
    let mut tt = Pb::default();
    tt.vint(1, 1);
    tt.msg(2, shape);
    let mut ty = Pb::default();
    ty.msg(1, tt);
    let mut vi = Pb::default();
    vi.string(1, name);
    vi.msg(2, ty);
    vi
}

/// Как записать полносвязный слой в граф.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerStyle {
    /// `Gemm(transB=1)` — как экспортирует PyTorch (`W` хранится как [n, k]).
    GemmTransB,
    /// `Gemm` без транспонирования (`W` как [k, n]).
    GemmPlain,
    /// `MatMul` + `Add`.
    MatMulAdd,
}

/// Сериализовать MLP: `layers[i] = (w [k*n] row-major, bias [n])`. ReLU между слоями.
pub fn write_mlp(in_dim: usize, layers: &[(Vec<f32>, Vec<f32>)], style: LayerStyle) -> Vec<u8> {
    let mut g = Pb::default();
    let mut cur = "input".to_string();
    let mut k = in_dim;
    let mut inits: Vec<Pb> = vec![];
    for (li, (w, b)) in layers.iter().enumerate() {
        let n = b.len();
        assert_eq!(w.len(), k * n);
        let (wn, bn) = (format!("w{li}"), format!("b{li}"));
        let is_last = li + 1 == layers.len();
        match style {
            LayerStyle::GemmTransB => {
                let mut wt = vec![0.0; k * n];
                for r in 0..k {
                    for c in 0..n {
                        wt[c * k + r] = w[r * n + c];
                    }
                }
                inits.push(write_tensor(&wn, &[n as i64, k as i64], &wt));
                let out = format!("fc{li}");
                g.msg(
                    1,
                    write_node(
                        "Gemm",
                        &format!("gemm{li}"),
                        &[&cur, &wn, &bn],
                        &[&out],
                        vec![("transB", AttrVal::I(1)), ("alpha", AttrVal::F(1.0)), ("beta", AttrVal::F(1.0))],
                    ),
                );
                cur = out;
            }
            LayerStyle::GemmPlain => {
                inits.push(write_tensor(&wn, &[k as i64, n as i64], w));
                let out = format!("fc{li}");
                g.msg(1, write_node("Gemm", &format!("gemm{li}"), &[&cur, &wn, &bn], &[&out], vec![]));
                cur = out;
            }
            LayerStyle::MatMulAdd => {
                inits.push(write_tensor(&wn, &[k as i64, n as i64], w));
                let (mm, add) = (format!("mm{li}"), format!("fc{li}"));
                g.msg(1, write_node("MatMul", &format!("matmul{li}"), &[&cur, &wn], &[&mm], vec![]));
                g.msg(1, write_node("Add", &format!("add{li}"), &[&mm, &bn], &[&add], vec![]));
                cur = add;
            }
        }
        inits.push(write_tensor(&bn, &[n as i64], b));
        if !is_last {
            let out = format!("relu{li}");
            g.msg(1, write_node("Relu", &format!("relu{li}"), &[&cur], &[&out], vec![]));
            cur = out;
        }
        k = n;
    }
    g.string(2, "mlp");
    for t in inits {
        g.msg(5, t);
    }
    g.msg(11, write_value_info("input", &[None, Some(in_dim as i64)]));
    g.msg(12, write_value_info(&cur, &[None, Some(k as i64)]));

    let mut opset = Pb::default();
    opset.vint(2, 13);
    let mut m = Pb::default();
    m.vint(1, 8); // ir_version
    m.string(2, "npu-test");
    m.msg(7, g);
    m.msg(8, opset);
    m.0
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn write_then_parse_mlp() {
        let w0 = vec![0.5, -1.0, 2.0, 0.25, 0.0, 1.5];
        let b0 = vec![0.1, 0.2];
        let w1 = vec![1.0, -1.0];
        let b1 = vec![0.3];
        let layers = vec![(w0.clone(), b0.clone()), (w1.clone(), b1.clone())];
        for style in [LayerStyle::GemmTransB, LayerStyle::GemmPlain, LayerStyle::MatMulAdd] {
            let bytes = write_mlp(3, &layers, style);
            let m = parse_model(&bytes).unwrap();
            assert_eq!(m.inputs[0].dims, vec![-1, 3]);
            assert!(m.nodes.iter().any(|n| n.op == "Relu"));
            assert_eq!(m.initializers["b0"].data, b0);
            assert_eq!(m.initializers["b1"].data, b1);
            let w = &m.initializers["w0"];
            assert_eq!(w.data.len(), 6);
        }
        let gemm = parse_model(&write_mlp(3, &layers, LayerStyle::GemmTransB)).unwrap();
        assert_eq!(gemm.nodes[0].attr_i("transB", 0), 1);
        assert_eq!(gemm.nodes[0].attr_f("alpha", 0.0), 1.0);
    }

    #[test]
    fn rejects_truncated_input() {
        let bytes = write_mlp(2, &[(vec![1.0, 2.0], vec![0.0])], LayerStyle::GemmPlain);
        assert!(parse_model(&bytes[..bytes.len() / 2]).is_err());
        assert!(parse_model(&[]).is_err());
    }
}
