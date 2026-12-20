//! Набор данных в простом бинарном формате `NPUD` (его пишет `tools/prepare_data.py`).
//!
//! ```text
//! "NPUD" | version:u32=1 | count:u32 | dim:u32 | count*dim f32 (LE) | count u8 labels
//! ```

use crate::util::{put_u32, ByteReader};
use crate::{bail, Result};

#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    pub dim: usize,
    pub x: Vec<f32>,
    pub y: Vec<u8>,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.y.len()
    }

    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }

    pub fn row(&self, i: usize) -> &[f32] {
        &self.x[i * self.dim..(i + 1) * self.dim]
    }

    pub fn take(&self, n: usize) -> Dataset {
        let n = n.min(self.len());
        Dataset { dim: self.dim, x: self.x[..n * self.dim].to_vec(), y: self.y[..n].to_vec() }
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"NPUD".to_vec();
        put_u32(&mut out, 1);
        put_u32(&mut out, self.len() as u32);
        put_u32(&mut out, self.dim as u32);
        for v in &self.x {
            out.extend_from_slice(&v.to_le_bytes());
        }
        out.extend_from_slice(&self.y);
        out
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Dataset> {
        let mut r = ByteReader::new(bytes);
        if r.bytes(4)? != b"NPUD" {
            bail!("not an NPUD dataset (bad magic)");
        }
        let ver = r.u32()?;
        if ver != 1 {
            bail!("unsupported NPUD version {ver}");
        }
        let count = r.u32()? as usize;
        let dim = r.u32()? as usize;
        let mut x = Vec::with_capacity(count * dim);
        for _ in 0..count * dim {
            x.push(r.f32()?);
        }
        let y = r.bytes(count)?.to_vec();
        Ok(Dataset { dim, x, y })
    }

    pub fn load(path: &str) -> Result<Dataset> {
        Dataset::from_bytes(&std::fs::read(path)?)
    }

    pub fn save(&self, path: &str) -> Result<()> {
        std::fs::write(path, self.to_bytes())?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundtrip() {
        let d = Dataset { dim: 3, x: vec![0.0, 0.5, 1.0, 2.0, 3.0, 4.0], y: vec![7, 9] };
        assert_eq!(Dataset::from_bytes(&d.to_bytes()).unwrap(), d);
        assert_eq!(d.row(1), &[2.0, 3.0, 4.0]);
        assert_eq!(d.take(1).len(), 1);
        assert!(Dataset::from_bytes(b"NPUD").is_err());
    }
}
