//! Образ программы (`.npub`): конфигурация машины, код, начальное содержимое DRAM,
//! описание входа/выхода и (необязательно) квантованная модель для CPU-эталона.
//!
//! Формат: магия `NPUB`, версия (u32), затем секции `tag[4] | len:u32 | payload`.

use crate::isa::{Instr, INSTR_BYTES};
use crate::quant::QModel;
use crate::util::{put_u32, ByteReader};
use crate::{bail, Result};

pub const MAGIC: &[u8; 4] = b"NPUB";
pub const VERSION: u32 = 1;

/// Параметры микроархитектуры. Входят в образ, поэтому запуск воспроизводим.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Config {
    /// Размер систолического массива N×N.
    pub array: u32,
    /// Объём SRAM (scratchpad), байт.
    pub sram_bytes: u32,
    /// Число строк аккумулятора (строка = N int32).
    pub acc_rows: u32,
    /// Объём DRAM, байт.
    pub dram_bytes: u32,
    /// Пропускная способность DMA, байт/такт.
    pub dma_bw: u32,
    /// Фиксированная задержка запуска DMA-передачи, тактов.
    pub dma_setup: u32,
    /// Задержка конвейера VPU, тактов.
    pub vpu_lat: u32,
}

impl Default for Config {
    fn default() -> Self {
        Config {
            array: 16,
            sram_bytes: 256 * 1024,
            acc_rows: 2048,
            dram_bytes: 16 * 1024 * 1024,
            dma_bw: 16,
            dma_setup: 20,
            vpu_lat: 4,
        }
    }
}

impl Config {
    pub const KEYS: [&'static str; 7] = ["array", "sram", "acc_rows", "dram", "dma_bw", "dma_setup", "vpu_lat"];

    pub fn set(&mut self, key: &str, v: u32) -> Result<()> {
        match key {
            "array" => self.array = v,
            "sram" => self.sram_bytes = v,
            "acc_rows" => self.acc_rows = v,
            "dram" => self.dram_bytes = v,
            "dma_bw" => self.dma_bw = v,
            "dma_setup" => self.dma_setup = v,
            "vpu_lat" => self.vpu_lat = v,
            _ => bail!("unknown config key '{key}' (expected one of {:?})", Self::KEYS),
        }
        Ok(())
    }

    pub fn validate(&self) -> Result<()> {
        if !(2..=128).contains(&self.array) {
            bail!("array must be in 2..=128");
        }
        if self.sram_bytes < 4096 || self.acc_rows == 0 || self.dram_bytes < 4096 {
            bail!("memories are too small");
        }
        if self.dma_bw == 0 {
            bail!("dma_bw must be >= 1");
        }
        Ok(())
    }

    /// Задержка конвейера массива: строка входит на такте 0, последний результат — через 2N-1.
    pub fn mxu_pipe(&self) -> u64 {
        2 * self.array as u64 - 1
    }

    pub fn peak_macs_per_cycle(&self) -> u64 {
        (self.array as u64) * (self.array as u64)
    }
}

/// Непрерывный кусок начального содержимого DRAM.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Segment {
    pub addr: u32,
    pub data: Vec<u8>,
}

/// Описание ввода/вывода: где лежат входные данные и результат.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Io {
    pub input_addr: u32,
    pub input_len: u32,
    pub output_addr: u32,
    pub output_len: u32,
    /// Число образцов, обрабатываемых программой за один запуск.
    pub batch: u32,
    pub in_dim: u32,
    /// Шаг строки входа (элементов int8, с выравниванием до N).
    pub in_stride: u32,
    pub out_dim: u32,
    /// Шаг строки выхода (элементов int32, с выравниванием до N).
    pub out_stride: u32,
    pub in_scale: f32,
}

#[derive(Clone, Debug)]
pub struct Image {
    pub cfg: Config,
    pub program: Vec<Instr>,
    pub segments: Vec<Segment>,
    pub io: Io,
    pub qmodel: Option<QModel>,
}

impl Image {
    pub fn new(cfg: Config) -> Self {
        Image { cfg, program: vec![], segments: vec![], io: Io::default(), qmodel: None }
    }

    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(MAGIC);
        put_u32(&mut out, VERSION);

        let mut conf = Vec::new();
        for v in [
            self.cfg.array,
            self.cfg.sram_bytes,
            self.cfg.acc_rows,
            self.cfg.dram_bytes,
            self.cfg.dma_bw,
            self.cfg.dma_setup,
            self.cfg.vpu_lat,
        ] {
            put_u32(&mut conf, v);
        }
        section(&mut out, b"CONF", &conf);

        let mut prog = Vec::with_capacity(self.program.len() * INSTR_BYTES);
        for i in &self.program {
            prog.extend_from_slice(&i.to_bytes()?);
        }
        section(&mut out, b"PROG", &prog);

        let mut data = Vec::new();
        put_u32(&mut data, self.segments.len() as u32);
        for s in &self.segments {
            put_u32(&mut data, s.addr);
            put_u32(&mut data, s.data.len() as u32);
            data.extend_from_slice(&s.data);
        }
        section(&mut out, b"DATA", &data);

        let io = &self.io;
        let mut b = Vec::new();
        for v in [
            io.input_addr,
            io.input_len,
            io.output_addr,
            io.output_len,
            io.batch,
            io.in_dim,
            io.in_stride,
            io.out_dim,
            io.out_stride,
            io.in_scale.to_bits(),
        ] {
            put_u32(&mut b, v);
        }
        section(&mut out, b"IO__", &b);

        if let Some(q) = &self.qmodel {
            section(&mut out, b"QMDL", &q.to_bytes());
        }
        Ok(out)
    }

    pub fn from_bytes(bytes: &[u8]) -> Result<Image> {
        let mut r = ByteReader::new(bytes);
        if r.bytes(4)? != MAGIC {
            bail!("not an NPUB image (bad magic)");
        }
        let ver = r.u32()?;
        if ver != VERSION {
            bail!("unsupported image version {ver}");
        }
        let mut img = Image::new(Config::default());
        while r.remaining() > 0 {
            let tag: [u8; 4] = r.bytes(4)?.try_into().unwrap();
            let len = r.u32()? as usize;
            let payload = r.bytes(len)?;
            let mut p = ByteReader::new(payload);
            match &tag {
                b"CONF" => {
                    img.cfg = Config {
                        array: p.u32()?,
                        sram_bytes: p.u32()?,
                        acc_rows: p.u32()?,
                        dram_bytes: p.u32()?,
                        dma_bw: p.u32()?,
                        dma_setup: p.u32()?,
                        vpu_lat: p.u32()?,
                    };
                }
                b"PROG" => {
                    if !len.is_multiple_of(INSTR_BYTES) {
                        bail!("PROG section size is not a multiple of {INSTR_BYTES}");
                    }
                    img.program = payload
                        .as_chunks::<INSTR_BYTES>()
                        .0
                        .iter()
                        .map(|c| Instr::from_bytes(c))
                        .collect::<Result<Vec<_>>>()?;
                }
                b"DATA" => {
                    let n = p.u32()?;
                    for _ in 0..n {
                        let addr = p.u32()?;
                        let l = p.u32()? as usize;
                        img.segments.push(Segment { addr, data: p.bytes(l)?.to_vec() });
                    }
                }
                b"IO__" => {
                    img.io = Io {
                        input_addr: p.u32()?,
                        input_len: p.u32()?,
                        output_addr: p.u32()?,
                        output_len: p.u32()?,
                        batch: p.u32()?,
                        in_dim: p.u32()?,
                        in_stride: p.u32()?,
                        out_dim: p.u32()?,
                        out_stride: p.u32()?,
                        in_scale: f32::from_bits(p.u32()?),
                    };
                }
                b"QMDL" => img.qmodel = Some(QModel::from_bytes(payload)?),
                _ => {} // неизвестные секции пропускаем (прямая совместимость)
            }
        }
        img.cfg.validate()?;
        Ok(img)
    }

    pub fn load(path: &str) -> Result<Image> {
        Image::from_bytes(&std::fs::read(path)?)
    }

    pub fn save(&self, path: &str) -> Result<()> {
        std::fs::write(path, self.to_bytes()?)?;
        Ok(())
    }
}

fn section(out: &mut Vec<u8>, tag: &[u8; 4], payload: &[u8]) {
    out.extend_from_slice(tag);
    put_u32(out, payload.len() as u32);
    out.extend_from_slice(payload);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn image_roundtrip() {
        let mut img = Image::new(Config::default());
        img.program = vec![Instr::DmaLd { sram: 0, dram: 64, len: 32 }, Instr::Sync, Instr::Halt];
        img.segments.push(Segment { addr: 64, data: vec![1, 2, 3, 4] });
        img.io = Io { input_addr: 64, input_len: 4, batch: 1, in_scale: 0.5, ..Io::default() };
        let bytes = img.to_bytes().unwrap();
        let back = Image::from_bytes(&bytes).unwrap();
        assert_eq!(back.cfg, img.cfg);
        assert_eq!(back.program, img.program);
        assert_eq!(back.segments, img.segments);
        assert_eq!(back.io, img.io);
    }

    #[test]
    fn rejects_garbage() {
        assert!(Image::from_bytes(b"XXXX\x01\0\0\0").is_err());
        assert!(Image::from_bytes(b"NPUB\x09\0\0\0").is_err());
        assert!(Image::from_bytes(b"NP").is_err());
    }
}
