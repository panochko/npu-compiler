//! Система команд NPU-IV ("NPU Instruction set, version 1").
//!
//! Инструкция занимает 192 бита (6 слов по 32 бита, little-endian):
//!
//! ```text
//! word0: [ op:8 | flags:8 | imm16:16 ]
//! word1..word5: 32-битные операнды (смысл зависит от операции)
//! ```
//!
//! Полная спецификация (семантика, тайминги, кодирование) — в `docs/ISA.md`.

use crate::{bail, Result};

pub const INSTR_WORDS: usize = 6;
pub const INSTR_BYTES: usize = INSTR_WORDS * 4;

pub mod opcode {
    pub const NOP: u8 = 0x00;
    pub const HALT: u8 = 0x01;
    pub const SYNC: u8 = 0x02;
    pub const DMA_LD: u8 = 0x10;
    pub const DMA_ST: u8 = 0x11;
    pub const LDW: u8 = 0x20;
    pub const MATMUL: u8 = 0x21;
    pub const VBIAS: u8 = 0x30;
    pub const VRELU: u8 = 0x31;
    pub const VREQ: u8 = 0x32;
    pub const VST32: u8 = 0x33;
    pub const VEPI: u8 = 0x34;
}

/// Исполнительные блоки ускорителя.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Engine {
    /// DMA: DRAM <-> SRAM.
    Dma = 0,
    /// Загрузчик весов в систолический массив (SRAM -> банк весов).
    Wld = 1,
    /// Систолический массив (матричные инструкции).
    Mxu = 2,
    /// Векторный блок (поэлементные операции над строками аккумулятора).
    Vpu = 3,
}

pub const ENGINE_NAMES: [&str; 4] = ["DMA", "WLD", "MXU", "VPU"];

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Instr {
    Nop,
    Halt,
    /// Барьер: ждёт завершения всех блоков.
    Sync,
    /// DRAM -> SRAM, `len` байт.
    DmaLd {
        sram: u32,
        dram: u32,
        len: u32,
    },
    /// SRAM -> DRAM, `len` байт.
    DmaSt {
        dram: u32,
        sram: u32,
        len: u32,
    },
    /// Загрузить тайл весов N×N (int8) из SRAM в банк `bank` (0/1).
    /// Строка k тайла лежит по адресу `sram + k*stride`.
    Ldw {
        bank: u8,
        sram: u32,
        stride: u32,
    },
    /// `rows` строк активаций (N байт каждая, шаг `stride`) через массив с весами банка
    /// `bank`; результат (int32, N лейнов) пишется/накапливается в ACC начиная со строки `acc`.
    Matmul {
        bank: u8,
        a: u32,
        stride: u32,
        acc: u32,
        rows: u32,
        accum: bool,
    },
    /// ACC[acc..acc+rows] += bias (вектор int32 из N элементов в SRAM).
    Vbias {
        acc: u32,
        rows: u32,
        bias: u32,
    },
    /// ACC[acc..acc+rows] = max(ACC, 0).
    Vrelu {
        acc: u32,
        rows: u32,
    },
    /// Реквантизация int32 -> int8: SRAM[dst + r*stride] = clamp(round(acc*mult >> shift)).
    Vreq {
        dst: u32,
        stride: u32,
        acc: u32,
        rows: u32,
        mult: i32,
        shift: u8,
    },
    /// Копия int32 из ACC в SRAM без реквантизации (`stride` — в байтах).
    Vst32 {
        dst: u32,
        stride: u32,
        acc: u32,
        rows: u32,
    },
    /// Fused-эпилог за один проход: bias + (relu) + (реквантизация | сырой int32).
    Vepi {
        dst: u32,
        stride: u32,
        acc: u32,
        rows: u32,
        bias: u32,
        mult: i32,
        shift: u8,
        relu: bool,
        raw32: bool,
    },
}

const MATMUL_ACCUM: u8 = 0x80;
const EPI_RELU: u8 = 0x01;
const EPI_RAW32: u8 = 0x02;

fn w0(op: u8, flags: u8, imm: u16) -> u32 {
    op as u32 | (flags as u32) << 8 | (imm as u32) << 16
}

fn pack_sr(stride: u32, rows: u32) -> Result<u32> {
    if stride > 0xFFFF || rows > 0xFFFF {
        bail!("stride ({stride}) and rows ({rows}) must fit in 16 bits");
    }
    Ok(stride << 16 | rows)
}

impl Instr {
    pub fn mnemonic(&self) -> &'static str {
        match self {
            Instr::Nop => "nop",
            Instr::Halt => "halt",
            Instr::Sync => "sync",
            Instr::DmaLd { .. } => "dma.ld",
            Instr::DmaSt { .. } => "dma.st",
            Instr::Ldw { .. } => "ldw",
            Instr::Matmul { .. } => "matmul",
            Instr::Vbias { .. } => "vbias",
            Instr::Vrelu { .. } => "vrelu",
            Instr::Vreq { .. } => "vreq",
            Instr::Vst32 { .. } => "vst32",
            Instr::Vepi { .. } => "vepi",
        }
    }

    pub fn engine(&self) -> Option<Engine> {
        match self {
            Instr::Nop | Instr::Halt | Instr::Sync => None,
            Instr::DmaLd { .. } | Instr::DmaSt { .. } => Some(Engine::Dma),
            Instr::Ldw { .. } => Some(Engine::Wld),
            Instr::Matmul { .. } => Some(Engine::Mxu),
            _ => Some(Engine::Vpu),
        }
    }

    pub fn encode(&self) -> Result<[u32; INSTR_WORDS]> {
        use opcode as o;
        Ok(match *self {
            Instr::Nop => [w0(o::NOP, 0, 0), 0, 0, 0, 0, 0],
            Instr::Halt => [w0(o::HALT, 0, 0), 0, 0, 0, 0, 0],
            Instr::Sync => [w0(o::SYNC, 0, 0), 0, 0, 0, 0, 0],
            Instr::DmaLd { sram, dram, len } => [w0(o::DMA_LD, 0, 0), sram, dram, len, 0, 0],
            Instr::DmaSt { dram, sram, len } => [w0(o::DMA_ST, 0, 0), dram, sram, len, 0, 0],
            Instr::Ldw { bank, sram, stride } => {
                if bank > 1 {
                    bail!("ldw: bank must be 0 or 1");
                }
                [w0(o::LDW, bank, 0), sram, stride, 0, 0, 0]
            }
            Instr::Matmul { bank, a, stride, acc, rows, accum } => {
                if bank > 1 {
                    bail!("matmul: bank must be 0 or 1");
                }
                let f = bank | if accum { MATMUL_ACCUM } else { 0 };
                [w0(o::MATMUL, f, 0), a, stride, acc, rows, 0]
            }
            Instr::Vbias { acc, rows, bias } => [w0(o::VBIAS, 0, 0), acc, rows, bias, 0, 0],
            Instr::Vrelu { acc, rows } => [w0(o::VRELU, 0, 0), acc, rows, 0, 0, 0],
            Instr::Vreq { dst, stride, acc, rows, mult, shift } => {
                [w0(o::VREQ, 0, shift as u16), dst, pack_sr(stride, rows)?, acc, 0, mult as u32]
            }
            Instr::Vst32 { dst, stride, acc, rows } => [w0(o::VST32, 0, 0), dst, pack_sr(stride, rows)?, acc, 0, 0],
            Instr::Vepi { dst, stride, acc, rows, bias, mult, shift, relu, raw32 } => {
                let f = if relu { EPI_RELU } else { 0 } | if raw32 { EPI_RAW32 } else { 0 };
                [w0(o::VEPI, f, shift as u16), dst, pack_sr(stride, rows)?, acc, bias, mult as u32]
            }
        })
    }

    pub fn decode(w: [u32; INSTR_WORDS]) -> Result<Instr> {
        use opcode as o;
        let op = (w[0] & 0xFF) as u8;
        let flags = ((w[0] >> 8) & 0xFF) as u8;
        let imm = (w[0] >> 16) as u16;
        let (stride, rows) = (w[2] >> 16, w[2] & 0xFFFF);
        Ok(match op {
            o::NOP => Instr::Nop,
            o::HALT => Instr::Halt,
            o::SYNC => Instr::Sync,
            o::DMA_LD => Instr::DmaLd { sram: w[1], dram: w[2], len: w[3] },
            o::DMA_ST => Instr::DmaSt { dram: w[1], sram: w[2], len: w[3] },
            o::LDW => Instr::Ldw { bank: flags & 0x0F, sram: w[1], stride: w[2] },
            o::MATMUL => Instr::Matmul {
                bank: flags & 0x0F,
                a: w[1],
                stride: w[2],
                acc: w[3],
                rows: w[4],
                accum: flags & MATMUL_ACCUM != 0,
            },
            o::VBIAS => Instr::Vbias { acc: w[1], rows: w[2], bias: w[3] },
            o::VRELU => Instr::Vrelu { acc: w[1], rows: w[2] },
            o::VREQ => Instr::Vreq { dst: w[1], stride, acc: w[3], rows, mult: w[5] as i32, shift: imm as u8 },
            o::VST32 => Instr::Vst32 { dst: w[1], stride, acc: w[3], rows },
            o::VEPI => Instr::Vepi {
                dst: w[1],
                stride,
                acc: w[3],
                rows,
                bias: w[4],
                mult: w[5] as i32,
                shift: imm as u8,
                relu: flags & EPI_RELU != 0,
                raw32: flags & EPI_RAW32 != 0,
            },
            _ => bail!("unknown opcode {op:#04x}"),
        })
    }

    pub fn to_bytes(&self) -> Result<[u8; INSTR_BYTES]> {
        let words = self.encode()?;
        let mut out = [0u8; INSTR_BYTES];
        for (i, w) in words.iter().enumerate() {
            out[i * 4..i * 4 + 4].copy_from_slice(&w.to_le_bytes());
        }
        Ok(out)
    }

    pub fn from_bytes(b: &[u8]) -> Result<Instr> {
        if b.len() != INSTR_BYTES {
            bail!("instruction must be {INSTR_BYTES} bytes, got {}", b.len());
        }
        let mut w = [0u32; INSTR_WORDS];
        for (i, c) in b.as_chunks::<4>().0.iter().enumerate() {
            w[i] = u32::from_le_bytes([c[0], c[1], c[2], c[3]]);
        }
        Instr::decode(w)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn samples() -> Vec<Instr> {
        vec![
            Instr::Nop,
            Instr::Halt,
            Instr::Sync,
            Instr::DmaLd { sram: 0x100, dram: 0xDEAD00, len: 4096 },
            Instr::DmaSt { dram: 0x40, sram: 0x20, len: 7 },
            Instr::Ldw { bank: 1, sram: 0x4000, stride: 16 },
            Instr::Matmul { bank: 0, a: 0x800, stride: 784, acc: 33, rows: 32, accum: true },
            Instr::Matmul { bank: 1, a: 0, stride: 16, acc: 0, rows: 1, accum: false },
            Instr::Vbias { acc: 5, rows: 8, bias: 0x1000 },
            Instr::Vrelu { acc: 9, rows: 2 },
            Instr::Vreq { dst: 0x300, stride: 128, acc: 0, rows: 16, mult: -123456789, shift: 37 },
            Instr::Vst32 { dst: 0x20, stride: 64, acc: 16, rows: 4 },
            Instr::Vepi {
                dst: 0x500,
                stride: 128,
                acc: 32,
                rows: 16,
                bias: 0x900,
                mult: 1_500_000_000,
                shift: 41,
                relu: true,
                raw32: false,
            },
            Instr::Vepi {
                dst: 0x500,
                stride: 64,
                acc: 0,
                rows: 3,
                bias: 0x10,
                mult: 0,
                shift: 0,
                relu: false,
                raw32: true,
            },
        ]
    }

    #[test]
    fn encode_decode_roundtrip() {
        for i in samples() {
            let w = i.encode().unwrap();
            assert_eq!(Instr::decode(w).unwrap(), i, "{i:?}");
            let b = i.to_bytes().unwrap();
            assert_eq!(Instr::from_bytes(&b).unwrap(), i);
        }
    }

    #[test]
    fn rejects_bad_fields() {
        assert!(Instr::Ldw { bank: 2, sram: 0, stride: 16 }.encode().is_err());
        assert!(Instr::Vrelu { acc: 0, rows: 1 }.encode().is_ok());
        assert!(Instr::Vst32 { dst: 0, stride: 70000, acc: 0, rows: 1 }.encode().is_err());
        assert!(Instr::decode([0xFF, 0, 0, 0, 0, 0]).is_err());
    }
}
