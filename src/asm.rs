//! Текстовый ассемблер и дизассемблер NPU-IV.
//!
//! ```text
//! ; комментарий (также '#')
//! .config array=16 sram=262144 acc_rows=2048
//! .equ    A_BUF, 0x100
//! .dram8  0x0, 1, 2, 3, -4          ; начальные байты DRAM
//! .dram32 0x40, 1000, -5            ; начальные int32 (little-endian)
//! .input  0x0, 64                   ; где лежит вход (адрес, длина)
//! .output 0x400, 1024               ; где лежит результат
//!
//! dma.ld  sram=0x0 dram=0x0 len=64
//! ldw     bank=0 sram=0x0 stride=16
//! matmul  bank=0 a=0x100 stride=16 acc=0 rows=4 accum
//! vepi    dst=0x200 stride=16 acc=0 rows=4 bias=0x300 mult=1073741824 shift=31 relu
//! halt
//! ```

use crate::image::{Config, Image, Segment};
use crate::isa::Instr;
use crate::{bail, err, Result};
use std::collections::HashMap;

pub fn format_instr(i: &Instr) -> String {
    match *i {
        Instr::Nop => "nop".into(),
        Instr::Halt => "halt".into(),
        Instr::Sync => "sync".into(),
        Instr::DmaLd { sram, dram, len } => {
            format!("dma.ld sram={sram:#x} dram={dram:#x} len={len}")
        }
        Instr::DmaSt { dram, sram, len } => {
            format!("dma.st dram={dram:#x} sram={sram:#x} len={len}")
        }
        Instr::Ldw { bank, sram, stride } => format!("ldw bank={bank} sram={sram:#x} stride={stride}"),
        Instr::Matmul { bank, a, stride, acc, rows, accum } => format!(
            "matmul bank={bank} a={a:#x} stride={stride} acc={acc} rows={rows}{}",
            if accum { " accum" } else { "" }
        ),
        Instr::Vbias { acc, rows, bias } => format!("vbias acc={acc} rows={rows} bias={bias:#x}"),
        Instr::Vrelu { acc, rows } => format!("vrelu acc={acc} rows={rows}"),
        Instr::Vreq { dst, stride, acc, rows, mult, shift } => {
            format!("vreq dst={dst:#x} stride={stride} acc={acc} rows={rows} mult={mult} shift={shift}")
        }
        Instr::Vst32 { dst, stride, acc, rows } => {
            format!("vst32 dst={dst:#x} stride={stride} acc={acc} rows={rows}")
        }
        Instr::Vepi { dst, stride, acc, rows, bias, mult, shift, relu, raw32 } => format!(
            "vepi dst={dst:#x} stride={stride} acc={acc} rows={rows} bias={bias:#x} mult={mult} shift={shift}{}{}",
            if relu { " relu" } else { "" },
            if raw32 { " raw32" } else { "" }
        ),
    }
}

/// Дизассемблирование программы; `comments[i]` (если есть) добавляется к i-й инструкции.
pub fn disassemble_program(prog: &[Instr], comments: Option<&[String]>) -> String {
    let mut s = String::new();
    for (i, ins) in prog.iter().enumerate() {
        let line = format_instr(ins);
        match comments.and_then(|c| c.get(i)).filter(|c| !c.is_empty()) {
            Some(c) => s.push_str(&format!("{line:<92} ; #{i} {c}\n")),
            None => s.push_str(&format!("{line}\n")),
        }
    }
    s
}

pub fn disassemble_image(img: &Image, comments: Option<&[String]>) -> String {
    let c = &img.cfg;
    let mut s = format!(
        ".config array={} sram={} acc_rows={} dram={} dma_bw={} dma_setup={} vpu_lat={}\n",
        c.array, c.sram_bytes, c.acc_rows, c.dram_bytes, c.dma_bw, c.dma_setup, c.vpu_lat
    );
    if img.io.input_len > 0 {
        s.push_str(&format!(".input {:#x}, {}\n", img.io.input_addr, img.io.input_len));
    }
    if img.io.output_len > 0 {
        s.push_str(&format!(".output {:#x}, {}\n", img.io.output_addr, img.io.output_len));
    }
    let total: usize = img.segments.iter().map(|x| x.data.len()).sum();
    s.push_str(&format!("; DRAM image: {} segment(s), {} bytes (omitted)\n", img.segments.len(), total));
    s.push_str(&disassemble_program(&img.program, comments));
    s
}

struct Ctx {
    equs: HashMap<String, i64>,
}

impl Ctx {
    fn int(&self, tok: &str) -> Result<i64> {
        let t = tok.trim().replace('_', "");
        if let Some(v) = self.equs.get(&t) {
            return Ok(*v);
        }
        let (neg, body) = match t.strip_prefix('-') {
            Some(r) => (true, r.to_string()),
            None => (false, t.clone()),
        };
        let v = if let Some(h) = body.strip_prefix("0x").or_else(|| body.strip_prefix("0X")) {
            i64::from_str_radix(h, 16)
        } else if let Some(b) = body.strip_prefix("0b") {
            i64::from_str_radix(b, 2)
        } else {
            body.parse::<i64>()
        }
        .map_err(|_| err!("bad number or unknown symbol '{tok}'"))?;
        Ok(if neg { -v } else { v })
    }
}

/// Именованные операнды одной строки: `key=value` и флаги без значения.
struct Operands {
    kv: HashMap<String, String>,
    flags: Vec<String>,
}

impl Operands {
    fn parse(tokens: &[&str]) -> Operands {
        let mut kv = HashMap::new();
        let mut flags = vec![];
        for t in tokens {
            match t.split_once('=') {
                Some((k, v)) => {
                    kv.insert(k.to_ascii_lowercase(), v.to_string());
                }
                None => flags.push(t.to_ascii_lowercase()),
            }
        }
        Operands { kv, flags }
    }

    fn take(&mut self, ctx: &Ctx, key: &str) -> Result<i64> {
        let v = self.kv.remove(key).ok_or_else(|| err!("missing operand '{key}='"))?;
        ctx.int(&v)
    }

    fn take_u32(&mut self, ctx: &Ctx, key: &str) -> Result<u32> {
        let v = self.take(ctx, key)?;
        u32::try_from(v).map_err(|_| err!("operand '{key}' = {v} does not fit in u32"))
    }

    fn flag(&mut self, name: &str) -> bool {
        let before = self.flags.len();
        self.flags.retain(|f| f != name);
        self.flags.len() != before
    }

    fn finish(&self) -> Result<()> {
        if let Some(k) = self.kv.keys().next() {
            bail!("unexpected operand '{k}='");
        }
        if let Some(f) = self.flags.first() {
            bail!("unexpected flag '{f}'");
        }
        Ok(())
    }
}

fn parse_instr(mn: &str, toks: &[&str], ctx: &Ctx) -> Result<Instr> {
    let mut o = Operands::parse(toks);
    let ins = match mn {
        "nop" => Instr::Nop,
        "halt" => Instr::Halt,
        "sync" => Instr::Sync,
        "dma.ld" => Instr::DmaLd {
            sram: o.take_u32(ctx, "sram")?,
            dram: o.take_u32(ctx, "dram")?,
            len: o.take_u32(ctx, "len")?,
        },
        "dma.st" => Instr::DmaSt {
            dram: o.take_u32(ctx, "dram")?,
            sram: o.take_u32(ctx, "sram")?,
            len: o.take_u32(ctx, "len")?,
        },
        "ldw" => Instr::Ldw {
            bank: o.take_u32(ctx, "bank")? as u8,
            sram: o.take_u32(ctx, "sram")?,
            stride: o.take_u32(ctx, "stride")?,
        },
        "matmul" => Instr::Matmul {
            bank: o.take_u32(ctx, "bank")? as u8,
            a: o.take_u32(ctx, "a")?,
            stride: o.take_u32(ctx, "stride")?,
            acc: o.take_u32(ctx, "acc")?,
            rows: o.take_u32(ctx, "rows")?,
            accum: o.flag("accum"),
        },
        "vbias" => Instr::Vbias {
            acc: o.take_u32(ctx, "acc")?,
            rows: o.take_u32(ctx, "rows")?,
            bias: o.take_u32(ctx, "bias")?,
        },
        "vrelu" => Instr::Vrelu { acc: o.take_u32(ctx, "acc")?, rows: o.take_u32(ctx, "rows")? },
        "vreq" => Instr::Vreq {
            dst: o.take_u32(ctx, "dst")?,
            stride: o.take_u32(ctx, "stride")?,
            acc: o.take_u32(ctx, "acc")?,
            rows: o.take_u32(ctx, "rows")?,
            mult: i32::try_from(o.take(ctx, "mult")?).map_err(|_| err!("mult does not fit in i32"))?,
            shift: u8::try_from(o.take(ctx, "shift")?).map_err(|_| err!("shift must be 0..=255"))?,
        },
        "vst32" => Instr::Vst32 {
            dst: o.take_u32(ctx, "dst")?,
            stride: o.take_u32(ctx, "stride")?,
            acc: o.take_u32(ctx, "acc")?,
            rows: o.take_u32(ctx, "rows")?,
        },
        "vepi" => {
            let dst = o.take_u32(ctx, "dst")?;
            let stride = o.take_u32(ctx, "stride")?;
            let acc = o.take_u32(ctx, "acc")?;
            let rows = o.take_u32(ctx, "rows")?;
            let bias = o.take_u32(ctx, "bias")?;
            let raw32 = o.flag("raw32");
            let (mult, shift) = if raw32 && !o.kv.contains_key("mult") {
                (0, 0)
            } else {
                (
                    i32::try_from(o.take(ctx, "mult")?).map_err(|_| err!("mult does not fit in i32"))?,
                    u8::try_from(o.take(ctx, "shift")?).map_err(|_| err!("shift must be 0..=255"))?,
                )
            };
            Instr::Vepi { dst, stride, acc, rows, bias, mult, shift, relu: o.flag("relu"), raw32 }
        }
        _ => bail!("unknown mnemonic '{mn}'"),
    };
    o.finish()?;
    // проверим, что инструкция вообще кодируется (поля помещаются в разрядность)
    ins.encode()?;
    Ok(ins)
}

fn tokens(line: &str) -> Vec<&str> {
    line.split(|c: char| c.is_whitespace() || c == ',').filter(|t| !t.is_empty()).collect()
}

/// Собрать текст программы в образ.
pub fn assemble(src: &str) -> Result<Image> {
    let mut ctx = Ctx { equs: HashMap::new() };
    let mut img = Image::new(Config::default());
    for (ln, raw) in src.lines().enumerate() {
        let line = raw.split([';', '#']).next().unwrap_or("").trim();
        if line.is_empty() {
            continue;
        }
        let at = |e: crate::Error| err!("line {}: {}", ln + 1, e.0);
        let toks = tokens(line);
        let head = toks[0].to_ascii_lowercase();
        let rest = &toks[1..];
        if let Some(dir) = head.strip_prefix('.') {
            match dir {
                "config" => {
                    for kv in rest {
                        let (k, v) = kv.split_once('=').ok_or_else(|| err!("line {}: expected key=value", ln + 1))?;
                        let v = ctx.int(v).map_err(at)? as u32;
                        img.cfg.set(&k.to_ascii_lowercase(), v).map_err(at)?;
                    }
                }
                "equ" => {
                    if rest.len() != 2 {
                        bail!("line {}: .equ NAME, VALUE", ln + 1);
                    }
                    let v = ctx.int(rest[1]).map_err(at)?;
                    ctx.equs.insert(rest[0].to_string(), v);
                }
                "dram8" | "dram32" => {
                    if rest.len() < 2 {
                        bail!("line {}: .{dir} ADDR, VALUE...", ln + 1);
                    }
                    let addr = ctx.int(rest[0]).map_err(at)? as u32;
                    let mut data = Vec::new();
                    for v in &rest[1..] {
                        let x = ctx.int(v).map_err(at)?;
                        if dir == "dram8" {
                            if !(-128..=255).contains(&x) {
                                bail!("line {}: byte value {x} out of range", ln + 1);
                            }
                            data.push(x as u8);
                        } else {
                            let x = i32::try_from(x).or_else(|_| u32::try_from(x).map(|u| u as i32));
                            let x = x.map_err(|_| err!("line {}: int32 value out of range", ln + 1))?;
                            data.extend_from_slice(&x.to_le_bytes());
                        }
                    }
                    img.segments.push(Segment { addr, data });
                }
                "input" | "output" => {
                    if rest.len() != 2 {
                        bail!("line {}: .{dir} ADDR, LEN", ln + 1);
                    }
                    let a = ctx.int(rest[0]).map_err(at)? as u32;
                    let l = ctx.int(rest[1]).map_err(at)? as u32;
                    if dir == "input" {
                        img.io.input_addr = a;
                        img.io.input_len = l;
                    } else {
                        img.io.output_addr = a;
                        img.io.output_len = l;
                    }
                }
                _ => bail!("line {}: unknown directive '.{dir}'", ln + 1),
            }
        } else {
            let ins = parse_instr(&head, rest, &ctx).map_err(at)?;
            img.program.push(ins);
        }
    }
    img.cfg.validate()?;
    Ok(img)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn program_roundtrips_through_text() {
        let prog = vec![
            Instr::DmaLd { sram: 0x100, dram: 0x2000, len: 800 },
            Instr::Ldw { bank: 1, sram: 0x100, stride: 16 },
            Instr::Matmul { bank: 1, a: 0x4000, stride: 784, acc: 16, rows: 16, accum: true },
            Instr::Matmul { bank: 0, a: 0x4000, stride: 784, acc: 0, rows: 16, accum: false },
            Instr::Vbias { acc: 0, rows: 16, bias: 0x40 },
            Instr::Vrelu { acc: 0, rows: 16 },
            Instr::Vreq { dst: 0x800, stride: 128, acc: 0, rows: 16, mult: 1_234_567_890, shift: 40 },
            Instr::Vst32 { dst: 0x900, stride: 64, acc: 0, rows: 16 },
            Instr::Vepi {
                dst: 0xA00,
                stride: 128,
                acc: 0,
                rows: 16,
                bias: 0x40,
                mult: -5,
                shift: 33,
                relu: true,
                raw32: false,
            },
            Instr::Vepi {
                dst: 0xB00,
                stride: 64,
                acc: 0,
                rows: 16,
                bias: 0x40,
                mult: 0,
                shift: 0,
                relu: false,
                raw32: true,
            },
            Instr::Sync,
            Instr::Nop,
            Instr::DmaSt { dram: 0x9000, sram: 0xB00, len: 1024 },
            Instr::Halt,
        ];
        let text = disassemble_program(&prog, None);
        let img = assemble(&text).unwrap();
        assert_eq!(img.program, prog);
    }

    #[test]
    fn directives_and_symbols() {
        let src = "
            .config array=8
            .equ BUF, 0x40
            .dram8 0x10, 1, -2, 0xFF
            .dram32 0x20, -7, 100000
            .input 0x10, 3
            .output 0x20, 8
            dma.ld sram=BUF dram=0x10 len=3 ; load
            halt
        ";
        let img = assemble(src).unwrap();
        assert_eq!(img.cfg.array, 8);
        assert_eq!(img.segments[0].data, vec![1, 0xFE, 0xFF]);
        assert_eq!(img.segments[1].data, [(-7i32).to_le_bytes(), 100000i32.to_le_bytes()].concat());
        assert_eq!(img.program[0], Instr::DmaLd { sram: 0x40, dram: 0x10, len: 3 });
        assert_eq!((img.io.input_addr, img.io.input_len), (0x10, 3));
    }

    #[test]
    fn errors_are_reported_with_line_numbers() {
        let e = assemble("nop\nfoo bar=1\n").unwrap_err();
        assert!(e.0.contains("line 2"), "{}", e.0);
        let e = assemble("ldw bank=0 sram=0 stride=16 extra=1").unwrap_err();
        assert!(e.0.contains("extra"), "{}", e.0);
        assert!(assemble("matmul bank=0 a=0 stride=16 acc=0").is_err());
    }
}
