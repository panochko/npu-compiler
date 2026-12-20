//! Цикл-точный симулятор NPU-IV.
//!
//! Модель исполнения (подробно — `docs/ARCHITECTURE.md`):
//!
//! * Фронтенд выдаёт **одну инструкцию за такт, строго по порядку**. Инструкция стартует,
//!   когда свободен её исполнительный блок (DMA / WLD / MXU / VPU) и сняты все
//!   **зависимости по данным** (RAW/WAR/WAW), отслеживаемые по диапазонам SRAM, строкам ACC
//!   и банкам весов (scoreboard). Пока инструкция ждёт, фронтенд стоит.
//! * Блоки работают параллельно: это даёт перекрытие DMA следующего тайла с вычислением
//!   текущего (double buffering) и перекрытие эпилога VPU со следующим тайлом MXU.
//! * Функционально инструкция выполняется в момент старта; так как конфликтующие обращения
//!   упорядочены scoreboard-ом, результат совпадает с последовательной семантикой.
//!
//! Временные параметры:
//!
//! | операция | занятость блока | результат готов через |
//! |----------|-----------------|-----------------------|
//! | `dma.*`  | `setup + ceil(len/bw)` | то же |
//! | `ldw`    | `N`             | `N` |
//! | `matmul` | `rows`          | `rows + 2N-1` (заполнение/опустошение массива) |
//! | `v*`     | `rows`          | `rows + vpu_lat` |

use crate::image::{Config, Segment};
use crate::isa::{Engine, Instr, ENGINE_NAMES};
use crate::{bail, err, Result};
use std::collections::BTreeMap;
use std::fmt::Write as _;

const RES_SRAM: u8 = 0;
const RES_ACC: u8 = 1;
const RES_WBANK0: u8 = 2; // 2 и 3 — банки весов

#[derive(Clone, Debug, Default)]
pub struct Metrics {
    pub cycles: u64,
    pub instrs: u64,
    /// Занятость блоков (такты): DMA, WLD, MXU, VPU.
    pub busy: [u64; 4],
    pub stall_engine: u64,
    pub stall_hazard: u64,
    pub stall_sync: u64,
    /// MAC-операции, выполненные массивом (с учётом заполнения до N×N).
    pub macs: u64,
    pub dram_read: u64,
    pub dram_write: u64,
    /// SRAM -> систолический массив: активации + веса, байт.
    pub sram_to_mxu: u64,
    pub acc_read: u64,
    pub acc_write: u64,
    /// Записи VPU в SRAM, байт.
    pub sram_write_vpu: u64,
    pub vpu_passes: u64,
    pub counts: BTreeMap<&'static str, u64>,
}

impl Metrics {
    pub fn util(&self, e: Engine) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            self.busy[e as usize] as f64 / self.cycles as f64
        }
    }

    /// Доля пиковой MAC-производительности, реально использованная массивом.
    pub fn mac_util(&self, cfg: &Config) -> f64 {
        if self.cycles == 0 {
            0.0
        } else {
            self.macs as f64 / (self.cycles as f64 * cfg.peak_macs_per_cycle() as f64)
        }
    }

    pub fn report(&self, cfg: &Config) -> String {
        let mut s = String::new();
        let _ = writeln!(s, "cycles             : {}", self.cycles);
        let _ = writeln!(s, "instructions       : {}", self.instrs);
        let counts: Vec<String> = self.counts.iter().map(|(k, v)| format!("{k} {v}")).collect();
        let _ = writeln!(s, "  by opcode        : {}", counts.join(", "));
        let _ = writeln!(s, "engine utilization :");
        for (i, name) in ENGINE_NAMES.iter().enumerate() {
            let _ = writeln!(
                s,
                "  {name}              : {:>6.2} %  ({} busy cycles)",
                100.0 * self.busy[i] as f64 / self.cycles.max(1) as f64,
                self.busy[i]
            );
        }
        let _ = writeln!(
            s,
            "MXU MAC utilization: {:.2} %  ({} MACs executed, {:.1} MAC/cycle of {} peak)",
            100.0 * self.mac_util(cfg),
            self.macs,
            self.macs as f64 / self.cycles.max(1) as f64,
            cfg.peak_macs_per_cycle()
        );
        let _ = writeln!(
            s,
            "frontend stalls    : waiting for engine {}, waiting for data {}, sync {} cycles",
            self.stall_engine, self.stall_hazard, self.stall_sync
        );
        let _ = writeln!(s, "memory traffic     :");
        let _ = writeln!(s, "  DRAM -> SRAM     : {} B", self.dram_read);
        let _ = writeln!(s, "  SRAM -> DRAM     : {} B", self.dram_write);
        let _ = writeln!(s, "  SRAM -> MXU      : {} B (activations + weights)", self.sram_to_mxu);
        let _ = writeln!(s, "  ACC read/write   : {} B / {} B", self.acc_read, self.acc_write);
        let _ = writeln!(s, "  VPU -> SRAM      : {} B in {} vector passes", self.sram_write_vpu, self.vpu_passes);
        s
    }

    pub fn to_json(&self, cfg: &Config) -> String {
        let counts: Vec<String> = self.counts.iter().map(|(k, v)| format!("\"{k}\": {v}")).collect();
        format!(
            "{{\"cycles\": {}, \"instructions\": {}, \"busy\": {{\"dma\": {}, \"wld\": {}, \"mxu\": {}, \"vpu\": {}}}, \
\"mac_utilization\": {:.6}, \"macs\": {}, \"stalls\": {{\"engine\": {}, \"data\": {}, \"sync\": {}}}, \
\"traffic_bytes\": {{\"dram_read\": {}, \"dram_write\": {}, \"sram_to_mxu\": {}, \"acc_read\": {}, \"acc_write\": {}, \"vpu_to_sram\": {}}}, \
\"vpu_passes\": {}, \"opcodes\": {{{}}}}}",
            self.cycles,
            self.instrs,
            self.busy[0],
            self.busy[1],
            self.busy[2],
            self.busy[3],
            self.mac_util(cfg),
            self.macs,
            self.stall_engine,
            self.stall_hazard,
            self.stall_sync,
            self.dram_read,
            self.dram_write,
            self.sram_to_mxu,
            self.acc_read,
            self.acc_write,
            self.sram_write_vpu,
            self.vpu_passes,
            counts.join(", ")
        )
    }
}

#[derive(Clone, Debug)]
pub struct TraceEntry {
    pub idx: usize,
    pub instr: Instr,
    /// Такт, когда фронтенд готов выдать инструкцию.
    pub issue: u64,
    /// Такт фактического старта (после ожидания блока и данных).
    pub start: u64,
    /// Такт, когда результаты инструкции доступны.
    pub done: u64,
}

#[derive(Clone, Debug, Default)]
pub struct RunOpts {
    pub trace: bool,
}

pub struct RunReport {
    pub metrics: Metrics,
    pub trace: Vec<TraceEntry>,
}

struct Rec {
    res: u8,
    lo: u64,
    hi: u64,
    write: bool,
    done: u64,
    mxu_acc: bool,
}

struct Access {
    res: u8,
    lo: u64,
    hi: u64,
    write: bool,
    off: u64,
    mxu_acc: bool,
}

struct Plan {
    engine: Option<Engine>,
    busy: u64,
    done_off: u64,
    acc: Vec<Access>,
}

pub struct Sim {
    pub cfg: Config,
    pub dram: Vec<u8>,
    pub sram: Vec<u8>,
    pub acc: Vec<i32>,
    wbank: [Vec<i8>; 2],
}

fn ceil_div(a: u64, b: u64) -> u64 {
    a.div_ceil(b)
}

/// Реквантизация: round-half-up((acc*mult) / 2^shift) с насыщением в int8.
#[inline]
pub fn requant_i8(acc: i32, mult: i32, shift: u8) -> i8 {
    let p = acc as i64 * mult as i64 + (1i64 << (shift - 1));
    (p >> shift).clamp(-128, 127) as i8
}

impl Sim {
    pub fn new(cfg: Config) -> Result<Sim> {
        cfg.validate()?;
        let n = cfg.array as usize;
        Ok(Sim {
            dram: vec![0; cfg.dram_bytes as usize],
            sram: vec![0; cfg.sram_bytes as usize],
            acc: vec![0; cfg.acc_rows as usize * n],
            wbank: [vec![0; n * n], vec![0; n * n]],
            cfg,
        })
    }

    pub fn load(&mut self, segments: &[Segment]) -> Result<()> {
        for s in segments {
            let (a, l) = (s.addr as usize, s.data.len());
            if a + l > self.dram.len() {
                bail!("segment at {:#x} (+{l} bytes) does not fit in DRAM", s.addr);
            }
            self.dram[a..a + l].copy_from_slice(&s.data);
        }
        Ok(())
    }

    /// Сбросить SRAM/ACC/банки весов (DRAM не трогаем).
    pub fn reset_onchip(&mut self) {
        self.sram.iter_mut().for_each(|b| *b = 0);
        self.acc.iter_mut().for_each(|b| *b = 0);
        self.wbank.iter_mut().for_each(|b| b.iter_mut().for_each(|v| *v = 0));
    }

    pub fn write_dram(&mut self, addr: u32, data: &[u8]) -> Result<()> {
        let a = addr as usize;
        if a + data.len() > self.dram.len() {
            bail!("DRAM write out of range");
        }
        self.dram[a..a + data.len()].copy_from_slice(data);
        Ok(())
    }

    pub fn read_dram(&self, addr: u32, len: usize) -> Result<&[u8]> {
        let a = addr as usize;
        if a + len > self.dram.len() {
            bail!("DRAM read out of range");
        }
        Ok(&self.dram[a..a + len])
    }

    // ---------------------------------------------------------------- планирование (тайминги)

    fn chk_sram(&self, lo: u64, hi: u64) -> Result<()> {
        if hi > self.cfg.sram_bytes as u64 {
            bail!("SRAM range [{lo:#x}, {hi:#x}) exceeds SRAM size {:#x}", self.cfg.sram_bytes);
        }
        Ok(())
    }

    fn chk_acc(&self, lo: u64, rows: u64) -> Result<()> {
        if rows == 0 {
            bail!("rows must be >= 1");
        }
        if lo + rows > self.cfg.acc_rows as u64 {
            bail!("ACC rows [{lo}, {}) exceed ACC size {}", lo + rows, self.cfg.acc_rows);
        }
        Ok(())
    }

    fn plan(&self, ins: &Instr) -> Result<Plan> {
        let n = self.cfg.array as u64;
        let lat = self.cfg.vpu_lat as u64;
        let mut p = Plan { engine: ins.engine(), busy: 0, done_off: 0, acc: vec![] };
        let mut add = |res: u8, lo: u64, hi: u64, write: bool, off: u64, mxu_acc: bool| {
            p.acc.push(Access { res, lo, hi, write, off, mxu_acc })
        };
        match *ins {
            Instr::Nop | Instr::Halt | Instr::Sync => {}
            Instr::DmaLd { sram, dram, len } | Instr::DmaSt { dram, sram, len } => {
                if len == 0 {
                    bail!("DMA length must be >= 1");
                }
                let (s, l) = (sram as u64, len as u64);
                self.chk_sram(s, s + l)?;
                if dram as u64 + l > self.cfg.dram_bytes as u64 {
                    bail!("DRAM range [{dram:#x}, {:#x}) exceeds DRAM size", dram as u64 + l);
                }
                let d = self.cfg.dma_setup as u64 + ceil_div(l, self.cfg.dma_bw as u64);
                p.busy = d;
                p.done_off = d;
                let is_ld = matches!(ins, Instr::DmaLd { .. });
                add(RES_SRAM, s, s + l, is_ld, d, false);
            }
            Instr::Ldw { bank, sram, stride } => {
                if bank > 1 {
                    bail!("bank must be 0 or 1");
                }
                let (s, st) = (sram as u64, stride as u64);
                let hi = s + (n - 1) * st + n;
                self.chk_sram(s, hi)?;
                p.busy = n;
                p.done_off = n;
                add(RES_SRAM, s, hi, false, n, false);
                add(RES_WBANK0 + bank, 0, 1, true, n, false);
            }
            Instr::Matmul { bank, a, stride, acc, rows, .. } => {
                if bank > 1 {
                    bail!("bank must be 0 or 1");
                }
                let (s, st, r) = (a as u64, stride as u64, rows as u64);
                self.chk_acc(acc as u64, r)?;
                let hi = s + (r - 1) * st + n;
                self.chk_sram(s, hi)?;
                p.busy = r;
                p.done_off = r + self.cfg.mxu_pipe();
                add(RES_SRAM, s, hi, false, r, false);
                add(RES_WBANK0 + bank, 0, 1, false, r, false);
                add(RES_ACC, acc as u64, acc as u64 + r, true, p.done_off, true);
            }
            Instr::Vbias { acc, rows, bias } => {
                let r = rows as u64;
                self.chk_acc(acc as u64, r)?;
                self.chk_sram(bias as u64, bias as u64 + 4 * n)?;
                p.busy = r;
                p.done_off = r + lat;
                add(RES_SRAM, bias as u64, bias as u64 + 4 * n, false, r, false);
                add(RES_ACC, acc as u64, acc as u64 + r, true, p.done_off, false);
            }
            Instr::Vrelu { acc, rows } => {
                let r = rows as u64;
                self.chk_acc(acc as u64, r)?;
                p.busy = r;
                p.done_off = r + lat;
                add(RES_ACC, acc as u64, acc as u64 + r, true, p.done_off, false);
            }
            Instr::Vreq { dst, stride, acc, rows, shift, .. } => {
                if !(1..=62).contains(&shift) {
                    bail!("vreq: shift must be in 1..=62");
                }
                let (d, st, r) = (dst as u64, stride as u64, rows as u64);
                self.chk_acc(acc as u64, r)?;
                let hi = d + (r - 1) * st + n;
                self.chk_sram(d, hi)?;
                p.busy = r;
                p.done_off = r + lat;
                add(RES_ACC, acc as u64, acc as u64 + r, false, r, false);
                add(RES_SRAM, d, hi, true, p.done_off, false);
            }
            Instr::Vst32 { dst, stride, acc, rows } => {
                let (d, st, r) = (dst as u64, stride as u64, rows as u64);
                self.chk_acc(acc as u64, r)?;
                let hi = d + (r - 1) * st + 4 * n;
                self.chk_sram(d, hi)?;
                p.busy = r;
                p.done_off = r + lat;
                add(RES_ACC, acc as u64, acc as u64 + r, false, r, false);
                add(RES_SRAM, d, hi, true, p.done_off, false);
            }
            Instr::Vepi { dst, stride, acc, rows, bias, shift, raw32, .. } => {
                if !raw32 && !(1..=62).contains(&shift) {
                    bail!("vepi: shift must be in 1..=62 (or use raw32)");
                }
                let (d, st, r) = (dst as u64, stride as u64, rows as u64);
                self.chk_acc(acc as u64, r)?;
                let w = if raw32 { 4 * n } else { n };
                let hi = d + (r - 1) * st + w;
                self.chk_sram(d, hi)?;
                self.chk_sram(bias as u64, bias as u64 + 4 * n)?;
                p.busy = r;
                p.done_off = r + lat;
                add(RES_ACC, acc as u64, acc as u64 + r, false, r, false);
                add(RES_SRAM, bias as u64, bias as u64 + 4 * n, false, r, false);
                add(RES_SRAM, d, hi, true, p.done_off, false);
            }
        }
        Ok(p)
    }

    fn account(m: &mut Metrics, ins: &Instr, p: &Plan, n: u64) {
        m.instrs += 1;
        *m.counts.entry(ins.mnemonic()).or_insert(0) += 1;
        if let Some(e) = p.engine {
            m.busy[e as usize] += p.busy;
        }
        match *ins {
            Instr::DmaLd { len, .. } => m.dram_read += len as u64,
            Instr::DmaSt { len, .. } => m.dram_write += len as u64,
            Instr::Ldw { .. } => m.sram_to_mxu += n * n,
            Instr::Matmul { rows, accum, .. } => {
                let r = rows as u64;
                m.macs += r * n * n;
                m.sram_to_mxu += r * n;
                m.acc_write += r * n * 4;
                if accum {
                    m.acc_read += r * n * 4;
                }
            }
            Instr::Vbias { rows, .. } => {
                m.vpu_passes += 1;
                m.acc_read += rows as u64 * n * 4;
                m.acc_write += rows as u64 * n * 4;
            }
            Instr::Vrelu { rows, .. } => {
                m.vpu_passes += 1;
                m.acc_read += rows as u64 * n * 4;
                m.acc_write += rows as u64 * n * 4;
            }
            Instr::Vreq { rows, .. } => {
                m.vpu_passes += 1;
                m.acc_read += rows as u64 * n * 4;
                m.sram_write_vpu += rows as u64 * n;
            }
            Instr::Vst32 { rows, .. } => {
                m.vpu_passes += 1;
                m.acc_read += rows as u64 * n * 4;
                m.sram_write_vpu += rows as u64 * n * 4;
            }
            Instr::Vepi { rows, raw32, .. } => {
                m.vpu_passes += 1;
                m.acc_read += rows as u64 * n * 4;
                m.sram_write_vpu += rows as u64 * n * if raw32 { 4 } else { 1 };
            }
            _ => {}
        }
    }

    // ---------------------------------------------------------------- функциональное исполнение

    fn sram_i32(&self, at: usize) -> i32 {
        i32::from_le_bytes([self.sram[at], self.sram[at + 1], self.sram[at + 2], self.sram[at + 3]])
    }

    fn exec(&mut self, ins: &Instr) {
        let n = self.cfg.array as usize;
        match *ins {
            Instr::Nop | Instr::Halt | Instr::Sync => {}
            Instr::DmaLd { sram, dram, len } => {
                let (s, d, l) = (sram as usize, dram as usize, len as usize);
                self.sram[s..s + l].copy_from_slice(&self.dram[d..d + l]);
            }
            Instr::DmaSt { dram, sram, len } => {
                let (s, d, l) = (sram as usize, dram as usize, len as usize);
                self.dram[d..d + l].copy_from_slice(&self.sram[s..s + l]);
            }
            Instr::Ldw { bank, sram, stride } => {
                let (s, st) = (sram as usize, stride as usize);
                let wb = &mut self.wbank[bank as usize];
                for k in 0..n {
                    for c in 0..n {
                        wb[k * n + c] = self.sram[s + k * st + c] as i8;
                    }
                }
            }
            Instr::Matmul { bank, a, stride, acc, rows, accum } => {
                let (a, st, acc, rows) = (a as usize, stride as usize, acc as usize, rows as usize);
                let w = &self.wbank[bank as usize];
                let mut tmp = vec![0i32; n];
                for r in 0..rows {
                    tmp.iter_mut().for_each(|t| *t = 0);
                    let arow = a + r * st;
                    for k in 0..n {
                        let av = self.sram[arow + k] as i8 as i32;
                        if av == 0 {
                            continue;
                        }
                        let wr = &w[k * n..(k + 1) * n];
                        for (t, &wv) in tmp.iter_mut().zip(wr) {
                            *t += av * wv as i32;
                        }
                    }
                    let base = (acc + r) * n;
                    for (cell, &t) in self.acc[base..base + n].iter_mut().zip(&tmp) {
                        *cell = if accum { cell.wrapping_add(t) } else { t };
                    }
                }
            }
            Instr::Vbias { acc, rows, bias } => {
                let (acc, rows, bias) = (acc as usize, rows as usize, bias as usize);
                for c in 0..n {
                    let b = self.sram_i32(bias + 4 * c);
                    for r in 0..rows {
                        let cell = &mut self.acc[(acc + r) * n + c];
                        *cell = cell.wrapping_add(b);
                    }
                }
            }
            Instr::Vrelu { acc, rows } => {
                let (acc, rows) = (acc as usize, rows as usize);
                for v in &mut self.acc[acc * n..(acc + rows) * n] {
                    *v = (*v).max(0);
                }
            }
            Instr::Vreq { dst, stride, acc, rows, mult, shift } => {
                let (dst, st, acc, rows) = (dst as usize, stride as usize, acc as usize, rows as usize);
                for r in 0..rows {
                    for c in 0..n {
                        let v = self.acc[(acc + r) * n + c];
                        self.sram[dst + r * st + c] = requant_i8(v, mult, shift) as u8;
                    }
                }
            }
            Instr::Vst32 { dst, stride, acc, rows } => {
                let (dst, st, acc, rows) = (dst as usize, stride as usize, acc as usize, rows as usize);
                for r in 0..rows {
                    for c in 0..n {
                        let v = self.acc[(acc + r) * n + c];
                        let at = dst + r * st + 4 * c;
                        self.sram[at..at + 4].copy_from_slice(&v.to_le_bytes());
                    }
                }
            }
            Instr::Vepi { dst, stride, acc, rows, bias, mult, shift, relu, raw32 } => {
                let (dst, st, acc, rows, bias) =
                    (dst as usize, stride as usize, acc as usize, rows as usize, bias as usize);
                for c in 0..n {
                    let b = self.sram_i32(bias + 4 * c);
                    for r in 0..rows {
                        let mut v = self.acc[(acc + r) * n + c].wrapping_add(b);
                        if relu {
                            v = v.max(0);
                        }
                        if raw32 {
                            let at = dst + r * st + 4 * c;
                            self.sram[at..at + 4].copy_from_slice(&v.to_le_bytes());
                        } else {
                            self.sram[dst + r * st + c] = requant_i8(v, mult, shift) as u8;
                        }
                    }
                }
            }
        }
    }

    // ---------------------------------------------------------------- главный цикл

    pub fn run(&mut self, prog: &[Instr], opts: &RunOpts) -> Result<RunReport> {
        let n = self.cfg.array as u64;
        let mut m = Metrics::default();
        let mut trace = Vec::new();
        let mut cycle = 0u64; // самый ранний такт, когда фронтенд может выдать следующую инструкцию
        let mut free = [0u64; 4];
        let mut recs: Vec<Rec> = Vec::new();
        let mut done_max = 0u64;

        for (idx, ins) in prog.iter().enumerate() {
            let ctx = |e: crate::Error| err!("instruction #{idx} ({}): {}", ins.mnemonic(), e.0);
            let plan = self.plan(ins).map_err(ctx)?;
            let issue = cycle;
            let (start, done);
            match plan.engine {
                None => match ins {
                    Instr::Nop => {
                        start = cycle;
                        done = cycle + 1;
                        cycle += 1;
                    }
                    _ => {
                        // Sync / Halt: дождаться всех блоков
                        start = cycle.max(done_max);
                        m.stall_sync += start - cycle;
                        done = start + 1;
                        cycle = start + 1;
                    }
                },
                Some(e) => {
                    let t_engine = cycle.max(free[e as usize]);
                    let mut hz = 0u64;
                    for a in &plan.acc {
                        for r in &recs {
                            if r.res == a.res
                                && r.lo < a.hi
                                && a.lo < r.hi
                                && (r.write || a.write)
                                && !(r.mxu_acc && a.mxu_acc)
                            {
                                hz = hz.max(r.done);
                            }
                        }
                    }
                    start = t_engine.max(hz);
                    m.stall_engine += t_engine - cycle;
                    m.stall_hazard += start - t_engine;
                    free[e as usize] = start + plan.busy;
                    done = start + plan.done_off;
                    for a in &plan.acc {
                        recs.push(Rec {
                            res: a.res,
                            lo: a.lo,
                            hi: a.hi,
                            write: a.write,
                            done: start + a.off,
                            mxu_acc: a.mxu_acc,
                        });
                    }
                    done_max = done_max.max(done);
                    cycle = start + 1;
                    if recs.len() > 512 {
                        recs.retain(|r| r.done > cycle);
                    }
                }
            }
            Self::account(&mut m, ins, &plan, n);
            self.exec(ins);
            if opts.trace {
                trace.push(TraceEntry { idx, instr: *ins, issue, start, done });
            }
            if matches!(ins, Instr::Halt) {
                break;
            }
        }
        m.cycles = cycle.max(done_max);
        Ok(RunReport { metrics: m, trace })
    }
}

pub fn format_trace(trace: &[TraceEntry]) -> String {
    let mut s = String::from("   #   issue   start    done  instruction\n");
    for t in trace {
        let _ = writeln!(
            s,
            "{:>4} {:>7} {:>7} {:>7}  {}",
            t.idx,
            t.issue,
            t.start,
            t.done,
            crate::asm::format_instr(&t.instr)
        );
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    fn small_cfg() -> Config {
        Config { array: 4, sram_bytes: 4096, acc_rows: 64, dram_bytes: 8192, dma_bw: 8, dma_setup: 10, vpu_lat: 3 }
    }

    fn run(cfg: Config, prog: &[Instr]) -> (Sim, RunReport) {
        let mut sim = Sim::new(cfg).unwrap();
        let rep = sim.run(prog, &RunOpts { trace: true }).unwrap();
        (sim, rep)
    }

    #[test]
    fn dma_timing_and_copy() {
        let mut sim = Sim::new(small_cfg()).unwrap();
        sim.write_dram(0, &[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17]).unwrap();
        let rep =
            sim.run(&[Instr::DmaLd { sram: 0, dram: 0, len: 17 }, Instr::Halt], &RunOpts { trace: true }).unwrap();
        // 17 байт при 8 Б/такт = 3 такта + 10 setup = 13; halt ждёт завершения и занимает 1 такт
        assert_eq!(rep.trace[0].start, 0);
        assert_eq!(rep.trace[0].done, 13);
        assert_eq!(rep.trace[1].start, 13);
        assert_eq!(rep.metrics.cycles, 14);
        assert_eq!(&sim.sram[..17], &sim.dram[..17]);
    }

    #[test]
    fn matmul_is_correct_and_timed() {
        // N=4, веса W[k][c] = k*4+c-8, активации A[r][k] = r+k
        let cfg = small_cfg();
        let n = 4usize;
        let mut sim = Sim::new(cfg).unwrap();
        for k in 0..n {
            for c in 0..n {
                sim.sram[0x100 + k * n + c] = ((k * 4 + c) as i32 - 8) as i8 as u8;
            }
        }
        let rows = 3usize;
        for r in 0..rows {
            for k in 0..n {
                sim.sram[0x200 + r * n + k] = (r + k) as u8;
            }
        }
        let prog = [
            Instr::Ldw { bank: 0, sram: 0x100, stride: 4 },
            Instr::Matmul { bank: 0, a: 0x200, stride: 4, acc: 2, rows: 3, accum: false },
            Instr::Halt,
        ];
        let rep = sim.run(&prog, &RunOpts { trace: true }).unwrap();
        for r in 0..rows {
            for c in 0..n {
                let expect: i32 = (0..n).map(|k| (r + k) as i32 * ((k * 4 + c) as i32 - 8)).sum();
                assert_eq!(sim.acc[(2 + r) * n + c], expect, "r={r} c={c}");
            }
        }
        // ldw: [0,4); matmul ждёт данные банка весов -> стартует на 4, занимает 3 такта,
        // результат готов через rows + (2N-1) = 3 + 7 = 10 -> 14; halt стартует на 14.
        assert_eq!(rep.trace[0].done, 4);
        assert_eq!(rep.trace[1].start, 4);
        assert_eq!(rep.trace[1].done, 14);
        assert_eq!(rep.trace[2].start, 14);
        assert_eq!(rep.metrics.cycles, 15);
        assert_eq!(rep.metrics.macs, 3 * 16);
    }

    #[test]
    fn back_to_back_accumulating_matmuls_pipeline() {
        // два matmul в одни и те же строки ACC не должны ждать друг друга (порядок гарантирует MXU)
        let cfg = small_cfg();
        let prog = [
            Instr::Ldw { bank: 0, sram: 0, stride: 4 },
            Instr::Ldw { bank: 1, sram: 0, stride: 4 },
            Instr::Matmul { bank: 0, a: 0x100, stride: 4, acc: 0, rows: 8, accum: false },
            Instr::Matmul { bank: 1, a: 0x100, stride: 4, acc: 0, rows: 8, accum: true },
            Instr::Halt,
        ];
        let (_, rep) = run(cfg, &prog);
        let t = &rep.trace;
        // ldw0: [0,4); ldw1 ждёт блок загрузки весов и стартует на 4 -> [4,8).
        // Фронтенд выдаёт строго по порядку, поэтому mm0 выдаётся не раньше такта 5.
        assert_eq!(t[1].start, 4);
        assert_eq!(t[2].start, 5);
        // mm1: банк 1 готов на 8, MXU освободится на 5+8=13 -> старт на 13
        assert_eq!(t[3].start, 13);
        // и стартует он ровно когда освободился MXU, а не когда готов результат mm0 (5+8+7=20)
        assert!(t[3].start < t[2].done);
    }

    #[test]
    fn consumer_waits_for_producer_data() {
        let cfg = small_cfg();
        let n = 4u64;
        let prog = [
            Instr::Ldw { bank: 0, sram: 0, stride: 4 },
            Instr::Matmul { bank: 0, a: 0x100, stride: 4, acc: 0, rows: 4, accum: false },
            Instr::Vrelu { acc: 0, rows: 4 },
            Instr::Halt,
        ];
        let (_, rep) = run(cfg, &prog);
        let mm_done = rep.trace[1].done;
        assert_eq!(mm_done, 4 + 4 + (2 * n - 1));
        assert_eq!(rep.trace[2].start, mm_done, "vrelu must wait for the matmul result (RAW on ACC)");
    }

    #[test]
    fn independent_engines_overlap() {
        // DMA в один диапазон SRAM и LDW/MATMUL из другого — идут параллельно
        let cfg = small_cfg();
        let prog = [
            Instr::DmaLd { sram: 0x800, dram: 0, len: 64 },
            Instr::Ldw { bank: 0, sram: 0, stride: 4 },
            Instr::Matmul { bank: 0, a: 0x100, stride: 4, acc: 0, rows: 2, accum: false },
            Instr::Halt,
        ];
        let (_, rep) = run(cfg, &prog);
        let dma = &rep.trace[0];
        assert!(rep.trace[1].start < dma.done, "ldw must overlap with the DMA");
        assert!(rep.trace[2].start < dma.done, "matmul must overlap with the DMA");
    }

    #[test]
    fn war_hazard_protects_buffer_being_read() {
        // DMA пишет в буфер, который читает идущий LDW: должен дождаться окончания чтения
        let cfg = small_cfg();
        let prog =
            [Instr::Ldw { bank: 0, sram: 0, stride: 4 }, Instr::DmaLd { sram: 0, dram: 0, len: 16 }, Instr::Halt];
        let (_, rep) = run(cfg, &prog);
        assert_eq!(rep.trace[0].done, 4);
        assert_eq!(rep.trace[1].start, 4);
    }

    #[test]
    fn epilogue_requant_and_bias() {
        let cfg = small_cfg();
        let n = 4usize;
        let mut sim = Sim::new(cfg).unwrap();
        // ACC: строка 0 = [10, -20, 30, -40]; bias = [1,1,-1,-1]; mult/2^shift = 0.5
        for (c, v) in [10, -20, 30, -40].iter().enumerate() {
            sim.acc[c] = *v;
        }
        for (c, v) in [1i32, 1, -1, -1].iter().enumerate() {
            sim.sram[0x40 + 4 * c..0x40 + 4 * c + 4].copy_from_slice(&v.to_le_bytes());
        }
        let prog = [
            Instr::Vepi {
                dst: 0x80,
                stride: 4,
                acc: 0,
                rows: 1,
                bias: 0x40,
                mult: 1 << 30,
                shift: 31,
                relu: true,
                raw32: false,
            },
            Instr::Halt,
        ];
        let rep = sim.run(&prog, &RunOpts::default()).unwrap();
        // 11, -19->0 (relu), 29, -41->0   =>  *0.5 round-half-up: 6 (5.5), 0, 15 (14.5), 0
        assert_eq!(&sim.sram[0x80..0x80 + n], &[6, 0, 15, 0]);
        assert_eq!(rep.metrics.vpu_passes, 1);
    }

    #[test]
    fn errors_are_reported_with_instruction_index() {
        let mut sim = Sim::new(small_cfg()).unwrap();
        let e =
            sim.run(&[Instr::Nop, Instr::DmaLd { sram: 4000, dram: 0, len: 500 }], &RunOpts::default()).err().unwrap();
        assert!(e.0.contains("#1") && e.0.contains("SRAM"), "{}", e.0);
        let e = sim.run(&[Instr::Vrelu { acc: 63, rows: 2 }], &RunOpts::default()).err().unwrap();
        assert!(e.0.contains("ACC"), "{}", e.0);
    }
}
