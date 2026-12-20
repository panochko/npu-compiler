//! Кодогенерация: квантованная сеть -> образ программы NPU.
//!
//! Схема для слоя `Y[B×N] = act(X[B×K]·W[K×N] + b)` на массиве A×A:
//!
//! * Выходные колонки режутся на тайлы по A, батч — на блоки по `rb` строк (ограничены ACC),
//!   `K` — на тайлы по A (накопление в ACC через `matmul accum`).
//! * Веса заранее нарезаны компилятором на тайлы A×A (в DRAM лежат уже в порядке использования),
//!   один тайл = одна DMA-передача + один `ldw`.
//! * **tiling** — описанная выше нарезка; без неё слой не поместился бы в массив/SRAM.
//! * **fusion** — bias + ReLU + реквантизация выполняются одним проходом VPU (`vepi`) прямо над
//!   аккумулятором, без промежуточных записей в SRAM и отдельных проходов `vbias`/`vrelu`/`vreq`.
//! * **double buffering** — тайлы весов и банки весов чередуются, DMA следующего тайла идёт
//!   параллельно с матричным умножением текущего (зависимости проверяет scoreboard симулятора).

use crate::image::{Config, Image, Io, Segment};
use crate::isa::Instr;
use crate::quant::{quantize_input, QLayer, QModel};
use crate::util::align_up;
use crate::{bail, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Options {
    /// Объединять bias+ReLU+реквантизацию в один проход VPU.
    pub fuse: bool,
    /// Включить tiling с двойной буферизацией (иначе — наивная схема: один тайл за раз).
    pub tile: bool,
    /// Размер батча (число образцов за запуск).
    pub batch: u32,
}

impl Default for Options {
    fn default() -> Self {
        Options { fuse: true, tile: true, batch: 16 }
    }
}

impl Options {
    pub fn naive(batch: u32) -> Self {
        Options { fuse: false, tile: false, batch }
    }
}

#[derive(Debug)]
pub struct Compiled {
    pub image: Image,
    /// Человекочитаемые пометки к инструкциям (для дизассемблера).
    pub comments: Vec<String>,
}

struct Emitter {
    prog: Vec<Instr>,
    comments: Vec<String>,
    note: String,
}

impl Emitter {
    fn push(&mut self, i: Instr) {
        self.prog.push(i);
        self.comments.push(self.note.clone());
    }
}

struct Dram {
    segs: Vec<Segment>,
    top: u32,
    limit: u32,
}

impl Dram {
    fn alloc(&mut self, data: Vec<u8>, align: u32) -> Result<u32> {
        let addr = align_up(self.top as usize, align as usize) as u32;
        self.reserve(addr, data.len() as u32)?;
        if !data.is_empty() {
            self.segs.push(Segment { addr, data });
        }
        Ok(addr)
    }

    fn reserve(&mut self, addr: u32, len: u32) -> Result<()> {
        let end = addr as u64 + len as u64;
        if end > self.limit as u64 {
            bail!("DRAM overflow: need {end} bytes, have {}", self.limit);
        }
        self.top = end as u32;
        Ok(())
    }
}

/// Куда лежат подготовленные константы слоя в DRAM.
struct LayerData {
    /// Тайлы весов, порядок: для nt (колонки) → для kt (по K). Размер тайла A*A.
    w_addr: u32,
    bias_addr: u32,
    kt: usize,
    nt: usize,
}

fn pack_layer(l: &QLayer, a: usize, dram: &mut Dram) -> Result<LayerData> {
    let kt = l.k.div_ceil(a);
    let nt = l.n.div_ceil(a);
    let mut w = vec![0u8; kt * nt * a * a];
    for t_n in 0..nt {
        for t_k in 0..kt {
            let base = (t_n * kt + t_k) * a * a;
            for kk in 0..a {
                for cc in 0..a {
                    let (k, n) = (t_k * a + kk, t_n * a + cc);
                    if k < l.k && n < l.n {
                        w[base + kk * a + cc] = l.w[k * l.n + n] as u8;
                    }
                }
            }
        }
    }
    let mut bias = vec![0u8; nt * a * 4];
    for (i, b) in l.bias.iter().enumerate() {
        bias[i * 4..i * 4 + 4].copy_from_slice(&b.to_le_bytes());
    }
    let w_addr = dram.alloc(w, 64)?;
    let bias_addr = dram.alloc(bias, 64)?;
    Ok(LayerData { w_addr, bias_addr, kt, nt })
}

/// Максимум строк батча, которые одновременно помещаются в ACC для одного тайла колонок.
fn rows_per_block(cfg: &Config, batch: usize) -> usize {
    (cfg.acc_rows as usize).min(batch).max(1)
}

pub fn compile(model: &QModel, cfg: &Config, opts: &Options) -> Result<Compiled> {
    cfg.validate()?;
    if opts.batch == 0 {
        bail!("batch must be >= 1");
    }
    let a = cfg.array as usize;
    let batch = opts.batch as usize;
    let mut dram = Dram { segs: vec![], top: 0, limit: cfg.dram_bytes };

    // ---- раскладка DRAM: вход, выход, затем константы слоёв
    let in_stride = align_up(model.in_dim, a);
    let in_addr = dram.alloc(vec![0u8; 0], 64).map(|_| align_up(dram.top as usize, 64) as u32)?;
    dram.reserve(in_addr, (batch * in_stride) as u32)?;
    let out_dim = model.out_dim();
    let out_stride = align_up(out_dim, a);
    let out_addr = align_up(dram.top as usize, 64) as u32;
    dram.reserve(out_addr, (batch * out_stride * 4) as u32)?;
    // межслойные активации (int8, строка выровнена до A) тоже лежат в DRAM только в наивном режиме
    let ld: Vec<LayerData> = model.layers.iter().map(|l| pack_layer(l, a, &mut dram)).collect::<Result<_>>()?;

    // ---- раскладка SRAM
    let mut sram_top = 0usize;
    let mut salloc = |bytes: usize| -> Result<usize> {
        let at = align_up(sram_top, 64);
        sram_top = at + bytes;
        if sram_top > cfg.sram_bytes as usize {
            bail!("SRAM overflow while compiling: need {sram_top} bytes, have {}", cfg.sram_bytes);
        }
        Ok(at)
    };
    let max_width = model.layers.iter().map(|l| align_up(l.k, a).max(align_up(l.n, a))).max().unwrap_or(a);
    let in_w = align_up(model.in_dim, a);
    let act_cols = max_width.max(in_w);
    // два буфера активаций (ping-pong между слоями)
    let rb_cap = rows_per_block(cfg, batch);
    let act_bytes = rb_cap * act_cols;
    let act0 = salloc(act_bytes)?;
    let act1 = salloc(act_bytes)?;
    // буферы для тайлов весов (двойная буферизация)
    let wbuf = [salloc(a * a)?, salloc(a * a)?];
    // bias тайла + буфер сырых логитов
    let bias_buf = [salloc(a * 4)?, salloc(a * 4)?];
    let logit_buf = salloc(rb_cap * out_stride.max(a) * 4)?;

    let mut em = Emitter { prog: vec![], comments: vec![], note: String::new() };
    let nbanks = 2usize;

    // Блок батча: если ACC не вмещает весь батч за раз, режем батч на блоки.
    let rb = rb_cap;
    let blocks: Vec<(usize, usize)> = (0..batch).step_by(rb).map(|s| (s, rb.min(batch - s))).collect();

    for &(b0, rows) in &blocks {
        // вход блока: DRAM -> act0
        em.note = format!("input block rows {b0}..{}", b0 + rows);
        em.push(Instr::DmaLd {
            sram: act0 as u32,
            dram: in_addr + (b0 * in_stride) as u32,
            len: (rows * in_stride) as u32,
        });
        let mut cur = act0;
        let mut nxt = act1;
        let mut cur_stride = in_stride;
        let mut tile_no = 0usize;

        for (li, l) in model.layers.iter().enumerate() {
            let d = &ld[li];
            let last = l.last;
            let n_stride = align_up(l.n, a);
            for t_n in 0..d.nt {
                // ---- тайлы по K: загрузка весов -> ldw -> matmul
                for t_k in 0..d.kt {
                    let slot = tile_no % nbanks;
                    tile_no += 1;
                    em.note = format!("L{li} tile n{t_n} k{t_k}");
                    em.push(Instr::DmaLd {
                        sram: wbuf[slot] as u32,
                        dram: d.w_addr + ((t_n * d.kt + t_k) * a * a) as u32,
                        len: (a * a) as u32,
                    });
                    em.push(Instr::Ldw { bank: slot as u8, sram: wbuf[slot] as u32, stride: a as u32 });
                    em.push(Instr::Matmul {
                        bank: slot as u8,
                        a: (cur + t_k * a) as u32,
                        stride: cur_stride as u32,
                        acc: 0,
                        rows: rows as u32,
                        accum: t_k > 0,
                    });
                    if !opts.tile {
                        // наивно: ждём полного завершения тайла, никакого перекрытия DMA/MXU
                        em.push(Instr::Sync);
                    }
                }
                // ---- эпилог
                let bslot = t_n % 2;
                em.note = format!("L{li} epilogue n{t_n}");
                em.push(Instr::DmaLd {
                    sram: bias_buf[bslot] as u32,
                    dram: d.bias_addr + (t_n * a * 4) as u32,
                    len: (a * 4) as u32,
                });
                let (dst, dst_stride) =
                    if last { (logit_buf + t_n * a * 4, out_stride * 4) } else { (nxt + t_n * a, n_stride) };
                if opts.fuse {
                    em.push(Instr::Vepi {
                        dst: dst as u32,
                        stride: dst_stride as u32,
                        acc: 0,
                        rows: rows as u32,
                        bias: bias_buf[bslot] as u32,
                        mult: l.mult,
                        shift: l.shift,
                        relu: l.relu,
                        raw32: last,
                    });
                } else {
                    em.push(Instr::Vbias { acc: 0, rows: rows as u32, bias: bias_buf[bslot] as u32 });
                    if l.relu {
                        em.push(Instr::Vrelu { acc: 0, rows: rows as u32 });
                    }
                    if last {
                        em.push(Instr::Vst32 { dst: dst as u32, stride: dst_stride as u32, acc: 0, rows: rows as u32 });
                    } else {
                        em.push(Instr::Vreq {
                            dst: dst as u32,
                            stride: dst_stride as u32,
                            acc: 0,
                            rows: rows as u32,
                            mult: l.mult,
                            shift: l.shift,
                        });
                    }
                }
                if !opts.tile {
                    em.push(Instr::Sync);
                }
            }
            if !last {
                std::mem::swap(&mut cur, &mut nxt);
                cur_stride = n_stride;
            }
        }
        // ---- выход блока: logit_buf -> DRAM
        em.note = format!("output block rows {b0}..{}", b0 + rows);
        em.push(Instr::DmaSt {
            dram: out_addr + (b0 * out_stride * 4) as u32,
            sram: logit_buf as u32,
            len: (rows * out_stride * 4) as u32,
        });
    }
    em.note = "end".into();
    em.push(Instr::Sync);
    em.push(Instr::Halt);

    let mut image = Image::new(cfg.clone());
    image.program = em.prog;
    image.segments = dram.segs;
    image.io = Io {
        input_addr: in_addr,
        input_len: (batch * in_stride) as u32,
        output_addr: out_addr,
        output_len: (batch * out_stride * 4) as u32,
        batch: batch as u32,
        in_dim: model.in_dim as u32,
        in_stride: in_stride as u32,
        out_dim: out_dim as u32,
        out_stride: out_stride as u32,
        in_scale: model.in_scale,
    };
    image.qmodel = Some(model.clone());
    Ok(Compiled { image, comments: em.comments })
}

/// Подготовить вход батча (квантизация + выравнивание строк) в виде байтов для DRAM.
pub fn pack_input(io: &Io, samples: &[&[f32]]) -> Vec<u8> {
    let mut out = vec![0u8; io.batch as usize * io.in_stride as usize];
    for (i, s) in samples.iter().enumerate().take(io.batch as usize) {
        let q = quantize_input(io.in_scale, s);
        let base = i * io.in_stride as usize;
        for (j, v) in q.iter().enumerate() {
            out[base + j] = *v as u8;
        }
    }
    out
}

/// Разобрать выход батча в логиты int32.
pub fn unpack_output(io: &Io, raw: &[u8], sample: usize) -> Vec<i32> {
    let base = sample * io.out_stride as usize * 4;
    (0..io.out_dim as usize)
        .map(|j| {
            let at = base + j * 4;
            i32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]])
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reference::forward_q;
    use crate::sim::{RunOpts, Sim};
    use crate::util::Rng;

    fn random_qmodel(seed: u64, dims: &[usize]) -> QModel {
        let mut rng = Rng::new(seed);
        let mut layers = vec![];
        for (i, w) in dims.windows(2).enumerate() {
            let (k, n) = (w[0], w[1]);
            let last = i + 2 == dims.len();
            let wq: Vec<i8> = (0..k * n).map(|_| (rng.below(255) as i32 - 127) as i8).collect();
            let bias: Vec<i32> = (0..n).map(|_| rng.below(4001) as i32 - 2000).collect();
            // множитель подбираем так, чтобы значения не вырождались в 0 / насыщение
            let target = 1.0 / (k as f64 * 30.0);
            let (mult, shift) = crate::quant::choose_multiplier(target).unwrap();
            layers.push(QLayer {
                k,
                n,
                w: wq,
                bias,
                relu: !last,
                mult: if last { 0 } else { mult },
                shift: if last { 0 } else { shift },
                last,
            });
        }
        QModel { in_dim: dims[0], in_scale: 1.0, layers }
    }

    fn run_model(
        model: &QModel,
        cfg: &Config,
        opts: &Options,
        seed: u64,
    ) -> (Vec<Vec<i32>>, Vec<Vec<i32>>, crate::sim::Metrics) {
        let c = compile(model, cfg, opts).unwrap();
        let img = &c.image;
        let mut rng = Rng::new(seed);
        let batch = opts.batch as usize;
        let xs: Vec<Vec<i8>> =
            (0..batch).map(|_| (0..model.in_dim).map(|_| (rng.below(256) as i32 - 128) as i8).collect()).collect();
        let mut sim = Sim::new(cfg.clone()).unwrap();
        sim.load(&img.segments).unwrap();
        let mut input = vec![0u8; batch * img.io.in_stride as usize];
        for (i, x) in xs.iter().enumerate() {
            for (j, v) in x.iter().enumerate() {
                input[i * img.io.in_stride as usize + j] = *v as u8;
            }
        }
        sim.write_dram(img.io.input_addr, &input).unwrap();
        let rep = sim.run(&img.program, &RunOpts::default()).unwrap();
        let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize).unwrap().to_vec();
        let got: Vec<Vec<i32>> = (0..batch).map(|i| unpack_output(&img.io, &raw, i)).collect();
        let want: Vec<Vec<i32>> = xs.iter().map(|x| forward_q(model, x)).collect();
        (got, want, rep.metrics)
    }

    fn small_cfg(array: u32) -> Config {
        Config {
            array,
            sram_bytes: 128 * 1024,
            acc_rows: 64,
            dram_bytes: 1 << 20,
            dma_bw: 16,
            dma_setup: 20,
            vpu_lat: 4,
        }
    }

    #[test]
    fn matches_cpu_reference_bit_exact() {
        // размеры, не кратные массиву; несколько слоёв; батч больше, чем строк ACC (несколько блоков)
        let model = random_qmodel(1, &[37, 50, 23, 10]);
        for &array in &[4u32, 8, 16] {
            for opts in [
                Options { fuse: true, tile: true, batch: 70 },
                Options::naive(70),
                Options { fuse: true, tile: false, batch: 5 },
            ] {
                let (got, want, _) = run_model(&model, &small_cfg(array), &opts, 42);
                assert_eq!(got, want, "array={array} opts={opts:?}");
            }
        }
    }

    #[test]
    fn single_layer_and_batch_of_one() {
        let model = random_qmodel(5, &[20, 7]);
        let (got, want, _) = run_model(&model, &small_cfg(8), &Options { fuse: true, tile: true, batch: 1 }, 9);
        assert_eq!(got, want);
    }

    #[test]
    fn optimizations_reduce_cycles_and_vpu_passes() {
        let model = random_qmodel(3, &[64, 96, 48, 10]);
        let cfg = small_cfg(16);
        let (_, _, naive) = run_model(&model, &cfg, &Options::naive(32), 7);
        let (_, _, fused_only) = run_model(&model, &cfg, &Options { fuse: true, tile: false, batch: 32 }, 7);
        let (_, _, full) = run_model(&model, &cfg, &Options { fuse: true, tile: true, batch: 32 }, 7);
        assert!(fused_only.vpu_passes < naive.vpu_passes, "fusion must cut vector passes");
        assert!(fused_only.cycles < naive.cycles, "fusion must not be slower");
        assert!(full.cycles < fused_only.cycles, "double buffering must overlap DMA with compute");
        assert!(full.mac_util(&cfg) > naive.mac_util(&cfg));
        // оптимизации не меняют объём полезной работы MXU
        assert_eq!(full.macs, naive.macs);
    }

    #[test]
    fn dram_overflow_is_reported() {
        let model = random_qmodel(3, &[64, 96, 10]);
        let cfg = Config { dram_bytes: 4096, ..small_cfg(16) };
        let e = compile(&model, &cfg, &Options::default()).unwrap_err();
        assert!(e.0.contains("DRAM"), "{}", e.0);
    }

    #[test]
    fn compiled_program_survives_binary_roundtrip() {
        let model = random_qmodel(11, &[30, 20, 10]);
        let c = compile(&model, &small_cfg(8), &Options::default()).unwrap();
        let bytes = c.image.to_bytes().unwrap();
        let back = Image::from_bytes(&bytes).unwrap();
        assert_eq!(back.program, c.image.program);
        assert_eq!(back.qmodel.as_ref().unwrap(), &model);
        let text = crate::asm::disassemble_program(&c.image.program, None);
        assert_eq!(crate::asm::assemble(&text).unwrap().program, c.image.program);
    }
}
