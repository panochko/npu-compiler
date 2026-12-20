//! CLI: `npu <команда> ...` (см. `npu help`).

use npu::asm::{assemble, disassemble_image};
use npu::compiler::{compile, pack_input, unpack_output, Options};
use npu::data::Dataset;
use npu::frontend::{import, FGraph};
use npu::image::{Config, Image};
use npu::onnx::load_model;
use npu::quant::{quantize, quantize_input, QModel};
use npu::reference::{argmax_f32, argmax_i32, forward_q};
use npu::sim::{format_trace, Metrics, RunOpts, Sim};
use npu::{bail, err, Result};
use std::collections::HashMap;

const HELP: &str = "\
npu — компилятор тензорных программ и цикл-точный симулятор NPU

Использование:
  npu asm <prog.s> -o <out.npub>             ассемблировать текст в образ
  npu disasm <img.npub>                      дизассемблировать образ
  npu run <img.npub> [--input f.npud] [--count N] [--trace] [--json]
                                             выполнить образ на симуляторе, вывести метрики
  npu compile <model.onnx> --calib <train.npud> -o <out.npub> [--asm out.s]
              [--batch 16] [--no-fuse] [--no-tile] [--array 16 --sram 262144 ...]
                                             ONNX -> int8 -> программа для NPU
  npu eval <model.onnx> --calib <train.npud> --data <test.npud> [--count N]
              [--batch 16] [--no-fuse] [--no-tile] [--report out.md] [--json out.json]
                                             компиляция + прогон на симуляторе + сверка с CPU
  npu compare <model.onnx> --calib <train.npud> [--batch 16] [--array 16 ...]
                                             наивная и оптимизированная программы бок о бок
  npu demo <model.onnx> --calib <train.npud> --data <test.npud> [--count 8]
                                             показать распознавание по образцам (для видео)
  npu help

Параметры машины (общие): --array --sram --acc_rows --dram --dma_bw --dma_setup --vpu_lat
";

struct Args {
    pos: Vec<String>,
    opt: HashMap<String, String>,
}

impl Args {
    fn parse(argv: &[String]) -> Args {
        let mut pos = vec![];
        let mut opt = HashMap::new();
        let mut i = 0;
        while i < argv.len() {
            let a = &argv[i];
            if a == "-o" {
                if let Some(v) = argv.get(i + 1) {
                    opt.insert("o".to_string(), v.clone());
                    i += 1;
                }
            } else if let Some(k) = a.strip_prefix("--") {
                if let Some((k, v)) = k.split_once('=') {
                    opt.insert(k.to_string(), v.to_string());
                } else if argv.get(i + 1).is_some_and(|n| !n.starts_with('-')) {
                    opt.insert(k.to_string(), argv[i + 1].clone());
                    i += 1;
                } else {
                    opt.insert(k.to_string(), String::new());
                }
            } else {
                pos.push(a.clone());
            }
            i += 1;
        }
        Args { pos, opt }
    }

    fn flag(&self, k: &str) -> bool {
        self.opt.contains_key(k)
    }

    fn get(&self, k: &str) -> Option<&str> {
        self.opt.get(k).map(|s| s.as_str())
    }

    fn need(&self, k: &str) -> Result<&str> {
        self.get(k).filter(|s| !s.is_empty()).ok_or_else(|| err!("missing --{k} (see `npu help`)"))
    }

    fn num<T: std::str::FromStr>(&self, k: &str, default: T) -> Result<T> {
        match self.get(k) {
            None => Ok(default),
            Some(v) => v.parse().map_err(|_| err!("--{k}: bad number '{v}'")),
        }
    }

    fn path(&self, i: usize, what: &str) -> Result<&str> {
        self.pos.get(i).map(|s| s.as_str()).ok_or_else(|| err!("missing {what} (see `npu help`)"))
    }

    fn config(&self) -> Result<Config> {
        let mut c = Config::default();
        for k in Config::KEYS {
            if let Some(v) = self.get(k) {
                c.set(k, v.parse().map_err(|_| err!("--{k}: bad number '{v}'"))?)?;
            }
        }
        c.validate()?;
        Ok(c)
    }

    fn options(&self) -> Result<Options> {
        Ok(Options { fuse: !self.flag("no-fuse"), tile: !self.flag("no-tile"), batch: self.num("batch", 16u32)? })
    }
}

fn load_pipeline(args: &Args) -> Result<(FGraph, QModel)> {
    let model = load_model(args.path(1, "<model.onnx>")?)?;
    let graph = import(&model)?;
    let calib = Dataset::load(args.need("calib")?)?;
    let calib = calib.take(args.num("calib-count", 2000usize)?);
    let q = quantize(&graph, &calib)?;
    Ok((graph, q))
}

fn cmd_asm(args: &Args) -> Result<()> {
    let src = std::fs::read_to_string(args.path(1, "<prog.s>")?)?;
    let img = assemble(&src)?;
    let out = args.need("o")?;
    img.save(out)?;
    println!("assembled {} instruction(s) -> {out}", img.program.len());
    Ok(())
}

fn cmd_disasm(args: &Args) -> Result<()> {
    let img = Image::load(args.path(1, "<img.npub>")?)?;
    print!("{}", disassemble_image(&img, None));
    Ok(())
}

fn cmd_run(args: &Args) -> Result<()> {
    let img = Image::load(args.path(1, "<img.npub>")?)?;
    let mut sim = Sim::new(img.cfg.clone())?;
    sim.load(&img.segments)?;
    let mut samples: Vec<Vec<f32>> = vec![];
    let mut labels: Vec<u8> = vec![];
    if let Some(p) = args.get("input").filter(|s| !s.is_empty()) {
        let ds = Dataset::load(p)?;
        if ds.dim != img.io.in_dim as usize {
            bail!("dataset dim {} != program input dim {}", ds.dim, img.io.in_dim);
        }
        let n = args.num("count", img.io.batch as usize)?.min(ds.len()).min(img.io.batch as usize);
        for i in 0..n {
            samples.push(ds.row(i).to_vec());
            labels.push(ds.y[i]);
        }
        let refs: Vec<&[f32]> = samples.iter().map(|s| s.as_slice()).collect();
        sim.write_dram(img.io.input_addr, &pack_input(&img.io, &refs))?;
    }
    let rep = sim.run(&img.program, &RunOpts { trace: args.flag("trace") })?;
    if args.flag("trace") {
        print!("{}", format_trace(&rep.trace));
    }
    if args.flag("json") {
        println!("{}", rep.metrics.to_json(&img.cfg));
    } else {
        print!("{}", rep.metrics.report(&img.cfg));
    }
    if let Some(kind) = args.get("dump").filter(|_| img.io.output_len > 0) {
        let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize)?;
        match kind {
            "i32" => {
                let v: Vec<i32> = raw.as_chunks::<4>().0.iter().map(|c| i32::from_le_bytes(*c)).collect();
                println!("output ({} x int32): {v:?}", v.len());
            }
            _ => {
                let v: Vec<i8> = raw.iter().map(|&b| b as i8).collect();
                println!("output ({} x int8): {v:?}", v.len());
            }
        }
    }
    if !samples.is_empty() && img.io.output_len > 0 {
        let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize)?.to_vec();
        let mut ok = 0;
        for (i, &lab) in labels.iter().enumerate() {
            let logits = unpack_output(&img.io, &raw, i);
            let pred = argmax_i32(&logits);
            ok += (pred == lab as usize) as usize;
            println!("sample {i}: label {lab}, predicted {pred}");
        }
        println!("accuracy on {} sample(s): {ok}/{}", labels.len(), labels.len());
    }
    Ok(())
}

fn cmd_compile(args: &Args) -> Result<()> {
    let (graph, q) = load_pipeline(args)?;
    let cfg = args.config()?;
    let opts = args.options()?;
    let c = compile(&q, &cfg, &opts)?;
    let out = args.need("o")?;
    c.image.save(out)?;
    println!("model     : {}", graph.describe());
    println!(
        "machine   : {}x{} array, {} KiB SRAM, {} ACC rows",
        cfg.array,
        cfg.array,
        cfg.sram_bytes / 1024,
        cfg.acc_rows
    );
    println!("options   : fuse={} tile={} batch={}", opts.fuse, opts.tile, opts.batch);
    println!("program   : {} instructions -> {out}", c.image.program.len());
    if let Some(p) = args.get("asm").filter(|s| !s.is_empty()) {
        std::fs::write(p, disassemble_image(&c.image, Some(&c.comments)))?;
        println!("assembly  : {p}");
    }
    Ok(())
}

struct EvalResult {
    n: usize,
    float_ok: usize,
    int8_ok: usize,
    sim_ok: usize,
    mismatches: usize,
    total: Metrics,
    first_batch: Metrics,
    batches: usize,
}

fn evaluate(
    graph: &FGraph,
    q: &QModel,
    cfg: &Config,
    opts: &Options,
    test: &Dataset,
    count: usize,
) -> Result<(EvalResult, Image)> {
    let c = compile(q, cfg, opts)?;
    let img = c.image;
    let n = count.min(test.len());
    if test.dim != graph.in_dim {
        bail!("test data dim {} != model input dim {}", test.dim, graph.in_dim);
    }
    let batch = img.io.batch as usize;
    let mut sim = Sim::new(cfg.clone())?;
    sim.load(&img.segments)?;
    let mut res = EvalResult {
        n,
        float_ok: 0,
        int8_ok: 0,
        sim_ok: 0,
        mismatches: 0,
        total: Metrics::default(),
        first_batch: Metrics::default(),
        batches: 0,
    };
    let mut i = 0;
    while i < n {
        let m = batch.min(n - i);
        // последний неполный батч добиваем повтором образцов — результат берём только для m
        let refs: Vec<&[f32]> = (0..batch).map(|j| test.row(i + j.min(m - 1))).collect();
        sim.reset_onchip();
        sim.write_dram(img.io.input_addr, &pack_input(&img.io, &refs))?;
        let rep = sim.run(&img.program, &RunOpts::default())?;
        let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize)?.to_vec();
        for j in 0..m {
            let x = test.row(i + j);
            let label = test.y[i + j] as usize;
            let xq = quantize_input(q.in_scale, x);
            let want = forward_q(q, &xq);
            let got = unpack_output(&img.io, &raw, j);
            if want != got {
                res.mismatches += 1;
            }
            res.float_ok += (argmax_f32(&graph.forward(x)) == label) as usize;
            res.int8_ok += (argmax_i32(&want) == label) as usize;
            res.sim_ok += (argmax_i32(&got) == label) as usize;
        }
        if res.batches == 0 {
            res.first_batch = rep.metrics.clone();
        }
        merge(&mut res.total, &rep.metrics);
        res.batches += 1;
        i += m;
    }
    Ok((res, img))
}

fn merge(a: &mut Metrics, b: &Metrics) {
    a.cycles += b.cycles;
    a.instrs += b.instrs;
    for i in 0..4 {
        a.busy[i] += b.busy[i];
    }
    a.stall_engine += b.stall_engine;
    a.stall_hazard += b.stall_hazard;
    a.stall_sync += b.stall_sync;
    a.macs += b.macs;
    a.dram_read += b.dram_read;
    a.dram_write += b.dram_write;
    a.sram_to_mxu += b.sram_to_mxu;
    a.acc_read += b.acc_read;
    a.acc_write += b.acc_write;
    a.sram_write_vpu += b.sram_write_vpu;
    a.vpu_passes += b.vpu_passes;
    for (k, v) in &b.counts {
        *a.counts.entry(k).or_insert(0) += v;
    }
}

fn pct(a: usize, n: usize) -> f64 {
    100.0 * a as f64 / n.max(1) as f64
}

fn cmd_eval(args: &Args) -> Result<()> {
    let (graph, q) = load_pipeline(args)?;
    let cfg = args.config()?;
    let opts = args.options()?;
    let test = Dataset::load(args.need("data")?)?;
    let count = args.num("count", test.len())?;
    let (r, img) = evaluate(&graph, &q, &cfg, &opts, &test, count)?;

    let mut s = String::new();
    s.push_str(&format!("model            : {}\n", graph.describe()));
    s.push_str(&format!(
        "machine          : {a}x{a} systolic array, SRAM {} KiB, ACC {} rows, DMA {} B/cycle\n",
        cfg.sram_bytes / 1024,
        cfg.acc_rows,
        cfg.dma_bw,
        a = cfg.array
    ));
    s.push_str(&format!("compiler options : fuse={} tile={} batch={}\n", opts.fuse, opts.tile, opts.batch));
    s.push_str(&format!("program          : {} instructions\n", img.program.len()));
    s.push_str(&format!("samples          : {}\n", r.n));
    s.push_str(&format!("accuracy float32 : {:.2} %  ({}/{})\n", pct(r.float_ok, r.n), r.float_ok, r.n));
    s.push_str(&format!("accuracy int8 CPU: {:.2} %  ({}/{})\n", pct(r.int8_ok, r.n), r.int8_ok, r.n));
    s.push_str(&format!("accuracy simulator: {:.2} %  ({}/{})\n", pct(r.sim_ok, r.n), r.sim_ok, r.n));
    s.push_str(&format!(
        "simulator vs CPU : {} of {} logit vectors differ {}\n",
        r.mismatches,
        r.n,
        if r.mismatches == 0 { "(bit-exact)" } else { "(MISMATCH!)" }
    ));
    s.push_str(&format!(
        "cycles / batch   : {}   ({:.1} cycles per sample)\n\n",
        r.first_batch.cycles,
        r.first_batch.cycles as f64 / img.io.batch as f64
    ));
    s.push_str("--- performance report (one batch) ---\n");
    s.push_str(&r.first_batch.report(&cfg));
    print!("{s}");
    if let Some(p) = args.get("report").filter(|s| !s.is_empty()) {
        std::fs::write(p, format!("```\n{s}```\n"))?;
    }
    if let Some(p) = args.get("json").filter(|s| !s.is_empty()) {
        std::fs::write(p, r.first_batch.to_json(&cfg))?;
    }
    if r.mismatches != 0 {
        bail!("simulator disagrees with the CPU reference on {} sample(s)", r.mismatches);
    }
    Ok(())
}

fn cmd_compare(args: &Args) -> Result<()> {
    let (graph, q) = load_pipeline(args)?;
    let cfg = args.config()?;
    let batch = args.num("batch", 16u32)?;
    let dummy = Dataset { dim: graph.in_dim, x: vec![0.0; graph.in_dim * batch as usize], y: vec![0; batch as usize] };
    let variants = [
        ("naive (no fusion, no tiling pipeline)", Options::naive(batch)),
        ("+ fusion (bias+relu+requant in 1 pass)", Options { fuse: true, tile: false, batch }),
        ("+ tiling with double buffering", Options { fuse: true, tile: true, batch }),
    ];
    println!("model: {}\nmachine: {}x{} array, batch {batch}\n", graph.describe(), cfg.array, cfg.array);
    println!("{:<42} {:>9} {:>8} {:>9} {:>9} {:>8}", "variant", "cycles", "speedup", "MAC util", "VPU pass", "instrs");
    let mut base = 0u64;
    for (name, o) in variants {
        let (r, img) = evaluate(&graph, &q, &cfg, &o, &dummy, batch as usize)?;
        let m = &r.first_batch;
        if base == 0 {
            base = m.cycles;
        }
        println!(
            "{name:<42} {:>9} {:>7.2}x {:>8.1}% {:>9} {:>8}",
            m.cycles,
            base as f64 / m.cycles as f64,
            100.0 * m.mac_util(&cfg),
            m.vpu_passes,
            img.program.len()
        );
    }
    Ok(())
}

fn ascii_digit(x: &[f32]) -> String {
    let side = (x.len() as f64).sqrt() as usize;
    if side * side != x.len() {
        return String::new();
    }
    let max = x.iter().cloned().fold(0.0f32, f32::max).max(1e-6);
    let ramp: Vec<char> = " .:-=+*#%@".chars().collect();
    let mut s = String::new();
    for r in (0..side).step_by(2) {
        for c in 0..side {
            let v = (x[r * side + c] + x.get((r + 1) * side + c).copied().unwrap_or(0.0)) / 2.0 / max;
            s.push(ramp[((v * 9.0).round() as usize).min(9)]);
        }
        s.push('\n');
    }
    s
}

fn cmd_demo(args: &Args) -> Result<()> {
    let (graph, q) = load_pipeline(args)?;
    let cfg = args.config()?;
    let mut opts = args.options()?;
    let count = args.num("count", 8usize)?;
    opts.batch = count as u32;
    let test = Dataset::load(args.need("data")?)?.take(count);
    let c = compile(&q, &cfg, &opts)?;
    let img = c.image;
    let mut sim = Sim::new(cfg.clone())?;
    sim.load(&img.segments)?;
    let refs: Vec<&[f32]> = (0..test.len()).map(|i| test.row(i)).collect();
    sim.write_dram(img.io.input_addr, &pack_input(&img.io, &refs))?;
    let rep = sim.run(&img.program, &RunOpts::default())?;
    let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize)?.to_vec();
    println!(
        "NPU program: {} instructions, {} cycles for {} images\n",
        img.program.len(),
        rep.metrics.cycles,
        test.len()
    );
    let mut ok = 0;
    for i in 0..test.len() {
        let logits = unpack_output(&img.io, &raw, i);
        let pred = argmax_i32(&logits);
        let cpu = argmax_i32(&forward_q(&q, &quantize_input(q.in_scale, test.row(i))));
        ok += (pred == test.y[i] as usize) as usize;
        print!("{}", ascii_digit(test.row(i)));
        println!(
            "image {i}: label {}  NPU predicts {pred}  CPU reference {cpu}  {}\n",
            test.y[i],
            if pred == test.y[i] as usize { "OK" } else { "WRONG" }
        );
    }
    println!("correct: {ok}/{}", test.len());
    let _ = graph;
    Ok(())
}

fn real_main() -> Result<()> {
    let argv: Vec<String> = std::env::args().skip(1).collect();
    let Some(cmd) = argv.first() else {
        print!("{HELP}");
        return Ok(());
    };
    let args = Args::parse(&argv);
    match cmd.as_str() {
        "asm" => cmd_asm(&args),
        "disasm" => cmd_disasm(&args),
        "run" => cmd_run(&args),
        "compile" => cmd_compile(&args),
        "eval" => cmd_eval(&args),
        "compare" => cmd_compare(&args),
        "demo" => cmd_demo(&args),
        "help" | "--help" | "-h" => {
            print!("{HELP}");
            Ok(())
        }
        other => bail!("unknown command '{other}' (try `npu help`)"),
    }
}

fn main() {
    if let Err(e) = real_main() {
        eprintln!("error: {e}");
        std::process::exit(1);
    }
}
