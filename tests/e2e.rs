//! Сквозные тесты: ассемблер → симулятор, ONNX → компилятор → симулятор, CLI.
//! Главный критерий корректности: результат симулятора совпадает с эталонным расчётом на CPU.

use npu::asm::assemble;
use npu::compiler::{compile, pack_input, unpack_output, Options};
use npu::data::Dataset;
use npu::frontend::import;
use npu::image::Config;
use npu::onnx::{parse_model, write_mlp, LayerStyle};
use npu::quant::{quantize, quantize_input};
use npu::reference::{argmax_f32, argmax_i32, forward_q};
use npu::sim::{RunOpts, Sim};
use npu::util::Rng;
use std::path::PathBuf;
use std::process::Command;

fn cfg(array: u32) -> Config {
    Config { array, sram_bytes: 256 * 1024, acc_rows: 128, dram_bytes: 4 << 20, dma_bw: 16, dma_setup: 20, vpu_lat: 4 }
}

/// Классы — гауссовы облака в пространстве признаков; сеть обучать не нужно: веса строим
/// из центров облаков, так что классификатор заведомо осмысленный.
fn clusters(dim: usize, classes: usize, per_class: usize, seed: u64) -> (Dataset, Vec<Vec<f32>>) {
    let mut rng = Rng::new(seed);
    let centers: Vec<Vec<f32>> = (0..classes).map(|_| (0..dim).map(|_| rng.range_f32(0.0, 1.0)).collect()).collect();
    let (mut x, mut y) = (vec![], vec![]);
    for i in 0..per_class * classes {
        let c = i % classes;
        for &center in &centers[c] {
            x.push((center + 0.15 * rng.normal()).clamp(0.0, 1.0));
        }
        y.push(c as u8);
    }
    (Dataset { dim, x, y }, centers)
}

/// MLP dim -> hidden -> classes, веса — центры кластеров (скалярное произведение с центром).
fn cluster_net(dim: usize, hidden: usize, centers: &[Vec<f32>], seed: u64) -> Vec<(Vec<f32>, Vec<f32>)> {
    let mut rng = Rng::new(seed);
    let classes = centers.len();
    // слой 1: случайная проекция dim -> hidden
    let w0: Vec<f32> = (0..dim * hidden).map(|_| rng.normal() / (dim as f32).sqrt()).collect();
    let b0: Vec<f32> = (0..hidden).map(|_| rng.range_f32(0.0, 0.2)).collect();
    // слой 2: подгоняем под центры в пространстве hidden
    let proj = |c: &[f32]| -> Vec<f32> {
        (0..hidden)
            .map(|j| (c.iter().enumerate().map(|(i, v)| v * w0[i * hidden + j]).sum::<f32>() + b0[j]).max(0.0))
            .collect()
    };
    let hc: Vec<Vec<f32>> = centers.iter().map(|c| proj(c)).collect();
    let mut w1 = vec![0.0; hidden * classes];
    let mut b1 = vec![0.0; classes];
    for (c, h) in hc.iter().enumerate() {
        let norm: f32 = h.iter().map(|v| v * v).sum();
        for j in 0..hidden {
            w1[j * classes + c] = h[j];
        }
        b1[c] = -0.5 * norm;
    }
    vec![(w0, b0), (w1, b1)]
}

fn simulate(q: &npu::quant::QModel, cfg: &Config, opts: &Options, ds: &Dataset) -> (Vec<Vec<i32>>, npu::sim::Metrics) {
    let c = compile(q, cfg, opts).unwrap();
    let img = c.image;
    let batch = img.io.batch as usize;
    assert_eq!(ds.len() % batch, 0);
    let mut sim = Sim::new(cfg.clone()).unwrap();
    sim.load(&img.segments).unwrap();
    let mut all = vec![];
    let mut metrics = None;
    for s in (0..ds.len()).step_by(batch) {
        let rows: Vec<&[f32]> = (s..s + batch).map(|i| ds.row(i)).collect();
        sim.reset_onchip();
        sim.write_dram(img.io.input_addr, &pack_input(&img.io, &rows)).unwrap();
        let rep = sim.run(&img.program, &RunOpts::default()).unwrap();
        metrics.get_or_insert(rep.metrics);
        let raw = sim.read_dram(img.io.output_addr, img.io.output_len as usize).unwrap().to_vec();
        all.extend((0..batch).map(|i| unpack_output(&img.io, &raw, i)));
    }
    (all, metrics.unwrap())
}

#[test]
fn onnx_to_simulator_is_bit_exact_for_all_layer_styles_and_array_sizes() {
    let (dim, hidden, classes) = (50, 40, 6);
    let (ds, centers) = clusters(dim, classes, 20, 1);
    let layers = cluster_net(dim, hidden, &centers, 2);
    for style in [LayerStyle::GemmTransB, LayerStyle::GemmPlain, LayerStyle::MatMulAdd] {
        let graph = import(&parse_model(&write_mlp(dim, &layers, style)).unwrap()).unwrap();
        let q = quantize(&graph, &ds).unwrap();
        for array in [4u32, 8, 16, 32] {
            let opts = Options { fuse: true, tile: true, batch: 24 };
            let (got, _) = simulate(&q, &cfg(array), &opts, &ds.take(120));
            for (i, g) in got.iter().enumerate() {
                let want = forward_q(&q, &quantize_input(q.in_scale, ds.row(i)));
                assert_eq!(g, &want, "style={style:?} array={array} sample={i}");
            }
        }
    }
}

#[test]
fn int8_keeps_accuracy_of_float_model() {
    let (dim, hidden, classes) = (64, 48, 8);
    let (ds, centers) = clusters(dim, classes, 40, 3);
    let layers = cluster_net(dim, hidden, &centers, 4);
    let graph = import(&parse_model(&write_mlp(dim, &layers, LayerStyle::GemmTransB)).unwrap()).unwrap();
    let q = quantize(&graph, &ds).unwrap();
    let n = ds.len() / 16 * 16;
    let (got, _) = simulate(&q, &cfg(16), &Options::default(), &ds.take(n));
    let acc = |pred: &dyn Fn(usize) -> usize| (0..n).filter(|&i| pred(i) == ds.y[i] as usize).count() as f64 / n as f64;
    let float_acc = acc(&|i| argmax_f32(&graph.forward(ds.row(i))));
    let sim_acc = acc(&|i| argmax_i32(&got[i]));
    assert!(float_acc > 0.9, "test model must be meaningful: float accuracy {float_acc}");
    assert!(sim_acc >= float_acc - 0.02, "int8 accuracy {sim_acc} vs float {float_acc}");
}

#[test]
fn optimizations_help_and_do_not_change_results() {
    let (dim, hidden, classes) = (64, 64, 10);
    let (ds, centers) = clusters(dim, classes, 8, 5);
    let layers = cluster_net(dim, hidden, &centers, 6);
    let graph = import(&parse_model(&write_mlp(dim, &layers, LayerStyle::GemmTransB)).unwrap()).unwrap();
    let q = quantize(&graph, &ds).unwrap();
    let data = ds.take(64);
    let c = cfg(16);
    let (r_naive, m_naive) = simulate(&q, &c, &Options::naive(32), &data);
    let (r_fuse, m_fuse) = simulate(&q, &c, &Options { fuse: true, tile: false, batch: 32 }, &data);
    let (r_full, m_full) = simulate(&q, &c, &Options { fuse: true, tile: true, batch: 32 }, &data);
    assert_eq!(r_naive, r_fuse);
    assert_eq!(r_naive, r_full);
    assert!(m_fuse.cycles < m_naive.cycles && m_full.cycles < m_fuse.cycles);
    assert!(m_fuse.vpu_passes < m_naive.vpu_passes);
    assert!(m_full.mac_util(&c) > m_naive.mac_util(&c));
}

#[test]
fn hand_written_assembly_example_computes_expected_tile() {
    let src = std::fs::read_to_string("examples/tile.s").unwrap();
    let img = assemble(&src).unwrap();
    let mut sim = Sim::new(img.cfg.clone()).unwrap();
    sim.load(&img.segments).unwrap();
    let rep = sim.run(&img.program, &RunOpts::default()).unwrap();
    let out: Vec<i8> = sim.read_dram(img.io.output_addr, 8).unwrap().iter().map(|&b| b as i8).collect();
    assert_eq!(out, vec![3, 0, 6, 8, 0, 0, 0, 6]);
    assert!(rep.metrics.cycles > 0 && rep.metrics.macs == 2 * 16);
}

fn tmp_dir(name: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("npu-e2e-{}-{name}", std::process::id()));
    std::fs::create_dir_all(&d).unwrap();
    d
}

fn npu() -> Command {
    Command::new(env!("CARGO_BIN_EXE_npu"))
}

#[test]
fn cli_asm_and_run() {
    let dir = tmp_dir("asm");
    let out = dir.join("tile.npub");
    let o = npu().args(["asm", "examples/tile.s", "-o", out.to_str().unwrap()]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let o = npu().args(["run", out.to_str().unwrap(), "--dump", "i8"]).output().unwrap();
    assert!(o.status.success(), "{}", String::from_utf8_lossy(&o.stderr));
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(text.contains("[3, 0, 6, 8, 0, 0, 0, 6]"), "{text}");
    assert!(text.contains("cycles"), "{text}");
    let d = npu().args(["disasm", out.to_str().unwrap()]).output().unwrap();
    assert!(String::from_utf8_lossy(&d.stdout).contains("vepi"));
}

#[test]
fn cli_eval_reports_bit_exact_match() {
    let dir = tmp_dir("eval");
    let (dim, classes) = (32, 5);
    let (ds, centers) = clusters(dim, classes, 30, 7);
    let layers = cluster_net(dim, 24, &centers, 8);
    let onnx = dir.join("m.onnx");
    std::fs::write(&onnx, write_mlp(dim, &layers, LayerStyle::GemmTransB)).unwrap();
    let data = dir.join("d.npud");
    ds.save(data.to_str().unwrap()).unwrap();
    let o = npu()
        .args(["eval", onnx.to_str().unwrap(), "--calib", data.to_str().unwrap(), "--data", data.to_str().unwrap()])
        .args(["--batch", "10", "--array", "8"])
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&o.stdout);
    assert!(o.status.success(), "{text}\n{}", String::from_utf8_lossy(&o.stderr));
    assert!(text.contains("(bit-exact)"), "{text}");
    assert!(text.contains("MXU MAC utilization"), "{text}");
}

#[test]
fn cli_reports_errors_with_nonzero_exit() {
    let o = npu().args(["run", "/nonexistent.npub"]).output().unwrap();
    assert!(!o.status.success());
    assert!(String::from_utf8_lossy(&o.stderr).starts_with("error:"));
    let o = npu().args(["frobnicate"]).output().unwrap();
    assert!(!o.status.success());
}
