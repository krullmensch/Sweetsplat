//! End-to-end on the bundled fruits demo (`examples/fruits`, demo poses from
//! `server.DEMO_VIEWS`): ingest parity with Python, the `fast` preset training
//! run with the worker's chunked `step(n)` protocol, and pruning.

use std::io::BufReader;

use mvsplat_wasm::{
    Trainer,
    device::init_device,
    ingest,
    train::now_ms,
    types::{BgMode, PlyCoord, StageSpec, Style, TrainSettings, ViewInput},
};

const FRUITS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../examples/fruits");
const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
/// `server.DEMO_VIEWS`: (file stem, name, yaw).
const DEMO: [(&str, &str, f32); 3] = [
    ("apfel", "Apfel", 0.0),
    ("banane", "Banane", 120.0),
    ("birne", "Birne", 240.0),
];

fn load_png(path: &str) -> (u32, u32, Vec<u8>) {
    let file = std::fs::File::open(path).unwrap_or_else(|e| panic!("{path}: {e}"));
    let mut dec = png::Decoder::new(BufReader::new(file));
    dec.set_transformations(png::Transformations::normalize_to_color8());
    let mut reader = dec.read_info().unwrap();
    let mut buf = vec![0u8; reader.output_buffer_size().unwrap()];
    let info = reader.next_frame(&mut buf).unwrap();
    buf.truncate(info.buffer_size());
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf,
        png::ColorType::Rgb => buf.chunks_exact(3).flat_map(|p| [p[0], p[1], p[2], 255]).collect(),
        other => panic!("unsupported colour type {other:?}"),
    };
    (info.width, info.height, rgba)
}

fn demo_views() -> Vec<ViewInput> {
    DEMO.iter()
        .map(|&(stem, name, yaw)| {
            let (width, height, rgba) = load_png(&format!("{FRUITS}/{stem}.png"));
            let has_alpha = rgba.chunks_exact(4).any(|p| p[3] < 255);
            ViewInput {
                name: name.to_string(),
                width,
                height,
                rgba,
                has_alpha,
                yaw_deg: yaw,
                pitch_deg: 0.0,
                distance: 2.4,
                fov_deg: 48.0,
                weight: 1.0,
            }
        })
        .collect()
}

#[test]
fn ingest_matches_python() {
    let views = demo_views();
    let crops: Vec<_> = views.iter().map(|v| ingest::load_and_crop(v, None).unwrap()).collect();
    for (target, &(stem, ..)) in ingest::prepare_views(&crops, 96).iter().zip(DEMO.iter()) {
        let bytes = std::fs::read(format!("{FIX}/ingest_{stem}_96.u16")).expect("run make_fixtures.py");
        let py: Vec<f32> = bytes
            .chunks_exact(2)
            .map(|b| u16::from_le_bytes([b[0], b[1]]) as f32 / 65535.0)
            .collect();
        let mut max_diff = 0.0f32;
        let mut se = 0.0f64;
        for i in 0..96 * 96 {
            for c in 0..4 {
                let ours = if c < 3 { target.rgb[i * 3 + c] } else { target.alpha[i] };
                let d = (ours - py[i * 4 + c]).abs();
                max_diff = max_diff.max(d);
                se += (d as f64).powi(2);
            }
        }
        let psnr = -10.0 * (se / (96.0 * 96.0 * 4.0)).log10();
        eprintln!("ingest {stem}@96: max |diff| {max_diff:.2e}, PSNR {psnr:.1} dB");
        assert!(psnr > 60.0, "{stem}: ingest differs from Python ({psnr:.1} dB)");
    }
}

#[tokio::test]
async fn fruits_fast_preset() {
    let (device, info) = init_device().await.unwrap();
    eprintln!("device: {} ({})", info.adapter, info.backend);
    let settings = TrainSettings::fast();
    let t0 = now_ms();
    let mut trainer = Trainer::new(device, &demo_views(), settings.clone()).await.unwrap();
    let init_ms = now_ms() - t0;
    let plan = trainer.plan();
    eprintln!(
        "init: {} splats in {init_ms:.0} ms, hull coverage {:?}",
        plan.num_splats, trainer.init_stats.coverage_pct
    );
    assert_eq!(plan.total_steps, 140);
    assert_eq!(plan.num_splats, 3000);
    // Visual-hull statistics are RNG-free: compare with Python (`ingest.json` "hull").
    let py_cov = [97.67, 96.28, 93.31];
    let py_counts = [1191usize, 1061, 748];
    let st = &trainer.init_stats;
    for k in 0..3 {
        assert!((st.coverage_pct[k] - py_cov[k]).abs() < 0.05, "coverage {:?}", st.coverage_pct);
        assert!(st.counts_per_view[k].abs_diff(py_counts[k]) <= 3, "counts {:?}", st.counts_per_view);
    }

    // Drive it like the worker: chunks of 10, never crossing a stage boundary.
    let mut losses = Vec::new();
    let mut finished_flags = 0;
    let t1 = now_ms();
    let mut chunk_ms = Vec::new();
    loop {
        let tc = now_ms();
        let r = trainer.step(10).await.unwrap();
        chunk_ms.push(now_ms() - tc);
        assert!(r.stage_step <= r.stage_steps);
        assert!(r.loss.is_finite(), "loss not finite: {r:?}");
        losses.push((r.global_step, r.loss));
        if r.stage_finished {
            finished_flags += 1;
            assert_eq!((r.stage_index, r.global_step), (0, 60));
        }
        if r.done {
            assert_eq!(r.global_step, 140);
            eprintln!("final loss parts: {:?}", r.loss_parts);
            break;
        }
    }
    let train_ms = now_ms() - t1;
    assert_eq!(finished_flags, 1);
    let (first, last) = (losses[0].1, losses.last().unwrap().1);
    // Chunks 0 and 6 are the first at each resolution (kernel compilation).
    let warm: Vec<f64> = (0..chunk_ms.len()).filter(|&i| i != 0 && i != 6).map(|i| chunk_ms[i]).collect();
    eprintln!(
        "loss {first:.4} (step {}) -> {last:.4} (step 140); {:.1} ms/step overall, \
         {:.1} ms/step warm, first chunk {:.0} ms",
        losses[0].0,
        train_ms / 140.0,
        warm.iter().sum::<f64>() / (warm.len() * 10) as f64,
        chunk_ms[0]
    );
    assert!(last < first, "loss did not decrease");

    let m = trainer.evaluate().await.unwrap();
    for v in &m.per_view {
        eprintln!(
            "  {:7} PSNR(fg) {:.2}  SSIM {:.4}  IoU {:.4}  bgLeak {:.4}",
            v.name,
            v.psnr.unwrap(),
            v.ssim.unwrap(),
            v.mask_iou.unwrap(),
            v.bg_leak.unwrap()
        );
        assert!(v.psnr.unwrap() > 15.0 && v.mask_iou.unwrap() > 0.8);
    }

    // Deterministic reconstruction-loss parts at the last stage, averaged over
    // fixed backgrounds (same definition as python_fast_baseline.py).
    let targets = trainer.stage_targets(1).to_vec();
    let res = targets[0].res;
    let n = res * res;
    let bgs = [[0.0f32; 3], [1.0; 3], [0.5; 3]];
    let w = 1.0 / (targets.len() * bgs.len()) as f64;
    let mut parts = [0.0f64; 4]; // l1, ssim, alphaFg, alphaBg (weighted)
    for (i, t) in targets.iter().enumerate() {
        // Black-bg render: rgb premultiplied, so `rgb + (1 - a) * bg` composites.
        let raw = trainer.render_raw(i, res as u32).await.unwrap();
        for bg in bgs {
            let pred: Vec<f32> = (0..n * 3)
                .map(|k| raw[(k / 3) * 4 + k % 3] + (1.0 - raw[(k / 3) * 4 + 3]) * bg[k % 3])
                .collect();
            let gt: Vec<f32> = (0..n * 3)
                .map(|k| t.rgb[k] * t.alpha[k / 3] + (1.0 - t.alpha[k / 3]) * bg[k % 3])
                .collect();
            let l1: f64 = pred.iter().zip(&gt).map(|(a, b)| (a - b).abs() as f64).sum();
            parts[0] += w * 0.8 * l1 / (n * 3) as f64;
            parts[1] += w * 0.2 * (1.0 - mvsplat_wasm::metrics::ssim(&pred, &gt, res, res));
            for k in 0..n {
                let e = w * (raw[k * 4 + 3] - t.alpha[k]).abs() as f64 / n as f64;
                if t.alpha[k] < 0.05 {
                    parts[3] += 3.5 * e;
                } else {
                    parts[2] += e;
                }
            }
        }
    }
    eprintln!(
        "recon parts (fixed bg): l1 {:.5} ssim {:.5} alphaFg {:.5} alphaBg {:.5}",
        parts[0], parts[1], parts[2], parts[3]
    );

    // Exports and previews work at the end of training.
    let ply = trainer.export_ply(PlyCoord::Yup).await.unwrap();
    assert!(ply.starts_with(b"ply\nformat binary_little_endian 1.0\n"));
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("target/test-out");
    std::fs::create_dir_all(&out).unwrap();
    std::fs::write(out.join("fruits_fast_yup.ply"), &ply).unwrap();
    let colmap = trainer.export_ply(PlyCoord::Colmap).await.unwrap();
    std::fs::write(out.join("fruits_fast_colmap.ply"), colmap).unwrap();
    let img = trainer.render_view(1, 200).await.unwrap();
    assert_eq!((img.width, img.height, img.rgba.len()), (200, 200, 200 * 200 * 4));
    let px = || img.rgba.chunks_exact(4);
    assert!(px().any(|p| p[3] == 255) && px().any(|p| p[3] == 0));
}

#[tokio::test]
async fn pruning_drops_dead_splats() {
    let (device, _) = init_device().await.unwrap();
    let settings = TrainSettings {
        stages: vec![StageSpec {
            resolution: 64,
            steps: 12,
        }],
        num_splats: 1000,
        ..TrainSettings::fast()
    };
    let mut trainer = Trainer::new(device, &demo_views(), settings).await.unwrap();
    let mut cloud = trainer.download_cloud().await.unwrap();
    let n = cloud.len();
    // Kill 100 splats and push 50 far outside the hull.
    cloud.logit_opacity[..100].iter_mut().for_each(|o| *o = -12.0);
    cloud.xyz[300..450].iter_mut().for_each(|v| *v = 5.0);
    trainer.upload_cloud(&cloud);
    trainer.set_prune_every(5);
    let r = trainer.step(5).await.unwrap();
    assert_eq!(r.num_splats as usize, n - 150, "prune count");
    let r = trainer.step(100).await.unwrap(); // the remaining 7 steps (one more prune check)
    assert!(r.done && r.loss.is_finite());
    assert_eq!(r.global_step, 12);
}

/// Settings the fast preset never touches: SH degrees 0 / 1, hybrid / shell
/// init, fixed background, and opaque photos (auto corner-colour keying).
#[tokio::test]
async fn settings_variants() {
    let (device, _) = init_device().await.unwrap();
    let base = TrainSettings {
        stages: vec![
            StageSpec { resolution: 48, steps: 4 },
            StageSpec { resolution: 64, steps: 4 },
        ],
        num_splats: 400,
        ..TrainSettings::fast()
    };
    // Opaque inputs: fruits flattened onto a flat grey background.
    let opaque: Vec<ViewInput> = demo_views()
        .into_iter()
        .map(|mut v| {
            for p in v.rgba.chunks_exact_mut(4) {
                let a = p[3] as f32 / 255.0;
                for c in 0..3 {
                    p[c] = (p[c] as f32 * a + 60.0 * (1.0 - a)).round() as u8;
                }
                p[3] = 255;
            }
            v.has_alpha = false;
            v
        })
        .collect();
    // Keying recovers the silhouette: compare keyed vs. true alpha at 96 px.
    let key = ingest::resolve_bg_key(None, &opaque);
    assert_eq!(key, Some(ingest::AUTO_BG_KEY));
    let truth: Vec<_> = demo_views().iter().map(|v| ingest::load_and_crop(v, None).unwrap()).collect();
    let keyed: Vec<_> = opaque.iter().map(|v| ingest::load_and_crop(v, key).unwrap()).collect();
    for (t, k) in ingest::prepare_views(&truth, 96).iter().zip(ingest::prepare_views(&keyed, 96).iter()) {
        let (mut inter, mut union) = (0, 0);
        for (a, b) in t.alpha.iter().zip(&k.alpha) {
            inter += (*a >= 0.5 && *b >= 0.5) as usize;
            union += (*a >= 0.5 || *b >= 0.5) as usize;
        }
        let iou = inter as f64 / union as f64;
        eprintln!("keyed silhouette IoU {}: {iou:.3}", t.name);
        assert!(iou > 0.9);
    }

    let variants: Vec<(&str, TrainSettings, &[ViewInput])> = vec![
        ("sh0", TrainSettings { sh_degree: 0, ..base.clone() }, &[]),
        ("sh1 hybrid", TrainSettings { sh_degree: 1, style: Style::Hybrid, ..base.clone() }, &[]),
        (
            "shell fixed-bg",
            TrainSettings { style: Style::Shell, bg_mode: BgMode::Fixed, bg_color: [0.2, 0.5, 0.8], ..base.clone() },
            &[],
        ),
        ("opaque keyed", base.clone(), &opaque),
    ];
    let alpha_views = demo_views();
    for (label, settings, views) in variants {
        let views = if views.is_empty() { &alpha_views[..] } else { views };
        let mut t = Trainer::new(device.clone(), views, settings).await.unwrap();
        let last = loop {
            let r = t.step(3).await.unwrap();
            assert!(r.loss.is_finite(), "{label}: {r:?}");
            if r.done {
                break r.loss;
            }
        };
        let m = t.evaluate().await.unwrap();
        let ply = t.export_ply(PlyCoord::Colmap).await.unwrap();
        eprintln!(
            "{label}: loss {:.4}, IoU {:.3}, ply {} bytes",
            last,
            m.per_view[0].mask_iou.unwrap(),
            ply.len()
        );
        assert!(m.per_view.iter().all(|v| v.psnr.unwrap().is_finite()));
    }
}

/// Repro for "RuntimeError: unreachable" in the browser: `high` + `hybrid`,
/// driven exactly like the worker (chunks of 10, snapshot export at stage ends,
/// then export/evaluate/renderView), after a first job on the same device.
#[tokio::test]
async fn fruits_high_hybrid_like_worker() {
    let (device, _) = init_device().await.unwrap();
    let high = TrainSettings {
        stages: vec![
            StageSpec { resolution: 128, steps: 250 },
            StageSpec { resolution: 256, steps: 350 },
            StageSpec { resolution: 320, steps: 200 },
        ],
        num_splats: 10000,
        style: Style::Hybrid,
        preview_resolution: 384,
        ..TrainSettings::fast()
    };
    for (job, settings) in [("fast", TrainSettings::fast()), ("high+hybrid", high)].into_iter() {
        let mut t = Trainer::new(device.clone(), &demo_views(), settings.clone()).await.unwrap();
        eprintln!("[{job}] plan {:?}", t.plan());
        loop {
            let r = t.step(10).await.unwrap();
            if r.global_step % 50 == 0 || r.stage_finished || r.done {
                eprintln!("[{job}] step {} stage {} splats {} loss {:.4}", r.global_step, r.stage_index, r.num_splats, r.loss);
            }
            assert!(r.loss.is_finite());
            if r.done {
                break;
            }
            if r.stage_finished {
                t.export_ply(PlyCoord::Yup).await.unwrap();
            }
        }
        t.export_ply(PlyCoord::Yup).await.unwrap();
        t.export_ply(PlyCoord::Colmap).await.unwrap();
        t.evaluate().await.unwrap();
        for i in 0..3 {
            t.render_view(i, settings.preview_resolution).await.unwrap();
        }
        eprintln!("[{job}] ok");
    }
}
