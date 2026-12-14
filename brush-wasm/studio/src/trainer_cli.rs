//! `probe` and `train` subcommands: native Brush/Metal training driven by the
//! Python backend over a JSONL stdout protocol (see `cli_common`).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use mvsplat_wasm::Trainer;
use mvsplat_wasm::device::init_device;
use mvsplat_wasm::ply::save_ply;
use mvsplat_wasm::types::{BgMode, PlyCoord, StageSpec, Style, TrainSettings, ViewInput};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::cli_common::{
    default_progress_every, emit, install_cli_signal_handler, num, round2, run_async, spawn_stdin_watcher,
    write_atomic,
};

/// Loss parts that make up the reconstruction term (`recon` in progress events).
const RECON_PARTS: [&str; 4] = ["l1", "ssim", "alphaFg", "alphaBg"];

// ---------------------------------------------------------------------------
// Spec (snake_case, as written by the Python backend)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Deserialize)]
pub struct NativeSpec {
    pub views: Vec<SpecView>,
    pub settings: SpecSettings,
    pub out_dir: PathBuf,
    #[serde(default = "default_progress_every")]
    pub progress_every: u32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpecView {
    pub path: PathBuf,
    pub name: String,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub distance: f32,
    pub fov_deg: f32,
    #[serde(default = "default_weight")]
    pub weight: f32,
}

fn default_weight() -> f32 {
    1.0
}

#[derive(Debug, Clone, Deserialize)]
pub struct SpecSettings {
    /// `StageSpec` fields are single words, so its camelCase serde matches.
    pub stages: Vec<StageSpec>,
    pub num_splats: u32,
    pub sh_degree: u32,
    pub style: Style,
    pub depth_spread: f32,
    pub bg_mode: BgMode,
    pub bg_color: [f32; 3],
    #[serde(default)]
    pub bg_key_threshold: Option<f32>,
    pub seed: u64,
    pub preview_resolution: u32,
}

impl From<SpecSettings> for TrainSettings {
    fn from(s: SpecSettings) -> Self {
        TrainSettings {
            stages: s.stages,
            num_splats: s.num_splats,
            sh_degree: s.sh_degree,
            style: s.style,
            depth_spread: s.depth_spread,
            bg_mode: s.bg_mode,
            bg_color: s.bg_color,
            bg_key_threshold: s.bg_key_threshold,
            seed: s.seed,
            preview_resolution: s.preview_resolution,
        }
    }
}

pub fn parse_spec(text: &str) -> Result<NativeSpec, String> {
    let spec: NativeSpec = serde_json::from_str(text).map_err(|e| format!("invalid native spec: {e}"))?;
    for v in &spec.views {
        if !(v.weight.is_finite() && v.weight > 0.0) {
            return Err(format!("View {:?}: weight must be a finite number > 0, got {}", v.name, v.weight));
        }
    }
    Ok(spec)
}

// ---------------------------------------------------------------------------
// JSONL events
// ---------------------------------------------------------------------------

fn opt_num(v: Option<f32>) -> Value {
    v.map(|x| num(x as f64)).unwrap_or(Value::Null)
}

pub fn recon_of(parts: &BTreeMap<String, f32>) -> f32 {
    RECON_PARTS.iter().filter_map(|k| parts.get(*k)).sum()
}

pub fn init_event(
    adapter: &str,
    backend: &str,
    num_splats: usize,
    total_steps: u32,
    names: &[String],
    coverage: &[f64],
) -> Value {
    let cov: serde_json::Map<String, Value> = names
        .iter()
        .zip(coverage)
        .map(|(n, c)| (n.clone(), num(round2(*c))))
        .collect();
    json!({
        "event": "init",
        "adapter": adapter,
        "backend": backend,
        "num_splats": num_splats,
        "total_steps": total_steps,
        "vh_coverage_pct": cov,
    })
}

pub fn progress_event(report: &mvsplat_wasm::types::StepReport) -> Value {
    json!({
        "event": "progress",
        "stage": format!("stage_{}", report.stage_index + 1),
        "step": report.global_step,
        "total_steps": report.total_steps,
        "resolution": report.resolution,
        "loss": num(report.loss as f64),
        "recon": num(recon_of(&report.loss_parts) as f64),
        "num_splats": report.num_splats,
    })
}

pub fn metrics_json(per_view: &[mvsplat_wasm::types::PerViewMetric]) -> Value {
    let map: serde_json::Map<String, Value> = per_view
        .iter()
        .map(|m| {
            (
                m.name.clone(),
                json!({
                    "psnr_fg": opt_num(m.psnr),
                    "ssim": opt_num(m.ssim),
                    "mask_iou": opt_num(m.mask_iou),
                    "bg_leak_mean": opt_num(m.bg_leak),
                }),
            )
        })
        .collect();
    Value::Object(map)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn load_view(v: &SpecView) -> Result<ViewInput, String> {
    let img = image::open(&v.path).map_err(|e| format!("View {:?}: cannot read {}: {e}", v.name, v.path.display()))?;
    let rgba = img.to_rgba8();
    let (width, height) = rgba.dimensions();
    let raw = rgba.into_raw();
    let has_alpha = raw.chunks_exact(4).any(|p| p[3] < 255);
    Ok(ViewInput {
        name: v.name.clone(),
        width,
        height,
        rgba: raw,
        has_alpha,
        yaw_deg: v.yaw_deg,
        pitch_deg: v.pitch_deg,
        distance: v.distance,
        fov_deg: v.fov_deg,
        weight: v.weight,
    })
}

/// Download the cloud once and write it as `<colmap>` and `<yup>` PLYs.
async fn export_pair(trainer: &Trainer, out_dir: &Path, colmap: &str, yup: &str) -> Result<(), String> {
    let cloud = trainer.download_cloud().await?;
    write_atomic(out_dir, colmap, &save_ply(&cloud, PlyCoord::Colmap))?;
    write_atomic(out_dir, yup, &save_ply(&cloud, PlyCoord::Yup))
}

// ---------------------------------------------------------------------------
// probe
// ---------------------------------------------------------------------------

pub fn run_probe() -> i32 {
    match run_async(|| async { init_device().await.map(|(_, info)| info) }) {
        Ok(info) => {
            emit(&json!({"ok": true, "adapter": info.adapter, "backend": info.backend}));
            0
        }
        Err(e) => {
            eprintln!("mvsplat-studio probe failed: {e}");
            1
        }
    }
}

// ---------------------------------------------------------------------------
// train
// ---------------------------------------------------------------------------

pub fn run_train(spec_path: &Path) -> i32 {
    let cancelled = Arc::new(AtomicBool::new(false));
    install_cli_signal_handler(cancelled.clone());
    spawn_stdin_watcher(cancelled.clone());
    let spec_path = spec_path.to_path_buf();
    // Everything, spec parsing included, runs inside `run_async` so any panic
    // still ends in a JSONL `error` event.
    match run_async(move || train(spec_path, cancelled)) {
        Ok(()) => 0,
        Err(message) => {
            // JSONL first: a closed stderr must not cost the error event.
            emit(&json!({"event": "error", "message": &message}));
            let _ = writeln!(std::io::stderr(), "mvsplat-studio train failed: {message}");
            1
        }
    }
}

fn emit_cancelled(step: u32) {
    emit(&json!({"event": "cancelled", "step": step}));
}

async fn train(spec_path: PathBuf, cancelled: Arc<AtomicBool>) -> Result<(), String> {
    let text =
        fs::read_to_string(&spec_path).map_err(|e| format!("cannot read spec {}: {e}", spec_path.display()))?;
    let spec = parse_spec(&text)?;
    let out_dir = spec.out_dir;
    fs::create_dir_all(&out_dir).map_err(|e| format!("cannot create {}: {e}", out_dir.display()))?;
    let views: Vec<ViewInput> = spec.views.iter().map(load_view).collect::<Result<_, _>>()?;
    let settings: TrainSettings = spec.settings.into();
    let progress_every = spec.progress_every.max(1);

    let (device, info) = init_device().await?;
    eprintln!("mvsplat-studio: device {} ({})", info.adapter, info.backend);
    let mut trainer = Trainer::new(device, &views, settings).await?;
    drop(views);
    if cancelled.load(Ordering::SeqCst) {
        emit_cancelled(0);
        return Ok(());
    }
    emit(&init_event(
        &info.adapter,
        &info.backend,
        trainer.num_splats(),
        trainer.total_steps(),
        &trainer.view_names(),
        &trainer.init_stats.coverage_pct,
    ));

    // `step(n)` never crosses a stage boundary and flags `stage_finished`, so
    // progress chunks stay aligned with stages without mirroring its cursor.
    let mut global_step = 0u32;
    loop {
        if cancelled.load(Ordering::SeqCst) {
            emit_cancelled(global_step);
            return Ok(());
        }
        let report = trainer.step(progress_every).await?;
        global_step = report.global_step;
        if !report.loss.is_finite() {
            return Err(format!("loss became non-finite at step {global_step}"));
        }
        emit(&progress_event(&report));

        if report.stage_finished && report.stage_index == 0 && !report.done {
            if cancelled.load(Ordering::SeqCst) {
                emit_cancelled(global_step);
                return Ok(());
            }
            let (colmap, yup) = ("snapshot_stage1.ply", "snapshot_stage1.yup.ply");
            export_pair(&trainer, &out_dir, colmap, yup).await?;
            emit(&json!({
                "event": "snapshot",
                "stage_index": 0,
                "step": global_step,
                "colmap": colmap,
                "yup": yup,
            }));
        }

        if report.done {
            if cancelled.load(Ordering::SeqCst) {
                emit_cancelled(global_step);
                return Ok(());
            }
            export_pair(&trainer, &out_dir, "scene.ply", "scene.yup.ply").await?;
            let m = trainer.evaluate().await?;
            emit(&json!({
                "event": "done",
                "num_splats": m.num_splats,
                "elapsed_ms": num(m.elapsed_ms),
                "metrics": metrics_json(&m.per_view),
            }));
            return Ok(());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use mvsplat_wasm::types::{PerViewMetric, StepReport};

    const SPEC: &str = r#"{
      "views": [{"path": "/x/a.png", "name": "Apfel", "yaw_deg": 0.0, "pitch_deg": 0.0,
                 "distance": 2.4, "fov_deg": 48.0, "weight": 1.0}],
      "settings": {"stages": [{"resolution": 128, "steps": 200}, {"resolution": 256, "steps": 300}],
        "num_splats": 8000, "sh_degree": 3, "style": "staggered", "depth_spread": 0.92,
        "bg_mode": "any", "bg_color": [0.0, 0.0, 0.0], "bg_key_threshold": null,
        "seed": 42, "preview_resolution": 384},
      "out_dir": "/tmp/job", "progress_every": 5
    }"#;

    #[test]
    fn parses_python_spec_into_train_settings() {
        let spec = parse_spec(SPEC).unwrap();
        assert_eq!(spec.views[0].name, "Apfel");
        assert_eq!(spec.progress_every, 5);
        let s: TrainSettings = spec.settings.into();
        assert_eq!(s.stages.len(), 2);
        assert_eq!(s.stages[1].steps, 300);
        assert_eq!(s.style, Style::Staggered);
        assert_eq!(s.bg_mode, BgMode::Any);
        assert!(s.bg_key_threshold.is_none());
        s.validate(1).unwrap();
    }

    #[test]
    fn progress_event_shape() {
        let mut parts = BTreeMap::new();
        for (k, v) in [("l1", 0.1f32), ("ssim", 0.02), ("alphaFg", 0.005), ("alphaBg", 0.005), ("scaleReg", 1.0)] {
            parts.insert(k.to_string(), v);
        }
        let r = StepReport {
            global_step: 10,
            total_steps: 500,
            stage_index: 0,
            num_stages: 2,
            stage_step: 10,
            stage_steps: 200,
            resolution: 128,
            loss: 0.25,
            loss_parts: parts,
            num_splats: 8000,
            stage_finished: false,
            done: false,
        };
        let v = progress_event(&r);
        assert_eq!(v["event"], "progress");
        assert_eq!(v["stage"], "stage_1");
        assert_eq!(v["step"], 10);
        assert_eq!(v["total_steps"], 500);
        assert_eq!(v["resolution"], 128);
        assert_eq!(v["num_splats"], 8000);
        assert!((v["recon"].as_f64().unwrap() - 0.13).abs() < 1e-6);
        let line = crate::cli_common::event_line(&v);
        assert!(!line.contains('\n'));
    }

    #[test]
    fn init_event_rounds_coverage() {
        let v = init_event("M3", "Metal", 64, 10, &["A".into(), "B".into()], &[97.6666, 50.0]);
        assert_eq!(v["event"], "init");
        assert_eq!(v["vh_coverage_pct"]["A"], 97.67);
        assert_eq!(v["vh_coverage_pct"]["B"], 50.0);
        assert_eq!(v["num_splats"], 64);
    }

    #[test]
    fn metrics_mapping_and_nan_to_null() {
        let m = vec![PerViewMetric {
            name: "Apfel".into(),
            psnr: Some(30.5),
            ssim: Some(f32::NAN),
            mask_iou: Some(0.9),
            bg_leak: None,
        }];
        let v = metrics_json(&m);
        assert_eq!(v["Apfel"]["psnr_fg"], 30.5);
        assert!(v["Apfel"]["ssim"].is_null());
        assert!(v["Apfel"]["bg_leak_mean"].is_null());
        assert!((v["Apfel"]["mask_iou"].as_f64().unwrap() - 0.9).abs() < 1e-6);
    }

    #[test]
    fn rejects_bad_weights() {
        for w in ["0.0", "-1.0", "1e40"] {
            let bad = SPEC.replace(r#""weight": 1.0"#, &format!(r#""weight": {w}"#));
            assert!(parse_spec(&bad).is_err(), "{w}");
        }
    }
}
