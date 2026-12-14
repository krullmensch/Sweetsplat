//! End-to-end checks of the `probe` / `train` / `render-video` JSONL contract against the
//! compiled binary on the real GPU device.

use std::io::{BufRead, BufReader, Write};
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use serde_json::{Value, json};

fn bin() -> PathBuf {
    PathBuf::from(env!("CARGO_BIN_EXE_mvsplat-studio"))
}

fn workdir(tag: &str) -> PathBuf {
    let d = std::env::temp_dir().join(format!("mvsplat-studio-it-{tag}-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&d);
    std::fs::create_dir_all(&d).unwrap();
    d
}

/// 48x48 RGBA: opaque coloured disc (or square) on a transparent background.
fn write_view(path: &Path, color: [u8; 3], square: bool) {
    let n = 48u32;
    let img = image::RgbaImage::from_fn(n, n, |x, y| {
        let (dx, dy) = (x as f32 - 23.5, y as f32 - 23.5);
        let inside = if square { dx.abs() < 12.0 && dy.abs() < 12.0 } else { dx * dx + dy * dy < 14.0 * 14.0 };
        if inside {
            image::Rgba([color[0], color[1], color[2], 255])
        } else {
            image::Rgba([0, 0, 0, 0])
        }
    });
    img.save(path).unwrap();
}

fn write_spec(dir: &Path, stages: Value) -> PathBuf {
    let a = dir.join("a.png");
    let b = dir.join("b.png");
    write_view(&a, [230, 60, 40], false);
    write_view(&b, [40, 120, 230], true);
    let spec = json!({
        "views": [
            {"path": a, "name": "Apfel", "yaw_deg": 0.0, "pitch_deg": 0.0, "distance": 2.4, "fov_deg": 48.0, "weight": 1.0},
            {"path": b, "name": "Birne", "yaw_deg": 90.0, "pitch_deg": 0.0, "distance": 2.4, "fov_deg": 48.0, "weight": 1.0}
        ],
        "settings": {
            "stages": stages,
            "num_splats": 64,
            "sh_degree": 1,
            "style": "staggered",
            "depth_spread": 0.92,
            "bg_mode": "any",
            "bg_color": [0.0, 0.0, 0.0],
            "bg_key_threshold": null,
            "seed": 42,
            "preview_resolution": 64
        },
        "out_dir": dir.join("job"),
        "progress_every": 5
    });
    let p = dir.join("native_spec.json");
    std::fs::write(&p, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
    p
}

fn parse_lines(stdout: &[u8]) -> Vec<Value> {
    String::from_utf8_lossy(stdout)
        .lines()
        .map(|l| serde_json::from_str::<Value>(l).unwrap_or_else(|e| panic!("non-JSON stdout line {l:?}: {e}")))
        .collect()
}

fn assert_ply(path: &Path, splats_at_least: usize) {
    let bytes = std::fs::read(path).unwrap_or_else(|e| panic!("{}: {e}", path.display()));
    assert!(bytes.starts_with(b"ply\n"), "{} is not a PLY", path.display());
    let head = String::from_utf8_lossy(&bytes[..bytes.len().min(4096)]);
    assert!(head.contains("format binary_little_endian"));
    let n: usize = head
        .lines()
        .find_map(|l| l.strip_prefix("element vertex "))
        .and_then(|v| v.trim().parse().ok())
        .expect("vertex count");
    assert!(n >= splats_at_least, "{}: {n} splats", path.display());
}

#[test]
fn probe_prints_exactly_one_json_line() {
    let out = Command::new(bin()).arg("probe").stdin(Stdio::null()).output().unwrap();
    assert!(out.status.success(), "probe failed: {}", String::from_utf8_lossy(&out.stderr));
    let lines = parse_lines(&out.stdout);
    assert_eq!(lines.len(), 1, "stdout: {}", String::from_utf8_lossy(&out.stdout));
    let v = &lines[0];
    assert_eq!(v["ok"], true);
    assert!(!v["adapter"].as_str().unwrap().is_empty());
    assert!(!v["backend"].as_str().unwrap().is_empty());
}

#[test]
fn train_emits_init_progress_done_and_writes_plys() {
    let dir = workdir("train");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 10}]));
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    // Held (not dropped) until the child exits: EOF would cancel the run.
    let _stdin = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success(), "train exited {:?}", out.status);
    let ev = parse_lines(&out.stdout);
    let kinds: Vec<&str> = ev.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(kinds.first(), Some(&"init"), "{kinds:?}");
    assert_eq!(kinds.last(), Some(&"done"), "{kinds:?}");
    assert!(kinds.contains(&"progress"));
    assert!(!kinds.contains(&"snapshot"), "single stage must not snapshot");

    let init = &ev[0];
    assert_eq!(init["total_steps"], 10);
    assert_eq!(init["num_splats"], 64);
    for name in ["Apfel", "Birne"] {
        let c = init["vh_coverage_pct"][name].as_f64().unwrap();
        assert!((0.0..=100.0).contains(&c));
    }

    let progress: Vec<&Value> = ev.iter().filter(|e| e["event"] == "progress").collect();
    assert_eq!(progress.len(), 2, "10 steps / progress_every 5");
    let last = progress.last().unwrap();
    assert_eq!(last["stage"], "stage_1");
    assert_eq!(last["step"], 10);
    assert_eq!(last["total_steps"], 10);
    assert_eq!(last["resolution"], 48);
    assert!(last["loss"].as_f64().unwrap().is_finite());
    assert!(last["recon"].as_f64().unwrap().is_finite());

    let done = ev.last().unwrap();
    assert!(done["elapsed_ms"].as_f64().unwrap() > 0.0);
    for name in ["Apfel", "Birne"] {
        let m = &done["metrics"][name];
        let psnr = m["psnr_fg"].as_f64().expect("psnr");
        let ssim = m["ssim"].as_f64().expect("ssim");
        assert!(psnr.is_finite() && psnr > 0.0, "psnr {psnr}");
        assert!(ssim.is_finite() && (-1.0..=1.0).contains(&ssim), "ssim {ssim}");
        assert!(m["mask_iou"].as_f64().is_some());
        assert!(m["bg_leak_mean"].as_f64().is_some());
    }
    let job = dir.join("job");
    let n = done["num_splats"].as_u64().unwrap() as usize;
    assert_ply(&job.join("scene.ply"), n);
    assert_ply(&job.join("scene.yup.ply"), n);
    assert!(no_temp_files(&job), "temp files left in {}", job.display());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn two_stages_emit_stage1_snapshot() {
    let dir = workdir("snap");
    let spec = write_spec(&dir, json!([{"resolution": 32, "steps": 5}, {"resolution": 48, "steps": 5}]));
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    // Held (not dropped) until the child exits: EOF would cancel the run.
    let _stdin = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    let ev = parse_lines(&out.stdout);
    let snap = ev.iter().find(|e| e["event"] == "snapshot").expect("snapshot event");
    assert_eq!(snap["stage_index"], 0);
    assert_eq!(snap["step"], 5);
    assert_eq!(snap["colmap"], "snapshot_stage1.ply");
    assert_eq!(snap["yup"], "snapshot_stage1.yup.ply");
    let stages: Vec<&str> = ev.iter().filter_map(|e| e["stage"].as_str()).collect();
    assert_eq!(stages, ["stage_1", "stage_2"]);
    assert_ply(&dir.join("job").join("snapshot_stage1.ply"), 16);
    assert_ply(&dir.join("job").join("snapshot_stage1.yup.ply"), 16);
    assert_eq!(ev.last().unwrap()["event"], "done");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn cancel_line_stops_training() {
    let dir = workdir("cancel");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 100000}]));
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut events = Vec::new();
    // Wait for the first progress event, then cancel.
    read_until_progress(&mut reader, &mut events);
    let t0 = Instant::now();
    writeln!(stdin, "cancel").unwrap();
    stdin.flush().unwrap();
    for l in reader.lines() {
        events.push(serde_json::from_str(&l.unwrap()).unwrap());
    }
    let status = child.wait().unwrap();
    assert!(status.success(), "cancel must exit 0, got {status:?}");
    assert!(t0.elapsed() < Duration::from_secs(20));
    let last = events.last().unwrap();
    assert_eq!(last["event"], "cancelled", "{events:?}");
    assert!(last["step"].as_u64().unwrap() < 100000);
    assert!(!dir.join("job").join("scene.ply").exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn stdin_eof_cancels() {
    let dir = workdir("eof");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 100000}]));
    let out = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(out.status.success());
    let ev = parse_lines(&out.stdout);
    assert_eq!(ev.last().unwrap()["event"], "cancelled");
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn bad_spec_emits_error_event() {
    let dir = workdir("bad");
    let spec = dir.join("native_spec.json");
    std::fs::write(
        &spec,
        json!({
            "views": [{"path": dir.join("missing.png"), "name": "X", "yaw_deg": 0.0, "pitch_deg": 0.0,
                       "distance": 2.4, "fov_deg": 48.0, "weight": 1.0}],
            "settings": {"stages": [{"resolution": 48, "steps": 5}], "num_splats": 64, "sh_degree": 1,
                "style": "staggered", "depth_spread": 0.92, "bg_mode": "any", "bg_color": [0.0, 0.0, 0.0],
                "bg_key_threshold": null, "seed": 1, "preview_resolution": 64},
            "out_dir": dir.join("job"),
            "progress_every": 5
        })
        .to_string(),
    )
    .unwrap();
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    // Held (not dropped) until the child exits: EOF would cancel the run.
    let _stdin = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let ev = parse_lines(&out.stdout);
    assert_eq!(ev.len(), 1);
    assert_eq!(ev[0]["event"], "error");
    assert!(ev[0]["message"].as_str().unwrap().contains("missing.png"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn non_positive_weight_is_rejected() {
    let dir = workdir("weight");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 5}]));
    let text = std::fs::read_to_string(&spec).unwrap().replace("\"weight\": 1.0", "\"weight\": 0.0");
    std::fs::write(&spec, text).unwrap();
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let _stdin = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    assert_eq!(out.status.code(), Some(1));
    let ev = parse_lines(&out.stdout);
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert_eq!(ev[0]["event"], "error");
    assert!(ev[0]["message"].as_str().unwrap().contains("weight"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn crlf_cancel_line_stops_training() {
    let dir = workdir("crlf");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 100000}]));
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::null())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    stdin.write_all(b"noise\r\ncancel\r\n").unwrap();
    stdin.flush().unwrap();
    let out = child.wait_with_output().unwrap();
    assert!(out.status.success());
    assert_eq!(parse_lines(&out.stdout).last().unwrap()["event"], "cancelled");
    let _ = std::fs::remove_dir_all(&dir);
}

/// Send `sig` to `pid` via kill(1).
#[cfg(unix)]
fn send_signal(pid: u32, sig: &str) {
    let ok = Command::new("kill").args([format!("-{sig}"), pid.to_string()]).status().unwrap();
    assert!(ok.success());
}

/// Read stdout events until the first `progress`.
fn read_until_progress(reader: &mut impl BufRead, events: &mut Vec<Value>) {
    let mut line = String::new();
    loop {
        line.clear();
        assert!(reader.read_line(&mut line).unwrap() > 0, "EOF before progress: {events:?}");
        let v: Value = serde_json::from_str(line.trim()).unwrap();
        let is_progress = v["event"] == "progress";
        events.push(v);
        if is_progress {
            return;
        }
    }
}

#[cfg(unix)]
#[test]
fn sigterm_cancels_training_cleanly() {
    let dir = workdir("sigterm");
    let spec = write_spec(&dir, json!([{"resolution": 48, "steps": 100000}]));
    let mut child = Command::new(bin())
        .args(["train", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let _stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut events = Vec::new();
    read_until_progress(&mut reader, &mut events);
    send_signal(child.id(), "TERM");
    for l in reader.lines() {
        events.push(serde_json::from_str(&l.unwrap()).unwrap());
    }
    assert!(child.wait().unwrap().success(), "SIGTERM must unwind to a clean exit");
    assert_eq!(events.last().unwrap()["event"], "cancelled", "{events:?}");
    assert!(no_temp_files(&dir.join("job")));
    let _ = std::fs::remove_dir_all(&dir);
}

// ---------------------------------------------------------------------------
// render-video
// ---------------------------------------------------------------------------

/// 8 opaque coloured splats on a small cube around the origin (SH degree 0).
fn write_tiny_ply(path: &Path) {
    use mvsplat_wasm::cloud::HostCloud;
    use mvsplat_wasm::types::PlyCoord;
    let mut c = HostCloud {
        sh_degree: 0,
        ..Default::default()
    };
    for i in 0..8 {
        let s = |b: usize| if i & b == 0 { -0.25f32 } else { 0.25 };
        c.xyz.extend([s(1), s(2), s(4)]);
        c.log_scale.extend([(0.12f32).ln(); 3]);
        c.quat.extend([1.0f32, 0.0, 0.0, 0.0]);
        c.logit_opacity.push(3.0);
        c.sh.extend([1.2f32 * (i as f32 / 8.0 - 0.5), 0.6, -0.6]);
    }
    std::fs::write(path, mvsplat_wasm::ply::save_ply(&c, PlyCoord::Colmap)).unwrap();
}

fn write_render_spec(dir: &Path, ply: &Path, frames: usize, extra: Value) -> (PathBuf, PathBuf) {
    let out = dir.join("out").join("video.mp4");
    let frames: Vec<Value> = (0..frames)
        .map(|i| json!({"yaw_deg": i as f64 * 30.0, "pitch_deg": 10.0, "distance": 2.4, "fov_deg": 48.0}))
        .collect();
    let mut spec = json!({
        "ply_path": ply,
        "ply_coord": "colmap",
        "frames": frames,
        "width": 160,
        "height": 120,
        "fps": 24,
        "bg_color": [0.02, 0.02, 0.027],
        "output_path": out,
        "progress_every": 5
    });
    for (k, v) in extra.as_object().unwrap() {
        spec[k] = v.clone();
    }
    let out = PathBuf::from(spec["output_path"].as_str().unwrap());
    let p = dir.join("render_spec.json");
    std::fs::write(&p, serde_json::to_vec_pretty(&spec).unwrap()).unwrap();
    (p, out)
}

fn run_render(spec: &Path) -> (std::process::ExitStatus, Vec<Value>) {
    let mut child = Command::new(bin())
        .args(["render-video", "--spec"])
        .arg(spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    // Held (not dropped) until the child exits: EOF would cancel the run.
    let _stdin = child.stdin.take().unwrap();
    let out = child.wait_with_output().unwrap();
    (out.status, parse_lines(&out.stdout))
}

fn no_temp_files(dir: &Path) -> bool {
    std::fs::read_dir(dir)
        .map(|rd| rd.flatten().all(|e| !e.file_name().to_string_lossy().contains(".tmp")))
        .unwrap_or(true)
}

/// `(frames, width, height)` via ffprobe, if it is installed.
fn probe_video(path: &Path) -> Option<(u64, u64, u64)> {
    let out = Command::new("ffprobe")
        .args(["-v", "error", "-count_frames", "-select_streams", "v:0"])
        .args(["-show_entries", "stream=nb_read_frames,width,height", "-of", "json"])
        .arg(path)
        .output()
        .ok()?;
    let v: Value = serde_json::from_slice(&out.stdout).ok()?;
    let s = &v["streams"][0];
    let n = s["nb_read_frames"].as_str()?.parse().ok()?;
    Some((n, s["width"].as_u64()?, s["height"].as_u64()?))
}

#[test]
fn render_video_mp4_emits_init_progress_done() {
    let dir = workdir("render");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let (spec, out) = write_render_spec(&dir, &ply, 12, json!({}));
    let (status, ev) = run_render(&spec);
    assert!(status.success(), "render-video exited {status:?}: {ev:?}");
    let kinds: Vec<&str> = ev.iter().map(|e| e["event"].as_str().unwrap()).collect();
    assert_eq!(kinds, ["init", "progress", "progress", "progress", "done"], "{ev:?}");

    let init = &ev[0];
    assert_eq!(init["num_splats"], 8);
    assert_eq!(init["total_frames"], 12);
    assert!(!init["adapter"].as_str().unwrap().is_empty());
    let frames: Vec<u64> = ev[1..4].iter().map(|e| e["frame"].as_u64().unwrap()).collect();
    assert_eq!(frames, [5, 10, 12]);
    for p in &ev[1..4] {
        assert_eq!(p["total_frames"], 12);
        assert!(p["fps"].as_f64().unwrap() > 0.0);
    }
    let done = ev.last().unwrap();
    assert_eq!(done["total_frames"], 12);
    assert!(done["elapsed_ms"].as_u64().is_some());

    let meta = std::fs::metadata(&out).expect("output video");
    assert!(meta.len() > 0);
    assert_eq!(done["size_bytes"].as_u64().unwrap(), meta.len());
    let head = std::fs::read(&out).unwrap();
    assert_eq!(&head[4..8], b"ftyp", "not an MP4");
    assert!(no_temp_files(out.parent().unwrap()));
    if let Some((n, w, h)) = probe_video(&out) {
        assert_eq!((n, w, h), (12, 160, 120));
    }
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_gif_on_checker() {
    let dir = workdir("render-gif");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let out = dir.join("anim.gif");
    let (spec, _) = write_render_spec(
        &dir,
        &ply,
        4,
        json!({"format": "gif", "bg_checker": true, "width": 81, "height": 49, "output_path": out}),
    );
    let (status, ev) = run_render(&spec);
    assert!(status.success(), "{ev:?}");
    assert_eq!(ev.last().unwrap()["event"], "done");
    let bytes = std::fs::read(&out).unwrap();
    assert!(bytes.starts_with(b"GIF8"));
    assert!(no_temp_files(&dir));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_bad_ply_emits_error() {
    let dir = workdir("render-bad");
    let ply = dir.join("broken.ply");
    std::fs::write(&ply, b"not a ply at all").unwrap();
    let (spec, out) = write_render_spec(&dir, &ply, 3, json!({}));
    let (status, ev) = run_render(&spec);
    assert_eq!(status.code(), Some(1));
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert_eq!(ev[0]["event"], "error");
    assert!(ev[0]["message"].as_str().unwrap().contains("PLY"));
    assert!(!out.exists());
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_odd_size_mp4_is_rejected() {
    let dir = workdir("render-odd");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let (spec, _) = write_render_spec(&dir, &ply, 3, json!({"width": 161}));
    let (status, ev) = run_render(&spec);
    assert_eq!(status.code(), Some(1));
    assert_eq!(ev[0]["event"], "error");
    assert!(ev[0]["message"].as_str().unwrap().contains("even"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_rejects_directory_output_and_tiny_distance() {
    let dir = workdir("render-invalid");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let outdir = dir.join("is-a-dir");
    std::fs::create_dir_all(&outdir).unwrap();
    let (spec, _) = write_render_spec(&dir, &ply, 3, json!({"output_path": outdir}));
    let (status, ev) = run_render(&spec);
    assert_eq!(status.code(), Some(1));
    assert_eq!(ev.len(), 1, "{ev:?}");
    assert!(ev[0]["message"].as_str().unwrap().contains("directory"));

    let frames = json!([{"yaw_deg": 0.0, "pitch_deg": 0.0, "distance": 0.00001, "fov_deg": 48.0}]);
    let (spec, _) = write_render_spec(&dir, &ply, 1, json!({"frames": frames}));
    let (status, ev) = run_render(&spec);
    assert_eq!(status.code(), Some(1));
    assert!(ev[0]["message"].as_str().unwrap().contains("invalid camera"));
    let _ = std::fs::remove_dir_all(&dir);
}

#[cfg(unix)]
#[test]
fn render_video_sigterm_cleans_up_temp_and_ffmpeg() {
    let dir = workdir("render-sigterm");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let (spec, out) = write_render_spec(&dir, &ply, 100000, json!({"progress_every": 1}));
    let mut child = Command::new(bin())
        .args(["render-video", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let _stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut events = Vec::new();
    read_until_progress(&mut reader, &mut events);
    send_signal(child.id(), "TERM");
    for l in reader.lines() {
        events.push(serde_json::from_str(&l.unwrap()).unwrap());
    }
    assert!(child.wait().unwrap().success(), "SIGTERM must unwind to a clean exit");
    assert_eq!(events.last().unwrap()["event"], "cancelled", "{events:?}");
    assert!(!out.exists());
    assert!(no_temp_files(out.parent().unwrap()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_stdin_eof_cancels_and_cleans_up() {
    let dir = workdir("render-cancel");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let (spec, out) = write_render_spec(&dir, &ply, 5000, json!({}));
    let t0 = Instant::now();
    let o = Command::new(bin())
        .args(["render-video", "--spec"])
        .arg(&spec)
        .stdin(Stdio::null())
        .output()
        .unwrap();
    assert!(o.status.success(), "cancel must exit 0: {}", String::from_utf8_lossy(&o.stderr));
    assert!(t0.elapsed() < Duration::from_secs(60));
    let ev = parse_lines(&o.stdout);
    let last = ev.last().unwrap();
    assert_eq!(last["event"], "cancelled", "{ev:?}");
    assert!(last["frame"].as_u64().unwrap() < 5000);
    assert!(!out.exists());
    assert!(no_temp_files(out.parent().unwrap()));
    let _ = std::fs::remove_dir_all(&dir);
}

#[test]
fn render_video_cancel_line_mid_render() {
    let dir = workdir("render-cancel-line");
    let ply = dir.join("scene.ply");
    write_tiny_ply(&ply);
    let (spec, out) = write_render_spec(&dir, &ply, 100000, json!({"progress_every": 1}));
    let mut child = Command::new(bin())
        .args(["render-video", "--spec"])
        .arg(&spec)
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::inherit())
        .spawn()
        .unwrap();
    let mut stdin = child.stdin.take().unwrap();
    let mut reader = BufReader::new(child.stdout.take().unwrap());
    let mut events = Vec::new();
    read_until_progress(&mut reader, &mut events);
    writeln!(stdin, "cancel").unwrap();
    stdin.flush().unwrap();
    for l in reader.lines() {
        events.push(serde_json::from_str(&l.unwrap()).unwrap());
    }
    assert!(child.wait().unwrap().success());
    let last = events.last().unwrap();
    assert_eq!(last["event"], "cancelled", "{events:?}");
    assert!(last["frame"].as_u64().unwrap() >= 1);
    assert!(!out.exists());
    assert!(no_temp_files(out.parent().unwrap()));
    let _ = std::fs::remove_dir_all(&dir);
}
