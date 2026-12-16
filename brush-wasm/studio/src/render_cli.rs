//! `render-video` subcommand: render a trained PLY along a camera path on the
//! native GPU and pipe raw RGB24 frames straight into `ffmpeg` (no frame files
//! on disk).
//!
//! Same contract as `train` (see `cli_common`). The video is written to a
//! hidden, PID-scoped temp file next to `output_path` and renamed into place
//! only after ffmpeg exits cleanly.

use std::collections::VecDeque;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};
use std::process::{Child, ChildStdin, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use mvsplat_wasm::cameras::OrbitCamera;
use mvsplat_wasm::device::init_device;
use mvsplat_wasm::ply::read_ply;
use mvsplat_wasm::train::CloudRenderer;
use mvsplat_wasm::types::PlyCoord;
use serde::Deserialize;
use serde_json::{Value, json};

use crate::cli_common::{
    default_progress_every, emit, install_cli_signal_handler, is_executable, round2, run_async, spawn_stdin_watcher,
};

/// Bytes of ffmpeg stderr kept for error messages.
const STDERR_TAIL: usize = 4096;
const FFMPEG_FALLBACKS: [&str; 3] = ["/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg"];

// ---------------------------------------------------------------------------
// Spec (snake_case, as written by the Python backend)
// ---------------------------------------------------------------------------

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum VideoFormat {
    Mp4,
    Webm,
    Gif,
}

impl VideoFormat {
    /// ffmpeg muxer name (also the default file extension).
    pub fn muxer(self) -> &'static str {
        match self {
            VideoFormat::Mp4 => "mp4",
            VideoFormat::Webm => "webm",
            VideoFormat::Gif => "gif",
        }
    }

    fn needs_even_dims(self) -> bool {
        matches!(self, VideoFormat::Mp4 | VideoFormat::Webm)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Quality {
    Fast,
    Standard,
    High,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FrameSpec {
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub distance: f32,
    pub fov_deg: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RenderSpec {
    pub ply_path: PathBuf,
    pub ply_coord: PlyCoord,
    pub frames: Vec<FrameSpec>,
    pub width: u32,
    pub height: u32,
    pub fps: u32,
    #[serde(default = "default_format")]
    pub format: VideoFormat,
    #[serde(default = "default_quality")]
    pub quality: Quality,
    pub bg_color: [f32; 3],
    #[serde(default)]
    pub bg_checker: bool,
    pub output_path: PathBuf,
    #[serde(default)]
    pub ffmpeg_bin: Option<PathBuf>,
    #[serde(default = "default_progress_every")]
    pub progress_every: u32,
}

fn default_format() -> VideoFormat {
    VideoFormat::Mp4
}

fn default_quality() -> Quality {
    Quality::Standard
}

pub fn parse_render_spec(text: &str) -> Result<RenderSpec, String> {
    serde_json::from_str(text).map_err(|e| format!("invalid render spec: {e}"))
}

/// Size / rate / frame checks that do not touch the filesystem.
pub fn validate_shape(spec: &RenderSpec) -> Result<(), String> {
    let (w, h) = (spec.width, spec.height);
    if !(16..=4096).contains(&w) || !(16..=4096).contains(&h) {
        return Err(format!("Video size {w}x{h} out of range (16..4096 per side)."));
    }
    if spec.format.needs_even_dims() && (w % 2 != 0 || h % 2 != 0) {
        return Err(format!(
            "{} needs even width and height (yuv420p), got {w}x{h}.",
            spec.format.muxer()
        ));
    }
    if !(1..=120).contains(&spec.fps) {
        return Err(format!("fps {} out of range (1..120).", spec.fps));
    }
    if spec.frames.is_empty() {
        return Err("Render spec has no frames.".into());
    }
    for (i, f) in spec.frames.iter().enumerate() {
        let finite = [f.yaw_deg, f.pitch_deg, f.distance, f.fov_deg].iter().all(|v| v.is_finite());
        if !finite || f.distance < 1e-4 || !(1.0..179.0).contains(&f.fov_deg) {
            return Err(format!("Frame {i} has an invalid camera: {f:?}"));
        }
    }
    if spec.bg_color.iter().any(|v| !v.is_finite()) {
        return Err("bg_color must be finite.".into());
    }
    if spec.output_path.as_os_str().is_empty() {
        return Err("output_path is empty.".into());
    }
    Ok(())
}

pub fn validate(spec: &RenderSpec) -> Result<(), String> {
    validate_shape(spec)?;
    if !spec.ply_path.is_file() {
        return Err(format!("PLY not found: {}", spec.ply_path.display()));
    }
    if spec.output_path.is_dir() {
        return Err(format!("output_path {} is a directory.", spec.output_path.display()));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// ffmpeg
// ---------------------------------------------------------------------------

/// Full ffmpeg argument list: raw RGB24 frames on stdin -> `out`.
pub fn ffmpeg_args(format: VideoFormat, quality: Quality, width: u32, height: u32, fps: u32, out: &Path) -> Vec<String> {
    let mut a: Vec<String> = [
        "-hide_banner",
        "-loglevel",
        "error",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        &format!("{width}x{height}"),
        "-r",
        &fps.to_string(),
        "-i",
        "pipe:0",
    ]
    .iter()
    .map(|s| s.to_string())
    .collect();
    let codec: Vec<&str> = match format {
        VideoFormat::Mp4 => {
            let (crf, preset) = match quality {
                Quality::Fast => ("24", "veryfast"),
                Quality::Standard => ("18", "medium"),
                Quality::High => ("13", "slow"),
            };
            vec![
                "-c:v", "libx264", "-preset", preset, "-crf", crf, "-pix_fmt", "yuv420p", "-movflags", "+faststart",
            ]
        }
        VideoFormat::Webm => {
            let crf = match quality {
                Quality::Fast => "34",
                Quality::Standard => "26",
                Quality::High => "18",
            };
            vec![
                "-c:v", "libvpx-vp9", "-crf", crf, "-b:v", "0", "-deadline", "good", "-cpu-used", "4", "-row-mt", "1",
                "-pix_fmt", "yuv420p",
            ]
        }
        VideoFormat::Gif => vec![
            "-vf",
            "split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            "-loop",
            "0",
        ],
    };
    a.extend(codec.into_iter().map(String::from));
    // Explicit muxer: the temp name's extension must not decide the container.
    a.extend(["-f".to_string(), format.muxer().to_string(), "-y".to_string()]);
    a.push(out.to_string_lossy().into_owned());
    a
}

fn find_on_path(name: &str) -> Option<PathBuf> {
    let path = std::env::var_os("PATH")?;
    std::env::split_paths(&path).map(|d| d.join(name)).find(|p| is_executable(p))
}

/// `spec.ffmpeg_bin`, else `ffmpeg` (`ffmpeg.exe` on Windows) on PATH, else the Homebrew locations.
pub fn resolve_ffmpeg(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return if is_executable(p) {
            Ok(p.to_path_buf())
        } else {
            Err(format!("ffmpeg not found (or not executable) at {}", p.display()))
        };
    }
    let ffmpeg_name = if cfg!(windows) { "ffmpeg.exe" } else { "ffmpeg" };
    find_on_path(ffmpeg_name)
        .or_else(|| FFMPEG_FALLBACKS.iter().map(PathBuf::from).find(|p| is_executable(p)))
        .ok_or_else(|| "ffmpeg not found (install it, e.g. `brew install ffmpeg`, or set ffmpeg_bin).".into())
}

/// `<dir>/.<stem>.<pid>.tmp.<ext>`: hidden, unique per process (concurrent
/// renders never clobber each other), keeping the extension humans expect.
pub fn temp_output_path(output: &Path, format: VideoFormat) -> PathBuf {
    let stem = output.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_else(|| "video".into());
    let ext = output
        .extension()
        .map(|s| s.to_string_lossy().into_owned())
        .unwrap_or_else(|| format.muxer().into());
    let dir = output.parent().filter(|p| !p.as_os_str().is_empty()).unwrap_or(Path::new("."));
    dir.join(format!(".{stem}.{}.tmp.{ext}", std::process::id()))
}

/// Removes the temp file on drop unless `keep()` was called.
struct TempFile {
    path: PathBuf,
    armed: bool,
}

impl TempFile {
    fn keep(&mut self) {
        self.armed = false;
    }
}

impl Drop for TempFile {
    fn drop(&mut self) {
        if self.armed {
            let _ = fs::remove_file(&self.path);
        }
    }
}

/// Running ffmpeg with its stderr drained on a thread (so it can never block
/// on a full pipe); killed and reaped on drop if still alive.
struct Ffmpeg {
    child: Child,
    stdin: Option<ChildStdin>,
    tail: Arc<Mutex<VecDeque<u8>>>,
    drain: Option<std::thread::JoinHandle<()>>,
}

impl Ffmpeg {
    fn spawn(bin: &Path, args: &[String]) -> Result<Self, String> {
        let mut cmd = Command::new(bin);
        cmd.args(args).stdin(Stdio::piped()).stdout(Stdio::null()).stderr(Stdio::piped());
        // Own process group: a terminal Ctrl+C reaches only us, and we stop
        // ffmpeg ourselves (abort + temp cleanup) instead of racing its death.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        let mut child = cmd.spawn().map_err(|e| format!("cannot start {}: {e}", bin.display()))?;
        let stdin = child.stdin.take();
        let Some(mut err) = child.stderr.take() else {
            let _ = child.kill();
            let _ = child.wait();
            return Err("ffmpeg stderr not captured".into());
        };
        let tail = Arc::new(Mutex::new(VecDeque::with_capacity(STDERR_TAIL)));
        let sink = tail.clone();
        let drain = std::thread::Builder::new()
            .name("ffmpeg-stderr".into())
            .spawn(move || {
                let mut buf = [0u8; 4096];
                while let Ok(n) = err.read(&mut buf) {
                    if n == 0 {
                        break;
                    }
                    let _ = std::io::stderr().write_all(&buf[..n]);
                    let mut t = sink.lock().unwrap_or_else(|e| e.into_inner());
                    t.extend(&buf[..n]);
                    let excess = t.len().saturating_sub(STDERR_TAIL);
                    t.drain(..excess);
                }
            })
            .map_err(|e| format!("spawn ffmpeg stderr reader: {e}"));
        let drain = match drain {
            Ok(h) => h,
            Err(e) => {
                drop(stdin);
                let _ = child.kill();
                let _ = child.wait();
                return Err(e);
            }
        };
        Ok(Self {
            child,
            stdin,
            tail,
            drain: Some(drain),
        })
    }

    fn stderr_tail(&mut self) -> String {
        if let Some(h) = self.drain.take() {
            let _ = h.join();
        }
        let mut t = self.tail.lock().unwrap_or_else(|e| e.into_inner());
        String::from_utf8_lossy(t.make_contiguous()).trim().to_string()
    }

    fn write_frame(&mut self, rgb: &[u8]) -> Result<(), String> {
        let stdin = self.stdin.as_mut().ok_or("ffmpeg stdin already closed")?;
        if let Err(e) = stdin.write_all(rgb) {
            // Usually a broken pipe: ffmpeg died; its stderr says why.
            self.stdin = None;
            let _ = self.child.wait();
            return Err(format!("ffmpeg stopped accepting frames ({e}): {}", self.stderr_tail()));
        }
        Ok(())
    }

    /// Close stdin and wait for a clean exit. Finalisation (GIF palette pass,
    /// MP4 `+faststart`) can take a while, so keep honouring `cancelled`:
    /// returns `Ok(false)` after aborting ffmpeg on cancel.
    fn finish(&mut self, cancelled: &AtomicBool) -> Result<bool, String> {
        self.stdin = None;
        loop {
            match self.child.try_wait().map_err(|e| format!("wait for ffmpeg: {e}"))? {
                Some(status) if status.success() => return Ok(true),
                Some(status) => return Err(format!("ffmpeg failed ({status}): {}", self.stderr_tail())),
                None if cancelled.load(Ordering::SeqCst) => {
                    self.abort();
                    return Ok(false);
                }
                None => std::thread::sleep(Duration::from_millis(50)),
            }
        }
    }

    fn abort(&mut self) {
        self.stdin = None;
        let _ = self.child.kill();
        let _ = self.child.wait();
    }
}

impl Drop for Ffmpeg {
    fn drop(&mut self) {
        if matches!(self.child.try_wait(), Ok(None)) {
            self.abort();
        }
    }
}

// ---------------------------------------------------------------------------
// render-video
// ---------------------------------------------------------------------------

pub fn progress_event(frame: usize, total: usize, fps: f64) -> Value {
    json!({
        "event": "progress",
        "frame": frame,
        "total_frames": total,
        "fps": if fps.is_finite() { json!(round2(fps)) } else { Value::Null },
    })
}

pub fn run_render_video(spec_path: &Path) -> i32 {
    let cancelled = Arc::new(AtomicBool::new(false));
    install_cli_signal_handler(cancelled.clone());
    spawn_stdin_watcher(cancelled.clone());
    let spec_path = spec_path.to_path_buf();
    // Spec, PLY parsing and GPU setup all run inside `run_async`, so a panic
    // anywhere still ends in a JSONL `error` event.
    match run_async(move || render_video(spec_path, cancelled)) {
        Ok(()) => 0,
        Err(message) => {
            // JSONL first: a closed stderr must not cost the error event.
            emit(&json!({"event": "error", "message": &message}));
            let _ = writeln!(std::io::stderr(), "mvsplat-studio render-video failed: {message}");
            1
        }
    }
}

fn emit_cancelled(frame: usize) {
    emit(&json!({"event": "cancelled", "frame": frame}));
}

async fn render_video(spec_path: PathBuf, cancelled: Arc<AtomicBool>) -> Result<(), String> {
    let t0 = Instant::now();
    let text =
        fs::read_to_string(&spec_path).map_err(|e| format!("cannot read spec {}: {e}", spec_path.display()))?;
    let spec = parse_render_spec(&text)?;
    validate(&spec)?;
    let ffmpeg_bin = resolve_ffmpeg(spec.ffmpeg_bin.as_deref())?;
    if cancelled.load(Ordering::SeqCst) {
        emit_cancelled(0);
        return Ok(());
    }
    let bytes = fs::read(&spec.ply_path).map_err(|e| format!("cannot read {}: {e}", spec.ply_path.display()))?;
    let cloud = read_ply(&bytes, spec.ply_coord).map_err(|e| format!("invalid PLY {}: {e}", spec.ply_path.display()))?;
    drop(bytes);
    if cloud.is_empty() {
        return Err(format!("PLY {} has no splats.", spec.ply_path.display()));
    }
    if cancelled.load(Ordering::SeqCst) {
        emit_cancelled(0);
        return Ok(());
    }

    let total = spec.frames.len();
    let progress_every = spec.progress_every.max(1) as usize;
    let (device, info) = init_device().await?;
    eprintln!("mvsplat-studio: device {} ({})", info.adapter, info.backend);
    let renderer = CloudRenderer::new(&device, &cloud);
    drop(cloud);
    if cancelled.load(Ordering::SeqCst) {
        emit_cancelled(0);
        return Ok(());
    }
    emit(&json!({
        "event": "init",
        "adapter": info.adapter,
        "backend": info.backend,
        "num_splats": renderer.num_splats(),
        "total_frames": total,
    }));

    let out_path = spec.output_path.clone();
    if let Some(parent) = out_path.parent().filter(|p| !p.as_os_str().is_empty()) {
        fs::create_dir_all(parent).map_err(|e| format!("cannot create {}: {e}", parent.display()))?;
    }
    let mut tmp = TempFile {
        path: temp_output_path(&out_path, spec.format),
        armed: true,
    };
    let _ = fs::remove_file(&tmp.path);
    let args = ffmpeg_args(spec.format, spec.quality, spec.width, spec.height, spec.fps, &tmp.path);
    eprintln!("mvsplat-studio: {} {}", ffmpeg_bin.display(), args.join(" "));
    // Declared after `tmp` so it drops first: ffmpeg is reaped before the
    // temp file is removed on every early return.
    let mut ff = Ffmpeg::spawn(&ffmpeg_bin, &args)?;

    let t_render = Instant::now();
    for (idx, f) in spec.frames.iter().enumerate() {
        if cancelled.load(Ordering::SeqCst) {
            ff.abort();
            drop(tmp); // removes the partial file
            emit_cancelled(idx);
            return Ok(());
        }
        let cam = OrbitCamera::new(
            "frame",
            f.yaw_deg as f64,
            f.pitch_deg as f64,
            f.distance as f64,
            f.fov_deg as f64,
            spec.width,
            spec.height,
            1.0,
        );
        let rgb = renderer.render_frame_rgb24(&cam, spec.bg_color, spec.bg_checker).await?;
        ff.write_frame(&rgb)?;
        let done = idx + 1;
        if done % progress_every == 0 || done == total {
            let secs = t_render.elapsed().as_secs_f64();
            emit(&progress_event(done, total, done as f64 / secs.max(1e-9)));
        }
    }

    if !ff.finish(&cancelled)? {
        drop(tmp);
        emit_cancelled(total);
        return Ok(());
    }
    fs::rename(&tmp.path, &out_path).map_err(|e| format!("rename to {}: {e}", out_path.display()))?;
    tmp.keep();
    let size_bytes = fs::metadata(&out_path).map(|m| m.len()).unwrap_or(0);
    emit(&json!({
        "event": "done",
        "total_frames": total,
        "elapsed_ms": t0.elapsed().as_millis() as u64,
        "size_bytes": size_bytes,
    }));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const SPEC: &str = r#"{
      "ply_path": "/x/scene.ply",
      "ply_coord": "colmap",
      "frames": [{"yaw_deg": 0.0, "pitch_deg": 0.0, "distance": 2.4, "fov_deg": 48.0}],
      "width": 1280, "height": 720, "fps": 30,
      "bg_color": [0.02, 0.02, 0.027],
      "output_path": "/x/out/video.mp4"
    }"#;

    fn spec() -> RenderSpec {
        parse_render_spec(SPEC).unwrap()
    }

    fn pos(a: &[String], v: &str) -> usize {
        a.iter().position(|x| x == v).unwrap_or_else(|| panic!("{v} missing in {a:?}"))
    }

    #[test]
    fn parses_with_defaults() {
        let s = spec();
        assert_eq!(s.ply_coord, PlyCoord::Colmap);
        assert_eq!(s.format, VideoFormat::Mp4);
        assert_eq!(s.quality, Quality::Standard);
        assert!(!s.bg_checker);
        assert_eq!(s.progress_every, 5);
        assert!(s.ffmpeg_bin.is_none());
        validate_shape(&s).unwrap();

        let full = SPEC.replace(
            r#""fps": 30,"#,
            r#""fps": 30, "format": "gif", "quality": "high", "bg_checker": true, "ply_coord": "yup",
               "ffmpeg_bin": "/opt/homebrew/bin/ffmpeg", "progress_every": 2,"#,
        );
        let full = full.replace(r#""ply_coord": "colmap","#, "");
        let s = parse_render_spec(&full).unwrap();
        assert_eq!(s.format, VideoFormat::Gif);
        assert_eq!(s.quality, Quality::High);
        assert_eq!(s.ply_coord, PlyCoord::Yup);
        assert!(s.bg_checker);
        assert_eq!(s.progress_every, 2);

        assert!(parse_render_spec(&SPEC.replace("colmap", "zup")).is_err());
        assert!(parse_render_spec(r#"{"ply_path": "/x"}"#).unwrap_err().contains("invalid render spec"));
    }

    #[test]
    fn validates_ranges_and_even_dims() {
        let mut s = spec();
        s.width = 1281;
        assert!(validate_shape(&s).unwrap_err().contains("even"));
        s.format = VideoFormat::Webm;
        assert!(validate_shape(&s).unwrap_err().contains("even"));
        s.format = VideoFormat::Gif;
        validate_shape(&s).unwrap();

        let mut s = spec();
        s.width = 8;
        assert!(validate_shape(&s).is_err());
        s.width = 4098;
        assert!(validate_shape(&s).is_err());
        let mut s = spec();
        s.fps = 0;
        assert!(validate_shape(&s).is_err());
        s.fps = 121;
        assert!(validate_shape(&s).is_err());
        let mut s = spec();
        s.frames.clear();
        assert!(validate_shape(&s).unwrap_err().contains("no frames"));
        let mut s = spec();
        s.frames[0].distance = 0.0;
        assert!(validate_shape(&s).is_err());
        s.frames[0].distance = 1e-5;
        assert!(validate_shape(&s).is_err());
        let mut s = spec();
        for fov in [0.5, 179.0, f32::NAN, f32::INFINITY] {
            s.frames[0].fov_deg = fov;
            assert!(validate_shape(&s).is_err(), "fov {fov}");
        }
        let mut s = spec();
        s.output_path = PathBuf::new();
        assert!(validate_shape(&s).unwrap_err().contains("output_path"));
        // Missing PLY is caught by the full validation.
        assert!(validate(&spec()).unwrap_err().contains("PLY not found"));
    }

    #[test]
    fn mp4_args() {
        let a = ffmpeg_args(VideoFormat::Mp4, Quality::Standard, 1280, 720, 30, Path::new("/o/.v.tmp.mp4"));
        assert_eq!(a[pos(&a, "-s") + 1], "1280x720");
        assert_eq!(a[pos(&a, "-r") + 1], "30");
        assert_eq!(a[pos(&a, "-i") + 1], "pipe:0");
        assert_eq!(a[pos(&a, "-c:v") + 1], "libx264");
        assert_eq!(a[pos(&a, "-crf") + 1], "18");
        assert_eq!(a[pos(&a, "-preset") + 1], "medium");
        assert_eq!(a[pos(&a, "-movflags") + 1], "+faststart");
        assert_eq!(a.last().unwrap(), "/o/.v.tmp.mp4");
        assert_eq!(a[a.len() - 2], "-y");
        // Input pix_fmt rgb24 precedes -i; output yuv420p follows it.
        let i = pos(&a, "-i");
        assert_eq!(a[pos(&a, "-pix_fmt") + 1], "rgb24");
        assert!(a[i..].windows(2).any(|w| w[0] == "-pix_fmt" && w[1] == "yuv420p"));
        let fast = ffmpeg_args(VideoFormat::Mp4, Quality::Fast, 16, 16, 1, Path::new("o.mp4"));
        assert_eq!(fast[pos(&fast, "-crf") + 1], "24");
        assert_eq!(fast[pos(&fast, "-preset") + 1], "veryfast");
        let high = ffmpeg_args(VideoFormat::Mp4, Quality::High, 16, 16, 1, Path::new("o.mp4"));
        assert_eq!(high[pos(&high, "-crf") + 1], "13");
        assert_eq!(high[pos(&high, "-preset") + 1], "slow");
    }

    #[test]
    fn webm_args() {
        let a = ffmpeg_args(VideoFormat::Webm, Quality::Fast, 640, 480, 24, Path::new("o.webm"));
        assert_eq!(a[pos(&a, "-c:v") + 1], "libvpx-vp9");
        assert_eq!(a[pos(&a, "-crf") + 1], "34");
        assert_eq!(a[pos(&a, "-b:v") + 1], "0");
        assert_eq!(a[pos(&a, "-row-mt") + 1], "1");
        assert_eq!(a[pos(&a, "-deadline") + 1], "good");
        assert_eq!(a[pos(&a, "-cpu-used") + 1], "4");
        let i = pos(&a, "-i");
        assert!(a[i..].windows(2).any(|w| w == ["-f", "webm"]));
        for (q, crf) in [(Quality::Standard, "26"), (Quality::High, "18")] {
            let a = ffmpeg_args(VideoFormat::Webm, q, 640, 480, 24, Path::new("o.webm"));
            assert_eq!(a[pos(&a, "-crf") + 1], crf);
        }
    }

    #[test]
    fn gif_args() {
        let a = ffmpeg_args(VideoFormat::Gif, Quality::Standard, 320, 240, 15, Path::new("o.gif"));
        assert!(a[pos(&a, "-vf") + 1].contains("palettegen=max_colors=256:stats_mode=diff"));
        assert!(a[pos(&a, "-vf") + 1].contains("paletteuse=dither=bayer:bayer_scale=3"));
        assert_eq!(a[pos(&a, "-loop") + 1], "0");
        assert!(!a.iter().any(|x| x == "-c:v" || x == "-crf"));
    }

    #[test]
    fn temp_path_keeps_extension() {
        let pid = std::process::id();
        assert_eq!(
            temp_output_path(Path::new("/a/b/video.mp4"), VideoFormat::Mp4),
            PathBuf::from(format!("/a/b/.video.{pid}.tmp.mp4"))
        );
        assert_eq!(
            temp_output_path(Path::new("/a/clip"), VideoFormat::Gif),
            PathBuf::from(format!("/a/.clip.{pid}.tmp.gif"))
        );
        assert_eq!(
            temp_output_path(Path::new("x.webm"), VideoFormat::Webm),
            PathBuf::from(format!("./.x.{pid}.tmp.webm"))
        );
    }

    #[test]
    fn output_dir_is_rejected() {
        let d = std::env::temp_dir().join(format!("mvsplat-render-outdir-{}", std::process::id()));
        fs::create_dir_all(&d).unwrap();
        let ply = d.join("s.ply");
        fs::write(&ply, b"ply\n").unwrap();
        let mut s = spec();
        s.ply_path = ply;
        s.output_path = d.clone();
        assert!(validate(&s).unwrap_err().contains("directory"));
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn ffmpeg_resolution() {
        assert!(resolve_ffmpeg(Some(Path::new("/nonexistent/ffmpeg"))).unwrap_err().contains("not found"));
        assert!(resolve_ffmpeg(Some(&std::env::temp_dir())).is_err());
        // On Unix, a plain non-executable file is not an ffmpeg.
        #[cfg(unix)]
        {
            let f = std::env::temp_dir().join(format!("mvsplat-fake-ffmpeg-{}", std::process::id()));
            fs::write(&f, b"").unwrap();
            assert!(resolve_ffmpeg(Some(&f)).is_err());
            fs::remove_file(&f).unwrap();
        }
    }

    #[test]
    fn progress_shape() {
        let v = progress_event(5, 12, 41.23456);
        assert_eq!(v["event"], "progress");
        assert_eq!(v["frame"], 5);
        assert_eq!(v["total_frames"], 12);
        assert_eq!(v["fps"], 41.23);
    }
}
