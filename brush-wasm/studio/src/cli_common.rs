//! Plumbing shared by the `probe` / `train` / `render-video` subcommands.
//!
//! Contract (shared with the Python side):
//! - stdout carries only JSON lines, each flushed immediately;
//! - every diagnostic goes to stderr;
//! - stdin EOF, a line `cancel`, SIGINT or SIGTERM cancel the run.

use std::fs;
use std::io::{BufRead, Write};
use std::path::Path;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use serde_json::Value;

/// Write one JSON line to stdout and flush it.
pub fn emit(event: &Value) {
    let line = event_line(event);
    let mut out = std::io::stdout().lock();
    // A closed stdout (parent gone) is not worth a panic; stderr explains it.
    if writeln!(out, "{line}").and_then(|_| out.flush()).is_err() {
        let _ = writeln!(std::io::stderr(), "mvsplat-studio: stdout closed, dropping event");
    }
}

/// Compact single-line serialisation (never contains a raw newline).
pub fn event_line(event: &Value) -> String {
    serde_json::to_string(event).unwrap_or_else(|_| r#"{"event":"error","message":"serialise"}"#.into())
}

/// Round to 2 decimals for display-friendly numbers.
pub fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// JSON number for a float, or `null` if it is not finite.
pub fn num(v: f64) -> Value {
    serde_json::Number::from_f64(v).map(Value::Number).unwrap_or(Value::Null)
}

pub fn default_progress_every() -> u32 {
    5
}

/// Regular file with an executable bit (any regular file off Unix).
pub fn is_executable(p: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        p.metadata().map(|m| m.is_file() && m.permissions().mode() & 0o111 != 0).unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        p.is_file()
    }
}

/// Hidden, process-unique temp name for `name`: `.{name}.{pid}.tmp`.
pub fn temp_name(name: &str) -> String {
    format!(".{name}.{}.tmp", std::process::id())
}

/// Write `bytes` to `<dir>/<name>` via a PID-scoped temp file + rename
/// (atomic on one filesystem; concurrent writers never share a temp file).
pub fn write_atomic(dir: &Path, name: &str, bytes: &[u8]) -> Result<(), String> {
    let tmp = dir.join(temp_name(name));
    let dst = dir.join(name);
    if let Err(e) = fs::write(&tmp, bytes) {
        let _ = fs::remove_file(&tmp);
        return Err(format!("write {}: {e}", tmp.display()));
    }
    fs::rename(&tmp, &dst).map_err(|e| {
        let _ = fs::remove_file(&tmp);
        format!("rename to {}: {e}", dst.display())
    })
}

/// Cancel on stdin EOF or a `cancel` line.
pub fn spawn_stdin_watcher(cancelled: Arc<AtomicBool>) {
    let spawned = std::thread::Builder::new().name("stdin-watch".into()).spawn(move || {
        let stdin = std::io::stdin();
        for line in stdin.lock().lines() {
            match line {
                Ok(l) if l.trim() == "cancel" => break,
                Ok(_) => {}
                Err(_) => break,
            }
        }
        // Flag first: logging to a closed stderr must never delay or skip it.
        cancelled.store(true, Ordering::SeqCst);
        let _ = writeln!(std::io::stderr(), "mvsplat-studio: cancel requested");
    });
    if let Err(e) = spawned {
        let _ = writeln!(std::io::stderr(), "mvsplat-studio: cannot watch stdin for cancel: {e}");
    }
}

#[cfg(unix)]
static SIGNAL_CANCEL: std::sync::OnceLock<Arc<AtomicBool>> = std::sync::OnceLock::new();
#[cfg(unix)]
extern "C" fn on_cli_signal(_: libc::c_int) {
    // Async-signal-safe: an atomic load + store only. Repeated signals (the
    // backend's process-group SIGTERM plus Python's own `terminate()`) stay
    // harmless; the parent escalates with SIGKILL if the unwind hangs.
    if let Some(c) = SIGNAL_CANCEL.get() {
        c.store(true, Ordering::SeqCst);
    }
}

/// Route SIGINT/SIGTERM into `cancelled` so the run unwinds normally (temp
/// files removed, ffmpeg reaped).
pub fn install_cli_signal_handler(cancelled: Arc<AtomicBool>) {
    #[cfg(unix)]
    {
        if SIGNAL_CANCEL.set(cancelled).is_err() {
            return;
        }
        // SAFETY: the handler only touches atomics and async-signal-safe calls.
        unsafe {
            let h = on_cli_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::signal(libc::SIGINT, h);
            libc::signal(libc::SIGTERM, h);
        }
    }
    #[cfg(not(unix))]
    let _ = cancelled;
}

pub fn panic_message(p: &(dyn std::any::Any + Send)) -> String {
    if let Some(s) = p.downcast_ref::<&str>() {
        (*s).to_string()
    } else if let Some(s) = p.downcast_ref::<String>() {
        s.clone()
    } else {
        "unknown panic".into()
    }
}

/// Run `f` on a fresh current-thread tokio runtime in a worker thread so any
/// panic (GPU, parsing, IO) turns into `Err` instead of a silent teardown.
pub fn run_async<T, F, Fut>(f: F) -> Result<T, String>
where
    T: Send + 'static,
    F: FnOnce() -> Fut + Send + 'static,
    Fut: std::future::Future<Output = Result<T, String>>,
{
    let handle = std::thread::Builder::new()
        .name("mvsplat-gpu".into())
        .spawn(move || {
            let rt = tokio::runtime::Builder::new_current_thread()
                .enable_all()
                .build()
                .map_err(|e| format!("tokio runtime: {e}"))?;
            rt.block_on(f())
        })
        .map_err(|e| format!("spawn worker: {e}"))?;
    match handle.join() {
        Ok(r) => r,
        Err(p) => Err(format!("panic: {}", panic_message(p.as_ref()))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn atomic_write_leaves_no_tmp() {
        let dir = std::env::temp_dir().join(format!("mvsplat-atomic-{}", std::process::id()));
        fs::create_dir_all(&dir).unwrap();
        write_atomic(&dir, "scene.ply", b"ply\n").unwrap();
        assert_eq!(fs::read(dir.join("scene.ply")).unwrap(), b"ply\n");
        let names: Vec<String> =
            fs::read_dir(&dir).unwrap().flatten().map(|e| e.file_name().to_string_lossy().into_owned()).collect();
        assert_eq!(names, ["scene.ply"]);
        fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn temp_name_is_pid_scoped_and_hidden() {
        let t = temp_name("scene.ply");
        assert!(t.starts_with(".scene.ply."));
        assert!(t.ends_with(".tmp"));
        assert!(t.contains(&std::process::id().to_string()));
    }

    #[test]
    fn run_async_turns_panic_into_err() {
        let r: Result<(), String> = run_async(|| async { panic!("boom") });
        assert_eq!(r.unwrap_err(), "panic: boom");
        assert_eq!(run_async(|| async { Ok::<_, String>(7) }).unwrap(), 7);
    }

    #[test]
    fn executable_check() {
        assert!(!is_executable(Path::new("/nonexistent/x")));
        assert!(!is_executable(&std::env::temp_dir()));
        #[cfg(unix)]
        assert!(is_executable(Path::new("/bin/sh")));
    }
}
