//! Python backend lifecycle: locate the project, spawn `mvsplat serve`, wait
//! for `/api/health`, and tear it down reliably.

use std::collections::VecDeque;
use std::ffi::OsString;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{SocketAddr, TcpListener, TcpStream};
use std::path::{Path, PathBuf};
use std::process::{Child, Command, Stdio};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

use crate::cli_common::is_executable;

const LOG_TAIL_LINES: usize = 80;
/// Health timeout with a ready `.venv`.
const HEALTH_TIMEOUT: Duration = Duration::from_secs(45);
/// Health timeout via `uv run`, which may first create the env and sync deps.
const HEALTH_TIMEOUT_UV: Duration = Duration::from_secs(120);
const POLL_INTERVAL: Duration = Duration::from_millis(150);
/// Long enough for the FastAPI lifespan to cancel running train/render jobs.
const TERM_GRACE: Duration = Duration::from_millis(4500);
/// Bytes of `/api/health` response read before giving up on finding the body.
const HEALTH_MAX_BYTES: usize = 8192;

pub type LogTail = Arc<Mutex<VecDeque<String>>>;

/// True if `dir` is the multiview-splat project root.
fn is_project_root(dir: &Path) -> bool {
    dir.join("pyproject.toml").is_file() && dir.join("src").join("multiview_splat").is_dir()
}

/// `dir` itself or `dir/tools/multiview-splat`, whichever is a project root.
fn root_at(dir: &Path) -> Option<PathBuf> {
    if is_project_root(dir) {
        return Some(dir.to_path_buf());
    }
    let nested = dir.join("tools").join("multiview-splat");
    is_project_root(&nested).then_some(nested)
}

/// First project root among `start` and its ancestors.
pub fn find_root_from(start: &Path) -> Option<PathBuf> {
    start.ancestors().find_map(root_at)
}

/// Project root embedded in a standalone bundle:
/// - macOS: `<App>.app/Contents/Resources/app` (`build-desktop.sh --standalone`)
/// - portable (Linux/Windows): `<exe_dir>/app` (`build-linux.sh --standalone`, `build-windows.ps1 -Standalone`)
fn bundled_root(exe_path: &Path) -> Option<PathBuf> {
    let exe_dir = exe_path.parent()?;
    if let Some(contents) = exe_dir.parent() {
        let macos = contents.join("Resources").join("app");
        if is_project_root(&macos) {
            return Some(macos);
        }
    }
    let portable = exe_dir.join("app");
    is_project_root(&portable).then_some(portable)
}

/// True if `root` lives inside a standalone bundle (read-only; never write there).
pub fn is_bundled_root(root: &Path) -> bool {
    root.ends_with("Contents/Resources/app") || root.join(".sweetsplat-bundled").is_file()
}

#[cfg(any(target_os = "macos", test))]
fn macos_storage_dir(home: &Path) -> PathBuf {
    home.join("Library").join("Application Support").join("Sweetsplat")
}

fn user_home() -> Option<PathBuf> {
    #[cfg(target_os = "windows")]
    {
        std::env::var_os("USERPROFILE")
            .filter(|v| !v.is_empty())
            .or_else(|| std::env::var_os("HOME").filter(|v| !v.is_empty()))
            .map(PathBuf::from)
    }
    #[cfg(not(target_os = "windows"))]
    {
        std::env::var_os("HOME").filter(|v| !v.is_empty()).map(PathBuf::from)
    }
}

#[cfg(any(target_os = "windows", test))]
fn windows_storage_dir(
    local_appdata: Option<&Path>,
    appdata: Option<&Path>,
    home: Option<&Path>,
) -> Option<PathBuf> {
    if let Some(d) = local_appdata {
        return Some(d.join("Sweetsplat"));
    }
    if let Some(d) = appdata {
        return Some(d.join("Sweetsplat"));
    }
    home.map(|h| h.join("AppData").join("Local").join("Sweetsplat"))
}

#[cfg(any(all(unix, not(target_os = "macos")), test))]
fn linux_storage_dir(home: &Path, xdg_data_home: Option<&std::ffi::OsStr>) -> PathBuf {
    if let Some(xdg) = xdg_data_home.filter(|v| !v.is_empty()) {
        let p = Path::new(xdg);
        if p.is_absolute() {
            return p.join("Sweetsplat");
        }
    }
    home.join(".local").join("share").join("Sweetsplat")
}

/// Where a bundled app keeps uploads and jobs:
/// - macOS: `~/Library/Application Support/Sweetsplat`
/// - Windows: `%LOCALAPPDATA%\Sweetsplat` -> `%APPDATA%\Sweetsplat` -> `<home>\AppData\Local\Sweetsplat`
/// - Linux: `$XDG_DATA_HOME/Sweetsplat` (when non-empty and absolute), else `~/.local/share/Sweetsplat`
pub fn bundled_storage_dir(home: &Path) -> PathBuf {
    #[cfg(target_os = "macos")]
    {
        macos_storage_dir(home)
    }
    #[cfg(target_os = "windows")]
    {
        let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
        let roaming = std::env::var_os("APPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
        windows_storage_dir(local.as_deref(), roaming.as_deref(), Some(home))
            .unwrap_or_else(|| home.join("AppData").join("Local").join("Sweetsplat"))
    }
    #[cfg(all(unix, not(target_os = "macos")))]
    {
        linux_storage_dir(home, std::env::var_os("XDG_DATA_HOME").as_deref())
    }
    #[cfg(not(any(unix, target_os = "windows")))]
    {
        home.join("Sweetsplat")
    }
}

/// Default writable app data directory for a bundled install (also used for WebView2 data on Windows).
pub fn default_bundled_storage_dir() -> Option<PathBuf> {
    let home = user_home();
    #[cfg(target_os = "windows")]
    {
        let local = std::env::var_os("LOCALAPPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
        let roaming = std::env::var_os("APPDATA").filter(|v| !v.is_empty()).map(PathBuf::from);
        windows_storage_dir(local.as_deref(), roaming.as_deref(), home.as_deref())
    }
    #[cfg(not(target_os = "windows"))]
    {
        home.as_deref().map(bundled_storage_dir)
    }
}

/// Check `<exe>/../Resources/project_root.txt` (for relocated macOS `.app` bundles).
fn root_from_resources_file(exe_path: &Path) -> Option<PathBuf> {
    let hint = exe_path.parent()?.parent()?.join("Resources").join("project_root.txt");
    let raw = std::fs::read_to_string(hint).ok()?;
    let trimmed = raw.trim();
    (!trimmed.is_empty()).then(|| Path::new(trimmed)).and_then(root_at)
}

/// Append common user/homebrew bin directories missing from minimal GUI `PATH`.
fn augmented_path_for(home: Option<&Path>, current: Option<&std::ffi::OsStr>) -> OsString {
    let mut dirs: Vec<PathBuf> = current
        .map(|v| std::env::split_paths(v).collect())
        .unwrap_or_default();
    let mut extras: Vec<PathBuf> = Vec::new();
    if let Some(h) = home {
        extras.push(h.join(".local").join("bin"));
        extras.push(h.join(".cargo").join("bin"));
    }
    #[cfg(unix)]
    {
        extras.push(PathBuf::from("/opt/homebrew/bin"));
        extras.push(PathBuf::from("/usr/local/bin"));
    }
    for dir in extras {
        if !dirs.iter().any(|d| d == &dir) {
            dirs.push(dir);
        }
    }
    std::env::join_paths(dirs).unwrap_or_else(|_| current.unwrap_or_default().to_os_string())
}

/// `--project-dir` -> `MVSPLAT_ROOT` -> root embedded in the bundle -> ancestors
/// of the executable -> of the cwd -> `<exe>/../Resources/project_root.txt`.
pub fn discover_project_root(explicit: Option<&Path>) -> Result<PathBuf, String> {
    if let Some(p) = explicit {
        return root_at(p).ok_or_else(|| {
            format!("--project-dir {} is not a multiview-splat project (pyproject.toml + src/multiview_splat).", p.display())
        });
    }
    if let Some(env) = std::env::var_os("MVSPLAT_ROOT").filter(|v| !v.is_empty()) {
        let p = PathBuf::from(env);
        return root_at(&p)
            .ok_or_else(|| format!("MVSPLAT_ROOT={} is not a multiview-splat project.", p.display()));
    }
    let raw_exe = std::env::current_exe().ok();
    let canon_exe = raw_exe.as_ref().map(|exe| exe.canonicalize().unwrap_or_else(|_| exe.clone()));
    for exe in [raw_exe.as_deref(), canon_exe.as_deref()].into_iter().flatten() {
        if let Some(found) = bundled_root(exe) {
            return Ok(found);
        }
    }
    let mut starts = Vec::new();
    if let Some(ref exe) = canon_exe {
        starts.push(exe.clone());
    }
    if let Ok(cwd) = std::env::current_dir() {
        starts.push(cwd);
    }
    if let Some(found) = starts.iter().find_map(|s| find_root_from(s)) {
        return Ok(found);
    }
    for exe in [raw_exe.as_deref(), canon_exe.as_deref()].into_iter().flatten() {
        if let Some(found) = root_from_resources_file(exe) {
            return Ok(found);
        }
    }
    Err("Could not find the multiview-splat project. Pass --project-dir or set MVSPLAT_ROOT.".into())
}

/// Program + leading args that start the `mvsplat` CLI for `root`.
pub fn resolve_backend_command(root: &Path) -> (PathBuf, Vec<String>) {
    #[cfg(target_os = "windows")]
    {
        let venv = root.join(".venv");
        let scripts = venv.join("Scripts");
        let mvsplat = scripts.join("mvsplat.exe");
        if is_executable(&mvsplat) {
            return (mvsplat, vec![]);
        }
        let scripts_py = scripts.join("python.exe");
        if is_executable(&scripts_py) {
            return (scripts_py, vec!["-m".into(), "multiview_splat.cli".into()]);
        }
        // `python-build-standalone` on Windows places `python.exe` at the prefix root.
        let root_py = venv.join("python.exe");
        if is_executable(&root_py) {
            return (root_py, vec!["-m".into(), "multiview_splat.cli".into()]);
        }
    }
    #[cfg(not(target_os = "windows"))]
    {
        let venv_bin = root.join(".venv").join("bin");
        let mvsplat = venv_bin.join("mvsplat");
        if is_executable(&mvsplat) {
            return (mvsplat, vec![]);
        }
        for name in ["python", "python3"] {
            let python = venv_bin.join(name);
            if is_executable(&python) {
                return (python, vec!["-m".into(), "multiview_splat.cli".into()]);
            }
        }
    }
    (
        PathBuf::from("uv"),
        vec!["run".into(), "--directory".into(), root.display().to_string(), "mvsplat".into()],
    )
}

/// `preferred` if nonzero, else a free ephemeral port on 127.0.0.1.
pub fn pick_port(preferred: u16) -> std::io::Result<u16> {
    if preferred != 0 {
        return Ok(preferred);
    }
    let l = TcpListener::bind("127.0.0.1:0")?;
    Ok(l.local_addr()?.port())
}

/// True if `GET /api/health` answers `HTTP/1.x 200` with our JSON body (a
/// `"status"` key), so an unrelated service on the port is never mistaken
/// for the backend.
pub fn health_ok(port: u16) -> bool {
    let addr = SocketAddr::from(([127, 0, 0, 1], port));
    let t = Duration::from_millis(500);
    let Ok(mut s) = TcpStream::connect_timeout(&addr, t) else {
        return false;
    };
    let _ = s.set_read_timeout(Some(t));
    let _ = s.set_write_timeout(Some(t));
    let req = format!("GET /api/health HTTP/1.1\r\nHost: 127.0.0.1:{port}\r\nConnection: close\r\n\r\n");
    if s.write_all(req.as_bytes()).is_err() {
        return false;
    }
    let mut buf = vec![0u8; HEALTH_MAX_BYTES];
    let mut n = 0;
    while n < buf.len() {
        match s.read(&mut buf[n..]) {
            Ok(0) | Err(_) => break,
            Ok(k) => n += k,
        }
        if is_health_response(&buf[..n]) {
            return true;
        }
    }
    false
}

fn is_health_response(raw: &[u8]) -> bool {
    let text = String::from_utf8_lossy(raw);
    let Some((head, body)) = text.split_once("\r\n\r\n") else {
        return false;
    };
    head.starts_with("HTTP/1.") && head.get(9..12) == Some("200") && body.contains("\"status\"")
}

fn push_line(tail: &LogTail, line: String) {
    let mut t = tail.lock().unwrap_or_else(|e| e.into_inner());
    if t.len() >= LOG_TAIL_LINES {
        t.pop_front();
    }
    t.push_back(line);
}

/// Drain `reader` line by line into stderr and `tail`. Byte-based so
/// non-UTF-8 output never stops the drain (which would block the child on a
/// full pipe).
fn pump<R: Read + Send + 'static>(reader: R, tail: LogTail, tag: &'static str) {
    let _ = std::thread::Builder::new().name(format!("backend-{tag}")).spawn(move || {
        let mut reader = BufReader::new(reader);
        let mut buf = Vec::with_capacity(256);
        loop {
            buf.clear();
            match reader.read_until(b'\n', &mut buf) {
                Ok(0) => break,
                Ok(_) => {}
                Err(e) if e.kind() == std::io::ErrorKind::Interrupted => continue,
                Err(_) => break,
            }
            let line = String::from_utf8_lossy(&buf);
            let line = line.trim_end_matches(['\n', '\r']).to_string();
            let _ = writeln!(std::io::stderr(), "[backend] {line}");
            push_line(&tail, line);
        }
    });
}

pub struct BackendConfig {
    pub root: PathBuf,
    pub port: u16,
    pub storage_dir: Option<PathBuf>,
}

pub struct BackendProcess {
    child: Option<Child>,
    pub port: u16,
    logs: LogTail,
    /// How long `wait_healthy` waits (longer when `uv` may sync first).
    health_timeout: Duration,
}

impl BackendProcess {
    pub fn spawn(cfg: &BackendConfig) -> Result<Self, String> {
        let port = pick_port(cfg.port).map_err(|e| format!("No free port: {e}"))?;
        let (program, mut args) = resolve_backend_command(&cfg.root);
        let bundled = is_bundled_root(&cfg.root);
        // `uv` may sync first; a fresh bundle is scanned by Gatekeeper on first launch.
        let health_timeout = if program == Path::new("uv") || bundled { HEALTH_TIMEOUT_UV } else { HEALTH_TIMEOUT };
        let home = user_home();
        let storage_dir = match (&cfg.storage_dir, bundled) {
            (Some(dir), _) => Some(dir.clone()),
            (None, true) => default_bundled_storage_dir(),
            (None, false) => None,
        };
        args.extend([
            "serve".into(),
            "--host".into(),
            "127.0.0.1".into(),
            "--port".into(),
            port.to_string(),
            "--parent-pid".into(),
            std::process::id().to_string(),
        ]);
        if let Some(dir) = &storage_dir {
            args.push("--storage-dir".into());
            args.push(dir.display().to_string());
        }
        let mut cmd = Command::new(&program);
        let child_path = augmented_path_for(home.as_deref(), std::env::var_os("PATH").as_deref());
        // A bundled root is read-only, so run from the storage dir instead.
        let cwd = match (&storage_dir, bundled) {
            (Some(dir), true) => {
                std::fs::create_dir_all(dir).map_err(|e| format!("Could not create {}: {e}", dir.display()))?;
                dir.clone()
            }
            _ => cfg.root.clone(),
        };
        cmd.args(&args)
            .current_dir(&cwd)
            .env("PATH", child_path)
            .env("MVSPLAT_DESKTOP", "1")
            .env("PYTHONUNBUFFERED", "1")
            .stdin(Stdio::null())
            .stdout(Stdio::piped())
            .stderr(Stdio::piped());
        if let Ok(exe) = std::env::current_exe() {
            cmd.env("MVSPLAT_NATIVE_BIN", exe);
        }
        if bundled {
            // The embedded interpreter must not pick up the user's Python setup,
            // and must not write bytecode into the signed bundle.
            cmd.env_remove("PYTHONHOME")
                .env_remove("PYTHONPATH")
                .env("PYTHONNOUSERSITE", "1")
                .env("PYTHONDONTWRITEBYTECODE", "1");
        }
        // Own process group, so `shutdown` can signal `uv` and its Python child
        // (plus any train/render subprocesses) together.
        #[cfg(unix)]
        std::os::unix::process::CommandExt::process_group(&mut cmd, 0);
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            cmd.creation_flags(CREATE_NO_WINDOW);
        }
        eprintln!("mvsplat-studio: starting backend: {} {}", program.display(), args.join(" "));
        let mut child = cmd
            .spawn()
            .map_err(|e| format!("Could not start the Python backend ({}): {e}", program.display()))?;
        let logs: LogTail = Arc::new(Mutex::new(VecDeque::with_capacity(LOG_TAIL_LINES)));
        if let Some(out) = child.stdout.take() {
            pump(out, logs.clone(), "stdout");
        }
        if let Some(err) = child.stderr.take() {
            pump(err, logs.clone(), "stderr");
        }
        Ok(Self {
            child: Some(child),
            port,
            logs,
            health_timeout,
        })
    }

    pub fn url(&self) -> String {
        format!("http://127.0.0.1:{}/", self.port)
    }

    pub fn log_tail(&self) -> String {
        let mut t = self.logs.lock().unwrap_or_else(|e| e.into_inner());
        t.make_contiguous().join("\n")
    }

    /// `Some(status)` if the child has exited.
    pub fn exited(&mut self) -> Option<String> {
        let child = self.child.as_mut()?;
        match child.try_wait() {
            Ok(Some(st)) => Some(st.to_string()),
            Ok(None) => None,
            Err(e) => Some(format!("wait failed: {e}")),
        }
    }

    #[cfg(test)]
    pub fn is_running(&self) -> bool {
        self.child.is_some()
    }
}

/// Poll health until ready, the child exits, or the timeout elapses. Takes the
/// shared slot so a concurrent shutdown (window closed during startup) wins.
/// On failure the backend is removed from the slot and stopped, so no orphan
/// Python process outlives a failed start.
pub fn wait_healthy(slot: &Arc<Mutex<Option<BackendProcess>>>, port: u16) -> Result<(), String> {
    let result = poll_healthy(slot, port);
    if result.is_err() {
        let taken = slot.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(mut bp) = taken {
            bp.shutdown();
        }
    }
    result
}

fn slot_log_tail(slot: &Arc<Mutex<Option<BackendProcess>>>) -> String {
    slot.lock().unwrap_or_else(|e| e.into_inner()).as_ref().map(|b| b.log_tail()).unwrap_or_default()
}

/// `Some(exit status)` if our child has exited; `Err` if it was shut down.
fn child_exited(slot: &Arc<Mutex<Option<BackendProcess>>>) -> Result<Option<String>, String> {
    let mut guard = slot.lock().unwrap_or_else(|e| e.into_inner());
    let Some(bp) = guard.as_mut() else {
        return Err("Backend was shut down during startup.".into());
    };
    Ok(bp.exited())
}

fn poll_healthy(slot: &Arc<Mutex<Option<BackendProcess>>>, port: u16) -> Result<(), String> {
    let timeout = slot
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_ref()
        .map(|b| b.health_timeout)
        .unwrap_or(HEALTH_TIMEOUT);
    let deadline = Instant::now() + timeout;
    let exited_early = |status: String| {
        // Give the pump threads a moment to drain the last lines.
        std::thread::sleep(Duration::from_millis(200));
        format!("Python backend exited early ({status}).\n\n{}", slot_log_tail(slot))
    };
    loop {
        if let Some(status) = child_exited(slot)? {
            return Err(exited_early(status));
        }
        if health_ok(port) {
            // Re-check: a foreign process holding `port` must not pass for
            // ours while our child has just crashed (e.g. on "address in use").
            return match child_exited(slot)? {
                None => Ok(()),
                Some(status) => Err(exited_early(status)),
            };
        }
        if Instant::now() >= deadline {
            return Err(format!(
                "Python backend did not become healthy within {}s.\n\n{}",
                timeout.as_secs(),
                slot_log_tail(slot)
            ));
        }
        std::thread::sleep(POLL_INTERVAL);
    }
}

impl BackendProcess {
    /// SIGTERM to the process group, wait up to `TERM_GRACE`, then SIGKILL
    /// (on Windows: `taskkill /PID <pid> /T /F`, falling back to `child.kill()`).
    /// Idempotent.
    pub fn shutdown(&mut self) {
        let Some(mut child) = self.child.take() else {
            return;
        };
        if let Ok(Some(_)) = child.try_wait() {
            return;
        }
        #[cfg(unix)]
        {
            signal_tree(&child, libc::SIGTERM);
            let deadline = Instant::now() + TERM_GRACE;
            while Instant::now() < deadline {
                match child.try_wait() {
                    Ok(Some(_)) => return,
                    Ok(None) => std::thread::sleep(Duration::from_millis(50)),
                    Err(_) => break,
                }
            }
        }
        #[cfg(windows)]
        {
            use std::os::windows::process::CommandExt;
            const CREATE_NO_WINDOW: u32 = 0x0800_0000;
            let _ = Command::new("taskkill")
                .args(["/PID", &child.id().to_string(), "/T", "/F"])
                .stdin(Stdio::null())
                .stdout(Stdio::null())
                .stderr(Stdio::null())
                .creation_flags(CREATE_NO_WINDOW)
                .status();
            if let Ok(Some(_)) = child.try_wait() {
                return;
            }
        }
        eprintln!("mvsplat-studio: backend did not stop, killing it");
        #[cfg(unix)]
        signal_tree(&child, libc::SIGKILL);
        let _ = child.kill();
        let _ = child.wait();
    }
}

/// Signal the child's process group (it leads one, see `spawn`), falling back
/// to the child alone if it has no group of its own.
#[cfg(unix)]
fn signal_tree(child: &Child, sig: libc::c_int) {
    let pid = child.id() as libc::pid_t;
    // SAFETY: plain syscalls on our own child's pid / process group.
    unsafe {
        if libc::kill(-pid, sig) != 0 {
            libc::kill(pid, sig);
        }
    }
}

impl Drop for BackendProcess {
    fn drop(&mut self) {
        self.shutdown();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    fn tmpdir(tag: &str) -> PathBuf {
        let d = std::env::temp_dir().join(format!("mvsplat-studio-{tag}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&d);
        fs::create_dir_all(&d).unwrap();
        d
    }

    fn make_project(dir: &Path) {
        fs::create_dir_all(dir.join("src").join("multiview_splat")).unwrap();
        fs::write(dir.join("pyproject.toml"), "[project]\nname='x'\n").unwrap();
    }

    #[test]
    fn finds_root_from_nested_path() {
        let base = tmpdir("root");
        make_project(&base);
        let deep = base.join("brush-wasm").join("target").join("release");
        fs::create_dir_all(&deep).unwrap();
        assert_eq!(find_root_from(&deep).unwrap(), base);
        assert_eq!(discover_project_root(Some(&base)).unwrap(), base);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn finds_root_via_tools_subdir() {
        let repo = tmpdir("repo");
        let proj = repo.join("tools").join("multiview-splat");
        make_project(&proj);
        assert_eq!(find_root_from(&repo).unwrap(), proj);
        assert_eq!(discover_project_root(Some(&repo)).unwrap(), proj);
        fs::remove_dir_all(&repo).unwrap();
    }

    #[test]
    fn finds_root_embedded_in_bundle() {
        let base = tmpdir("bundled");
        let contents = base.join("Sweetsplat.app").join("Contents");
        let app = contents.join("Resources").join("app");
        make_project(&app);
        let exe = contents.join("MacOS").join("mvsplat-studio");
        assert_eq!(bundled_root(&exe).unwrap(), app);
        assert!(is_bundled_root(&app));
        assert!(!is_bundled_root(&base));
        #[cfg(target_os = "macos")]
        assert_eq!(
            bundled_storage_dir(Path::new("/h")),
            PathBuf::from("/h/Library/Application Support/Sweetsplat")
        );
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn finds_root_in_portable_sibling_bundle() {
        let base = tmpdir("portable-bundled");
        let dist = base.join("Sweetsplat");
        let app = dist.join("app");
        make_project(&app);
        let exe = dist.join("mvsplat-studio");
        assert_eq!(bundled_root(&exe).unwrap(), app);
        assert!(!is_bundled_root(&app));
        fs::write(app.join(".sweetsplat-bundled"), b"").unwrap();
        assert!(is_bundled_root(&app));
        fs::remove_dir_all(&base).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn storage_dirs_match_macos_and_linux_xdg_conventions() {
        use std::ffi::OsStr;
        assert_eq!(
            macos_storage_dir(Path::new("/h")),
            PathBuf::from("/h/Library/Application Support/Sweetsplat")
        );
        assert_eq!(
            linux_storage_dir(Path::new("/home/u"), Some(OsStr::new("/var/data"))),
            PathBuf::from("/var/data/Sweetsplat")
        );
        assert_eq!(
            linux_storage_dir(Path::new("/home/u"), Some(OsStr::new("relative/data"))),
            PathBuf::from("/home/u/.local/share/Sweetsplat")
        );
        assert_eq!(
            linux_storage_dir(Path::new("/home/u"), Some(OsStr::new(""))),
            PathBuf::from("/home/u/.local/share/Sweetsplat")
        );
        assert_eq!(
            linux_storage_dir(Path::new("/home/u"), None),
            PathBuf::from("/home/u/.local/share/Sweetsplat")
        );
    }

    #[test]
    fn windows_storage_dir_precedence() {
        assert_eq!(
            windows_storage_dir(Some(Path::new("C:/Local")), Some(Path::new("C:/Roaming")), Some(Path::new("C:/Users/u"))),
            Some(PathBuf::from("C:/Local").join("Sweetsplat"))
        );
        assert_eq!(
            windows_storage_dir(None, Some(Path::new("C:/Roaming")), Some(Path::new("C:/Users/u"))),
            Some(PathBuf::from("C:/Roaming").join("Sweetsplat"))
        );
        assert_eq!(
            windows_storage_dir(None, None, Some(Path::new("C:/Users/u"))),
            Some(PathBuf::from("C:/Users/u").join("AppData").join("Local").join("Sweetsplat"))
        );
        assert_eq!(windows_storage_dir(None, None, None), None);
    }

    #[cfg(target_os = "windows")]
    #[test]
    fn resolves_windows_venv_candidates_in_order() {
        let d = tmpdir("win-venv");
        make_project(&d);
        let venv = d.join(".venv");
        let scripts = venv.join("Scripts");
        fs::create_dir_all(&scripts).unwrap();

        let root_py = venv.join("python.exe");
        fs::write(&root_py, b"").unwrap();
        let (prog, args) = resolve_backend_command(&d);
        assert_eq!(prog, root_py);
        assert_eq!(args, vec!["-m", "multiview_splat.cli"]);

        let scripts_py = scripts.join("python.exe");
        fs::write(&scripts_py, b"").unwrap();
        let (prog, args) = resolve_backend_command(&d);
        assert_eq!(prog, scripts_py);
        assert_eq!(args, vec!["-m", "multiview_splat.cli"]);

        let mvsplat = scripts.join("mvsplat.exe");
        fs::write(&mvsplat, b"").unwrap();
        let (prog, args) = resolve_backend_command(&d);
        assert_eq!(prog, mvsplat);
        assert!(args.is_empty());

        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn rejects_non_project_dir() {
        let d = tmpdir("none");
        assert!(discover_project_root(Some(&d)).is_err());
        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn falls_back_to_uv_without_venv() {
        let d = tmpdir("uv");
        make_project(&d);
        let (prog, args) = resolve_backend_command(&d);
        assert_eq!(prog, PathBuf::from("uv"));
        assert_eq!(args.last().unwrap(), "mvsplat");
        fs::remove_dir_all(&d).unwrap();
    }

    #[cfg(unix)]
    #[test]
    fn resolves_venv_mvsplat_then_python_then_python3() {
        use std::os::unix::fs::PermissionsExt;
        let d = tmpdir("venv-res");
        make_project(&d);
        let bin = d.join(".venv").join("bin");
        fs::create_dir_all(&bin).unwrap();
        let make_exec = |name: &str| {
            let p = bin.join(name);
            fs::write(&p, b"#!/bin/sh\n").unwrap();
            fs::set_permissions(&p, fs::Permissions::from_mode(0o755)).unwrap();
            p
        };

        let py3 = make_exec("python3");
        assert_eq!(
            resolve_backend_command(&d),
            (py3, vec!["-m".into(), "multiview_splat.cli".into()])
        );

        let py = make_exec("python");
        assert_eq!(
            resolve_backend_command(&d),
            (py, vec!["-m".into(), "multiview_splat.cli".into()])
        );

        let mv = make_exec("mvsplat");
        assert_eq!(resolve_backend_command(&d), (mv, vec![]));

        fs::remove_dir_all(&d).unwrap();
    }

    #[test]
    fn picks_free_port() {
        let p = pick_port(0).unwrap();
        assert_ne!(p, 0);
        assert!(p >= 1024, "ephemeral port expected, got {p}");
        assert_eq!(pick_port(8123).unwrap(), 8123);
    }

    #[test]
    fn health_check_against_fake_server() {
        let l = TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let (mut s, _) = l.accept().unwrap();
            let mut buf = [0u8; 256];
            let _ = s.read(&mut buf);
            s.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 15\r\n\r\n{\"status\":\"ok\"}").unwrap();
        });
        assert!(health_ok(port));
        h.join().unwrap();
        let dead = pick_port(0).unwrap();
        assert!(!health_ok(dead));
    }

    #[test]
    fn health_rejects_foreign_service() {
        assert!(is_health_response(b"HTTP/1.1 200 OK\r\n\r\n{\"status\":\"ok\",\"device\":\"mps\"}"));
        assert!(!is_health_response(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\nok"));
        assert!(!is_health_response(b"HTTP/1.1 404 Not Found\r\n\r\n{\"status\":1}"));
        assert!(!is_health_response(b"HTTP/1.1 200 OK\r\n"));
    }

    #[test]
    fn log_tail_is_bounded() {
        let tail: LogTail = Arc::new(Mutex::new(VecDeque::new()));
        for i in 0..200 {
            push_line(&tail, i.to_string());
        }
        let t = tail.lock().unwrap();
        assert_eq!(t.len(), LOG_TAIL_LINES);
        assert_eq!(t.front().unwrap(), "120");
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_is_idempotent() {
        let child = Command::new("sleep").arg("30").spawn().unwrap();
        let mut bp = BackendProcess {
            child: Some(child),
            port: 0,
            logs: Arc::new(Mutex::new(VecDeque::new())),
            health_timeout: HEALTH_TIMEOUT,
        };
        let t0 = Instant::now();
        bp.shutdown();
        assert!(t0.elapsed() < Duration::from_secs(2));
        assert!(!bp.is_running());
        bp.shutdown();
    }

    #[cfg(unix)]
    #[test]
    fn shutdown_kills_whole_process_group() {
        use std::os::unix::process::CommandExt;
        let mut child = Command::new("sh")
            .args(["-c", "sleep 30 & echo $!; wait"])
            .stdout(Stdio::piped())
            .process_group(0)
            .spawn()
            .unwrap();
        let mut line = String::new();
        BufReader::new(child.stdout.take().unwrap()).read_line(&mut line).unwrap();
        let grandchild: libc::pid_t = line.trim().parse().unwrap();
        let mut bp = BackendProcess {
            child: Some(child),
            port: 0,
            logs: Arc::new(Mutex::new(VecDeque::new())),
            health_timeout: HEALTH_TIMEOUT,
        };
        bp.shutdown();
        // The orphaned `sleep` may linger as a zombie briefly; poll for it.
        let deadline = Instant::now() + Duration::from_secs(3);
        // SAFETY: signal 0 only probes for existence.
        while unsafe { libc::kill(grandchild, 0) } == 0 && Instant::now() < deadline {
            std::thread::sleep(Duration::from_millis(20));
        }
        // SAFETY: signal 0 only probes for existence.
        assert_ne!(unsafe { libc::kill(grandchild, 0) }, 0, "grandchild {grandchild} survived shutdown");
    }

    #[cfg(unix)]
    #[test]
    fn failed_start_empties_slot() {
        let child = Command::new("false").spawn().unwrap();
        let slot = Arc::new(Mutex::new(Some(BackendProcess {
            child: Some(child),
            port: 0,
            logs: Arc::new(Mutex::new(VecDeque::new())),
            health_timeout: Duration::from_secs(5),
        })));
        let dead = pick_port(0).unwrap();
        let err = wait_healthy(&slot, dead).unwrap_err();
        assert!(err.contains("exited early"), "{err}");
        assert!(slot.lock().unwrap().is_none());
    }

    #[test]
    fn finds_root_from_bundle_resources_file() {
        let base = tmpdir("bundle-res");
        let proj = base.join("project");
        make_project(&proj);
        let exe = base
            .join("Other")
            .join("Sweetsplat.app")
            .join("Contents")
            .join("MacOS")
            .join("mvsplat-studio");
        let res_dir = exe.parent().unwrap().parent().unwrap().join("Resources");
        fs::create_dir_all(exe.parent().unwrap()).unwrap();
        fs::create_dir_all(&res_dir).unwrap();
        fs::write(res_dir.join("project_root.txt"), format!("{}\n", proj.display())).unwrap();
        assert_eq!(root_from_resources_file(&exe).unwrap(), proj);
        fs::remove_dir_all(&base).unwrap();
    }

    #[test]
    fn augmented_path_adds_uv_dirs_without_duplicates() {
        let home = PathBuf::from("/tmp/fakehome");
        let existing_dirs = [
            PathBuf::from("/usr/bin"),
            home.join(".local").join("bin"),
            #[cfg(unix)]
            PathBuf::from("/opt/homebrew/bin"),
        ];
        let existing = std::env::join_paths(&existing_dirs).unwrap();
        let out = augmented_path_for(Some(&home), Some(&existing));
        let dirs: Vec<PathBuf> = std::env::split_paths(&out).collect();
        assert_eq!(dirs[0], PathBuf::from("/usr/bin"));
        assert_eq!(dirs.iter().filter(|d| *d == &home.join(".local").join("bin")).count(), 1);
        assert!(dirs.contains(&home.join(".cargo").join("bin")));
        #[cfg(unix)]
        assert_eq!(dirs.iter().filter(|d| *d == Path::new("/opt/homebrew/bin")).count(), 1);
    }
}
