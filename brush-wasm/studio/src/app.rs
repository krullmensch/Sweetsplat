//! Native desktop window: tao event loop + muda menu + wry WebView hosting the
//! studio served by the Python backend.

use std::cell::RefCell;
use std::collections::{HashMap, HashSet, VecDeque};
use std::path::PathBuf;
use std::rc::Rc;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use muda::accelerator::Accelerator;
use muda::{Menu, MenuEvent, MenuId, MenuItem, PredefinedMenuItem, Submenu};
use tao::dpi::LogicalSize;
use tao::event::{Event, WindowEvent};
use tao::event_loop::{ControlFlow, EventLoopBuilder, EventLoopProxy};
use tao::window::{Theme, WindowBuilder};
use wry::WebViewBuilder;

use crate::backend::{self, BackendConfig, BackendProcess};
use crate::downloads;

pub struct AppConfig {
    pub port: u16,
    pub project_dir: Option<PathBuf>,
    pub storage_dir: Option<PathBuf>,
    pub dev_url: Option<String>,
    pub devtools: bool,
    pub no_backend: bool,
}

#[derive(Debug)]
enum UserEvent {
    BackendReady(String),
    BackendFailed(String),
    DownloadCompleted(PathBuf),
    Menu(MenuId),
    /// SIGINT / SIGTERM / SIGHUP received (e.g. Ctrl+C in the launching terminal).
    Terminate,
}

/// Backend lifecycle as seen by the window (drives what ⌘R does).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum BackendState {
    Starting,
    Ready,
    Failed,
}

static TERM_REQUESTED: AtomicBool = AtomicBool::new(false);

#[cfg(unix)]
extern "C" fn on_term_signal(sig: libc::c_int) {
    // Async-signal-safe only: atomics, signal(2), raise(3). A watcher thread
    // does the real work; a second signal (shutdown stuck) kills us outright.
    if TERM_REQUESTED.swap(true, Ordering::SeqCst) {
        // SAFETY: both calls are async-signal-safe.
        unsafe {
            libc::signal(sig, libc::SIG_DFL);
            libc::raise(sig);
        }
    }
}

/// Route SIGINT/SIGTERM/SIGHUP through the event loop so the backend is
/// stopped before the process exits.
fn install_signal_forwarding(proxy: EventLoopProxy<UserEvent>) {
    #[cfg(unix)]
    {
        // SAFETY: the handler only touches atomics and async-signal-safe calls.
        unsafe {
            let h = on_term_signal as extern "C" fn(libc::c_int) as libc::sighandler_t;
            libc::signal(libc::SIGINT, h);
            libc::signal(libc::SIGTERM, h);
            libc::signal(libc::SIGHUP, h);
        }
        let _ = std::thread::Builder::new().name("signal-watch".into()).spawn(move || {
            while !TERM_REQUESTED.load(Ordering::SeqCst) {
                std::thread::sleep(std::time::Duration::from_millis(100));
            }
            let _ = proxy.send_event(UserEvent::Terminate);
        });
    }
    #[cfg(not(unix))]
    let _ = proxy;
}

const WINDOW_TITLE: &str = "Sweetsplat · Multi-View 3DGS Studio";

const SPLASH_HTML: &str = r#"<!doctype html>
<html lang="de"><head><meta charset="utf-8">
<meta name="color-scheme" content="dark">
<style>
  html,body{margin:0;height:100%;background:#000;color:#e8e8e8;
    font:15px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",sans-serif;
    -webkit-font-smoothing:antialiased;user-select:none;cursor:default}
  main{height:100%;display:flex;flex-direction:column;align-items:center;justify-content:center;gap:22px}
  h1{margin:0;font-weight:600;font-size:22px;letter-spacing:-.01em}
  h1 span{color:#8a8a8a;font-weight:400}
  .spin{width:22px;height:22px;border-radius:50%;border:2px solid #2a2a2a;border-top-color:#e8e8e8;
    animation:r .8s linear infinite}
  p{margin:0;color:#8a8a8a;font-size:13px}
  @keyframes r{to{transform:rotate(360deg)}}
</style></head>
<body><main>
  <h1>Sweetsplat <span>· Multi-View 3DGS Studio</span></h1>
  <div class="spin" aria-hidden="true"></div>
  <p id="status">Starte Python-Backend…</p>
</main></body></html>"#;

fn html_escape(s: &str) -> String {
    s.replace('&', "&amp;").replace('<', "&lt;").replace('>', "&gt;").replace('"', "&quot;")
}

const BACKEND_ERROR_TITLE: &str = "Backend konnte nicht gestartet werden";
#[cfg(target_os = "macos")]
const BACKEND_ERROR_HINT: &str = "Prüfe die Python-Umgebung (<code>uv sync</code> im Projektordner); ⌘R startet das Backend neu.";
#[cfg(not(target_os = "macos"))]
const BACKEND_ERROR_HINT: &str = "Prüfe die Python-Umgebung (<code>uv sync</code> im Projektordner); Strg+R startet das Backend neu.";
const NO_BACKEND_ERROR_TITLE: &str = "Studio-Oberfläche nicht erreichbar";
#[cfg(target_os = "macos")]
const NO_BACKEND_ERROR_HINT: &str = "Gestartet mit <code>--no-backend</code>: Prüfe <code>--dev-url</code> / <code>--port</code> und ob der externe Server läuft; ⌘R versucht es erneut.";
#[cfg(not(target_os = "macos"))]
const NO_BACKEND_ERROR_HINT: &str = "Gestartet mit <code>--no-backend</code>: Prüfe <code>--dev-url</code> / <code>--port</code> und ob der externe Server läuft; Strg+R versucht es erneut.";

#[cfg(test)]
fn error_html(message: &str) -> String {
    error_html_with_title(BACKEND_ERROR_TITLE, message, BACKEND_ERROR_HINT)
}

/// Error page; `heading` and `message` are escaped, `hint_html` is trusted.
fn error_html_with_title(heading: &str, message: &str, hint_html: &str) -> String {
    let (head, tail) = message.split_once("\n\n").unwrap_or((message, ""));
    format!(
        r#"<!doctype html><html lang="de"><head><meta charset="utf-8"><meta name="color-scheme" content="dark">
<style>
  html,body{{margin:0;min-height:100%;background:#000;color:#e8e8e8;
    font:15px/1.5 -apple-system,BlinkMacSystemFont,"SF Pro Text","Helvetica Neue",sans-serif;-webkit-font-smoothing:antialiased}}
  main{{max-width:880px;margin:0 auto;padding:64px 32px}}
  h1{{margin:0 0 8px;font-size:20px;font-weight:600}}
  .msg{{color:#ff6b6b;margin:0 0 24px;white-space:pre-wrap}}
  pre{{background:#0d0d0d;border:1px solid #222;border-radius:8px;padding:16px;color:#bdbdbd;
    font:12px/1.5 ui-monospace,"SF Mono",Menlo,monospace;white-space:pre-wrap;word-break:break-word;max-height:60vh;overflow:auto}}
  p.hint{{color:#8a8a8a;font-size:13px}}
</style></head><body><main>
<h1>{}</h1>
<p class="msg">{}</p>
{}
<p class="hint">{}</p>
</main></body></html>"#,
        html_escape(heading),
        html_escape(head),
        if tail.is_empty() { String::new() } else { format!("<pre>{}</pre>", html_escape(tail)) },
        hint_html
    )
}

/// Shared slot owning the backend child; also reachable from the startup thread.
#[derive(Clone, Default)]
struct BackendSlot {
    inner: Arc<Mutex<Option<BackendProcess>>>,
    shutting_down: Arc<AtomicBool>,
}

impl BackendSlot {
    /// Store a freshly spawned child, unless shutdown already started.
    fn install(&self, mut bp: BackendProcess) -> bool {
        let mut g = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if self.shutting_down.load(Ordering::SeqCst) {
            bp.shutdown();
            return false;
        }
        *g = Some(bp);
        true
    }

    fn shutdown(&self) {
        self.shutting_down.store(true, Ordering::SeqCst);
        let taken = self.inner.lock().unwrap_or_else(|e| e.into_inner()).take();
        if let Some(mut bp) = taken {
            eprintln!("mvsplat-studio: stopping backend");
            bp.shutdown();
        }
    }
}

fn start_backend(cfg: &AppConfig, slot: BackendSlot, proxy: EventLoopProxy<UserEvent>) {
    let root = cfg.project_dir.clone();
    let port = cfg.port;
    let storage_dir = cfg.storage_dir.clone();
    let dev_url = cfg.dev_url.clone();
    std::thread::Builder::new()
        .name("backend-start".into())
        .spawn(move || {
            let result = (|| -> Result<String, String> {
                let root = backend::discover_project_root(root.as_deref())?;
                eprintln!("mvsplat-studio: project root {}", root.display());
                let bp = BackendProcess::spawn(&BackendConfig {
                    root,
                    port,
                    storage_dir,
                })?;
                let (port, url) = (bp.port, bp.url());
                if !slot.install(bp) {
                    return Err("shutting down".into());
                }
                backend::wait_healthy(&slot.inner, port)?;
                Ok(dev_url.unwrap_or(url))
            })();
            let _ = proxy.send_event(match result {
                Ok(url) => UserEvent::BackendReady(url),
                Err(e) => UserEvent::BackendFailed(e),
            });
        })
        .expect("spawn backend thread");
}

struct MenuIds {
    quit: MenuId,
    reload: MenuId,
    devtools: MenuId,
}

fn build_menu(devtools_enabled: bool) -> (Menu, MenuIds) {
    let menu = Menu::new();
    let app_menu = Submenu::new("Sweetsplat", true);
    let quit = MenuItem::new("Sweetsplat beenden", true, "CmdOrCtrl+Q".parse::<Accelerator>().ok());
    #[cfg(target_os = "macos")]
    let _ = app_menu.append_items(&[
        &PredefinedMenuItem::about(None, None),
        &PredefinedMenuItem::separator(),
        &PredefinedMenuItem::hide(None),
        &PredefinedMenuItem::hide_others(None),
        &PredefinedMenuItem::show_all(None),
        &PredefinedMenuItem::separator(),
        &quit,
    ]);
    #[cfg(not(target_os = "macos"))]
    let _ = app_menu.append_items(&[
        &PredefinedMenuItem::about(None, None),
        &PredefinedMenuItem::separator(),
        &quit,
    ]);
    let edit_menu = Submenu::new("Bearbeiten", true);
    let _ = edit_menu.append_items(&[
        &PredefinedMenuItem::undo(None),
        &PredefinedMenuItem::redo(None),
        &PredefinedMenuItem::separator(),
        &PredefinedMenuItem::cut(None),
        &PredefinedMenuItem::copy(None),
        &PredefinedMenuItem::paste(None),
        &PredefinedMenuItem::select_all(None),
    ]);
    let reload = MenuItem::new("Neu laden", true, "CmdOrCtrl+R".parse::<Accelerator>().ok());
    // Greyed out unless the inspector is enabled (`--devtools` or debug build).
    let devtools =
        MenuItem::new("Entwicklerwerkzeuge", devtools_enabled, "CmdOrCtrl+Alt+I".parse::<Accelerator>().ok());
    let view_menu = Submenu::new("Ansicht", true);
    let _ = view_menu.append_items(&[&reload, &devtools]);
    let window_menu = Submenu::new("Fenster", true);
    let _ = window_menu.append_items(&[
        &PredefinedMenuItem::minimize(None),
        &PredefinedMenuItem::separator(),
        &PredefinedMenuItem::close_window(None),
    ]);
    let _ = menu.append_items(&[&app_menu, &edit_menu, &view_menu, &window_menu]);
    let ids = MenuIds {
        quit: quit.id().clone(),
        reload: reload.id().clone(),
        devtools: devtools.id().clone(),
    };
    (menu, ids)
}

fn show_error(webview: &wry::WebView, no_backend: bool, msg: &str) {
    let html = if no_backend {
        error_html_with_title(NO_BACKEND_ERROR_TITLE, msg, NO_BACKEND_ERROR_HINT)
    } else {
        error_html_with_title(BACKEND_ERROR_TITLE, msg, BACKEND_ERROR_HINT)
    };
    let _ = webview.load_html(&html);
}

/// Start the backend, or (with `--no-backend`) resolve the external URL.
fn connect(cfg: &AppConfig, slot: &BackendSlot, proxy: &EventLoopProxy<UserEvent>) {
    if !cfg.no_backend {
        start_backend(cfg, slot.clone(), proxy.clone());
        return;
    }
    let ev = match (&cfg.dev_url, cfg.port) {
        (Some(url), _) => UserEvent::BackendReady(url.clone()),
        (None, 0) => UserEvent::BackendFailed("--no-backend needs --dev-url or an explicit --port.".into()),
        (None, port) => UserEvent::BackendReady(format!("http://127.0.0.1:{port}/")),
    };
    let _ = proxy.send_event(ev);
}

/// In-flight downloads. `started` only knows the URL on macOS `completed`,
/// so destinations queue per URL; `active` keeps concurrent downloads of
/// the same name from being handed the same path.
#[derive(Default)]
struct Downloads {
    by_url: HashMap<String, VecDeque<PathBuf>>,
    active: HashSet<PathBuf>,
}

impl Downloads {
    fn reserve(&mut self, url: &str, suggested: Option<&std::path::Path>) -> PathBuf {
        let dir = downloads::downloads_dir();
        let _ = std::fs::create_dir_all(&dir);
        let target = downloads::download_destination(&dir, url, suggested, &self.active);
        self.active.insert(target.clone());
        self.by_url.entry(url.to_string()).or_default().push_back(target.clone());
        target
    }

    /// Release the oldest reservation for `url`; the reported `path` wins.
    fn complete(&mut self, url: &str, path: Option<PathBuf>) -> Option<PathBuf> {
        let reserved = match self.by_url.get_mut(url) {
            Some(q) => {
                let p = q.pop_front();
                if q.is_empty() {
                    self.by_url.remove(url);
                }
                p
            }
            None => None,
        };
        if let Some(r) = &reserved {
            self.active.remove(r);
        }
        if let Some(p) = &path {
            self.active.remove(p);
        }
        path.or(reserved)
    }
}

pub fn run(cfg: AppConfig) -> ! {
    let event_loop = EventLoopBuilder::<UserEvent>::with_user_event().build();
    let proxy = event_loop.create_proxy();

    let devtools_enabled = cfg.devtools || cfg!(debug_assertions);
    let (menu, ids) = build_menu(devtools_enabled);
    #[cfg(target_os = "macos")]
    menu.init_for_nsapp();
    {
        let proxy = proxy.clone();
        MenuEvent::set_event_handler(Some(Arc::new(move |e: MenuEvent| {
            let _ = proxy.send_event(UserEvent::Menu(e.id));
        })));
    }

    let window = WindowBuilder::new()
        .with_title(WINDOW_TITLE)
        .with_inner_size(LogicalSize::new(1440.0, 900.0))
        .with_min_inner_size(LogicalSize::new(1024.0, 680.0))
        .with_theme(Some(Theme::Dark))
        .with_background_color((0, 0, 0, 255))
        .build(&event_loop)
        .unwrap_or_else(|e| {
            eprintln!("mvsplat-studio: cannot create window: {e}");
            std::process::exit(1);
        });

    #[cfg(target_os = "linux")]
    {
        use tao::platform::unix::WindowExtUnix;
        let _ = menu.init_for_gtk_window(window.gtk_window(), window.default_vbox());
    }

    #[cfg(target_os = "windows")]
    {
        use tao::platform::windows::WindowExtWindows;
        unsafe {
            let _ = menu.init_for_hwnd_with_theme(window.hwnd(), muda::MenuTheme::Dark);
        }
    }

    #[cfg(target_os = "windows")]
    let mut _web_context = {
        let webview_data_dir = backend::default_bundled_storage_dir()
            .unwrap_or_else(|| std::env::temp_dir().join("Sweetsplat"))
            .join("WebView2");
        let _ = std::fs::create_dir_all(&webview_data_dir);
        wry::WebContext::new(Some(webview_data_dir))
    };

    let pending: Rc<RefCell<Downloads>> = Rc::default();
    let webview = {
        let pending_start = pending.clone();
        let pending_done = pending.clone();
        let proxy_dl = proxy.clone();
        #[cfg(target_os = "windows")]
        let builder = {
            use wry::WebViewBuilderExtWindows;
            WebViewBuilder::new_with_web_context(&mut _web_context).with_theme(wry::Theme::Dark)
        };
        #[cfg(not(target_os = "windows"))]
        let builder = WebViewBuilder::new();
        let builder = builder
            .with_background_color((0, 0, 0, 255))
            .with_devtools(devtools_enabled)
            .with_html(SPLASH_HTML)
            .with_download_started_handler(move |url, dest| {
                let suggested = (!dest.as_os_str().is_empty()).then(|| dest.clone());
                let target = pending_start.borrow_mut().reserve(&url, suggested.as_deref());
                eprintln!("mvsplat-studio: download {} -> {}", downloads::loggable_url(&url), target.display());
                *dest = target;
                true
            })
            .with_download_completed_handler(move |url, path, success| {
                // Always release the reservation first, so nothing leaks.
                let path = pending_done.borrow_mut().complete(&url, path);
                if !success {
                    eprintln!("mvsplat-studio: download failed: {}", downloads::loggable_url(&url));
                } else if let Some(p) = path {
                    let _ = proxy_dl.send_event(UserEvent::DownloadCompleted(p));
                }
            });
        #[cfg(target_os = "linux")]
        let res = {
            use tao::platform::unix::WindowExtUnix;
            use wry::WebViewBuilderExtUnix;
            builder.build_gtk(window.default_vbox().expect("default gtk vbox"))
        };
        #[cfg(not(target_os = "linux"))]
        let res = builder.build(&window);
        res.unwrap_or_else(|e| {
            eprintln!("mvsplat-studio: cannot create webview: {e}");
            std::process::exit(1);
        })
    };

    let slot = BackendSlot::default();
    install_signal_forwarding(proxy.clone());
    let mut state = BackendState::Starting;
    connect(&cfg, &slot, &proxy);

    event_loop.run(move |event, _target, control_flow| {
        *control_flow = ControlFlow::Wait;
        // Keep the menu (and Windows WebView2 context) alive for the lifetime of the loop.
        let _ = &menu;
        #[cfg(target_os = "windows")]
        let _ = &_web_context;
        match event {
            Event::UserEvent(UserEvent::BackendReady(url)) => {
                eprintln!("mvsplat-studio: loading {url}");
                state = BackendState::Ready;
                if let Err(e) = webview.load_url(&url) {
                    state = BackendState::Failed;
                    show_error(&webview, cfg.no_backend, &format!("Cannot load {url}: {e}"));
                }
            }
            Event::UserEvent(UserEvent::BackendFailed(msg)) => {
                eprintln!("mvsplat-studio: backend failed: {msg}");
                state = BackendState::Failed;
                show_error(&webview, cfg.no_backend, &msg);
            }
            Event::UserEvent(UserEvent::DownloadCompleted(path)) => {
                let detail = serde_json::json!({ "path": path.display().to_string() });
                let js = format!(
                    "window.dispatchEvent(new CustomEvent('mvsplat:download', {{ detail: {} }}));",
                    serde_json::to_string(&detail).unwrap_or_else(|_| "{}".into())
                );
                let _ = webview.evaluate_script(&js);
            }
            Event::UserEvent(UserEvent::Menu(id)) => {
                if id == ids.quit {
                    slot.shutdown();
                    *control_flow = ControlFlow::Exit;
                } else if id == ids.reload {
                    match state {
                        BackendState::Ready => {
                            let _ = webview.reload();
                        }
                        // A static error page has nothing to reload: retry the start.
                        BackendState::Failed if !slot.shutting_down.load(Ordering::SeqCst) => {
                            eprintln!("mvsplat-studio: retrying backend start");
                            state = BackendState::Starting;
                            let _ = webview.load_html(SPLASH_HTML);
                            connect(&cfg, &slot, &proxy);
                        }
                        BackendState::Failed | BackendState::Starting => {}
                    }
                } else if id == ids.devtools && devtools_enabled {
                    webview.open_devtools();
                }
            }
            Event::UserEvent(UserEvent::Terminate)
            | Event::WindowEvent {
                event: WindowEvent::CloseRequested,
                ..
            } => {
                slot.shutdown();
                *control_flow = ControlFlow::Exit;
            }
            Event::LoopDestroyed => {
                slot.shutdown();
            }
            _ => {}
        }
        let _ = &window;
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn error_html_escapes_log_tail() {
        let h = error_html("exited (1)\n\n<script>alert(1)</script>");
        assert!(h.contains("&lt;script&gt;"));
        assert!(!h.contains("<script>alert"));
        assert!(h.contains("<pre>"));
        assert!(!error_html("plain").contains("<pre>"));
        #[cfg(target_os = "macos")]
        assert!(h.contains("⌘R"));
        #[cfg(not(target_os = "macos"))]
        assert!(h.contains("Strg+R"));
        let h = error_html_with_title(NO_BACKEND_ERROR_TITLE, "x", NO_BACKEND_ERROR_HINT);
        assert!(h.contains("--no-backend"));
        assert!(!h.contains("uv sync"));
    }

    #[test]
    fn downloads_queue_per_url_and_release() {
        let mut d = Downloads::default();
        let url = "http://127.0.0.1:1/api/jobs/x/never-existing-mvsplat-test.ply";
        let a = d.reserve(url, None);
        let b = d.reserve(url, None);
        assert_ne!(a, b, "concurrent same-URL downloads must not share a path");
        // macOS reports no path: reservations come back in FIFO order.
        assert_eq!(d.complete(url, None), Some(a.clone()));
        // A reported path wins, but the reservation is still released.
        let other = PathBuf::from("/tmp/elsewhere.ply");
        assert_eq!(d.complete(url, Some(other.clone())), Some(other));
        assert!(d.by_url.is_empty());
        assert!(d.active.is_empty());
        assert_eq!(d.complete(url, None), None);
        let _ = b;
    }

    #[test]
    fn menu_accelerators_parse() {
        for a in ["CmdOrCtrl+Q", "CmdOrCtrl+R", "CmdOrCtrl+Alt+I"] {
            a.parse::<Accelerator>().unwrap_or_else(|e| panic!("{a}: {e}"));
        }
    }

    #[test]
    fn splash_is_black() {
        assert!(SPLASH_HTML.contains("background:#000"));
        assert!(SPLASH_HTML.contains("Starte Python-Backend…"));
    }
}
