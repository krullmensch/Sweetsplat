//! `mvsplat-studio`: native desktop shell for the multi-view 3DGS studio and a
//! native Brush/Metal trainer and video renderer driven by the Python backend.

#![cfg_attr(all(target_os = "windows", not(debug_assertions)), windows_subsystem = "windows")]

mod app;
mod backend;
mod cli_common;
mod downloads;
mod render_cli;
mod trainer_cli;

use std::path::PathBuf;

use clap::{Parser, Subcommand};

#[derive(Debug, Parser)]
#[command(name = "mvsplat-studio", version, about = "Sweetsplat: multi-view 3DGS studio (desktop + native trainer)")]
struct Cli {
    #[command(subcommand)]
    command: Option<Cmd>,

    /// Backend port (0 = pick a free port on 127.0.0.1).
    #[arg(long, default_value_t = 0)]
    port: u16,
    /// multiview-splat project root (default: MVSPLAT_ROOT or auto-discovery).
    #[arg(long)]
    project_dir: Option<PathBuf>,
    /// Passed to the backend as `--storage-dir`.
    #[arg(long)]
    storage_dir: Option<PathBuf>,
    /// Load this URL instead of the backend root (e.g. a Vite dev server).
    #[arg(long)]
    dev_url: Option<String>,
    /// Enable the WebView inspector.
    #[arg(long)]
    devtools: bool,
    /// Do not start the Python backend (use with --dev-url or an external server).
    #[arg(long)]
    no_backend: bool,
}

#[derive(Debug, Subcommand)]
enum Cmd {
    /// Probe the native GPU device; prints one JSON line.
    Probe,
    /// Train natively from a JSON spec; JSONL events on stdout.
    Train {
        #[arg(long)]
        spec: PathBuf,
    },
    /// Render a PLY along a camera path straight into ffmpeg; JSONL events on stdout.
    RenderVideo {
        #[arg(long)]
        spec: PathBuf,
    },
}

fn main() {
    let cli = Cli::parse();
    match cli.command {
        Some(Cmd::Probe) => std::process::exit(trainer_cli::run_probe()),
        Some(Cmd::Train { spec }) => std::process::exit(trainer_cli::run_train(&spec)),
        Some(Cmd::RenderVideo { spec }) => std::process::exit(render_cli::run_render_video(&spec)),
        None => app::run(app::AppConfig {
            port: cli.port,
            project_dir: cli.project_dir,
            storage_dir: cli.storage_dir,
            dev_url: cli.dev_url,
            devtools: cli.devtools,
            no_backend: cli.no_backend,
        }),
    }
}
