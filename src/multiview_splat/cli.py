"""CLI entrypoints (`mvsplat build`, `render`, `inspect`, `serve`)."""

from __future__ import annotations

import argparse
import json
import os
import signal
import threading
import time
import webbrowser
from pathlib import Path
from typing import Callable

import torch

from .cameras import build_cameras
from .config import (
    PipelineConfig,
    StageConfig,
    load_config,
    parse_color,
    parse_config_dict,
    validate_config,
)
from .ingest import load_and_prepare_views
from .optimize import evaluate_views, optimize_cloud
from .ply_io import inspect_ply, read_ply, save_ply
from .preview import render_verification_outputs
from .rasterizer import select_device
from .visual_hull import initialize_visual_hull_cloud


def _build_from_args(args: argparse.Namespace) -> PipelineConfig:
    if args.config:
        cfg = load_config(args.config)
    elif args.images:
        cfg = parse_config_dict({"views": [{"image": p} for p in args.images]})
    else:
        raise ValueError("Provide either --config <file> or --images <img1> [<img2> ...].")

    if args.preset:
        cfg.camera.preset = args.preset
    if args.style:
        cfg.init.style = args.style
    if args.num_splats is not None:
        cfg.init.num_splats = args.num_splats
    if args.sh_degree is not None:
        cfg.init.sh_degree = args.sh_degree
    if args.bg_mode:
        cfg.optimize.bg_mode = args.bg_mode
    if args.bg_color:
        cfg.optimize.bg_color = parse_color(args.bg_color)
    if args.depth_spread is not None:
        cfg.init.depth_spread = args.depth_spread
    if args.device:
        cfg.optimize.device = args.device
    if args.preview_bg:
        cfg.export.preview_bg = args.preview_bg
    if args.coord_system:
        cfg.export.ply_coord_system = args.coord_system
    if args.fast:
        cfg.init.num_splats = min(cfg.init.num_splats, 3000)
        cfg.optimize.stages = [StageConfig(96, 80), StageConfig(160, 100)]
        cfg.export.preview_resolution = min(cfg.export.preview_resolution, 256)
        cfg.export.turntable_frames = 12
    validate_config(cfg)
    return cfg


def cmd_build(args: argparse.Namespace) -> int:
    t_start = time.perf_counter()
    cfg = _build_from_args(args)
    out_dir = Path(args.out).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    device, dev_note = select_device(cfg.optimize.device)
    print(f"[mvsplat] {dev_note}")

    resolutions = sorted({s.resolution for s in cfg.optimize.stages} | {cfg.export.preview_resolution})
    views_by_res = {
        r: load_and_prepare_views(cfg.views, cfg.ingest, r) for r in resolutions
    }
    cameras_by_res = {
        r: build_cameras(cfg.views, cfg.camera, r) for r in resolutions
    }

    init_res = max(s.resolution for s in cfg.optimize.stages)
    print(
        f"[mvsplat] Initializing {cfg.init.num_splats} splats (style={cfg.init.style}, "
        f"sh={cfg.init.sh_degree}, bg_mode={cfg.optimize.bg_mode}) at {init_res}px..."
    )
    cloud, init_stats = initialize_visual_hull_cloud(
        views_by_res[init_res],
        cameras_by_res[init_res],
        cfg.init,
        cfg.optimize.seed,
        device,
        alpha_threshold=cfg.ingest.alpha_threshold,
    )
    print(f"[mvsplat] Visual Hull coverage (%): {init_stats['vh_coverage_pct']}")

    opt_views = {s.resolution: views_by_res[s.resolution] for s in cfg.optimize.stages}
    opt_cams = {s.resolution: cameras_by_res[s.resolution] for s in cfg.optimize.stages}
    cloud, opt_report = optimize_cloud(
        cloud, opt_views, opt_cams, cfg.optimize, cfg.init.hull_radius, device
    )

    ply_path = save_ply(out_dir / "scene.ply", cloud, coord_system=cfg.export.ply_coord_system)
    print(f"[mvsplat] Saved PLY: {ply_path}")

    prev_res = cfg.export.preview_resolution
    outputs = render_verification_outputs(
        ply_path=ply_path,
        out_dir=out_dir,
        views=views_by_res[prev_res],
        cameras=cameras_by_res[prev_res],
        cfg=cfg,
        metrics=opt_report["final_metrics"],
        init_stats=init_stats,
        device=device,
    )
    elapsed = time.perf_counter() - t_start
    print(f"[mvsplat] Final metrics: {json.dumps(opt_report['final_metrics'])}")
    print(f"[mvsplat] Artifacts written in {elapsed:.1f}s -> {out_dir}")
    for k, p in outputs.items():
        print(f"  - {k}: {p}")
    return 0


def cmd_render(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.device:
        cfg.optimize.device = args.device
    if args.preview_bg:
        cfg.export.preview_bg = args.preview_bg
    device, dev_note = select_device(cfg.optimize.device)
    print(f"[mvsplat] {dev_note}")

    res = args.resolution or cfg.export.preview_resolution
    views = load_and_prepare_views(cfg.views, cfg.ingest, res)
    cams = build_cameras(cfg.views, cfg.camera, res)

    cloud = read_ply(args.ply, coord_system=cfg.export.ply_coord_system, device=device)
    targets = [
        (
            torch.from_numpy(v.rgb).to(device),
            torch.from_numpy(v.alpha).to(device),
            c,
            1.0 / len(cams),
        )
        for v, c in zip(views, cams)
    ]
    metrics = evaluate_views(cloud, targets)
    outputs = render_verification_outputs(
        ply_path=args.ply,
        out_dir=args.out,
        views=views,
        cameras=cams,
        cfg=cfg,
        metrics=metrics,
        init_stats=None,
        device=device,
    )
    print(json.dumps({"metrics": metrics, "outputs": outputs}, indent=2))
    return 0


def cmd_inspect(args: argparse.Namespace) -> int:
    info = inspect_ply(args.ply)
    print(json.dumps(info, indent=2))
    return 0


def _pid_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes

        PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
        ERROR_ACCESS_DENIED = 5
        STILL_ACTIVE = 259
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.argtypes = [wintypes.DWORD, wintypes.BOOL, wintypes.DWORD]
        kernel32.OpenProcess.restype = wintypes.HANDLE
        kernel32.GetExitCodeProcess.argtypes = [wintypes.HANDLE, ctypes.POINTER(wintypes.DWORD)]
        kernel32.GetExitCodeProcess.restype = wintypes.BOOL
        kernel32.CloseHandle.argtypes = [wintypes.HANDLE]
        kernel32.CloseHandle.restype = wintypes.BOOL

        handle = kernel32.OpenProcess(PROCESS_QUERY_LIMITED_INFORMATION, False, pid)
        if not handle:
            return ctypes.get_last_error() == ERROR_ACCESS_DENIED
        try:
            exit_code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return exit_code.value == STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def start_parent_watchdog(
    parent_pid: int,
    on_parent_dead: Callable[[], None] | None = None,
    poll_interval: float = 1.0,
) -> threading.Thread:
    """Daemon thread that fires `on_parent_dead` (default: terminate self) once `parent_pid` is gone."""
    initial_ppid = os.getppid() if hasattr(os, "getppid") else None

    def parent_gone() -> bool:
        if not _pid_alive(parent_pid):
            return True
        # Reparented to init => the original parent exited (Unix).
        return (
            os.name == "posix" and initial_ppid == parent_pid and os.getppid() == 1
        )

    def loop() -> None:
        while not parent_gone():
            time.sleep(poll_interval)
        if on_parent_dead is not None:
            on_parent_dead()
        elif os.name == "nt":
            os._exit(0)
        else:
            os.kill(os.getpid(), signal.SIGTERM)

    t = threading.Thread(target=loop, name="mvsplat-parent-watchdog", daemon=True)
    t.start()
    return t


def cmd_serve(args: argparse.Namespace) -> int:
    import uvicorn

    from .server import create_app

    native_bin = Path(args.native_bin) if args.native_bin else None
    app = create_app(
        storage_dir=Path(args.storage_dir) if args.storage_dir else None, native_bin=native_bin
    )
    parent_pid = args.parent_pid
    if parent_pid is None and os.environ.get("MVSPLAT_PARENT_PID", "").strip().isdigit():
        parent_pid = int(os.environ["MVSPLAT_PARENT_PID"])
    if parent_pid is not None:
        start_parent_watchdog(parent_pid)
    url = f"http://{args.host}:{args.port}"
    print(f"[mvsplat] Studio backend on {url}")
    if args.open:
        threading.Timer(1.0, webbrowser.open, args=(url,)).start()
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mvsplat",
        description="Generate viewpoint-dependent 3D Gaussian Splats from multi-view 2D images.",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser("build", help="Optimize a multi-view 3DGS .ply from images/config.")
    p_build.add_argument("--config", type=str, help="Path to YAML or JSON config.")
    p_build.add_argument("--images", nargs="+", help="Input image paths (alternative to --config).")
    p_build.add_argument("--out", type=str, default="out/scene", help="Output directory.")
    p_build.add_argument("--preset", choices=["azimuth", "orthogonal", "sweetspot", "custom"])
    p_build.add_argument("--style", choices=["staggered", "shell", "hybrid"])
    p_build.add_argument("--num-splats", type=int)
    p_build.add_argument("--sh-degree", type=int, choices=[0, 1, 2, 3])
    p_build.add_argument("--bg-mode", choices=["any", "fixed"])
    p_build.add_argument("--bg-color", type=str, help="Background color name or #RRGGBB.")
    p_build.add_argument("--depth-spread", type=float)
    p_build.add_argument("--preview-bg", choices=["checker", "black", "grey", "white"])
    p_build.add_argument("--coord-system", choices=["colmap", "yup"])
    p_build.add_argument("--device", type=str, default=None, help="auto, mps, cuda, or cpu.")
    p_build.add_argument("--fast", action="store_true", help="Quick smoke-test settings.")
    p_build.set_defaults(func=cmd_build)

    p_render = sub.add_parser("render", help="Render comparison & turntable from an existing .ply.")
    p_render.add_argument("--ply", required=True, type=str)
    p_render.add_argument("--config", required=True, type=str)
    p_render.add_argument("--out", type=str, default="out/render")
    p_render.add_argument("--resolution", type=int, default=None)
    p_render.add_argument("--preview-bg", choices=["checker", "black", "grey", "white"])
    p_render.add_argument("--device", type=str, default=None)
    p_render.set_defaults(func=cmd_render)

    p_inspect = sub.add_parser("inspect", help="Inspect a 3DGS .ply file.")
    p_inspect.add_argument("--ply", required=True, type=str)
    p_inspect.set_defaults(func=cmd_inspect)

    p_serve = sub.add_parser("serve", help="Run the live training web backend (FastAPI + SSE).")
    p_serve.add_argument("--host", type=str, default="127.0.0.1")
    p_serve.add_argument("--port", type=int, default=8765)
    p_serve.add_argument("--open", action="store_true", help="Open the studio in a browser.")
    p_serve.add_argument("--storage-dir", type=str, default=None, help="Uploads/jobs root.")
    p_serve.add_argument(
        "--parent-pid",
        type=int,
        default=None,
        help="Exit when this process dies (also $MVSPLAT_PARENT_PID); used by the desktop shell.",
    )
    p_serve.add_argument(
        "--native-bin", type=str, default=None, help="Path to the native Brush trainer (mvsplat-studio)."
    )
    p_serve.set_defaults(func=cmd_serve)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
