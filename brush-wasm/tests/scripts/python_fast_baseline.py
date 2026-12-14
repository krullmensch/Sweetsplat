"""Python reference run of the fruits demo at the `fast` preset (no previews).

    uv run python brush-wasm/tests/scripts/python_fast_baseline.py [--device auto|cpu|mps]

Same settings as the studio's demo job (jobs.build_job_config): demo poses from
server.DEMO_VIEWS, fast stages, default init/optimiser. Prints per-view metrics
and timing as JSON for comparison with `cargo test --release --test fruits`.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from multiview_splat.cameras import build_cameras
from multiview_splat.config import CameraConfig, IngestConfig, InitConfig, OptimizeConfig, ViewConfig
from multiview_splat.ingest import load_and_prepare_views
from multiview_splat.jobs import QUALITY_PRESETS
import torch
import torch.nn.functional as F

from multiview_splat.optimize import optimize_cloud, ssim_loss
from multiview_splat.rasterizer import render_gaussians
from multiview_splat.rasterizer import select_device
from multiview_splat.server import DEMO_VIEWS
from multiview_splat.visual_hull import initialize_visual_hull_cloud

ROOT = Path(__file__).resolve().parents[3]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    preset = QUALITY_PRESETS["fast"]
    views = [
        ViewConfig(
            image=str(ROOT / "examples" / "fruits" / f"{stem}.png"),
            name=name,
            yaw_deg=yaw,
            pitch_deg=0.0,
            distance=2.4,
            fov_deg=48.0,
        )
        for stem, name, yaw in DEMO_VIEWS
    ]
    cam_cfg = CameraConfig(preset="custom")
    ingest_cfg = IngestConfig()  # the demo PNGs carry alpha -> no bg keying
    init_cfg = InitConfig(num_splats=preset["num_splats"])
    opt_cfg = OptimizeConfig(stages=preset["stages"], log_every=0)
    device, note = select_device(args.device)

    t0 = time.perf_counter()
    resolutions = sorted({s.resolution for s in opt_cfg.stages})
    views_by_res = {r: load_and_prepare_views(views, ingest_cfg, r) for r in resolutions}
    cams_by_res = {r: build_cameras(views, cam_cfg, r) for r in resolutions}
    init_res = max(resolutions)
    cloud, stats = initialize_visual_hull_cloud(
        views_by_res[init_res], cams_by_res[init_res], init_cfg, opt_cfg.seed, device
    )
    t_init = time.perf_counter() - t0

    losses: list[tuple[int, float]] = []
    t1 = time.perf_counter()
    cloud, report = optimize_cloud(
        cloud,
        views_by_res,
        cams_by_res,
        opt_cfg,
        init_cfg.hull_radius,
        device,
        on_progress=lambda info: losses.append((info["step"], info["loss"])),
    )
    t_opt = time.perf_counter() - t1
    total_steps = sum(s.steps for s in opt_cfg.stages)

    # Deterministic reconstruction-loss parts of the final cloud at the last
    # stage, averaged over fixed backgrounds (same definition as the Rust test).
    res = opt_cfg.stages[-1].resolution
    parts = {"l1": 0.0, "ssim": 0.0, "alphaFg": 0.0, "alphaBg": 0.0}
    bgs = [(0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (0.5, 0.5, 0.5)]
    with torch.no_grad():
        for bg_t in bgs:
            bg = torch.tensor(bg_t, dtype=torch.float32, device=device)
            for v, cam in zip(views_by_res[res], cams_by_res[res]):
                rgb = torch.from_numpy(v.rgb).to(device)
                a = torch.from_numpy(v.alpha).to(device)
                comp = rgb * a[..., None] + bg.view(1, 1, 3) * (1.0 - a[..., None])
                pred, pa = render_gaussians(cloud, cam, bg)
                w = 1.0 / len(views) / len(bgs)
                parts["l1"] += w * opt_cfg.w_l1 * float(F.l1_loss(pred, comp))
                parts["ssim"] += w * opt_cfg.w_ssim * float(ssim_loss(pred, comp))
                bgm = (a < 0.05).float()
                err = (pa - a).abs()
                parts["alphaFg"] += w * opt_cfg.w_alpha_fg * float((err * (1 - bgm)).mean())
                parts["alphaBg"] += w * opt_cfg.w_alpha_bg * float((err * bgm).mean())
    print(
        json.dumps(
            {
                "device": note,
                "init_splats": stats["num_splats"],
                "final_splats": cloud.num_gaussians,
                "init_s": round(t_init, 2),
                "optimize_s": round(t_opt, 2),
                "ms_per_step": round(1000 * t_opt / total_steps, 1),
                "loss_first_last": [losses[0], losses[-1]],
                "recon_parts_fixed_bg": {k: round(x, 5) for k, x in parts.items()},
                "metrics": report["final_metrics"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
