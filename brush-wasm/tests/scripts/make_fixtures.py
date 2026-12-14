"""Generate parity fixtures for the Rust tests (run from the project root).

    uv run python brush-wasm/tests/scripts/make_fixtures.py

Writes into brush-wasm/tests/fixtures/:
  parity_cloud.ply          random anisotropic SH-3 cloud (yup frame, ply_io.save_ply)
  parity_cloud_colmap.ply   same cloud exported in the colmap frame
  parity_<k>.f32            Python render of camera k: float32 (H, W, 4) = rgb + alpha
  parity.json               cameras, background, image size
  ingest_<view>_<res>.u16   ingest canvases (H, W, 4) straight RGBA * 65535 for the fruits demo
  ingest.json               ingest fixture metadata + visual-hull stats (fast preset, 160 px)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch

from multiview_splat.cameras import build_cameras, make_orbit_camera
from multiview_splat.config import CameraConfig, IngestConfig, InitConfig, ViewConfig
from multiview_splat.ingest import load_and_prepare_views
from multiview_splat.ply_io import save_ply
from multiview_splat.rasterizer import render_gaussians
from multiview_splat.visual_hull import GaussianCloud, initialize_visual_hull_cloud

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "brush-wasm" / "tests" / "fixtures"


def parity_cloud(n: int = 400, seed: int = 7) -> GaussianCloud:
    rng = np.random.default_rng(seed)
    xyz = rng.uniform(-0.45, 0.45, size=(n, 3)).astype(np.float32)
    # Anisotropic scales (log-uniform per axis) and random non-identity rotations.
    log_scale = rng.uniform(math.log(0.012), math.log(0.07), size=(n, 3)).astype(np.float32)
    quat = rng.normal(size=(n, 4)).astype(np.float32)
    quat /= np.linalg.norm(quat, axis=-1, keepdims=True)
    op = rng.uniform(0.3, 0.9, size=n)
    logit = np.log(op / (1.0 - op)).astype(np.float32)
    # Base colour in [0.2, 0.8] and small higher bands so every view colour stays inside [0, 1].
    base = rng.uniform(0.2, 0.8, size=(n, 3))
    sh_dc = ((base - 0.5) / 0.28209479177387814).astype(np.float32)[:, None, :]
    rest = np.zeros((n, 15, 3), dtype=np.float32)
    rest[:, 0:3] = rng.uniform(-0.12, 0.12, size=(n, 3, 3))
    rest[:, 3:8] = rng.uniform(-0.06, 0.06, size=(n, 5, 3))
    rest[:, 8:15] = rng.uniform(-0.04, 0.04, size=(n, 7, 3))
    return GaussianCloud(
        xyz=torch.from_numpy(xyz),
        log_scale=torch.from_numpy(log_scale),
        quat=torch.from_numpy(quat),
        logit_opacity=torch.from_numpy(logit),
        sh_dc=torch.from_numpy(sh_dc),
        sh_rest=torch.from_numpy(rest),
        sh_degree=3,
    )


def make_parity() -> None:
    cloud = parity_cloud()
    save_ply(OUT / "parity_cloud.ply", cloud, coord_system="yup")
    save_ply(OUT / "parity_cloud_colmap.ply", cloud, coord_system="colmap")
    size = 128
    bg = [0.2, 0.35, 0.5]
    cams = [
        {"yaw_deg": 35.0, "pitch_deg": 20.0, "distance": 2.4, "fov_deg": 48.0},
        {"yaw_deg": -120.0, "pitch_deg": -35.0, "distance": 2.0, "fov_deg": 40.0},
    ]
    for k, c in enumerate(cams):
        cam = make_orbit_camera(f"cam{k}", c["yaw_deg"], c["pitch_deg"], c["distance"], c["fov_deg"], size, size)
        with torch.no_grad():
            rgb, alpha = render_gaussians(cloud, cam, torch.tensor(bg, dtype=torch.float32))
        img = torch.cat([rgb, alpha[..., None]], dim=-1).numpy().astype("<f4")
        img.tofile(OUT / f"parity_{k}.f32")
    (OUT / "parity.json").write_text(json.dumps({"size": size, "bg": bg, "cameras": cams}, indent=2))


def make_ingest() -> None:
    fruits = ROOT / "examples" / "fruits"
    # Demo poses (server.DEMO_VIEWS).
    views = [
        ViewConfig(image=str(fruits / f"{s}.png"), name=s, yaw_deg=yaw, pitch_deg=0.0, distance=2.4, fov_deg=48.0)
        for s, yaw in (("apfel", 0.0), ("banane", 120.0), ("birne", 240.0))
    ]
    meta = {"views": [v.name for v in views], "resolutions": [96]}
    for res in meta["resolutions"]:
        for v in load_and_prepare_views(views, IngestConfig(), res):
            q = np.clip(np.rint(v.rgba * 65535.0), 0, 65535).astype("<u2")
            q.tofile(OUT / f"ingest_{v.name}_{res}.u16")
    # Visual-hull statistics of the fast preset (RNG-free: coverage and per-view counts).
    res = 160
    _, stats = initialize_visual_hull_cloud(
        load_and_prepare_views(views, IngestConfig(), res),
        build_cameras(views, CameraConfig(preset="custom"), res),
        InitConfig(num_splats=3000),
        seed=42,
        device=torch.device("cpu"),
    )
    meta["hull"] = {
        "resolution": res,
        "num_splats": 3000,
        "coverage_pct": [stats["vh_coverage_pct"][v.name] for v in views],
        "counts_per_view": [stats["counts_per_view"][v.name] for v in views],
    }
    (OUT / "ingest.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    make_parity()
    make_ingest()
    print("fixtures written to", OUT)
