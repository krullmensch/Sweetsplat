"""Visual verification renders: comparison grid, showcase strip, turntable strip & GIF."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import torch
from PIL import Image, ImageDraw

from .cameras import Camera, cameras_to_json, make_orbit_camera
from .config import ExportConfig, PipelineConfig, config_to_dict
from .ingest import TargetViewData
from .ply_io import read_ply
from .rasterizer import render_gaussians
from .visual_hull import GaussianCloud


def _make_background_image(h: int, w: int, style: str, tile: int = 16) -> np.ndarray:
    """Create RGB background image (H, W, 3) in [0, 1] for visual presentation."""
    if style == "black":
        return np.zeros((h, w, 3), dtype=np.float32)
    if style == "grey":
        return np.full((h, w, 3), 0.4666667, dtype=np.float32)
    if style == "white":
        return np.ones((h, w, 3), dtype=np.float32)
    # Neutral checkerboard highlights clean transparent silhouette cutouts.
    yy, xx = np.indices((h, w))
    c = ((yy // tile) + (xx // tile)) & 1
    bg = np.where(c[..., None] == 0, 0.18, 0.25).astype(np.float32)
    return np.repeat(bg, 3, axis=-1)


def _composite_over_bg(
    rgb_premul_black: np.ndarray, alpha: np.ndarray, bg_img: np.ndarray
) -> np.ndarray:
    """Composite a zero-background render onto an arbitrary RGB backdrop image."""
    a = alpha[..., None]
    return np.clip(rgb_premul_black + bg_img * (1.0 - a), 0.0, 1.0)


def _to_pil(arr: np.ndarray) -> Image.Image:
    u8 = np.clip(np.round(arr * 255.0), 0.0, 255.0).astype(np.uint8)
    return Image.fromarray(u8, mode="RGB")


def _annotate(img: Image.Image, text: str) -> Image.Image:
    out = img.copy()
    draw = ImageDraw.Draw(out)
    draw.rectangle([4, 4, min(out.width - 4, 8 + 7 * len(text)), 22], fill=(15, 15, 15))
    draw.text((8, 7), text, fill=(240, 240, 240))
    return out


@torch.no_grad()
def render_verification_outputs(
    ply_path: str | Path,
    out_dir: str | Path,
    views: list[TargetViewData],
    cameras: list[Camera],
    cfg: PipelineConfig,
    metrics: dict[str, dict[str, float]] | None,
    init_stats: dict[str, Any] | None,
    device: torch.device,
) -> dict[str, str]:
    """
    Reload scene.ply from disk and render target comparison grid, sweet-spot vs
    intermediate-angle showcase strip, 12-angle turntable contact sheet, and animated GIF.
    """
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    exp: ExportConfig = cfg.export

    cloud = read_ply(ply_path, coord_system=exp.ply_coord_system, device=device)
    bg_zero = torch.zeros(3, dtype=torch.float32, device=device)

    res = cameras[0].width
    bg_disp = _make_background_image(res, res, exp.preview_bg)

    # 1. Comparison grid: Target | Rendered | Alpha | Error x3
    comp_rows: list[Image.Image] = []
    for view, cam in zip(views, cameras):
        pred_rgb_z, pred_alpha_t = render_gaussians(cloud, cam, bg_zero)
        pred_rgb_np = pred_rgb_z.cpu().numpy()
        pred_a_np = pred_alpha_t.cpu().numpy()

        tgt_comp = _composite_over_bg(view.rgb * view.alpha[..., None], view.alpha, bg_disp)
        ren_comp = _composite_over_bg(pred_rgb_np, pred_a_np, bg_disp)
        alpha_vis = np.repeat(pred_a_np[..., None], 3, axis=-1)
        err_vis = np.clip(
            np.abs(pred_rgb_np - view.rgb * view.alpha[..., None]) * 3.0, 0.0, 1.0
        )

        m = metrics.get(view.name, {}) if metrics else {}
        psnr_str = f"PSNR {m.get('psnr_fg', '?')} IoU {m.get('mask_iou', '?')}"
        p0 = _annotate(_to_pil(tgt_comp), f"Target: {view.name} ({cam.yaw_deg:.0f} deg)")
        p1 = _annotate(_to_pil(ren_comp), f"Render | {psnr_str}")
        p2 = _annotate(_to_pil(alpha_vis), f"Alpha (leak {m.get('bg_leak_mean', '?')})")
        p3 = _annotate(_to_pil(err_vis), "Abs Error x3")

        row_img = Image.new("RGB", (4 * res, res))
        for j, panel in enumerate([p0, p1, p2, p3]):
            row_img.paste(panel, (j * res, 0))
        comp_rows.append(row_img)

    comp_grid = Image.new("RGB", (4 * res, len(comp_rows) * res))
    for i, row in enumerate(comp_rows):
        comp_grid.paste(row, (0, i * res))
    comp_path = out / "comparison_grid.png"
    comp_grid.save(comp_path)

    # 2. Showcase strip: Target sweet spots interleaved with midpoint intermediate views
    showcase_angles: list[tuple[str, float, float, float, float]] = []
    sorted_cams = sorted(cameras, key=lambda c: c.yaw_deg % 360.0)
    for idx, c in enumerate(sorted_cams):
        showcase_angles.append((f"Sweet: {c.name}", c.yaw_deg, c.pitch_deg, c.distance, c.fov_deg))
        if len(sorted_cams) >= 2:
            nxt = sorted_cams[(idx + 1) % len(sorted_cams)]
            y0 = c.yaw_deg % 360.0
            y1 = nxt.yaw_deg % 360.0
            if y1 <= y0:
                y1 += 360.0
            mid_yaw = (0.5 * (y0 + y1)) % 360.0
            mid_pitch = 0.5 * (c.pitch_deg + nxt.pitch_deg)
            showcase_angles.append(
                (f"Mid {mid_yaw:.0f} deg", mid_yaw, mid_pitch, c.distance, c.fov_deg)
            )
        else:
            showcase_angles.append(("Off-Angle +45 deg", c.yaw_deg + 45.0, c.pitch_deg + 10.0, c.distance, c.fov_deg))
            showcase_angles.append(("Off-Angle -45 deg", c.yaw_deg - 45.0, c.pitch_deg - 10.0, c.distance, c.fov_deg))

    sc_panels: list[Image.Image] = []
    for label, yaw, pitch, dist, fov in showcase_angles:
        c_tmp = make_orbit_camera(label, yaw, pitch, dist, fov, res, res, cfg.camera.near, cfg.camera.far)
        pr, pa = render_gaussians(cloud, c_tmp, bg_zero)
        comp = _composite_over_bg(pr.cpu().numpy(), pa.cpu().numpy(), bg_disp)
        sc_panels.append(_annotate(_to_pil(comp), f"{label} ({yaw:.0f} deg)"))

    showcase_img = Image.new("RGB", (len(sc_panels) * res, res))
    for i, pan in enumerate(sc_panels):
        showcase_img.paste(pan, (i * res, 0))
    showcase_path = out / "showcase_3panel.png"
    showcase_img.save(showcase_path)

    # 3. Turntable 360-deg contact strip (12 angles every 30 deg) + animated GIF
    n_frames = max(8, exp.turntable_frames)
    gif_frames: list[Image.Image] = []
    base_c = cameras[0]
    for f_idx in range(n_frames):
        yaw = base_c.yaw_deg + (360.0 * f_idx) / n_frames
        c_f = make_orbit_camera(
            f"turn_{f_idx}",
            yaw,
            base_c.pitch_deg,
            base_c.distance,
            base_c.fov_deg,
            res,
            res,
            cfg.camera.near,
            cfg.camera.far,
        )
        pr, pa = render_gaussians(cloud, c_f, bg_zero)
        comp = _composite_over_bg(pr.cpu().numpy(), pa.cpu().numpy(), bg_disp)
        gif_frames.append(_annotate(_to_pil(comp), f"yaw {yaw % 360.0:.0f} deg"))

    gif_path = out / "turntable.gif"
    gif_frames[0].save(
        gif_path,
        save_all=True,
        append_images=gif_frames[1:],
        duration=max(40, int(1000 / max(1, exp.turntable_fps))),
        loop=0,
    )

    # 12 evenly spaced angles into a 6x2 contact sheet.
    strip_indices = [int(round(i * n_frames / 12)) % n_frames for i in range(12)]
    cols, rows = 6, 2
    strip_img = Image.new("RGB", (cols * res, rows * res))
    for idx_pos, f_i in enumerate(strip_indices):
        gx, gy = idx_pos % cols, idx_pos // cols
        strip_img.paste(gif_frames[f_i], (gx * res, gy * res))
    strip_path = out / "turntable_strip.png"
    strip_img.save(strip_path)

    # 4. Metadata & cameras JSON
    meta = {
        "ply_file": str(Path(ply_path).name),
        "ply_coord_system": exp.ply_coord_system,
        "num_splats": cloud.num_gaussians,
        "sh_degree": cloud.sh_degree,
        "init_stats": init_stats or {},
        "metrics": metrics or {},
        "cameras": cameras_to_json(cameras, exp.ply_coord_system),
        "config": config_to_dict(cfg),
    }
    cam_json_path = out / "cameras.json"
    cam_json_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "comparison_grid": str(comp_path),
        "showcase_3panel": str(showcase_path),
        "turntable_strip": str(strip_path),
        "turntable_gif": str(gif_path),
        "cameras_json": str(cam_json_path),
    }
