"""Unit, parity, and CLI smoke tests for multiview-splat."""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image

from multiview_splat.cameras import Camera, build_cameras, make_orbit_camera
from multiview_splat.cli import main as cli_main
from multiview_splat.config import CameraConfig, IngestConfig, ViewConfig
from multiview_splat.ingest import load_and_prepare_views
from multiview_splat.optimize import ssim_loss
from multiview_splat.ply_io import inspect_ply, read_ply, save_ply
from multiview_splat.rasterizer import quat_to_rotmat, render_gaussians
from multiview_splat.sh import SH_FLIP_YZ_SIGNS, eval_sh_bases, eval_sh_rgb, solve_sh_lsq
from multiview_splat.visual_hull import GaussianCloud


def test_sh_bases_and_three_view_analytical_recovery() -> None:
    torch.manual_seed(0)
    n = 64
    yaws = [0.0, 2.0 * math.pi / 3.0, 4.0 * math.pi / 3.0]
    dirs = torch.tensor(
        [[-math.sin(y), 0.0, -math.cos(y)] for y in yaws], dtype=torch.float32
    ).unsqueeze(0).expand(n, 3, 3)
    colors = torch.rand((n, 3, 3), dtype=torch.float32) * 0.9 + 0.05
    valid = torch.ones((n, 3), dtype=torch.bool)

    sh_dc, sh_rest = solve_sh_lsq(dirs, colors, valid, deg=3, ridge=1e-4)
    for k in range(3):
        pred, _ = eval_sh_rgb(3, sh_dc, sh_rest, dirs[:, k, :])
        err = float((pred - colors[:, k, :]).abs().max().item())
        assert err < 1e-3, f"View {k} SH recovery max_err={err}"


def test_ply_roundtrip_and_channel_major_layout(tmp_path: Path) -> None:
    torch.manual_seed(123)
    n = 12
    for deg in (0, 1, 2, 3):
        k_rest = (deg + 1) ** 2 - 1
        cloud = GaussianCloud(
            xyz=torch.randn((n, 3), dtype=torch.float32),
            log_scale=torch.randn((n, 3), dtype=torch.float32) * 0.2 - 3.0,
            quat=torch.nn.functional.normalize(torch.randn((n, 4), dtype=torch.float32), dim=-1),
            logit_opacity=torch.randn((n,), dtype=torch.float32),
            sh_dc=torch.randn((n, 1, 3), dtype=torch.float32),
            sh_rest=torch.randn((n, k_rest, 3), dtype=torch.float32),
            sh_degree=deg,
        )
        p = tmp_path / f"test_deg{deg}.ply"
        save_ply(p, cloud, coord_system="colmap")

        loaded = read_ply(p, coord_system="colmap")
        assert loaded.sh_degree == deg
        assert torch.allclose(loaded.xyz, cloud.xyz, atol=1e-5)
        assert torch.allclose(loaded.log_scale, cloud.log_scale, atol=1e-5)
        assert torch.allclose(loaded.logit_opacity, cloud.logit_opacity, atol=1e-5)
        assert torch.allclose(loaded.sh_dc, cloud.sh_dc, atol=1e-5)
        assert torch.allclose(loaded.sh_rest, cloud.sh_rest, atol=1e-5)
        # Rotation matrices match even if quaternion sign flipped.
        assert torch.allclose(quat_to_rotmat(loaded.quat), quat_to_rotmat(cloud.quat), atol=1e-5)

    # Explicitly verify channel-major f_rest order for deg=3 (45 scalars: R0..R14, G0..G14, B0..B14).
    p3 = tmp_path / "layout_check.ply"
    sh_rest = torch.zeros((1, 15, 3), dtype=torch.float32)
    for k in range(15):
        sh_rest[0, k, 0] = 100.0 + k
        sh_rest[0, k, 1] = 200.0 + k
        sh_rest[0, k, 2] = 300.0 + k
    cloud_yup = GaussianCloud(
        xyz=torch.zeros((1, 3)),
        log_scale=torch.full((1, 3), -3.0),
        quat=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        logit_opacity=torch.tensor([1.0]),
        sh_dc=torch.zeros((1, 1, 3)),
        sh_rest=sh_rest,
        sh_degree=3,
    )
    save_ply(p3, cloud_yup, coord_system="yup")
    raw = p3.read_bytes()
    hdr_end = raw.index(b"end_header\n") + len(b"end_header\n")
    # 62 float32 properties: x,y,z(3) + n(3) + dc(3) + f_rest(45) + op(1) + scale(3) + rot(4) = 62
    vals = struct.unpack("<62f", raw[hdr_end:])
    f_rest_vals = vals[9:54]
    assert f_rest_vals[:15] == tuple(100.0 + k for k in range(15))
    assert f_rest_vals[15:30] == tuple(200.0 + k for k in range(15))
    assert f_rest_vals[30:45] == tuple(300.0 + k for k in range(15))


def test_colmap_rx180_render_invariance(tmp_path: Path) -> None:
    torch.manual_seed(7)
    n = 10
    cloud_yup = GaussianCloud(
        xyz=torch.randn((n, 3), dtype=torch.float32) * 0.4,
        log_scale=torch.full((n, 3), -2.6, dtype=torch.float32)
        + torch.randn((n, 3), dtype=torch.float32) * 0.25,
        quat=torch.nn.functional.normalize(torch.randn((n, 4), dtype=torch.float32), dim=-1),
        logit_opacity=torch.full((n,), 1.4, dtype=torch.float32),
        sh_dc=torch.randn((n, 1, 3), dtype=torch.float32) * 0.3,
        sh_rest=torch.randn((n, 15, 3), dtype=torch.float32) * 0.2,
        sh_degree=3,
    )
    cam_yup = make_orbit_camera("v", yaw_deg=37.0, pitch_deg=14.0, distance=2.5, fov_deg=48.0, width=64, height=64)
    bg = torch.tensor([0.1, 0.2, 0.3], dtype=torch.float32)
    rgb_yup, alpha_yup = render_gaussians(cloud_yup, cam_yup, bg)

    # Export as COLMAP, read back WITHOUT un-rotating (raw COLMAP coords), render with COLMAP camera.
    ply_path = tmp_path / "colmap_scene.ply"
    save_ply(ply_path, cloud_yup, coord_system="colmap")
    cloud_colmap_raw = read_ply(ply_path, coord_system="yup")

    flip = np.diag([1.0, -1.0, -1.0])
    cam_colmap = Camera(
        name=cam_yup.name,
        yaw_deg=cam_yup.yaw_deg,
        pitch_deg=cam_yup.pitch_deg,
        distance=cam_yup.distance,
        fov_deg=cam_yup.fov_deg,
        width=cam_yup.width,
        height=cam_yup.height,
        near=cam_yup.near,
        far=cam_yup.far,
        eye=flip @ cam_yup.eye,
        R_w2c=cam_yup.R_w2c @ flip,
        fx=cam_yup.fx,
        fy=cam_yup.fy,
        cx=cam_yup.cx,
        cy=cam_yup.cy,
    )
    rgb_col, alpha_col = render_gaussians(cloud_colmap_raw, cam_colmap, bg)
    assert torch.allclose(rgb_yup, rgb_col, atol=1e-4)
    assert torch.allclose(alpha_yup, alpha_col, atol=1e-4)

    # Verify SH sign symmetry directly as well.
    d = torch.nn.functional.normalize(torch.randn((5, 3)), dim=-1)
    d_flip = d * torch.tensor([1.0, -1.0, -1.0])
    b = eval_sh_bases(3, d)
    b_flip = eval_sh_bases(3, d_flip)
    signs = torch.tensor(SH_FLIP_YZ_SIGNS)
    assert torch.allclose(b_flip, b * signs, atol=1e-5)


def test_ingest_preserves_aspect_ratio_and_prevents_halos(tmp_path: Path) -> None:
    # Wide 16:9 image containing a 100x50 red rectangle (aspect 2:1)
    w_im = Image.new("RGBA", (320, 180), (0, 0, 0, 0))
    arr_w = np.array(w_im)
    arr_w[65:115, 110:210] = [240, 40, 40, 255]
    p_wide = tmp_path / "wide.png"
    Image.fromarray(arr_w, mode="RGBA").save(p_wide)

    # Square 1:1 image containing an 80x80 green square (aspect 1:1)
    s_im = Image.new("RGBA", (200, 200), (0, 0, 0, 0))
    arr_s = np.array(s_im)
    arr_s[60:140, 60:140] = [40, 220, 40, 255]
    p_sq = tmp_path / "square.png"
    Image.fromarray(arr_s, mode="RGBA").save(p_sq)

    views = load_and_prepare_views(
        [ViewConfig(str(p_wide), "wide"), ViewConfig(str(p_sq), "sq")],
        IngestConfig(align_mode="height", padding_frac=0.10),
        resolution=128,
    )
    a_wide = views[0].alpha >= 0.5
    ys_w, xs_w = np.where(a_wide)
    h_w = ys_w.max() - ys_w.min() + 1
    w_w = xs_w.max() - xs_w.min() + 1
    assert abs((w_w / h_w) - 2.0) < 0.15

    a_sq = views[1].alpha >= 0.5
    ys_s, xs_s = np.where(a_sq)
    h_s = ys_s.max() - ys_s.min() + 1
    w_s = xs_s.max() - xs_s.min() + 1
    assert abs((w_s / h_s) - 1.0) < 0.1
    assert abs(int(h_w) - int(h_s)) <= 2

    # Outside foreground mask RGB must stay zero (no bleed/halo).
    outside = views[0].alpha < 1e-3
    assert float(views[0].rgb[outside].max()) == 0.0


def test_rasterizer_occlusion_and_autograd_gradients() -> None:
    cam = make_orbit_camera("front", 0.0, 0.0, 2.0, 45.0, 64, 64)
    bg = torch.zeros(3, dtype=torch.float32)

    # Front red splat occluding back blue splat at origin (anisotropic so quat.grad != 0).
    cloud = GaussianCloud(
        xyz=torch.tensor([[0.0, 0.0, 0.2], [0.0, 0.0, -0.2]], dtype=torch.float32, requires_grad=True),
        log_scale=torch.tensor(
            [[math.log(0.18), math.log(0.12), math.log(0.08)], [math.log(0.16), math.log(0.10), math.log(0.08)]],
            dtype=torch.float32,
            requires_grad=True,
        ),
        quat=torch.nn.functional.normalize(
            torch.tensor([[1.0, 0.1, -0.1, 0.05], [1.0, -0.1, 0.1, 0.0]], dtype=torch.float32),
            dim=-1,
        ).detach().requires_grad_(True),
        logit_opacity=torch.tensor([4.0, 4.0], dtype=torch.float32, requires_grad=True),
        sh_dc=torch.tensor(
            [
                [[(0.85 - 0.5) / 0.28209479, (0.15 - 0.5) / 0.28209479, (0.15 - 0.5) / 0.28209479]],
                [[(0.15 - 0.5) / 0.28209479, (0.15 - 0.5) / 0.28209479, (0.85 - 0.5) / 0.28209479]],
            ],
            dtype=torch.float32,
            requires_grad=True,
        ),
        sh_rest=torch.zeros((2, 15, 3), dtype=torch.float32, requires_grad=True),
        sh_degree=3,
    )
    rgb, alpha = render_gaussians(cloud, cam, bg)
    center = rgb[32, 32]
    assert center[0] > 0.78 and center[2] < 0.20, f"Expected front red occlusion, got {center}"
    assert alpha[32, 32] > 0.95

    loss = ((rgb - 0.5) ** 2).mean() + (alpha - 0.5).pow(2).mean() + ssim_loss(rgb, rgb.detach())
    assert float(1.0 - ssim_loss(torch.zeros_like(rgb), torch.zeros_like(rgb)).item()) > 0.999
    loss.backward()
    for name, tensor in [
        ("xyz", cloud.xyz),
        ("log_scale", cloud.log_scale),
        ("quat", cloud.quat),
        ("logit_opacity", cloud.logit_opacity),
        ("sh_dc", cloud.sh_dc),
        ("sh_rest", cloud.sh_rest),
    ]:
        assert tensor.grad is not None, f"{name}.grad is None"
        assert torch.isfinite(tensor.grad).all(), f"{name}.grad has non-finite values"
        assert float(tensor.grad.abs().sum().item()) > 0.0, f"{name}.grad is all zero"

    if torch.backends.mps.is_available():
        dev_mps = torch.device("mps")
        cloud_mps = cloud.detach().to(dev_mps)
        rgb_m, alpha_m = render_gaussians(cloud_mps, cam, bg.to(dev_mps))
        assert torch.allclose(rgb.detach(), rgb_m.cpu(), atol=1e-4)
        assert torch.allclose(alpha.detach(), alpha_m.cpu(), atol=1e-4)


def test_cli_smoke_end_to_end(tmp_path: Path) -> None:
    # Create two synthetic RGBA discs (red front vs cyan side)
    imgs = []
    for name, color in [("a", (230, 50, 50, 255)), ("b", (40, 200, 220, 255))]:
        arr = np.zeros((96, 96, 4), dtype=np.uint8)
        yy, xx = np.ogrid[:96, :96]
        mask = (xx - 48) ** 2 + (yy - 48) ** 2 <= 28 ** 2
        arr[mask] = color
        p = tmp_path / f"{name}.png"
        Image.fromarray(arr, mode="RGBA").save(p)
        imgs.append(str(p))

    cfg_path = tmp_path / "smoke.yaml"
    cfg_path.write_text(
        f"""
views:
  - image: {imgs[0]}
    name: A
  - image: {imgs[1]}
    name: B
init:
  num_splats: 300
  ray_depth_samples: 32
optimize:
  stages:
    - resolution: 64
      steps: 15
    - resolution: 96
      steps: 15
  log_every: 15
  device: cpu
export:
  preview_resolution: 96
  turntable_frames: 8
""",
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_smoke"
    rc = cli_main(["build", "--config", str(cfg_path), "--out", str(out_dir)])
    assert rc == 0
    ply_path = out_dir / "scene.ply"
    assert ply_path.exists()
    assert (out_dir / "comparison_grid.png").exists()
    assert (out_dir / "showcase_3panel.png").exists()
    assert (out_dir / "turntable_strip.png").exists()
    assert (out_dir / "turntable.gif").exists()
    assert (out_dir / "cameras.json").exists()

    info = inspect_ply(ply_path)
    assert info["sh_degree"] == 3
    assert info["nan_or_inf_count"] == 0
    assert info["num_splats"] > 100

    rerender_dir = tmp_path / "out_rerender"
    rc2 = cli_main(
        [
            "render",
            "--ply",
            str(ply_path),
            "--config",
            str(cfg_path),
            "--out",
            str(rerender_dir),
            "--device",
            "cpu",
        ]
    )
    assert rc2 == 0
    assert (rerender_dir / "comparison_grid.png").exists()


def test_load_views_accepts_heic_and_exif_rotated_jpeg(tmp_path: Path) -> None:
    pillow_heif = pytest.importorskip("pillow_heif")
    pillow_heif.register_heif_opener()
    heic = tmp_path / "a.heic"
    rgba = Image.new("RGBA", (40, 20), (0, 0, 0, 0))
    rgba.paste((200, 40, 40, 255), (0, 0, 40, 20))
    rgba.save(heic, format="HEIF", quality=95)

    jpg = tmp_path / "b.jpg"
    src = Image.new("RGB", (40, 20), (40, 40, 220))  # stored landscape, displayed portrait via Orientation=6
    exif = Image.Exif()
    exif[274] = 6
    src.save(jpg, format="JPEG", quality=95, exif=exif)

    views = load_and_prepare_views(
        [ViewConfig(image=str(heic), name="heic"), ViewConfig(image=str(jpg), name="jpg")],
        IngestConfig(align_mode="none", padding_frac=0.0),
        resolution=32,
    )
    assert [v.name for v in views] == ["heic", "jpg"]
    assert views[0].orig_size == (40, 20)
    assert views[1].orig_size == (20, 40)  # EXIF-rotated to portrait
    assert float(views[0].alpha.max()) > 0.9
