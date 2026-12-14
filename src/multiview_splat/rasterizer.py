"""Differentiable tiled EWA 3D Gaussian Splatting rasterizer in PyTorch (MPS / CUDA / CPU)."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from .cameras import Camera
from .sh import eval_sh_rgb
from .visual_hull import GaussianCloud


def quat_to_rotmat(q: torch.Tensor) -> torch.Tensor:
    """Convert normalized quaternions (N, 4) [w, x, y, z] to rotation matrices (N, 3, 3)."""
    qn = F.normalize(q, dim=-1)
    w, x, y, z = qn[:, 0], qn[:, 1], qn[:, 2], qn[:, 3]
    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    r00 = 1.0 - 2.0 * (yy + zz)
    r01 = 2.0 * (xy - wz)
    r02 = 2.0 * (xz + wy)
    r10 = 2.0 * (xy + wz)
    r11 = 1.0 - 2.0 * (xx + zz)
    r12 = 2.0 * (yz - wx)
    r20 = 2.0 * (xz - wy)
    r21 = 2.0 * (yz + wx)
    r22 = 1.0 - 2.0 * (xx + yy)

    row0 = torch.stack([r00, r01, r02], dim=-1)
    row1 = torch.stack([r10, r11, r12], dim=-1)
    row2 = torch.stack([r20, r21, r22], dim=-1)
    return torch.stack([row0, row1, row2], dim=1)


def select_device(requested: str = "auto") -> tuple[torch.device, str]:
    """
    Pick best available compute device, probing forward + backward (including cumprod) on MPS.

    Returns:
        (device, note)
    """
    req = requested.lower()
    if req == "cpu":
        return torch.device("cpu"), "Using CPU (requested)."
    if req == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda"), "Using CUDA."

    candidates: list[torch.device] = []
    if req == "auto":
        if torch.cuda.is_available():
            candidates.append(torch.device("cuda"))
        if torch.backends.mps.is_available():
            candidates.append(torch.device("mps"))
        candidates.append(torch.device("cpu"))
    elif req == "mps":
        if not torch.backends.mps.is_available():
            raise RuntimeError("MPS requested but not available.")
        candidates.append(torch.device("mps"))
    else:
        return torch.device(req), f"Using {req}."

    for dev in candidates:
        if dev.type == "cpu":
            return dev, "Using CPU."
        if dev.type == "cuda":
            return dev, f"Using CUDA ({torch.cuda.get_device_name(0)})."
        if dev.type == "mps":
            try:
                # Verify MPS supports cumprod autograd cleanly before committing.
                x = torch.tensor([[0.8, 0.7, 0.6]], device=dev, requires_grad=True)
                y = torch.cumprod(x, dim=1).sum()
                y.backward()
                if x.grad is None or not torch.isfinite(x.grad).all() or float(x.grad.abs().sum()) == 0.0:
                    raise RuntimeError("Invalid MPS cumprod gradient.")
                return dev, "Using Apple Silicon MPS."
            except Exception as exc:
                if req == "mps":
                    raise RuntimeError(f"MPS self-test failed: {exc}") from exc
                continue
    return torch.device("cpu"), "Fallback to CPU."


def render_gaussians(
    cloud: GaussianCloud,
    cam: Camera,
    bg_color: torch.Tensor,
    tile_size: int = 16,
    chunk_size: int = 64,
    eps_2d: float = 0.3,
    tile_batch_size: int = 32,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Differentiable EWA 3D Gaussian Splatting forward pass (tiled front-to-back alpha compositing).

    Args:
        cloud: GaussianCloud parameters on target device.
        cam: Target Camera (width x height).
        bg_color: (3,) RGB background tensor on target device.

    Returns:
        rgb: (H, W, 3) rendered image in [0, 1].
        alpha: (H, W) accumulated opacity in [0, 1].
    """
    device = cloud.xyz.device
    w, h = cam.width, cam.height
    eye = torch.tensor(cam.eye, dtype=torch.float32, device=device)
    r_w2c = torch.tensor(cam.R_w2c, dtype=torch.float32, device=device)

    # 1. Frustum & distance culling without breaking gradient tracking for visible splats.
    with torch.no_grad():
        p_cam_all = (cloud.xyz - eye[None, :]) @ r_w2c.T
        z_all = p_cam_all[:, 2]
        in_z = (z_all > cam.near) & (z_all < cam.far)
        safe_z_all = z_all.clamp(min=1e-4)
        u_all = cam.fx * (p_cam_all[:, 0] / safe_z_all) + cam.cx
        v_all = cam.fy * (p_cam_all[:, 1] / safe_z_all) + cam.cy
        # Conservative screen radius bound using max scale.
        max_s = torch.exp(cloud.log_scale).max(dim=-1).values
        r_bound = 3.5 * cam.fx * (max_s / safe_z_all) + 4.0
        in_screen = (
            (u_all + r_bound > 0.0)
            & (u_all - r_bound < float(w))
            & (v_all + r_bound > 0.0)
            & (v_all - r_bound < float(h))
        )
        vis_idx = torch.where(in_z & in_screen)[0]

    if vis_idx.numel() == 0:
        bg_img = bg_color.view(1, 1, 3).expand(h, w, 3).clone()
        alpha_img = torch.zeros((h, w), dtype=torch.float32, device=device)
        return bg_img, alpha_img

    # Sort visible indices front-to-back by ascending camera z.
    with torch.no_grad():
        order = torch.argsort(z_all[vis_idx], descending=False)
        vis_idx = vis_idx[order]

    xyz_v = cloud.xyz[vis_idx]
    scales_v = torch.exp(cloud.log_scale[vis_idx])
    rot_v = quat_to_rotmat(cloud.quat[vis_idx])
    opacity_v = torch.sigmoid(cloud.logit_opacity[vis_idx])
    sh_dc_v = cloud.sh_dc[vis_idx]
    sh_rest_v = cloud.sh_rest[vis_idx]

    # 2. Project visible splats to 2D EWA covariances.
    p_cam = (xyz_v - eye[None, :]) @ r_w2c.T  # (M, 3)
    x_c, y_c, z_c = p_cam[:, 0], p_cam[:, 1], p_cam[:, 2]

    lim_x = 1.3 * (w * 0.5) / cam.fx
    lim_y = 1.3 * (h * 0.5) / cam.fy
    tx = (x_c / z_c).clamp(-lim_x, lim_x) * z_c
    ty = (y_c / z_c).clamp(-lim_y, lim_y) * z_c
    inv_z = 1.0 / z_c
    inv_z2 = inv_z * inv_z

    # J (M, 2, 3)
    zeros = torch.zeros_like(z_c)
    j0 = torch.stack([cam.fx * inv_z, zeros, -cam.fx * tx * inv_z2], dim=-1)
    j1 = torch.stack([zeros, cam.fy * inv_z, -cam.fy * ty * inv_z2], dim=-1)
    j_mat = torch.stack([j0, j1], dim=1)  # (M, 2, 3)

    # T_proj = J @ R_w2c -> (M, 2, 3), A = (T_proj @ R_splat) * scale
    t_proj = torch.matmul(j_mat, r_w2c.unsqueeze(0))
    a_mat = torch.matmul(t_proj, rot_v) * scales_v.unsqueeze(1)
    cov2 = torch.matmul(a_mat, a_mat.transpose(-1, -2))  # (M, 2, 2)

    cxx = cov2[:, 0, 0] + eps_2d
    cxy = cov2[:, 0, 1]
    cyy = cov2[:, 1, 1] + eps_2d
    det = (cxx * cyy - cxy * cxy).clamp(min=1e-6)
    inv_det = 1.0 / det

    conic_a = cyy * inv_det
    conic_b = -cxy * inv_det
    conic_c = cxx * inv_det

    mid = 0.5 * (cxx + cyy)
    half_diff = 0.5 * (cxx - cyy)
    disc = torch.sqrt((half_diff * half_diff + cxy * cxy).clamp(min=1e-8))
    sigma_max = torch.sqrt((mid + disc).clamp(min=1e-6))

    u = cam.fx * (x_c * inv_z) + cam.cx
    v = cam.fy * (y_c * inv_z) + cam.cy

    # 3. Evaluate SH view-dependent RGB (camera-to-splat direction).
    dirs = F.normalize(xyz_v - eye[None, :], dim=-1)
    rgb_v, _ = eval_sh_rgb(cloud.sh_degree, sh_dc_v, sh_rest_v, dirs)

    # 4. Tile binning (no autograd needed for integer index packing).
    n_tx = math.ceil(w / tile_size)
    n_ty = math.ceil(h / tile_size)
    n_tiles = n_tx * n_ty

    with torch.no_grad():
        rad = torch.ceil(3.0 * sigma_max)
        tx_coords = torch.arange(n_tx, device=device, dtype=torch.float32) * tile_size
        ty_coords = torch.arange(n_ty, device=device, dtype=torch.float32) * tile_size
        tile_x0 = tx_coords.repeat(n_ty)  # (T,)
        tile_y0 = ty_coords.repeat_interleave(n_tx)
        tile_x1 = (tile_x0 + tile_size).clamp(max=float(w)) - 0.5
        tile_y1 = (tile_y0 + tile_size).clamp(max=float(h)) - 0.5
        tile_x0p = tile_x0 - 0.5
        tile_y0p = tile_y0 - 0.5

        overlap = (
            ((u + rad)[None, :] >= tile_x0p[:, None])
            & ((u - rad)[None, :] <= tile_x1[:, None])
            & ((v + rad)[None, :] >= tile_y0p[:, None])
            & ((v - rad)[None, :] <= tile_y1[:, None])
        )  # (T, M)
        counts = overlap.sum(dim=1)
        active_tiles = torch.where(counts > 0)[0]
        if active_tiles.numel() > 0:
            tile_order = torch.argsort(counts[active_tiles])
            active_tiles = active_tiles[tile_order]

        # Local pixel offsets within a tile (0..tile_size-1).
        py_local = torch.arange(tile_size, device=device, dtype=torch.float32)
        px_local = torch.arange(tile_size, device=device, dtype=torch.float32)
        grid_y, grid_x = torch.meshgrid(py_local, px_local, indexing="ij")
        local_xy = torch.stack([grid_x.reshape(-1), grid_y.reshape(-1)], dim=-1)  # (P, 2)

    p_pix = tile_size * tile_size
    padded_w = n_tx * tile_size
    padded_h = n_ty * tile_size

    if active_tiles.numel() == 0:
        bg_img = bg_color.view(1, 1, 3).expand(h, w, 3).clone()
        alpha_img = torch.zeros((h, w), dtype=torch.float32, device=device)
        return bg_img, alpha_img

    # Accumulate rendered tile outputs in a scatter-built tile tensor.
    out_tiles_rgb = bg_color.view(1, 1, 3).expand(n_tiles, p_pix, 3).clone()
    out_tiles_alpha = torch.zeros((n_tiles, p_pix), dtype=torch.float32, device=device)

    tile_rgb_batches: list[torch.Tensor] = []
    tile_alpha_batches: list[torch.Tensor] = []
    tile_id_batches: list[torch.Tensor] = []

    n_active = int(active_tiles.numel())
    for start_t in range(0, n_active, tile_batch_size):
        batch_t = active_tiles[start_t : min(start_t + tile_batch_size, n_active)]
        bsz = int(batch_t.numel())

        with torch.no_grad():
            sub_ov = overlap[batch_t]  # (B, M)
            k_max = int(counts[batch_t].max().item())
            row_pos = sub_ov.long().cumsum(dim=1) - 1
            rr, cc = torch.where(sub_ov)
            pos_k = row_pos[rr, cc]
            packed_idx = torch.zeros((bsz, k_max), dtype=torch.long, device=device)
            packed_valid = torch.zeros((bsz, k_max), dtype=torch.bool, device=device)
            packed_idx[rr, pos_k] = cc
            packed_valid[rr, pos_k] = True

            # Pixel world-screen coords (B, P).
            px = tile_x0[batch_t][:, None] + local_xy[None, :, 0] + 0.5
            py = tile_y0[batch_t][:, None] + local_xy[None, :, 1] + 0.5

        t_acc = torch.ones((bsz, p_pix), dtype=torch.float32, device=device)
        rgb_acc = torch.zeros((bsz, p_pix, 3), dtype=torch.float32, device=device)

        for c_start in range(0, k_max, chunk_size):
            if float(t_acc.max().detach()) < 1e-3:
                break
            c_end = min(c_start + chunk_size, k_max)
            c_idx = packed_idx[:, c_start:c_end]  # (B, C)
            c_val = packed_valid[:, c_start:c_end]  # (B, C)

            dx = px[:, None, :] - u[c_idx][:, :, None]  # (B, C, P)
            dy = py[:, None, :] - v[c_idx][:, :, None]  # (B, C, P)
            ca = conic_a[c_idx][:, :, None]
            cb = conic_b[c_idx][:, :, None]
            cc_ = conic_c[c_idx][:, :, None]

            m2 = ca * dx * dx + 2.0 * cb * dx * dy + cc_ * dy * dy
            # Guard exp argument and apply exact 3-sigma cutoff + packed validity mask.
            raw_g = torch.exp(-0.5 * m2.clamp(min=0.0, max=20.0))
            in_ellipse = (m2 <= 9.0) & c_val[:, :, None]
            alpha_c = (opacity_v[c_idx][:, :, None] * raw_g).clamp(max=0.99) * in_ellipse.float()

            one_minus_a = 1.0 - alpha_c  # >= 0.01 everywhere, safe for cumprod backward
            cum = torch.cumprod(one_minus_a, dim=1)
            ones = torch.ones((bsz, 1, p_pix), dtype=torch.float32, device=device)
            t_local = torch.cat([ones, cum[:, :-1, :]], dim=1)
            weights = t_acc[:, None, :] * t_local * alpha_c  # (B, C, P)

            rgb_c = rgb_v[c_idx]  # (B, C, 3)
            rgb_acc = rgb_acc + torch.einsum("bcp,bcx->bpx", weights, rgb_c)
            t_acc = t_acc * cum[:, -1, :]

        tile_alpha = (1.0 - t_acc).clamp(0.0, 1.0)
        tile_rgb = rgb_acc + t_acc[:, :, None] * bg_color.view(1, 1, 3)

        tile_id_batches.append(batch_t)
        tile_rgb_batches.append(tile_rgb)
        tile_alpha_batches.append(tile_alpha)

    all_t = torch.cat(tile_id_batches, dim=0)
    all_rgb = torch.cat(tile_rgb_batches, dim=0)
    all_alpha = torch.cat(tile_alpha_batches, dim=0)

    out_tiles_rgb = out_tiles_rgb.index_copy(0, all_t, all_rgb)
    out_tiles_alpha = out_tiles_alpha.index_copy(0, all_t, all_alpha)

    # Reshape (n_ty, n_tx, tile_size, tile_size, ...) -> (H, W, ...)
    rgb_full = (
        out_tiles_rgb.view(n_ty, n_tx, tile_size, tile_size, 3)
        .permute(0, 2, 1, 3, 4)
        .reshape(padded_h, padded_w, 3)[:h, :w, :]
    )
    alpha_full = (
        out_tiles_alpha.view(n_ty, n_tx, tile_size, tile_size)
        .permute(0, 2, 1, 3)
        .reshape(padded_h, padded_w)[:h, :w]
    )
    return rgb_full, alpha_full
