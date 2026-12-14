"""3D Visual-Hull ray marching, depth-dispersed sampling, and analytical SH initialization."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .cameras import Camera
from .config import InitConfig
from .ingest import TargetViewData
from .sh import num_sh_bases, solve_sh_lsq


@dataclass
class GaussianCloud:
    """Differentiable or exported 3D Gaussian cloud in world space."""

    xyz: torch.Tensor  # (N, 3)
    log_scale: torch.Tensor  # (N, 3)
    quat: torch.Tensor  # (N, 4) in (w, x, y, z)
    logit_opacity: torch.Tensor  # (N,)
    sh_dc: torch.Tensor  # (N, 1, 3)
    sh_rest: torch.Tensor  # (N, K_rest, 3)
    sh_degree: int = 3

    @property
    def num_gaussians(self) -> int:
        return int(self.xyz.shape[0])

    def to(self, device: torch.device) -> "GaussianCloud":
        return GaussianCloud(
            xyz=self.xyz.to(device),
            log_scale=self.log_scale.to(device),
            quat=self.quat.to(device),
            logit_opacity=self.logit_opacity.to(device),
            sh_dc=self.sh_dc.to(device),
            sh_rest=self.sh_rest.to(device),
            sh_degree=self.sh_degree,
        )

    def detach(self) -> "GaussianCloud":
        return GaussianCloud(
            xyz=self.xyz.detach(),
            log_scale=self.log_scale.detach(),
            quat=self.quat.detach(),
            logit_opacity=self.logit_opacity.detach(),
            sh_dc=self.sh_dc.detach(),
            sh_rest=self.sh_rest.detach(),
            sh_degree=self.sh_degree,
        )

    def subset(self, mask: torch.Tensor) -> "GaussianCloud":
        return GaussianCloud(
            xyz=self.xyz[mask].detach(),
            log_scale=self.log_scale[mask].detach(),
            quat=self.quat[mask].detach(),
            logit_opacity=self.logit_opacity[mask].detach(),
            sh_dc=self.sh_dc[mask].detach(),
            sh_rest=self.sh_rest[mask].detach(),
            sh_degree=self.sh_degree,
        )


def _dilate_mask(mask: torch.Tensor, radius_px: float) -> torch.Tensor:
    """Morphological dilation without SciPy via F.max_pool2d."""
    if radius_px < 0.5:
        return mask
    r = max(1, int(round(radius_px)))
    return F.max_pool2d(mask[None, None], kernel_size=2 * r + 1, stride=1, padding=r)[0, 0]


def _sample_view_images(
    pts_world: torch.Tensor,
    cameras: list[Camera],
    rgb_imgs: list[torch.Tensor],
    dilated_masks: list[torch.Tensor],
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Project world points (N, 3) into all K views and sample target RGB & dilated mask hit.

    Returns:
        colors: (N, K, 3) sampled target RGB
        hits: (N, K) boolean mask indicating inside-silhouette hit
    """
    n = pts_world.shape[0]
    k_views = len(cameras)
    device = pts_world.device

    colors = torch.zeros((n, k_views, 3), dtype=torch.float32, device=device)
    hits = torch.zeros((n, k_views), dtype=torch.bool, device=device)

    for j, cam in enumerate(cameras):
        eye = torch.tensor(cam.eye, dtype=torch.float32, device=device)
        r_w2c = torch.tensor(cam.R_w2c, dtype=torch.float32, device=device)
        p_cam = (pts_world - eye) @ r_w2c.T
        z = p_cam[:, 2]
        in_front = z > cam.near
        safe_z = z.clamp(min=1e-4)

        u = cam.fx * (p_cam[:, 0] / safe_z) + cam.cx
        v = cam.fy * (p_cam[:, 1] / safe_z) + cam.cy

        gx = (u / cam.width) * 2.0 - 1.0
        gy = (v / cam.height) * 2.0 - 1.0
        in_frame = in_front & (gx >= -1.0) & (gx <= 1.0) & (gy >= -1.0) & (gy <= 1.0)

        grid = torch.stack([gx, gy], dim=-1).view(1, n, 1, 2)
        m_j = dilated_masks[j][None, None]  # (1, 1, H, W)
        sampled_m = F.grid_sample(
            m_j, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        ).view(n)
        hits[:, j] = in_frame & (sampled_m >= 0.5)

        rgb_j = rgb_imgs[j].permute(2, 0, 1)[None]  # (1, 3, H, W)
        sampled_rgb = F.grid_sample(
            rgb_j, grid, mode="bilinear", padding_mode="zeros", align_corners=False
        )[0, :, :, 0].T  # (N, 3)
        colors[:, j, :] = sampled_rgb

    return colors, hits


def _ray_sphere_bounds(
    eye: torch.Tensor,
    d_rays: torch.Tensor,
    radius: float,
    near: float,
    far: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute entry/exit ray parameters (t_near, t_far, valid) with bounding sphere ||p|| <= radius."""
    b = (d_rays * eye[None, :]).sum(dim=-1)
    c = float((eye * eye).sum().item()) - radius * radius
    disc = b * b - c
    valid = disc > 0.0
    sqrt_disc = torch.sqrt(disc.clamp(min=0.0))
    t0 = (-b - sqrt_disc).clamp(min=near, max=far)
    t1 = (-b + sqrt_disc).clamp(min=near, max=far)
    valid = valid & (t1 > t0 + 1e-4)
    return t0, t1, valid


def _allocate_counts(weights: list[float], total: int) -> list[int]:
    """Hamilton largest-remainder apportionment of `total` splats across views."""
    w_sum = sum(weights)
    if w_sum <= 0.0:
        weights = [1.0] * len(weights)
        w_sum = float(len(weights))
    raw = [total * w / w_sum for w in weights]
    counts = [int(math.floor(x)) for x in raw]
    rem = total - sum(counts)
    order = sorted(range(len(weights)), key=lambda i: raw[i] - counts[i], reverse=True)
    for idx in order[:rem]:
        counts[idx] += 1
    return counts


@torch.no_grad()
def initialize_visual_hull_cloud(
    views: list[TargetViewData],
    cameras: list[Camera],
    init_cfg: InitConfig,
    seed: int,
    device: torch.device,
    alpha_threshold: float = 0.5,
) -> tuple[GaussianCloud, dict[str, Any]]:
    """
    Build an initial 3DGS cloud inside the multi-view Visual Hull with depth staggering
    and closed-form Degree-3 Spherical Harmonics color fitting.
    """
    k_views = len(views)
    min_hits = init_cfg.min_views_hit if init_cfg.min_views_hit is not None else k_views
    min_hits = max(1, min(min_hits, k_views))

    # Visual hull ray-marching uses CPU or target device cleanly; CPU keeps grid_sample deterministic.
    work_dev = torch.device("cpu")
    rgb_imgs = [torch.from_numpy(v.rgb).to(work_dev) for v in views]
    alpha_imgs = [torch.from_numpy(v.alpha).to(work_dev) for v in views]
    dilated_masks = [
        _dilate_mask((a >= alpha_threshold).float(), init_cfg.hull_margin_px) for a in alpha_imgs
    ]

    rng = np.random.default_rng(seed)
    s_steps = max(8, init_cfg.ray_depth_samples)
    s_fracs = torch.linspace(0.02, 0.98, s_steps, device=work_dev)

    view_candidates: list[dict[str, Any]] = []
    coverage_stats: dict[str, float] = {}

    for k, (view, cam) in enumerate(zip(views, cameras)):
        ys, xs = torch.where(alpha_imgs[k] >= alpha_threshold)
        n_fg = int(len(xs))
        if n_fg == 0:
            raise ValueError(f"View {view.name!r} has zero foreground pixels.")

        dir_cam = torch.stack(
            [
                (xs.float() + 0.5 - cam.cx) / cam.fx,
                (ys.float() + 0.5 - cam.cy) / cam.fy,
                torch.ones(n_fg, dtype=torch.float32, device=work_dev),
            ],
            dim=-1,
        )
        dir_cam = F.normalize(dir_cam, dim=-1)
        r_w2c = torch.tensor(cam.R_w2c, dtype=torch.float32, device=work_dev)
        eye = torch.tensor(cam.eye, dtype=torch.float32, device=work_dev)
        d_rays = dir_cam @ r_w2c

        t0, t1, ray_ok = _ray_sphere_bounds(
            eye, d_rays, init_cfg.hull_radius, cam.near, cam.far
        )
        ok_idx = torch.where(ray_ok)[0]
        if len(ok_idx) == 0:
            raise ValueError(f"No foreground rays intersect hull_radius={init_cfg.hull_radius}.")

        t_mat = t0[ok_idx, None] + s_fracs[None, :] * (t1[ok_idx, None] - t0[ok_idx, None])
        valid_hull_rows: list[torch.Tensor] = []
        chunk = 4096
        for start in range(0, len(ok_idx), chunk):
            end = min(start + chunk, len(ok_idx))
            b_idx = ok_idx[start:end]
            pts = (
                eye[None, None, :]
                + t_mat[start:end, :, None] * d_rays[b_idx, None, :]
            ).reshape(-1, 3)
            _, hits = _sample_view_images(pts, cameras, rgb_imgs, dilated_masks)
            vh = (hits.sum(dim=-1) >= min_hits).view(end - start, s_steps)
            valid_hull_rows.append(vh)

        vh_mask = torch.cat(valid_hull_rows, dim=0)  # (len(ok_idx), S)
        covered_local = torch.where(vh_mask.any(dim=1))[0]
        cov_pct = 100.0 * float(len(covered_local)) / float(n_fg)
        coverage_stats[view.name] = round(cov_pct, 2)

        if len(covered_local) == 0:
            # Fallback to single-view rays inside bounding sphere if min_hits excluded everything.
            covered_local = torch.arange(len(ok_idx), device=work_dev)
            vh_mask = torch.ones_like(vh_mask)

        view_candidates.append(
            {
                "n_fg": n_fg,
                "eye": eye,
                "d_rays": d_rays[ok_idx[covered_local]],
                "t_mat": t_mat[covered_local],
                "vh_mask": vh_mask[covered_local],
                "cam": cam,
                "weight": cam.weight,
            }
        )

    # Allocate splats proportionally to covered pixel area × view weight.
    alloc_weights = [vc["vh_mask"].shape[0] * vc["weight"] for vc in view_candidates]
    counts = _allocate_counts(alloc_weights, init_cfg.num_splats)

    all_xyz: list[torch.Tensor] = []
    all_scales: list[torch.Tensor] = []

    total_splats = sum(counts)
    for k, (vc, n_k) in enumerate(zip(view_candidates, counts)):
        if n_k <= 0:
            continue
        m_cov = vc["vh_mask"].shape[0]
        if n_k <= m_cov:
            perm = torch.from_numpy(rng.choice(m_cov, size=n_k, replace=False)).long()
        else:
            reps = n_k // m_cov
            rem = n_k % m_cov
            base = torch.arange(m_cov, dtype=torch.long).repeat(reps)
            extra = torch.from_numpy(rng.choice(m_cov, size=rem, replace=False)).long()
            perm = torch.cat([base, extra], dim=0)

        vh_sel = vc["vh_mask"][perm]  # (n_k, S)
        t_sel = vc["t_mat"][perm]  # (n_k, S)
        d_sel = vc["d_rays"][perm]  # (n_k, 3)

        # Depth dispersion along valid visual-hull segments.
        if init_cfg.style == "shell":
            u_depth = rng.uniform(0.0, 0.16, size=n_k)
        elif init_cfg.style == "hybrid":
            half = n_k // 2
            a = max(0.28, 1.0 - 0.72 * init_cfg.depth_spread)
            u_front = rng.uniform(0.0, 0.16, size=half)
            u_stag = rng.beta(a, a, size=n_k - half)
            u_depth = np.concatenate([u_front, u_stag])
            rng.shuffle(u_depth)
        else:  # "staggered"
            a = max(0.28, 1.0 - 0.72 * init_cfg.depth_spread)
            u_depth = rng.beta(a, a, size=n_k)

        u_t = torch.from_numpy(u_depth.astype(np.float32))
        cumsum = vh_sel.long().cumsum(dim=1)
        valid_cnt = cumsum[:, -1].clamp(min=1)
        rank = (u_t * valid_cnt.float()).floor().long().clamp(max=s_steps - 1) + 1
        rank = torch.minimum(rank, valid_cnt)
        chosen_s = ((cumsum == rank[:, None]) & vh_sel).float().argmax(dim=1)
        t_chosen = t_sel[torch.arange(n_k), chosen_s]

        # Small sub-step depth + lateral jitter prevents identical stacked coordinates.
        dt = (t_sel[:, 1] - t_sel[:, 0]).clamp(min=1e-4)
        t_jitter = torch.from_numpy(rng.uniform(-0.4, 0.4, size=n_k).astype(np.float32)) * dt
        pts = vc["eye"][None, :] + (t_chosen + t_jitter)[:, None] * d_sel
        pts = pts + torch.from_numpy(rng.normal(0.0, 1.5e-3, size=(n_k, 3)).astype(np.float32))

        # World-space scale matching pixel density at chosen depth.
        cam = vc["cam"]
        px_spacing = math.sqrt(max(1.0, vc["n_fg"]) / max(1, total_splats))
        sigma = init_cfg.scale_factor * (t_chosen / cam.fx) * px_spacing
        sigma = sigma.clamp(min=0.004, max=0.05)
        all_xyz.append(pts)
        all_scales.append(sigma[:, None].expand(n_k, 3))

    xyz = torch.cat(all_xyz, dim=0)
    scales = torch.cat(all_scales, dim=0)
    n_total = int(xyz.shape[0])

    # Randomize initial rotation slightly so anisotropic optimization has clean gradient directions.
    q_rand = torch.from_numpy(rng.normal(0.0, 0.05, size=(n_total, 4)).astype(np.float32))
    q_rand[:, 0] += 1.0
    quat = F.normalize(q_rand, dim=-1)

    op = float(np.clip(init_cfg.initial_opacity, 0.02, 0.98))
    logit_op = torch.full((n_total,), math.log(op / (1.0 - op)), dtype=torch.float32)

    # Project all points to all views and solve Degree-3 SH in closed form.
    colors, hits = _sample_view_images(xyz, cameras, rgb_imgs, dilated_masks)
    dirs_list = []
    for cam in cameras:
        eye_c = torch.tensor(cam.eye, dtype=torch.float32)
        dirs_list.append(F.normalize(xyz - eye_c[None, :], dim=-1))
    dirs = torch.stack(dirs_list, dim=1)  # (N, K, 3)

    sh_dc, sh_rest = solve_sh_lsq(
        dirs=dirs,
        colors=colors,
        valid_mask=hits,
        deg=init_cfg.sh_degree,
        ridge=init_cfg.sh_init_ridge,
    )

    k_rest = num_sh_bases(init_cfg.sh_degree) - 1
    if sh_rest.shape[1] != k_rest:
        sh_rest = sh_rest[:, :k_rest, :]

    cloud = GaussianCloud(
        xyz=xyz.to(device),
        log_scale=torch.log(scales).to(device),
        quat=quat.to(device),
        logit_opacity=logit_op.to(device),
        sh_dc=sh_dc.to(device),
        sh_rest=sh_rest.to(device),
        sh_degree=init_cfg.sh_degree,
    )
    stats = {
        "num_splats": n_total,
        "min_views_hit": min_hits,
        "vh_coverage_pct": coverage_stats,
        "counts_per_view": {v.name: c for v, c in zip(views, counts)},
    }
    return cloud, stats
