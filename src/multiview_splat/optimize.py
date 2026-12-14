"""Coarse-to-fine multi-view optimization with anti-ghosting & SH regularization."""

from __future__ import annotations

import math
import threading
from collections.abc import Callable
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from .cameras import Camera
from .config import OptimizeConfig
from .ingest import TargetViewData
from .rasterizer import render_gaussians
from .sh import eval_sh_rgb
from .visual_hull import GaussianCloud


class TrainingCancelled(Exception):
    """Raised inside `optimize_cloud` when the caller's cancel_event is set."""


def _gaussian_window(window_size: int, sigma: float, device: torch.device) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32, device=device) - window_size // 2
    g = torch.exp(-(coords * coords) / (2.0 * sigma * sigma))
    g = g / g.sum()
    win2d = g[:, None] * g[None, :]
    return win2d.expand(3, 1, window_size, window_size).contiguous()


def ssim_loss(pred: torch.Tensor, target: torch.Tensor, window_size: int = 11) -> torch.Tensor:
    """Compute 1 - SSIM between two (H, W, 3) tensors in [0, 1]."""
    img1 = pred.permute(2, 0, 1).unsqueeze(0)
    img2 = target.permute(2, 0, 1).unsqueeze(0)
    win = _gaussian_window(window_size, 1.5, pred.device)
    pad = window_size // 2

    mu1 = F.conv2d(img1, win, padding=pad, groups=3)
    mu2 = F.conv2d(img2, win, padding=pad, groups=3)
    mu1_sq, mu2_sq, mu1_mu2 = mu1 * mu1, mu2 * mu2, mu1 * mu2

    sigma1_sq = F.conv2d(img1 * img1, win, padding=pad, groups=3) - mu1_sq
    sigma2_sq = F.conv2d(img2 * img2, win, padding=pad, groups=3) - mu2_sq
    sigma12 = F.conv2d(img1 * img2, win, padding=pad, groups=3) - mu1_mu2

    c1, c2 = 0.01**2, 0.03**2
    num = (2.0 * mu1_mu2 + c1) * (2.0 * sigma12 + c2)
    den = (mu1_sq + mu2_sq + c1) * (sigma1_sq + sigma2_sq + c2)
    ssim_map = num / den.clamp(min=1e-12)
    return 1.0 - ssim_map.mean()


def _build_optimizer(
    params: dict[str, torch.Tensor], cfg: OptimizeConfig, lr_scale_factor: float = 1.0
) -> torch.optim.Adam:
    return torch.optim.Adam(
        [
            {"params": [params["xyz"]], "lr": cfg.lr_xyz * lr_scale_factor},
            {"params": [params["log_scale"]], "lr": cfg.lr_scale * lr_scale_factor},
            {"params": [params["quat"]], "lr": cfg.lr_rot * lr_scale_factor},
            {"params": [params["logit_opacity"]], "lr": cfg.lr_opacity * lr_scale_factor},
            {"params": [params["sh_dc"]], "lr": cfg.lr_sh_dc * lr_scale_factor},
            {"params": [params["sh_rest"]], "lr": cfg.lr_sh_rest * lr_scale_factor},
        ],
        eps=1e-15,
    )


def _sample_intermediate_dirs(
    cameras: list[Camera], n_dirs: int, rng: np.random.Generator, device: torch.device
) -> torch.Tensor:
    """Sample unit camera-to-origin directions well away from the target sweet spots."""
    cam_dirs = []
    for c in cameras:
        d = -c.eye / max(float(np.linalg.norm(c.eye)), 1e-6)
        cam_dirs.append(d)
    cam_arr = np.stack(cam_dirs, axis=0)  # (K, 3)

    picked: list[np.ndarray] = []
    for _ in range(n_dirs * 6):
        yaw = rng.uniform(0.0, 2.0 * math.pi)
        pitch = rng.uniform(-0.45, 0.45)
        eye_dir = np.array(
            [
                math.cos(pitch) * math.sin(yaw),
                math.sin(pitch),
                math.cos(pitch) * math.cos(yaw),
            ],
            dtype=np.float32,
        )
        ray_dir = -eye_dir
        dots = cam_arr @ ray_dir
        if float(dots.max()) < math.cos(math.radians(22.0)):
            picked.append(ray_dir)
            if len(picked) >= n_dirs:
                break
    if not picked:
        picked.append(np.array([0.0, 1.0, 0.0], dtype=np.float32))
    return torch.from_numpy(np.stack(picked, axis=0)).to(device)


def _snapshot_cloud(params: dict[str, torch.Tensor], sh_degree: int) -> GaussianCloud:
    """Detached copy of the current parameters as a GaussianCloud."""
    return GaussianCloud(
        xyz=params["xyz"].detach().clone(),
        log_scale=params["log_scale"].detach().clone(),
        quat=F.normalize(params["quat"].detach(), dim=-1).clone(),
        logit_opacity=params["logit_opacity"].detach().clone(),
        sh_dc=params["sh_dc"].detach().clone(),
        sh_rest=params["sh_rest"].detach().clone(),
        sh_degree=sh_degree,
    )


def optimize_cloud(
    cloud: GaussianCloud,
    views_by_res: dict[int, list[TargetViewData]],
    cameras_by_res: dict[int, list[Camera]],
    cfg: OptimizeConfig,
    hull_radius: float,
    device: torch.device,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
    on_stage_end: Callable[[int, GaussianCloud], None] | None = None,
    cancel_event: threading.Event | None = None,
) -> tuple[GaussianCloud, dict[str, Any]]:
    """
    Run coarse-to-fine differentiable 3DGS optimization across all target views.

    Optional hooks (all backwards compatible):
      on_progress(dict): called every 5 steps (every step if total_steps <= 40) and at each
        stage end with stage/step/loss/num_splats info.
      on_stage_end(stage_idx, cloud): called after each stage with a detached snapshot copy.
      cancel_event: checked at the start of every step; raises TrainingCancelled when set.
    """
    rng = np.random.default_rng(cfg.seed)
    torch.manual_seed(cfg.seed)

    # Pre-upload target tensors per stage resolution.
    stage_targets: dict[int, list[tuple[torch.Tensor, torch.Tensor, Camera, float]]] = {}
    for res, v_list in views_by_res.items():
        c_list = cameras_by_res[res]
        w_sum = sum(c.weight for c in c_list) or 1.0
        stage_targets[res] = [
            (
                torch.from_numpy(v.rgb).to(device),
                torch.from_numpy(v.alpha).to(device),
                c,
                c.weight / w_sum,
            )
            for v, c in zip(v_list, c_list)
        ]

    params: dict[str, torch.Tensor] = {
        "xyz": cloud.xyz.detach().clone().to(device).requires_grad_(True),
        "log_scale": cloud.log_scale.detach().clone().to(device).requires_grad_(True),
        "quat": cloud.quat.detach().clone().to(device).requires_grad_(True),
        "logit_opacity": cloud.logit_opacity.detach().clone().to(device).requires_grad_(True),
        "sh_dc": cloud.sh_dc.detach().clone().to(device).requires_grad_(True),
        "sh_rest": cloud.sh_rest.detach().clone().to(device).requires_grad_(True),
    }
    xyz_anchor = cloud.xyz.detach().clone().to(device)

    total_steps = sum(s.steps for s in cfg.stages)
    global_step = 0
    history: list[dict[str, float]] = []
    min_log_s = math.log(max(cfg.min_scale, 1e-5))
    max_log_s = math.log(max(cfg.max_scale, cfg.min_scale + 1e-4))
    max_aniso_log = math.log(max(cfg.max_anisotropy, 1.01))
    fixed_bg = torch.tensor(cfg.bg_color, dtype=torch.float32, device=device)

    for stage_idx, stage in enumerate(cfg.stages):
        targets = stage_targets[stage.resolution]
        cam_list = [t[2] for t in targets]
        lr_mul = 1.0 if stage_idx == 0 else 0.72
        optimizer = _build_optimizer(params, cfg, lr_scale_factor=lr_mul)
        mid_dirs = _sample_intermediate_dirs(cam_list, 6, rng, device)

        for local_step in range(1, stage.steps + 1):
            if cancel_event is not None and cancel_event.is_set():
                raise TrainingCancelled()
            global_step += 1
            optimizer.zero_grad(set_to_none=True)

            cur_cloud = GaussianCloud(
                xyz=params["xyz"],
                log_scale=params["log_scale"],
                quat=params["quat"],
                logit_opacity=params["logit_opacity"],
                sh_dc=params["sh_dc"],
                sh_rest=params["sh_rest"],
                sh_degree=cloud.sh_degree,
            )

            loss_recon = torch.zeros((), dtype=torch.float32, device=device)
            for tgt_rgb, tgt_alpha, cam, w_norm in targets:
                if cfg.bg_mode == "any":
                    bg = torch.from_numpy(rng.uniform(0.0, 1.0, size=3).astype(np.float32)).to(
                        device
                    )
                else:
                    bg = fixed_bg

                tgt_comp = tgt_rgb * tgt_alpha[..., None] + bg.view(1, 1, 3) * (
                    1.0 - tgt_alpha[..., None]
                )
                pred_rgb, pred_alpha = render_gaussians(cur_cloud, cam, bg)

                l1 = F.l1_loss(pred_rgb, tgt_comp)
                dssim = ssim_loss(pred_rgb, tgt_comp) if cfg.w_ssim > 0.0 else 0.0
                rgb_loss = cfg.w_l1 * l1 + cfg.w_ssim * dssim

                # Weighted foreground/background alpha loss crushes outside-silhouette bleed.
                bg_mask = (tgt_alpha < 0.05).float()
                fg_mask = 1.0 - bg_mask
                alpha_err = torch.abs(pred_alpha - tgt_alpha)
                alpha_loss = (
                    cfg.w_alpha_fg * (alpha_err * fg_mask).mean()
                    + cfg.w_alpha_bg * (alpha_err * bg_mask).mean()
                )

                loss_recon = loss_recon + w_norm * (rgb_loss + alpha_loss)

            # Structural & SH regularizers.
            ls = params["log_scale"]
            scale_over = F.relu(ls - max_log_s).pow(2).mean()
            scale_under = F.relu(min_log_s - ls).pow(2).mean()
            aniso = ls.max(dim=-1).values - ls.min(dim=-1).values
            aniso_over = F.relu(aniso - max_aniso_log).pow(2).mean()
            loss_scale = cfg.w_scale_reg * (scale_over + scale_under + 0.5 * aniso_over)

            loss_sh = cfg.w_sh_reg * params["sh_rest"].pow(2).mean()

            # Keep SH colors valid inside [0, 1] at intermediate viewing directions.
            loss_mid = torch.zeros((), dtype=torch.float32, device=device)
            if cfg.w_mid_bounds > 0.0 and cur_cloud.num_gaussians > 0:
                sub_idx = torch.randperm(cur_cloud.num_gaussians, device=device)[
                    : min(512, cur_cloud.num_gaussians)
                ]
                d_choice = mid_dirs[int(rng.integers(0, len(mid_dirs)))].view(1, 3).expand(
                    len(sub_idx), 3
                )
                _, raw_mid = eval_sh_rgb(
                    cloud.sh_degree,
                    params["sh_dc"][sub_idx],
                    params["sh_rest"][sub_idx],
                    d_choice,
                )
                loss_mid = cfg.w_mid_bounds * (
                    F.relu(raw_mid - 1.0).pow(2).mean() + F.relu(-raw_mid).pow(2).mean()
                )

            # Encourage crisp binary opacities (0 or 1) so silhouettes stay sharp without haze.
            op_sig = torch.sigmoid(params["logit_opacity"])
            loss_op = cfg.w_opacity_crisp * (op_sig * (1.0 - op_sig)).mean()

            # Gentle depth-dispersion anchor keeps the staggered 3D cloud from collapsing into 2D.
            loss_anchor = torch.zeros((), dtype=torch.float32, device=device)
            if cfg.w_depth_anchor > 0.0:
                loss_anchor = cfg.w_depth_anchor * F.mse_loss(params["xyz"], xyz_anchor)

            total_loss = (
                loss_recon + loss_scale + loss_sh + loss_mid + loss_op + loss_anchor
            )
            total_loss.backward()

            torch.nn.utils.clip_grad_norm_(list(params.values()), max_norm=5.0)
            optimizer.step()

            with torch.no_grad():
                params["log_scale"].clamp_(min=min_log_s - 0.5, max=max_log_s + 0.5)
                params["quat"].copy_(F.normalize(params["quat"], dim=-1))

            if cfg.log_every > 0 and (
                global_step % cfg.log_every == 0 or local_step == stage.steps
            ):
                entry = {
                    "step": float(global_step),
                    "res": float(stage.resolution),
                    "loss": float(total_loss.item()),
                    "recon": float(loss_recon.item()),
                    "n_splats": float(params["xyz"].shape[0]),
                }
                history.append(entry)
                print(
                    f"[step {global_step:4d}/{total_steps} | {stage.resolution}px] "
                    f"loss={entry['loss']:.4f} recon={entry['recon']:.4f} "
                    f"splats={int(entry['n_splats'])}"
                )

            if on_progress is not None and (
                total_steps <= 40 or global_step % 5 == 0 or local_step == stage.steps
            ):
                on_progress(
                    {
                        "stage": f"stage_{stage_idx + 1}",
                        "step": global_step,
                        "total_steps": total_steps,
                        "resolution": stage.resolution,
                        "loss": float(total_loss.item()),
                        "recon": float(loss_recon.item()),
                        "num_splats": int(params["xyz"].shape[0]),
                    }
                )

            # Periodic pruning of dead/far-outlier splats.
            is_final_step = stage_idx == len(cfg.stages) - 1 and local_step == stage.steps
            if (
                cfg.prune_every > 0
                and global_step % cfg.prune_every == 0
                and not is_final_step
                and params["xyz"].shape[0] > 256
            ):
                with torch.no_grad():
                    op_vals = torch.sigmoid(params["logit_opacity"])
                    rad_vals = torch.linalg.norm(params["xyz"], dim=-1)
                    keep = (op_vals >= cfg.prune_opacity_thresh) & (rad_vals <= 1.6 * hull_radius)
                    if int(keep.sum().item()) >= 128 and int(keep.sum().item()) < int(keep.numel()):
                        for k_name in list(params.keys()):
                            params[k_name] = params[k_name][keep].detach().clone().requires_grad_(True)
                        xyz_anchor = xyz_anchor[keep].detach().clone()
                        optimizer = _build_optimizer(params, cfg, lr_scale_factor=lr_mul)

        if on_stage_end is not None:
            on_stage_end(stage_idx, _snapshot_cloud(params, cloud.sh_degree))

    final_cloud = GaussianCloud(
        xyz=params["xyz"].detach().clone(),
        log_scale=params["log_scale"].detach().clone(),
        quat=F.normalize(params["quat"].detach(), dim=-1).clone(),
        logit_opacity=params["logit_opacity"].detach().clone(),
        sh_dc=params["sh_dc"].detach().clone(),
        sh_rest=params["sh_rest"].detach().clone(),
        sh_degree=cloud.sh_degree,
    )

    # Evaluate final metrics on the highest configured stage resolution.
    eval_res = cfg.stages[-1].resolution
    eval_targets = stage_targets[eval_res]
    metrics = evaluate_views(final_cloud, eval_targets)
    return final_cloud, {"history": history, "final_metrics": metrics}


@torch.no_grad()
def evaluate_views(
    cloud: GaussianCloud,
    targets: list[tuple[torch.Tensor, torch.Tensor, Camera, float]],
) -> dict[str, dict[str, float]]:
    """Compute per-view PSNR (full & foreground), SSIM, Mask-IoU, and background alpha leak."""
    device = cloud.xyz.device
    bg_zero = torch.zeros(3, dtype=torch.float32, device=device)
    out: dict[str, dict[str, float]] = {}

    for tgt_rgb, tgt_alpha, cam, _ in targets:
        pred_rgb, pred_alpha = render_gaussians(cloud, cam, bg_zero)
        tgt_comp = tgt_rgb * tgt_alpha[..., None]

        mse_full = float(F.mse_loss(pred_rgb, tgt_comp).item())
        psnr_full = 20.0 * math.log10(1.0 / max(math.sqrt(mse_full), 1e-6))

        fg_mask = tgt_alpha >= 0.5
        if bool(fg_mask.any()):
            mse_fg = float(F.mse_loss(pred_rgb[fg_mask], tgt_rgb[fg_mask]).item())
            psnr_fg = 20.0 * math.log10(1.0 / max(math.sqrt(mse_fg), 1e-6))
        else:
            psnr_fg = 0.0

        ssim_val = float((1.0 - ssim_loss(pred_rgb, tgt_comp)).item())

        pred_bin = pred_alpha >= 0.5
        tgt_bin = tgt_alpha >= 0.5
        inter = float((pred_bin & tgt_bin).sum().item())
        union = float((pred_bin | tgt_bin).sum().item())
        mask_iou = inter / max(union, 1.0)

        bg_mask = tgt_alpha < 0.05
        bg_leak = float(pred_alpha[bg_mask].mean().item()) if bool(bg_mask.any()) else 0.0

        out[cam.name] = {
            "psnr_full": round(psnr_full, 2),
            "psnr_fg": round(psnr_fg, 2),
            "ssim": round(ssim_val, 4),
            "mask_iou": round(mask_iou, 4),
            "bg_leak_mean": round(bg_leak, 4),
        }
    return out
