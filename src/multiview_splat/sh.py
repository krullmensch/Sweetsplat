"""Real Spherical Harmonics (Degrees 0..3) matching standard Inria 3DGS convention."""

from __future__ import annotations

import torch

C0 = 0.28209479177387814
C1 = 0.4886025119029199
C2 = (
    1.0925484305920792,
    -1.0925484305920792,
    0.31539156525252005,
    -1.0925484305920792,
    0.5462742152960396,
)
C3 = (
    -0.5900435899266435,
    2.890611442640554,
    -0.4570457994644658,
    0.3731763325901154,
    -0.4570457994644658,
    1.445305721320277,
    -0.5900435899266435,
)

# Exact sign multipliers for SH coefficients under 180-deg X rotation: (x, y, z) -> (x, -y, -z).
SH_FLIP_YZ_SIGNS: tuple[float, ...] = (
    1.0,  # l=0
    -1.0, -1.0, 1.0,  # l=1: y, z, x
    -1.0, 1.0, 1.0, -1.0, 1.0,  # l=2: xy, yz, 2z^2-x^2-y^2, xz, x^2-y^2
    -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0,  # l=3
)


def num_sh_bases(deg: int) -> int:
    """Return total SH basis count (deg + 1)^2."""
    if not (0 <= deg <= 3):
        raise ValueError(f"SH degree must be in 0..3, got {deg}.")
    return (deg + 1) ** 2


def eval_sh_bases(deg: int, dirs: torch.Tensor) -> torch.Tensor:
    """Evaluate real SH basis functions up to degree `deg` for unit directions (..., 3)."""
    if not (0 <= deg <= 3):
        raise ValueError(f"SH degree must be in 0..3, got {deg}.")
    x = dirs[..., 0]
    y = dirs[..., 1]
    z = dirs[..., 2]

    bases = [torch.full_like(x, C0)]
    if deg >= 1:
        bases.extend([-C1 * y, C1 * z, -C1 * x])
    if deg >= 2:
        xx, yy, zz = x * x, y * y, z * z
        xy, yz, xz = x * y, y * z, x * z
        bases.extend(
            [
                C2[0] * xy,
                C2[1] * yz,
                C2[2] * (2.0 * zz - xx - yy),
                C2[3] * xz,
                C2[4] * (xx - yy),
            ]
        )
    if deg >= 3:
        xx, yy, zz = x * x, y * y, z * z
        bases.extend(
            [
                C3[0] * y * (3.0 * xx - yy),
                C3[1] * x * y * z,
                C3[2] * y * (4.0 * zz - xx - yy),
                C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy),
                C3[4] * x * (4.0 * zz - xx - yy),
                C3[5] * z * (xx - yy),
                C3[6] * x * (xx - 3.0 * yy),
            ]
        )
    return torch.stack(bases, dim=-1)


def eval_sh_rgb(
    deg: int,
    sh_dc: torch.Tensor,
    sh_rest: torch.Tensor,
    dirs: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Evaluate 3DGS SH colors for directions `dirs` (N, 3) pointing from camera to splat.

    Args:
        sh_dc: (N, 1, 3)
        sh_rest: (N, K_rest, 3) where K_rest >= (deg + 1)^2 - 1
        dirs: (N, 3) unit vectors (normalize(xyz - cam_eye))

    Returns:
        (rgb_clamped, rgb_raw), each (N, 3).
    """
    b = eval_sh_bases(deg, dirs)  # (N, M)
    m = b.shape[-1]
    if deg == 0:
        coeffs = sh_dc
    else:
        coeffs = torch.cat([sh_dc, sh_rest[:, : m - 1, :]], dim=1)  # (N, M, 3)
    raw = 0.5 + (coeffs * b.unsqueeze(-1)).sum(dim=1)
    return raw.clamp(0.0, 1.0), raw


def solve_sh_lsq(
    dirs: torch.Tensor,
    colors: torch.Tensor,
    valid_mask: torch.Tensor,
    deg: int = 3,
    ridge: float = 1e-2,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Closed-form ridge-regularized least-squares initialization of SH coefficients per splat.

    Args:
        dirs: (N, K, 3) camera-to-splat unit directions for each view k.
        colors: (N, K, 3) target RGB colors in [0, 1].
        valid_mask: (N, K) boolean mask indicating valid target views per splat.
        deg: SH degree 0..3.
        ridge: Base L2 regularization for higher-order bands (higher order receives stronger damping).

    Returns:
        (sh_dc (N, 1, 3), sh_rest (N, M - 1, 3))
    """
    n, _, _ = dirs.shape
    m = num_sh_bases(deg)
    device = dirs.device
    dtype = dirs.dtype

    # Work in float32 on CPU if needed because small batched linear solves are fast & exact.
    work_device = torch.device("cpu") if device.type == "mps" else device
    dirs_w = dirs.to(work_device, dtype=torch.float32)
    cols_w = colors.to(work_device, dtype=torch.float32)
    mask_w = valid_mask.to(work_device, dtype=torch.float32)  # (N, K)

    basis = eval_sh_bases(deg, dirs_w)  # (N, K, M)
    bw = basis * mask_w.unsqueeze(-1)  # zero out invalid views
    target = (cols_w - 0.5) * mask_w.unsqueeze(-1)  # (N, K, 3)

    # Band-weighted ridge keeps DC unpenalized and gently damps higher degrees.
    band_weights = [0.0]
    if deg >= 1:
        band_weights.extend([0.25 * ridge] * 3)
    if deg >= 2:
        band_weights.extend([1.0 * ridge] * 5)
    if deg >= 3:
        band_weights.extend([2.0 * ridge] * 7)
    reg_diag = torch.tensor(band_weights, device=work_device, dtype=torch.float32)
    # Small jitter on diagonal guarantees invertibility even for 1 valid view.
    reg_diag = reg_diag + 1e-6

    btb = torch.einsum("nkm,nkl->nml", bw, bw)
    btb = btb + torch.diag(reg_diag).unsqueeze(0)
    bty = torch.einsum("nkm,nkc->nmc", bw, target)

    coeffs = torch.linalg.solve(btb, bty)  # (N, M, 3)
    coeffs = coeffs.to(device=device, dtype=dtype)
    sh_dc = coeffs[:, :1, :].contiguous()
    sh_rest = coeffs[:, 1:, :].contiguous()
    return sh_dc, sh_rest
