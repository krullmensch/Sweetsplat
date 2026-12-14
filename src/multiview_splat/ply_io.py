"""Standard binary little-endian 3DGS .ply writer, reader, and inspector."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import torch

from .sh import SH_FLIP_YZ_SIGNS, num_sh_bases
from .visual_hull import GaussianCloud


def _ply_degree_from_rest(n_rest_scalars: int) -> int:
    if n_rest_scalars % 3 != 0:
        raise ValueError(f"Invalid f_rest scalar count {n_rest_scalars}; must be divisible by 3.")
    total_bases = n_rest_scalars // 3 + 1
    deg = round(total_bases ** 0.5) - 1
    if (deg + 1) ** 2 != total_bases:
        raise ValueError(f"Unsupported total SH basis count {total_bases}.")
    return deg


def _apply_rx180_to_cloud(
    xyz: np.ndarray,
    quat: np.ndarray,
    sh_dc: np.ndarray,
    sh_rest: np.ndarray,
    sh_degree: int,
    inverse: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Exact 180-deg X-axis rotation R_x(180): (x, y, z) -> (x, -y, -z) converting between Y-up and COLMAP Y-down.
    Quaternion left-multiplication by q_x=(0,1,0,0) gives q' = (-x, w, -z, y); inverse is (x', -w', z', -y').
    """
    xyz_out = xyz.copy()
    xyz_out[:, 1] = -xyz_out[:, 1]
    xyz_out[:, 2] = -xyz_out[:, 2]

    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    if not inverse:
        q_out = np.stack([-x, w, -z, y], axis=-1)
    else:
        q_out = np.stack([x, -w, z, -y], axis=-1)
    norms = np.linalg.norm(q_out, axis=-1, keepdims=True)
    q_out = q_out / np.maximum(norms, 1e-12)

    m_total = num_sh_bases(sh_degree)
    signs = np.asarray(SH_FLIP_YZ_SIGNS[:m_total], dtype=np.float32)
    sh_dc_out = sh_dc * signs[0]
    sh_rest_out = sh_rest * signs[1:][None, :, None] if sh_rest.shape[1] > 0 else sh_rest.copy()
    return xyz_out, q_out, sh_dc_out, sh_rest_out


def save_ply(path: str | Path, cloud: GaussianCloud, coord_system: str = "colmap") -> Path:
    """Export GaussianCloud to standard Inria 3DGS binary_little_endian .ply."""
    if coord_system not in ("colmap", "yup"):
        raise ValueError(f"coord_system must be 'colmap' or 'yup', got {coord_system!r}.")

    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    c_cpu = cloud.detach().to(torch.device("cpu"))
    xyz = c_cpu.xyz.numpy().astype(np.float32, copy=False)
    log_scale = c_cpu.log_scale.numpy().astype(np.float32, copy=False)
    quat = c_cpu.quat.numpy().astype(np.float32, copy=False)
    logit_op = c_cpu.logit_opacity.numpy().astype(np.float32, copy=False)
    sh_dc = c_cpu.sh_dc.numpy().astype(np.float32, copy=False)  # (N, 1, 3)
    sh_rest = c_cpu.sh_rest.numpy().astype(np.float32, copy=False)  # (N, K_rest, 3)

    if coord_system == "colmap":
        xyz, quat, sh_dc, sh_rest = _apply_rx180_to_cloud(
            xyz, quat, sh_dc, sh_rest, c_cpu.sh_degree, inverse=False
        )

    n = int(xyz.shape[0])
    k_rest = int(sh_rest.shape[1])
    n_rest_scalars = 3 * k_rest

    # Channel-major packing: [R_1..R_k, G_1..G_k, B_1..B_k] matching Inria/SuperSplat/gsplat.
    sh_rest_flat = (
        sh_rest.transpose(0, 2, 1).reshape(n, n_rest_scalars)
        if k_rest > 0
        else np.zeros((n, 0), dtype=np.float32)
    )
    normals = np.zeros((n, 3), dtype=np.float32)

    prop_names = [
        "x", "y", "z",
        "nx", "ny", "nz",
        "f_dc_0", "f_dc_1", "f_dc_2",
        *[f"f_rest_{i}" for i in range(n_rest_scalars)],
        "opacity",
        "scale_0", "scale_1", "scale_2",
        "rot_0", "rot_1", "rot_2", "rot_3",
    ]
    header_lines = [
        "ply",
        "format binary_little_endian 1.0",
        f"element vertex {n}",
        *[f"property float {name}" for name in prop_names],
        "end_header\n",
    ]
    header_bytes = "\n".join(header_lines).encode("ascii")

    # Pack into float32 little-endian contiguous table.
    table = np.concatenate(
        [
            xyz,
            normals,
            sh_dc[:, 0, :],
            sh_rest_flat,
            logit_op[:, None],
            log_scale,
            quat,
        ],
        axis=1,
    ).astype("<f4", copy=False)

    with open(out_path, "wb") as fh:
        fh.write(header_bytes)
        fh.write(np.ascontiguousarray(table).tobytes())
    return out_path


def _parse_ply_header(raw_head: bytes) -> tuple[int, list[tuple[str, str]], int]:
    marker = b"end_header\n"
    idx = raw_head.find(marker)
    if idx < 0:
        marker = b"end_header\r\n"
        idx = raw_head.find(marker)
    if idx < 0:
        raise ValueError("PLY header missing 'end_header'.")
    header_text = raw_head[:idx].decode("ascii")
    data_offset = idx + len(marker)

    n_vertices = None
    props: list[tuple[str, str]] = []
    in_vertex = False
    for line in header_text.splitlines():
        parts = line.strip().split()
        if not parts:
            continue
        if parts[0] == "format" and (len(parts) < 2 or parts[1] != "binary_little_endian"):
            raise ValueError(f"Only binary_little_endian PLY supported, got: {line}")
        if parts[0] == "element":
            in_vertex = parts[1] == "vertex"
            if in_vertex:
                n_vertices = int(parts[2])
        elif parts[0] == "property" and in_vertex:
            props.append((parts[1], parts[2]))

    if n_vertices is None or not props:
        raise ValueError("PLY file missing vertex element or properties.")
    return n_vertices, props, data_offset


_PLY_DTYPE_MAP = {
    "float": "<f4",
    "float32": "<f4",
    "double": "<f8",
    "float64": "<f8",
    "uchar": "u1",
    "uint8": "u1",
    "int": "<i4",
    "int32": "<i4",
}


def read_ply(
    path: str | Path,
    coord_system: str = "colmap",
    device: torch.device | None = None,
) -> GaussianCloud:
    """Read standard binary_little_endian 3DGS .ply back into a GaussianCloud."""
    if coord_system not in ("colmap", "yup"):
        raise ValueError(f"coord_system must be 'colmap' or 'yup', got {coord_system!r}.")

    ply_path = Path(path)
    with open(ply_path, "rb") as fh:
        head = fh.read(65536)
        n_vertices, props, offset = _parse_ply_header(head)
        dtype = np.dtype([(name, _PLY_DTYPE_MAP[ptype]) for ptype, name in props])
        fh.seek(offset)
        arr = np.fromfile(fh, dtype=dtype, count=n_vertices)
        if len(arr) != n_vertices:
            raise ValueError(f"Expected {n_vertices} vertices, read {len(arr)}.")

    names = set(arr.dtype.names or ())
    xyz = np.stack([arr["x"], arr["y"], arr["z"]], axis=-1).astype(np.float32)
    log_scale = np.stack([arr["scale_0"], arr["scale_1"], arr["scale_2"]], axis=-1).astype(np.float32)
    quat = np.stack([arr["rot_0"], arr["rot_1"], arr["rot_2"], arr["rot_3"]], axis=-1).astype(np.float32)
    logit_op = arr["opacity"].astype(np.float32)
    sh_dc = np.stack([arr["f_dc_0"], arr["f_dc_1"], arr["f_dc_2"]], axis=-1)[:, None, :].astype(np.float32)

    rest_names = sorted(
        (n for n in names if n.startswith("f_rest_")),
        key=lambda s: int(s.split("_")[-1]),
    )
    sh_degree = _ply_degree_from_rest(len(rest_names))
    if rest_names:
        flat_rest = np.stack([arr[n] for n in rest_names], axis=-1).astype(np.float32)
        k_rest = len(rest_names) // 3
        sh_rest = flat_rest.reshape(n_vertices, 3, k_rest).transpose(0, 2, 1)
    else:
        sh_rest = np.zeros((n_vertices, 0, 3), dtype=np.float32)

    if coord_system == "colmap":
        xyz, quat, sh_dc, sh_rest = _apply_rx180_to_cloud(
            xyz, quat, sh_dc, sh_rest, sh_degree, inverse=True
        )

    dev = device or torch.device("cpu")
    return GaussianCloud(
        xyz=torch.from_numpy(np.ascontiguousarray(xyz)).to(dev),
        log_scale=torch.from_numpy(np.ascontiguousarray(log_scale)).to(dev),
        quat=torch.from_numpy(np.ascontiguousarray(quat)).to(dev),
        logit_opacity=torch.from_numpy(np.ascontiguousarray(logit_op)).to(dev),
        sh_dc=torch.from_numpy(np.ascontiguousarray(sh_dc)).to(dev),
        sh_rest=torch.from_numpy(np.ascontiguousarray(sh_rest)).to(dev),
        sh_degree=sh_degree,
    )


def inspect_ply(path: str | Path) -> dict[str, Any]:
    """Inspect .ply metadata, numerical health, opacity/scale stats, and bounding box."""
    ply_path = Path(path)
    cloud = read_ply(ply_path, coord_system="yup", device=torch.device("cpu"))
    xyz = cloud.xyz.numpy()
    scales = np.exp(cloud.log_scale.numpy())
    opacities = 1.0 / (1.0 + np.exp(-cloud.logit_opacity.numpy()))

    nan_inf = int(
        np.isnan(xyz).sum()
        + np.isinf(xyz).sum()
        + np.isnan(scales).sum()
        + np.isinf(scales).sum()
        + np.isnan(opacities).sum()
        + np.isnan(cloud.sh_dc.numpy()).sum()
        + np.isnan(cloud.sh_rest.numpy()).sum()
    )
    return {
        "path": str(ply_path),
        "file_size_mb": round(ply_path.stat().st_size / (1024 * 1024), 3),
        "num_splats": cloud.num_gaussians,
        "sh_degree": cloud.sh_degree,
        "nan_or_inf_count": nan_inf,
        "bbox_min": [round(float(v), 4) for v in xyz.min(axis=0)],
        "bbox_max": [round(float(v), 4) for v in xyz.max(axis=0)],
        "opacity_min_med_max": [
            round(float(opacities.min()), 4),
            round(float(np.median(opacities)), 4),
            round(float(opacities.max()), 4),
        ],
        "scale_min_med_max": [
            round(float(scales.min()), 5),
            round(float(np.median(scales)), 5),
            round(float(scales.max()), 5),
        ],
    }
