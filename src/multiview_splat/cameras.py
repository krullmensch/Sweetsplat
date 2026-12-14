"""Camera rig presets and projection math in right-handed Y-up world space."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import CameraConfig, ViewConfig


@dataclass
class Camera:
    """Pinhole camera with right-handed world-to-camera rotation (rows: right, down, forward)."""

    name: str
    yaw_deg: float
    pitch_deg: float
    distance: float
    fov_deg: float
    width: int
    height: int
    near: float
    far: float
    eye: np.ndarray  # (3,) float64
    R_w2c: np.ndarray  # (3, 3) float64, det = +1
    fx: float
    fy: float
    cx: float
    cy: float
    weight: float = 1.0


def _normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n < 1e-12:
        raise ValueError("Cannot normalize zero-length vector.")
    return v / n


def make_orbit_camera(
    name: str,
    yaw_deg: float,
    pitch_deg: float,
    distance: float,
    fov_deg: float,
    width: int,
    height: int,
    near: float = 0.1,
    far: float = 20.0,
    target: tuple[float, float, float] = (0.0, 0.0, 0.0),
    weight: float = 1.0,
) -> Camera:
    """Construct an orbit camera looking at target from (yaw_deg, pitch_deg, distance)."""
    yaw = math.radians(yaw_deg)
    pitch = math.radians(pitch_deg)
    tgt = np.asarray(target, dtype=np.float64)

    dir_vec = np.array(
        [
            math.cos(pitch) * math.sin(yaw),
            math.sin(pitch),
            math.cos(pitch) * math.cos(yaw),
        ],
        dtype=np.float64,
    )
    eye = tgt + float(distance) * dir_vec
    forward = _normalize(tgt - eye)

    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float64)
    if abs(float(np.dot(forward, world_up))) > 0.999:
        # Smooth fallback at top/bottom poles (+Y / -Y).
        world_up = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    right = _normalize(np.cross(forward, world_up))
    down = _normalize(np.cross(forward, right))
    R_w2c = np.stack([right, down, forward], axis=0)

    fy = float(height) / (2.0 * math.tan(math.radians(fov_deg) * 0.5))
    fx = fy
    cx = float(width) * 0.5
    cy = float(height) * 0.5

    return Camera(
        name=name,
        yaw_deg=float(yaw_deg),
        pitch_deg=float(pitch_deg),
        distance=float(distance),
        fov_deg=float(fov_deg),
        width=int(width),
        height=int(height),
        near=float(near),
        far=float(far),
        eye=eye,
        R_w2c=R_w2c,
        fx=fx,
        fy=fy,
        cx=cx,
        cy=cy,
        weight=float(weight),
    )


def build_cameras(views: list[ViewConfig], cam_cfg: CameraConfig, resolution: int) -> list[Camera]:
    """Generate target cameras according to preset and per-view overrides."""
    n = len(views)
    preset = cam_cfg.preset
    defaults: list[tuple[float, float]] = []

    if preset == "azimuth":
        step = 360.0 / n
        defaults = [(cam_cfg.yaw_offset_deg + k * step, cam_cfg.pitch_deg) for k in range(n)]
    elif preset == "orthogonal":
        if n == 2:
            defaults = [(0.0, 0.0), (90.0, 0.0)]
        elif n == 3:
            defaults = [(0.0, 0.0), (90.0, 0.0), (0.0, 89.5)]
        else:
            raise ValueError("orthogonal preset only supports 2 or 3 views.")
    elif preset == "sweetspot":
        defaults = [(cam_cfg.yaw_offset_deg, cam_cfg.pitch_deg)]
    elif preset == "custom":
        defaults = [
            (
                float(v.yaw_deg if v.yaw_deg is not None else 0.0),
                float(v.pitch_deg if v.pitch_deg is not None else 0.0),
            )
            for v in views
        ]
    else:
        raise ValueError(f"Unknown camera preset: {preset}")

    cameras: list[Camera] = []
    for k, view in enumerate(views):
        dyaw, dpitch = defaults[k]
        yaw = float(view.yaw_deg) if view.yaw_deg is not None else dyaw
        pitch = float(view.pitch_deg) if view.pitch_deg is not None else dpitch
        dist = float(view.distance) if view.distance is not None else cam_cfg.distance
        fov = float(view.fov_deg) if view.fov_deg is not None else cam_cfg.fov_deg
        name = view.name or f"view_{k}"
        cameras.append(
            make_orbit_camera(
                name=name,
                yaw_deg=yaw,
                pitch_deg=pitch,
                distance=dist,
                fov_deg=fov,
                width=resolution,
                height=resolution,
                near=cam_cfg.near,
                far=cam_cfg.far,
                weight=view.weight,
            )
        )
    return cameras


def cameras_to_json(cameras: list[Camera], coord_system: str = "colmap") -> list[dict[str, Any]]:
    """Serialize camera poses in both Y-up and exported PLY coordinate frames."""
    flip = np.diag([1.0, -1.0, -1.0]) if coord_system == "colmap" else np.eye(3)
    out: list[dict[str, Any]] = []
    for c in cameras:
        eye_out = flip @ c.eye
        R_out = c.R_w2c @ flip  # because flip^-1 = flip and p_out = flip @ p_yup
        out.append(
            {
                "name": c.name,
                "yaw_deg": c.yaw_deg,
                "pitch_deg": c.pitch_deg,
                "distance": c.distance,
                "fov_deg": c.fov_deg,
                "width": c.width,
                "height": c.height,
                "fx": c.fx,
                "fy": c.fy,
                "cx": c.cx,
                "cy": c.cy,
                "weight": c.weight,
                "coord_system": coord_system,
                "eye": [float(v) for v in eye_out],
                "R_w2c": [[float(v) for v in row] for row in R_out],
            }
        )
    return out
