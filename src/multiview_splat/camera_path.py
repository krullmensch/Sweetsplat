"""Orbit camera-path math for video rendering (mirrors the studio's `cameraPath.ts` 1:1)."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Iterable, Literal, NamedTuple

Easing = Literal["spline", "ease_in_out", "ease_in", "ease_out", "linear"]
Interpolation = Literal["catmull_rom", "linear"]

EASINGS: tuple[str, ...] = ("spline", "ease_in_out", "ease_in", "ease_out", "linear")
INTERPOLATIONS: tuple[str, ...] = ("catmull_rom", "linear")

PITCH_RANGE = (-89.5, 89.5)
DISTANCE_RANGE = (0.3, 20.0)
FOV_RANGE = (10.0, 110.0)
DEFAULT_POSE = (0.0, 0.0, 2.4, 48.0)
_FULL_SWEEP_DEG = 10.0  # |yaw sweep| above this is treated as an intended rotation, not a wobble
_MIN_CLOSING_STEP_DEG = 0.001


class OrbitPose(NamedTuple):
    yaw_deg: float
    pitch_deg: float
    distance: float
    fov_deg: float


@dataclass(frozen=True)
class Keyframe:
    time_sec: float
    yaw_deg: float
    pitch_deg: float = 0.0
    distance: float = 2.4
    fov_deg: float = 48.0
    hold_sec: float = 0.0
    easing: str = "spline"
    label: str | None = None

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Keyframe":
        return cls(
            time_sec=float(raw["time_sec"]),
            yaw_deg=float(raw.get("yaw_deg", 0.0)),
            pitch_deg=float(raw.get("pitch_deg", 0.0)),
            distance=float(raw.get("distance", 2.4)),
            fov_deg=float(raw.get("fov_deg", 48.0)),
            hold_sec=float(raw.get("hold_sec", 0.0) or 0.0),
            easing=str(raw.get("easing", "spline") or "spline"),
            label=raw.get("label"),
        )


@dataclass
class _UnwrappedPoint:
    time_sec: float
    hold_sec: float
    yaw: float
    pitch: float
    distance: float
    fov: float
    easing: str
    is_closing: bool = False


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v


def wrap360(deg: float) -> float:
    """Wrap an angle into [0, 360)."""
    r = math.fmod(deg, 360.0)
    if r < 0.0:
        r += 360.0
    return 0.0 if r >= 360.0 else r


def angle_delta(a: float, b: float) -> float:
    """Shortest signed rotation from `a` to `b`, in (-180, 180]."""
    d = math.fmod(b - a, 360.0)
    if d < 0.0:
        d += 360.0
    if d > 180.0:
        d -= 360.0
    return d


def _closing_yaw(first_yaw: float, last_yaw: float) -> float:
    sweep = last_yaw - first_yaw
    if abs(sweep) > _FULL_SWEEP_DEG:
        direction = 1.0 if sweep > 0 else -1.0
        # distance to the next value congruent to first_yaw (mod 360) in the sweep direction
        step = math.fmod((first_yaw - last_yaw) * direction, 360.0)
        if step < 0.0:
            step += 360.0
        if step < _MIN_CLOSING_STEP_DEG:
            step += 360.0
        return last_yaw + direction * step
    return last_yaw + angle_delta(last_yaw, first_yaw)


def unwrap_keyframes(
    keyframes: Iterable[Keyframe], loop: bool, duration_sec: float
) -> tuple[list[_UnwrappedPoint], float]:
    """
    Sort keyframes, unwrap yaw to a continuous angle and (when looping) append a closing point.

    Returns `(points, loop_yaw_step)`; the step is the yaw the closing point adds to `points[0]`
    (0.0 when no closing point exists).
    """
    sorted_kf = sorted(keyframes, key=lambda k: k.time_sec)
    if not sorted_kf:
        return [], 0.0
    explicit_unwrapped = any(k.yaw_deg < 0.0 or k.yaw_deg >= 360.0 for k in sorted_kf)
    pts: list[_UnwrappedPoint] = []
    prev_yaw = sorted_kf[0].yaw_deg
    for idx, k in enumerate(sorted_kf):
        if explicit_unwrapped or idx == 0:
            yaw = k.yaw_deg
        else:
            yaw = prev_yaw + angle_delta(prev_yaw, k.yaw_deg)
        prev_yaw = yaw
        pts.append(
            _UnwrappedPoint(
                time_sec=k.time_sec,
                hold_sec=max(0.0, k.hold_sec),
                yaw=yaw,
                pitch=k.pitch_deg,
                distance=k.distance,
                fov=k.fov_deg,
                easing=k.easing,
            )
        )
    loop_yaw_step = 0.0
    if loop and duration_sec > pts[-1].time_sec:
        closing_yaw = _closing_yaw(pts[0].yaw, pts[-1].yaw)
        loop_yaw_step = closing_yaw - pts[0].yaw
        pts.append(
            _UnwrappedPoint(
                time_sec=duration_sec,
                hold_sec=0.0,
                yaw=closing_yaw,
                pitch=pts[0].pitch,
                distance=pts[0].distance,
                fov=pts[0].fov,
                easing=pts[-1].easing,
                is_closing=True,
            )
        )
    return pts, loop_yaw_step


def _ease(name: str, u: float, hold_involved: bool) -> float:
    if name == "ease_in":
        return u**3
    if name == "ease_out":
        return 1.0 - (1.0 - u) ** 3
    if name == "ease_in_out" or (name == "spline" and hold_involved):
        return 4.0 * u**3 if u < 0.5 else 1.0 - ((-2.0 * u + 2.0) ** 3) / 2.0
    return u  # "linear", and "spline" without holds


def _catmull(p0: float, p1: float, p2: float, p3: float, s: float) -> float:
    return 0.5 * (
        (2.0 * p1)
        + (-p0 + p2) * s
        + (2.0 * p0 - 5.0 * p1 + 4.0 * p2 - p3) * s * s
        + (-p0 + 3.0 * p1 - 3.0 * p2 + p3) * s * s * s
    )


def _pose(yaw: float, pitch: float, distance: float, fov: float) -> OrbitPose:
    return OrbitPose(
        wrap360(yaw),
        _clamp(pitch, *PITCH_RANGE),
        _clamp(distance, *DISTANCE_RANGE),
        _clamp(fov, *FOV_RANGE),
    )


def evaluate_camera_path(
    keyframes: Iterable[Keyframe],
    t_sec: float,
    duration_sec: float,
    interpolation: str = "catmull_rom",
    loop: bool = True,
) -> OrbitPose:
    """Orbit pose `(yaw_deg, pitch_deg, distance, fov_deg)` of the path at time `t_sec`."""
    pts, loop_yaw_step = unwrap_keyframes(keyframes, loop, duration_sec)
    if not pts:
        return OrbitPose(*DEFAULT_POSE)
    if len(pts) == 1:
        return _pose(pts[0].yaw, pts[0].pitch, pts[0].distance, pts[0].fov)

    n = len(pts)
    t = _clamp(t_sec, pts[0].time_sec, pts[-1].time_sec)
    i = 0
    while i + 1 < n - 1 and pts[i + 1].time_sec <= t:
        i += 1
    a, b = pts[i], pts[i + 1]

    t_move_start = min(a.time_sec + max(0.0, a.hold_sec), b.time_sec)
    if t <= t_move_start or b.time_sec <= t_move_start:
        return _pose(a.yaw, a.pitch, a.distance, a.fov)

    u = _clamp((t - t_move_start) / (b.time_sec - t_move_start), 0.0, 1.0)
    s = _ease(a.easing, u, a.hold_sec > 0.0 or b.hold_sec > 0.0)

    p1 = (a.yaw, a.pitch, a.distance, a.fov)
    p2 = (b.yaw, b.pitch, b.distance, b.fov)
    if interpolation == "linear":
        ch = [v1 + (v2 - v1) * s for v1, v2 in zip(p1, p2)]
        return _pose(*ch)

    cyclic = loop and pts[-1].is_closing and n >= 3
    if cyclic:
        m = n - 1  # distinct points are pts[0..m-1]; pts[m] is the virtual closing point
        if i == 0:
            q = pts[m - 1]
            p0 = (q.yaw - loop_yaw_step, q.pitch, q.distance, q.fov)
        else:
            q = pts[i - 1]
            p0 = (q.yaw, q.pitch, q.distance, q.fov)
        if i == n - 2:
            q = pts[1]
            p3 = (q.yaw + loop_yaw_step, q.pitch, q.distance, q.fov)
        else:
            q = pts[i + 2]
            p3 = (q.yaw, q.pitch, q.distance, q.fov)
    else:
        q0, q3 = pts[max(0, i - 1)], pts[min(n - 1, i + 2)]
        p0 = (q0.yaw, q0.pitch, q0.distance, q0.fov)
        p3 = (q3.yaw, q3.pitch, q3.distance, q3.fov)
    ch = [_catmull(c0, c1, c2, c3, s) for c0, c1, c2, c3 in zip(p0, p1, p2, p3)]
    return _pose(*ch)


def sample_camera_path(
    keyframes: Iterable[Keyframe],
    duration_sec: float,
    fps: float,
    interpolation: str = "catmull_rom",
    loop: bool = True,
) -> list[dict[str, float]]:
    """Per-frame poses. Looping paths exclude the closing frame (it equals frame 0)."""
    kfs = list(keyframes)
    total_frames = max(2, math.floor(duration_sec * fps + 0.5))  # JS Math.round semantics (half up)
    frames: list[dict[str, float]] = []
    for k in range(total_frames):
        t_k = (k / total_frames) * duration_sec if loop else (k / (total_frames - 1)) * duration_sec
        pose = evaluate_camera_path(kfs, t_k, duration_sec, interpolation, loop)
        frames.append(
            {
                "yaw_deg": pose.yaw_deg,
                "pitch_deg": pose.pitch_deg,
                "distance": pose.distance,
                "fov_deg": pose.fov_deg,
            }
        )
    return frames
