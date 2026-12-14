import { angleDelta, wrap360, type OrbitPose } from "./cameraMath";

/**
 * Keyframed orbit camera path, mirrored 1:1 from the backend `camera_path.py`
 * so the browser preview and the rendered video show the same motion.
 * Pure module: no studio / DOM imports.
 */

export type KeyframeEasing = "spline" | "ease_in_out" | "ease_in" | "ease_out" | "linear";
export type PathInterpolation = "catmull_rom" | "linear";

export interface Keyframe {
  id: string;
  time_sec: number;
  hold_sec: number;
  yaw_deg: number;
  pitch_deg: number;
  distance: number;
  fov_deg: number;
  easing: KeyframeEasing;
  label?: string;
}

export const DEFAULT_PATH_POSE: OrbitPose = { yaw_deg: 0, pitch_deg: 0, distance: 2.4, fov_deg: 48 };

interface PathPoint {
  t: number;
  hold: number;
  easing: KeyframeEasing;
  yaw: number;
  pitch: number;
  dist: number;
  fov: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function finalize(yaw: number, pitch: number, dist: number, fov: number): OrbitPose {
  return {
    yaw_deg: wrap360(yaw),
    pitch_deg: clamp(pitch, -89.5, 89.5),
    distance: clamp(dist, 0.3, 20),
    fov_deg: clamp(fov, 10, 110),
  };
}

function poseOf(p: PathPoint): OrbitPose {
  return finalize(p.yaw, p.pitch, p.dist, p.fov);
}

function easeInOutCubic(u: number): number {
  return u < 0.5 ? 4 * u * u * u : 1 - Math.pow(-2 * u + 2, 3) / 2;
}

function applyEasing(easing: KeyframeEasing, u: number, a: PathPoint, b: PathPoint): number {
  switch (easing) {
    case "linear":
      return u;
    case "ease_in":
      return u * u * u;
    case "ease_out":
      return 1 - Math.pow(1 - u, 3);
    case "ease_in_out":
      return easeInOutCubic(u);
    case "spline":
    default:
      return a.hold > 0 || b.hold > 0 ? easeInOutCubic(u) : u;
  }
}

function catmullRom(p0: number, p1: number, p2: number, p3: number, s: number): number {
  const s2 = s * s;
  const s3 = s2 * s;
  return 0.5 * (2 * p1 + (-p0 + p2) * s + (2 * p0 - 5 * p1 + 4 * p2 - p3) * s2 + (-p0 + 3 * p1 - 3 * p2 + p3) * s3);
}

interface PreparedPath {
  pts: PathPoint[];
  /** Index count of real keyframes (pts may carry one extra closing point). */
  real: number;
  closed: boolean;
  loopYawStep: number;
}

function prepare(keyframes: readonly Keyframe[], durationSec: number, loop: boolean): PreparedPath {
  const sorted = [...keyframes].sort((a, b) => a.time_sec - b.time_sec);
  const pts: PathPoint[] = sorted.map((k) => ({
    t: k.time_sec,
    hold: k.hold_sec,
    easing: k.easing,
    yaw: k.yaw_deg,
    pitch: k.pitch_deg,
    dist: k.distance,
    fov: k.fov_deg,
  }));

  // Yaw unwrap: explicit raw yaws (outside [0, 360)) are kept verbatim.
  const explicit = pts.some((p) => p.yaw < 0 || p.yaw >= 360);
  if (!explicit) {
    for (let i = 1; i < pts.length; i++) pts[i].yaw = pts[i - 1].yaw + angleDelta(pts[i - 1].yaw, pts[i].yaw);
  }

  const real = pts.length;
  let closed = false;
  let loopYawStep = 0;
  if (loop && real >= 2 && durationSec > pts[real - 1].t) {
    const first = pts[0];
    const last = pts[real - 1];
    const sweep = last.yaw - first.yaw;
    let closingYaw: number;
    if (Math.abs(sweep) > 10) {
      // Advance in the sweep direction to the next yaw congruent to the first one.
      // A last yaw that is already congruent (e.g. 0 → 360) gets one more full turn,
      // exactly like `_closing_yaw` in camera_path.py.
      const dir = sweep > 0 ? 1 : -1;
      let step = ((first.yaw - last.yaw) * dir) % 360;
      if (step < 0) step += 360;
      if (step < 0.001) step += 360;
      closingYaw = last.yaw + dir * step;
    } else {
      closingYaw = last.yaw + angleDelta(last.yaw, first.yaw);
    }
    pts.push({ ...first, t: durationSec, hold: 0, easing: last.easing, yaw: closingYaw });
    loopYawStep = closingYaw - first.yaw;
    closed = true;
  }
  return { pts, real, closed, loopYawStep };
}

function evaluatePrepared(path: PreparedPath, tSec: number, interpolation: PathInterpolation): OrbitPose {
  const { pts, real, closed, loopYawStep } = path;
  const n = pts.length;
  // Clamp (not early-return) so a hold on the last segment wins at t = end, like camera_path.py.
  tSec = clamp(tSec, pts[0].t, pts[n - 1].t);

  let i = 0;
  while (i < n - 2 && pts[i + 1].t <= tSec) i++;
  const a = pts[i];
  const b = pts[i + 1];

  // Hold / dwell at the start of the segment.
  const tMoveStart = Math.min(a.t + Math.max(0, a.hold), b.t);
  if (tSec <= tMoveStart || b.t <= tMoveStart) return poseOf(a);

  const u = (tSec - tMoveStart) / (b.t - tMoveStart);
  const s = applyEasing(a.easing, clamp(u, 0, 1), a, b);

  if (interpolation === "linear") {
    const lerp = (x: number, y: number) => x + (y - x) * s;
    return finalize(lerp(a.yaw, b.yaw), lerp(a.pitch, b.pitch), lerp(a.dist, b.dist), lerp(a.fov, b.fov));
  }

  // Catmull-Rom neighbours: cyclic (yaw shifted by loopYawStep) for a closed loop, clamped otherwise.
  let p0: PathPoint;
  if (i > 0) p0 = pts[i - 1];
  else if (closed) p0 = { ...pts[real - 1], yaw: pts[real - 1].yaw - loopYawStep };
  else p0 = a;
  let p3: PathPoint;
  if (i + 2 < n) p3 = pts[i + 2];
  else if (closed) p3 = { ...pts[1], yaw: pts[1].yaw + loopYawStep };
  else p3 = b;

  return finalize(
    catmullRom(p0.yaw, a.yaw, b.yaw, p3.yaw, s),
    catmullRom(p0.pitch, a.pitch, b.pitch, p3.pitch, s),
    catmullRom(p0.dist, a.dist, b.dist, p3.dist, s),
    catmullRom(p0.fov, a.fov, b.fov, p3.fov, s),
  );
}

export function evaluateCameraPath(
  keyframes: readonly Keyframe[],
  tSec: number,
  durationSec: number,
  interpolation: PathInterpolation,
  loop: boolean,
): OrbitPose {
  if (!keyframes.length) return { ...DEFAULT_PATH_POSE };
  if (keyframes.length === 1) {
    const k = keyframes[0];
    return finalize(k.yaw_deg, k.pitch_deg, k.distance, k.fov_deg);
  }
  return evaluatePrepared(prepare(keyframes, durationSec, loop), tSec, interpolation);
}

/** `steps + 1` evenly spaced poses over [0, durationSec] (inclusive), for drawing the path. */
export function sampleCameraPath(
  keyframes: readonly Keyframe[],
  durationSec: number,
  steps: number,
  interpolation: PathInterpolation,
  loop: boolean,
): OrbitPose[] {
  const count = Math.max(1, Math.floor(steps));
  if (keyframes.length < 2) return keyframes.length ? [evaluateCameraPath(keyframes, 0, durationSec, interpolation, loop)] : [];
  const path = prepare(keyframes, durationSec, loop);
  const out: OrbitPose[] = [];
  for (let s = 0; s <= count; s++) out.push(evaluatePrepared(path, (durationSec * s) / count, interpolation));
  return out;
}

// ------------------------------------------------------------------ presets

export type PresetKind = "tour" | "turntable" | "pendulum" | "spiral";

export const PRESETS: { value: PresetKind; label: string; hint: string }[] = [
  { value: "tour", label: "Sweet-Spots-Tour", hint: "fährt alle Ansichten ab, kurzer Halt" },
  { value: "turntable", label: "360° Turntable", hint: "gleichmäßige Umrundung" },
  { value: "pendulum", label: "Pendel / Reveal", hint: "±45° um die aktuelle Pose" },
  { value: "spiral", label: "Spiral-Anflug", hint: "zoomt in 180°-Bogen heran" },
];

export interface PresetView extends OrbitPose {
  name: string;
  visible: boolean;
}

export interface PresetResult {
  keyframes: Keyframe[];
  interpolation: PathInterpolation;
  loop: boolean;
}

let kfCounter = 0;
export function newKeyframeId(): string {
  return `k${Date.now().toString(36)}${(kfCounter++).toString(36)}`;
}

function r(v: number, d = 3): number {
  const k = 10 ** d;
  return Math.round(v * k) / k;
}

function kf(time: number, pose: OrbitPose, extra: Partial<Keyframe> = {}): Keyframe {
  return {
    id: newKeyframeId(),
    time_sec: r(time),
    hold_sec: 0,
    yaw_deg: r(wrap360(pose.yaw_deg), 2),
    pitch_deg: r(clamp(pose.pitch_deg, -89.5, 89.5), 2),
    distance: r(clamp(pose.distance, 0.3, 20)),
    fov_deg: r(clamp(pose.fov_deg, 10, 110), 2),
    easing: "spline",
    ...extra,
  };
}

export function generatePreset(
  kind: PresetKind,
  ctx: { views: readonly PresetView[]; pose: OrbitPose; durationSec: number },
): PresetResult {
  const D = Math.max(0.5, ctx.durationSec);
  const p = ctx.pose;

  if (kind === "tour") {
    let stops: { pose: OrbitPose; label?: string }[] = ctx.views
      .filter((v) => v.visible)
      .map((v) => ({ pose: { yaw_deg: wrap360(v.yaw_deg), pitch_deg: v.pitch_deg, distance: v.distance, fov_deg: v.fov_deg }, label: v.name }))
      .sort((a, b) => a.pose.yaw_deg - b.pose.yaw_deg);
    if (stops.length < 2) {
      stops = [0, 120, 240].map((o) => ({ pose: { ...p, yaw_deg: wrap360(p.yaw_deg + o) } }));
    }
    // Start right after the largest yaw gap so the loop closes across it and every
    // inner step is < 180° (sequential unwrap then always moves forward).
    let gapIdx = 0;
    let gapMax = -1;
    for (let i = 0; i < stops.length; i++) {
      const cur = stops[i].pose.yaw_deg;
      const next = stops[(i + 1) % stops.length].pose.yaw_deg;
      const gap = wrap360(next - cur) || 360;
      if (gap > gapMax) {
        gapMax = gap;
        gapIdx = i;
      }
    }
    const ordered = [...stops.slice(gapIdx + 1), ...stops.slice(0, gapIdx + 1)];
    const step = D / ordered.length;
    const hold = Math.min(0.7, step * 0.4);
    return {
      keyframes: ordered.map((s, i) => kf(i * step, s.pose, { hold_sec: r(hold), label: s.label })),
      interpolation: "catmull_rom",
      loop: true,
    };
  }

  if (kind === "turntable") {
    return {
      keyframes: [0, 120, 240].map((o, i) => kf((i * D) / 3, { ...p, yaw_deg: p.yaw_deg + o }, { easing: "linear" })),
      interpolation: "linear",
      loop: true,
    };
  }

  if (kind === "pendulum") {
    // Boomerang that ends where it starts: seamless when played in a loop, no 360° closing sweep.
    const at = (o: number) => ({ ...p, yaw_deg: p.yaw_deg + o });
    const hold = Math.min(0.8, D * 0.1);
    return {
      keyframes: [
        kf(0, at(-45)),
        kf(D * 0.25, at(0), { hold_sec: r(hold) }),
        kf(D * 0.5, at(45)),
        kf(D * 0.75, at(0), { hold_sec: r(hold) }),
        kf(D, at(-45)),
      ],
      interpolation: "catmull_rom",
      loop: false,
    };
  }

  // spiral: high and far, orbiting 180° down onto the target pose.
  const pitchHi = clamp(p.pitch_deg + 22, -89.5, 89.5);
  return {
    keyframes: [
      kf(0, { ...p, yaw_deg: p.yaw_deg - 180, pitch_deg: pitchHi, distance: p.distance * 1.45 }),
      kf(D * 0.45, {
        ...p,
        yaw_deg: p.yaw_deg - 90,
        pitch_deg: (pitchHi + p.pitch_deg) / 2,
        distance: p.distance * 1.2,
      }, { easing: "ease_out" }),
      kf(D * 0.9, p, { hold_sec: r(D * 0.1) }),
    ],
    interpolation: "catmull_rom",
    loop: false,
  };
}
