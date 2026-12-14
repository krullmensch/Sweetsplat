import * as THREE from "three";

/**
 * Orbit camera math mirrored 1:1 from `multiview_splat/cameras.py`.
 * Right-handed, Y-up world: +X right, +Y up, +Z toward the viewer at yaw = 0°.
 */

export interface OrbitPose {
  yaw_deg: number;
  pitch_deg: number;
  distance: number;
  fov_deg: number;
}

const DEG = Math.PI / 180;

/** Direction from target to eye (unit vector) for yaw/pitch in degrees. */
export function orbitDirection(yawDeg: number, pitchDeg: number): THREE.Vector3 {
  const yaw = yawDeg * DEG;
  const pitch = pitchDeg * DEG;
  return new THREE.Vector3(
    Math.cos(pitch) * Math.sin(yaw),
    Math.sin(pitch),
    Math.cos(pitch) * Math.cos(yaw),
  );
}

/** eye = d * [cos(p) sin(y), sin(p), cos(p) cos(y)] looking at (0, 0, 0). */
export function orbitEye(yawDeg: number, pitchDeg: number, distance: number): THREE.Vector3 {
  return orbitDirection(yawDeg, pitchDeg).multiplyScalar(distance);
}

/** Inverse mapping from a camera position looking at the origin. */
export function poseFromPosition(pos: THREE.Vector3, fovDeg: number): OrbitPose {
  const distance = pos.length();
  if (distance < 1e-9) return { yaw_deg: 0, pitch_deg: 0, distance: 0, fov_deg: fovDeg };
  const s = Math.min(1, Math.max(-1, pos.y / distance));
  const pitch = Math.asin(s) / DEG;
  const yaw = ((Math.atan2(pos.x, pos.z) / DEG) % 360 + 360) % 360;
  return { yaw_deg: yaw, pitch_deg: pitch, distance, fov_deg: fovDeg };
}

/**
 * Camera basis identical to `make_orbit_camera`: forward = normalize(target - eye),
 * world_up = +Y with (0, 0, -1) fallback at the poles, right = forward × up,
 * down = forward × right. Returned `up` is -down (OpenGL convention).
 */
export function orbitBasis(eye: THREE.Vector3): {
  forward: THREE.Vector3;
  right: THREE.Vector3;
  up: THREE.Vector3;
} {
  const forward = eye.clone().multiplyScalar(-1).normalize();
  let worldUp = new THREE.Vector3(0, 1, 0);
  if (Math.abs(forward.dot(worldUp)) > 0.999) worldUp = new THREE.Vector3(0, 0, -1);
  const right = new THREE.Vector3().crossVectors(forward, worldUp).normalize();
  const down = new THREE.Vector3().crossVectors(forward, right).normalize();
  return { forward, right, up: down.multiplyScalar(-1) };
}

/** Shortest signed angular delta from a to b in degrees, range (-180, 180]. */
export function angleDelta(a: number, b: number): number {
  let d = ((b - a) % 360 + 540) % 360 - 180;
  if (d === -180) d = 180;
  return d;
}

export function wrap360(v: number): number {
  return ((v % 360) + 360) % 360;
}
