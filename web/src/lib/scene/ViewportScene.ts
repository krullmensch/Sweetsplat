import * as THREE from "three";
import { OrbitControls } from "three/examples/jsm/controls/OrbitControls.js";
import { SparkRenderer, SplatMesh, SplatFileType } from "@sparkjsdev/spark";
import { ViewportGizmo } from "three-viewport-gizmo";
import { angleDelta, orbitBasis, orbitEye, poseFromPosition, wrap360, type OrbitPose } from "./cameraMath";

export const VIEWPORT_BG = 0x050507;
export const GROUND_Y = -0.82;
export const BOUNDS_RADIUS = 0.85;

export interface SceneView extends OrbitPose {
  id: string;
  url: string;
  visible: boolean;
}

export interface SplatLoadResult {
  numSplats: number;
}

interface ViewEntry {
  view: SceneView;
  group: THREE.Group;
  frustum: THREE.LineSegments;
  frustumMat: THREE.LineBasicMaterial;
  card: THREE.Mesh;
  cardMat: THREE.MeshBasicMaterial;
  texture: THREE.Texture | null;
  aspect: number;
}

interface Flight {
  from: OrbitPose;
  to: OrbitPose;
  start: number | null;
  duration: number;
}

export interface ViewportCallbacks {
  onCameraChange?: (pose: OrbitPose) => void;
  onHoverView?: (id: string | null) => void;
  onSelectView?: (id: string) => void;
  /** A camera-path keyframe marker was clicked. */
  onSelectKeyframe?: (id: string) => void;
  /** The user started an orbit drag / wheel zoom (used to pause path playback). */
  onUserInteract?: () => void;
}

export interface PathKeyframeMarker {
  id: string;
  pose: OrbitPose;
  active: boolean;
}

interface MarkerEntry {
  mesh: THREE.Mesh;
  pose: OrbitPose;
  active: boolean;
}

const FRUSTUM_COLOR = new THREE.Color(0x71717a);
const FRUSTUM_ACTIVE = new THREE.Color(0xfafafa);
const FRUSTUM_HOVER = new THREE.Color(0xd4d4d8);

function easeInOutCubic(t: number): number {
  return t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2;
}

export class ViewportScene {
  readonly renderer: THREE.WebGLRenderer;
  readonly scene = new THREE.Scene();
  readonly camera: THREE.PerspectiveCamera;
  readonly controls: OrbitControls;
  readonly gizmo: ViewportGizmo;

  private readonly container: HTMLElement;
  private readonly spark: SparkRenderer;
  private readonly callbacks: ViewportCallbacks;
  private readonly resizeObserver: ResizeObserver;
  private readonly raycaster = new THREE.Raycaster();
  private readonly pointer = new THREE.Vector2();
  private downAt: { x: number; y: number } | null = null;

  private readonly gridGroup = new THREE.Group();
  private readonly boundsGroup = new THREE.Group();
  private readonly viewsGroup = new THREE.Group();
  private readonly views = new Map<string, ViewEntry>();
  private readonly textureLoader = new THREE.TextureLoader();

  private splat: SplatMesh | null = null;
  private splatGeneration = 0;

  private flight: Flight | null = null;
  private activeId: string | null = null;
  private hoverId: string | null = null;
  private cardsVisible = true;
  private frustumsVisible = true;
  private lastPoseKey = "";
  private disposed = false;

  // camera path overlay
  private readonly pathGroup = new THREE.Group();
  private readonly pathMat = new THREE.LineBasicMaterial({ color: 0xa1a1aa, transparent: true, opacity: 0.55, depthWrite: false });
  private readonly markerGeo = new THREE.OctahedronGeometry(1, 0);
  private readonly markerMat = new THREE.MeshBasicMaterial({ color: 0xa1a1aa, transparent: true, opacity: 0.85, depthWrite: false, toneMapped: false });
  private readonly markerActiveMat = new THREE.MeshBasicMaterial({ color: 0xffffff, depthWrite: false, toneMapped: false });
  private pathLine: THREE.Line | null = null;
  private readonly markers = new Map<string, MarkerEntry>();
  private pathVisible = false;
  private hoverMarkerId: string | null = null;
  /** While a timeline drives the camera, user damping / auto-rotate must not fight it. */
  private pathLocked = false;

  constructor(container: HTMLElement, callbacks: ViewportCallbacks = {}) {
    this.container = container;
    this.callbacks = callbacks;

    // Spark recommends antialias: false; MSAA does not help splats and costs fill rate.
    this.renderer = new THREE.WebGLRenderer({ antialias: false, alpha: false, powerPreference: "high-performance" });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
    this.renderer.setClearColor(VIEWPORT_BG, 1);
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    const canvas = this.renderer.domElement;
    canvas.style.display = "block";
    canvas.style.width = "100%";
    canvas.style.height = "100%";
    canvas.style.outline = "none";
    container.appendChild(canvas);

    this.scene.background = new THREE.Color(VIEWPORT_BG);

    this.camera = new THREE.PerspectiveCamera(48, 1, 0.02, 100);
    this.camera.position.copy(orbitEye(25, 15, 3.2));
    this.camera.lookAt(0, 0, 0);

    this.spark = new SparkRenderer({ renderer: this.renderer });
    this.scene.add(this.spark);

    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.target.set(0, 0, 0);
    this.controls.enableDamping = true;
    this.controls.dampingFactor = 0.08;
    // Pan stays off: the inverse pose math assumes the orbit target is the origin.
    this.controls.enablePan = false;
    this.controls.minDistance = 0.3;
    this.controls.maxDistance = 20;
    this.controls.rotateSpeed = 0.7;
    this.controls.zoomSpeed = 0.8;
    this.controls.autoRotateSpeed = 1.2;
    this.controls.addEventListener("start", () => {
      this.flight = null;
      this.callbacks.onUserInteract?.();
    });
    this.controls.update();

    this.gizmo = new ViewportGizmo(this.camera, this.renderer, {
      container,
      type: "sphere",
      placement: "top-right",
      size: 88,
      offset: { top: 12, right: 12 },
      animated: true,
      speed: 1.4,
      font: { family: "Inter, ui-sans-serif, system-ui, sans-serif", weight: 600 },
      background: { enabled: true, color: 0x111114, opacity: 0.9, hover: { color: 0x18181b, opacity: 1 } },
      x: { color: 0x8a3b3b, labelColor: 0xfafafa, line: true },
      y: { color: 0x4a7a4a, labelColor: 0xfafafa, line: true },
      z: { color: 0x3b5a8a, labelColor: 0xfafafa, line: true },
      nx: { color: 0x3f3f46, labelColor: 0xa1a1aa },
      ny: { color: 0x3f3f46, labelColor: 0xa1a1aa },
      nz: { color: 0x3f3f46, labelColor: 0xa1a1aa },
    });
    this.gizmo.attachControls(this.controls);

    this.buildGrid();
    this.buildBounds();
    this.scene.add(this.gridGroup, this.boundsGroup, this.viewsGroup, this.pathGroup);
    this.pathGroup.visible = false;
    this.boundsGroup.visible = false;

    canvas.addEventListener("pointermove", this.handlePointerMove);
    canvas.addEventListener("pointerleave", this.handlePointerLeave);
    canvas.addEventListener("pointerdown", this.handlePointerDown);
    canvas.addEventListener("click", this.handleClick);

    this.resizeObserver = new ResizeObserver(() => this.resize());
    this.resizeObserver.observe(container);
    this.resize();

    this.renderer.setAnimationLoop(this.tick);
  }

  // ---------------------------------------------------------------- helpers

  private buildGrid(): void {
    const size = 8;
    const minor = new THREE.GridHelper(size, 40, 0x17171b, 0x17171b);
    const major = new THREE.GridHelper(size, 8, 0x26262c, 0x26262c);
    for (const g of [minor, major]) {
      const mat = g.material as THREE.LineBasicMaterial;
      mat.transparent = true;
      mat.opacity = g === minor ? 0.9 : 1;
      mat.depthWrite = false;
      g.position.y = GROUND_Y;
      this.gridGroup.add(g);
    }
    const half = size / 2;
    const axis = (from: THREE.Vector3, to: THREE.Vector3, color: number) => {
      const geo = new THREE.BufferGeometry().setFromPoints([from, to]);
      const mat = new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.55, depthWrite: false });
      const line = new THREE.Line(geo, mat);
      line.position.y = GROUND_Y + 0.0005;
      this.gridGroup.add(line);
    };
    axis(new THREE.Vector3(-half, 0, 0), new THREE.Vector3(half, 0, 0), 0x5c2a2a); // X
    axis(new THREE.Vector3(0, 0, -half), new THREE.Vector3(0, 0, half), 0x2a3d5c); // Z
  }

  private buildBounds(): void {
    const mat = new THREE.LineBasicMaterial({ color: 0x52525b, transparent: true, opacity: 0.45, depthWrite: false });
    const segments = 96;
    const ring = (rotate: (v: THREE.Vector3) => THREE.Vector3) => {
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i < segments; i++) {
        const a = (i / segments) * Math.PI * 2;
        pts.push(rotate(new THREE.Vector3(Math.cos(a) * BOUNDS_RADIUS, Math.sin(a) * BOUNDS_RADIUS, 0)));
      }
      this.boundsGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), mat));
    };
    ring((v) => v);
    ring((v) => new THREE.Vector3(0, v.y, v.x));
    ring((v) => new THREE.Vector3(v.x, 0, v.y));
    for (const lat of [-0.5, 0.5]) {
      const r = Math.cos(Math.asin(lat)) * BOUNDS_RADIUS;
      const y = lat * BOUNDS_RADIUS;
      const pts: THREE.Vector3[] = [];
      for (let i = 0; i < segments; i++) {
        const a = (i / segments) * Math.PI * 2;
        pts.push(new THREE.Vector3(Math.cos(a) * r, y, Math.sin(a) * r));
      }
      this.boundsGroup.add(new THREE.LineLoop(new THREE.BufferGeometry().setFromPoints(pts), mat));
    }
  }

  private resize(): void {
    const w = Math.max(1, this.container.clientWidth);
    const h = Math.max(1, this.container.clientHeight);
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    this.gizmo.update();
  }

  private readonly tick = (time: number): void => {
    if (this.disposed) return;
    const flying = this.flight !== null;
    if (this.flight) {
      const f = this.flight;
      if (f.start === null) f.start = time;
      const t = f.duration > 0 ? Math.max(0, Math.min(1, (time - f.start) / f.duration)) : 1;
      const k = easeInOutCubic(t);
      const yaw = f.from.yaw_deg + angleDelta(f.from.yaw_deg, f.to.yaw_deg) * k;
      const pitch = f.from.pitch_deg + (f.to.pitch_deg - f.from.pitch_deg) * k;
      const dist = f.from.distance + (f.to.distance - f.from.distance) * k;
      const fov = f.from.fov_deg + (f.to.fov_deg - f.from.fov_deg) * k;
      this.applyPose({ yaw_deg: yaw, pitch_deg: pitch, distance: dist, fov_deg: fov });
      if (t >= 1) this.flight = null;
    }
    if (flying || this.pathLocked) {
      const prevDamping = this.controls.enableDamping;
      const prevAutoRotate = this.controls.autoRotate;
      this.controls.enableDamping = false;
      this.controls.autoRotate = false;
      this.controls.update();
      this.controls.enableDamping = prevDamping;
      this.controls.autoRotate = prevAutoRotate;
    } else {
      this.controls.update();
    }
    this.renderer.render(this.scene, this.camera);
    this.gizmo.render();
    this.emitPose();
  };

  private applyPose(p: OrbitPose): void {
    this.camera.position.copy(orbitEye(p.yaw_deg, p.pitch_deg, p.distance));
    this.camera.lookAt(0, 0, 0);
    if (Math.abs(this.camera.fov - p.fov_deg) > 1e-6) {
      this.camera.fov = p.fov_deg;
      this.camera.updateProjectionMatrix();
    }
  }

  private emitPose(): void {
    if (!this.callbacks.onCameraChange) return;
    const pose = this.getPose();
    const key = `${pose.yaw_deg.toFixed(2)}|${pose.pitch_deg.toFixed(2)}|${pose.distance.toFixed(3)}|${pose.fov_deg.toFixed(2)}`;
    if (key === this.lastPoseKey) return;
    this.lastPoseKey = key;
    this.callbacks.onCameraChange(pose);
  }

  private setPointer(ev: PointerEvent | MouseEvent): void {
    const rect = this.renderer.domElement.getBoundingClientRect();
    this.pointer.set(((ev.clientX - rect.left) / rect.width) * 2 - 1, -((ev.clientY - rect.top) / rect.height) * 2 + 1);
    this.raycaster.setFromCamera(this.pointer, this.camera);
  }

  /** Keyframe markers are small, explicit targets: they win over view cards when the path is shown. */
  private pickMarker(ev: PointerEvent | MouseEvent): string | null {
    if (!this.pathVisible || !this.markers.size) return null;
    this.setPointer(ev);
    const meshes = [...this.markers.values()].map((m) => m.mesh);
    const hit = this.raycaster.intersectObjects(meshes, false)[0];
    return (hit?.object.userData.keyframeId as string | undefined) ?? null;
  }

  private pick(ev: PointerEvent | MouseEvent): string | null {
    if (!this.cardsVisible && !this.frustumsVisible) return null;
    this.setPointer(ev);
    const cards: THREE.Object3D[] = [];
    for (const e of this.views.values()) if (e.group.visible && e.card.visible) cards.push(e.card);
    const hit = this.raycaster.intersectObjects(cards, false)[0];
    return (hit?.object.userData.viewId as string | undefined) ?? null;
  }

  private readonly handlePointerMove = (ev: PointerEvent): void => {
    if (ev.buttons !== 0) return;
    const markerId = this.pickMarker(ev);
    if (markerId !== this.hoverMarkerId) {
      this.hoverMarkerId = markerId;
      this.layoutMarkers();
    }
    const id = markerId ? null : this.pick(ev);
    this.renderer.domElement.style.cursor = markerId || id ? "pointer" : "";
    if (id !== this.hoverId) {
      this.hoverId = id;
      this.refreshHighlights();
      this.callbacks.onHoverView?.(id);
    }
  };

  private readonly handlePointerLeave = (): void => {
    if (this.hoverMarkerId !== null) {
      this.hoverMarkerId = null;
      this.layoutMarkers();
    }
    if (this.hoverId !== null) {
      this.hoverId = null;
      this.renderer.domElement.style.cursor = "";
      this.refreshHighlights();
      this.callbacks.onHoverView?.(null);
    }
  };

  private readonly handlePointerDown = (ev: PointerEvent): void => {
    this.downAt = { x: ev.clientX, y: ev.clientY };
  };

  private readonly handleClick = (ev: MouseEvent): void => {
    // Ignore the click that ends an orbit drag.
    const d = this.downAt;
    this.downAt = null;
    if (d && Math.hypot(ev.clientX - d.x, ev.clientY - d.y) > 4) return;
    const markerId = this.pickMarker(ev);
    if (markerId) {
      this.callbacks.onSelectKeyframe?.(markerId);
      return;
    }
    const id = this.pick(ev);
    if (id) this.callbacks.onSelectView?.(id);
  };

  private refreshHighlights(): void {
    for (const [id, e] of this.views) {
      const active = id === this.activeId;
      const hover = id === this.hoverId;
      e.frustumMat.color.copy(active ? FRUSTUM_ACTIVE : hover ? FRUSTUM_HOVER : FRUSTUM_COLOR);
      e.frustumMat.opacity = active ? 0.95 : hover ? 0.8 : 0.42;
      e.cardMat.opacity = active ? 0.62 : hover ? 0.55 : 0.36;
    }
  }

  /** Frustum + card geometry for a square render (cameras.py renders resolution × resolution). */
  private layoutView(e: ViewEntry): void {
    const v = e.view;
    const eye = orbitEye(v.yaw_deg, v.pitch_deg, v.distance);
    const { forward, right, up } = orbitBasis(eye);
    const half = v.distance * Math.tan((v.fov_deg * Math.PI) / 360);

    // Frustum: apex at the eye, base on the plane through the origin (orbit target).
    const center = new THREE.Vector3(0, 0, 0);
    const corners = [
      center.clone().addScaledVector(right, -half).addScaledVector(up, half),
      center.clone().addScaledVector(right, half).addScaledVector(up, half),
      center.clone().addScaledVector(right, half).addScaledVector(up, -half),
      center.clone().addScaledVector(right, -half).addScaledVector(up, -half),
    ];
    const pts: THREE.Vector3[] = [];
    for (const c of corners) pts.push(eye, c);
    for (let i = 0; i < 4; i++) pts.push(corners[i], corners[(i + 1) % 4]);
    // Small "up" tick above the top edge so the camera roll reads at a glance.
    const topMid = center.clone().addScaledVector(up, half);
    pts.push(
      topMid.clone().addScaledVector(right, -half * 0.18),
      topMid.clone().addScaledVector(up, half * 0.16),
      topMid.clone().addScaledVector(up, half * 0.16),
      topMid.clone().addScaledVector(right, half * 0.18),
    );
    e.frustum.geometry.dispose();
    e.frustum.geometry = new THREE.BufferGeometry().setFromPoints(pts);

    // Card: image fitted (contain) inside the square frame, plane normal faces the camera.
    const side = half * 2;
    const w = e.aspect >= 1 ? side : side * e.aspect;
    const h = e.aspect >= 1 ? side / e.aspect : side;
    e.card.geometry.dispose();
    e.card.geometry = new THREE.PlaneGeometry(w, h);
    const basis = new THREE.Matrix4().makeBasis(right, up, forward.clone().multiplyScalar(-1));
    e.card.quaternion.setFromRotationMatrix(basis);
    e.card.position.copy(center);
  }

  // ---------------------------------------------------------------- public API

  getPose(): OrbitPose {
    return poseFromPosition(this.camera.position, this.camera.fov);
  }

  setFov(fovDeg: number): void {
    if (this.flight) {
      this.flight.to.fov_deg = fovDeg;
      return;
    }
    this.camera.fov = fovDeg;
    this.camera.updateProjectionMatrix();
    this.gizmo.update();
  }

  flyTo(target: Partial<OrbitPose>, durationMs = 900): void {
    this.gizmo.animating = false;
    this.controls.enabled = true;
    const from = this.getPose();
    const to: OrbitPose = {
      yaw_deg: wrap360(target.yaw_deg ?? from.yaw_deg),
      pitch_deg: Math.max(-89.5, Math.min(89.5, target.pitch_deg ?? from.pitch_deg)),
      distance: target.distance ?? from.distance,
      fov_deg: target.fov_deg ?? from.fov_deg,
    };
    if (durationMs <= 0) {
      this.flight = null;
      this.applyPose(to);
      return;
    }
    this.flight = { from, to, start: null, duration: durationMs };
  }

  setAutoRotate(on: boolean): void {
    this.controls.autoRotate = on;
  }

  /**
   * Jump to a pose this frame (timeline scrubbing / playback): cancels flights and
   * auto-rotate and flushes any residual damping momentum so the pose sticks exactly.
   */
  setPoseImmediate(pose: OrbitPose): void {
    this.flight = null;
    this.gizmo.animating = false;
    this.controls.enabled = true;
    this.controls.autoRotate = false;
    const prevDamping = this.controls.enableDamping;
    this.controls.enableDamping = false;
    this.controls.update(); // consume pending rotate / zoom deltas before overriding
    this.applyPose(pose);
    this.controls.update();
    this.controls.enableDamping = prevDamping;
    this.gizmo.update();
  }

  /** Path playback active: suspends damping and auto-rotate in the render loop. */
  setPathPlayback(on: boolean): void {
    this.pathLocked = on;
    if (on) {
      this.flight = null;
      this.controls.autoRotate = false;
    }
  }

  /** Orbit-path spline through `points` plus diamond markers for keyframes. */
  setCameraPath(points: OrbitPose[], keyframes: PathKeyframeMarker[], visible: boolean): void {
    this.pathVisible = visible;
    this.pathGroup.visible = visible;
    if (this.pathLine) {
      this.pathGroup.remove(this.pathLine);
      this.pathLine.geometry.dispose();
      this.pathLine = null;
    }
    if (points.length >= 2) {
      const pts = points.map((p) => orbitEye(p.yaw_deg, p.pitch_deg, p.distance));
      const line = new THREE.Line(new THREE.BufferGeometry().setFromPoints(pts), this.pathMat);
      line.renderOrder = 3;
      this.pathLine = line;
      this.pathGroup.add(line);
    }
    const seen = new Set<string>();
    for (const k of keyframes) {
      seen.add(k.id);
      let m = this.markers.get(k.id);
      if (!m) {
        const mesh = new THREE.Mesh(this.markerGeo, this.markerMat);
        mesh.userData.keyframeId = k.id;
        mesh.renderOrder = 4;
        this.pathGroup.add(mesh);
        m = { mesh, pose: k.pose, active: k.active };
        this.markers.set(k.id, m);
      }
      m.pose = k.pose;
      m.active = k.active;
    }
    for (const [id, m] of this.markers) {
      if (!seen.has(id)) {
        this.pathGroup.remove(m.mesh);
        this.markers.delete(id);
      }
    }
    if (this.hoverMarkerId && !this.markers.has(this.hoverMarkerId)) this.hoverMarkerId = null;
    this.layoutMarkers();
  }

  private layoutMarkers(): void {
    for (const [id, m] of this.markers) {
      const p = m.pose;
      m.mesh.position.copy(orbitEye(p.yaw_deg, p.pitch_deg, p.distance));
      // Marker size follows the orbit radius so diamonds read the same at any zoom level.
      const base = Math.max(0.018, p.distance * 0.012);
      const hover = id === this.hoverMarkerId;
      m.mesh.scale.setScalar(base * (m.active ? 1.6 : hover ? 1.3 : 1));
      m.mesh.material = m.active || hover ? this.markerActiveMat : this.markerMat;
    }
  }

  setGridVisible(on: boolean): void {
    this.gridGroup.visible = on;
  }

  setBoundsVisible(on: boolean): void {
    this.boundsGroup.visible = on;
  }

  setCardsVisible(on: boolean): void {
    this.cardsVisible = on;
    for (const e of this.views.values()) e.card.visible = on;
  }

  setFrustumsVisible(on: boolean): void {
    this.frustumsVisible = on;
    for (const e of this.views.values()) e.frustum.visible = on;
  }

  setActiveView(id: string | null): void {
    this.activeId = id;
    this.refreshHighlights();
  }

  /** Diff placed views by id: create, update pose / visibility, remove stale. */
  setViews(list: SceneView[]): void {
    const seen = new Set<string>();
    for (const v of list) {
      seen.add(v.id);
      let e = this.views.get(v.id);
      if (!e) {
        e = this.createEntry(v);
        this.views.set(v.id, e);
      } else if (e.view.url !== v.url) {
        e.view = { ...v };
        this.loadTexture(e);
      }
      const poseChanged =
        e.view.yaw_deg !== v.yaw_deg ||
        e.view.pitch_deg !== v.pitch_deg ||
        e.view.distance !== v.distance ||
        e.view.fov_deg !== v.fov_deg;
      e.view = { ...v };
      e.group.visible = v.visible;
      if (poseChanged || !e.frustum.geometry.getAttribute("position")) this.layoutView(e);
    }
    for (const [id, e] of this.views) {
      if (!seen.has(id)) {
        this.disposeEntry(e);
        this.views.delete(id);
      }
    }
    this.refreshHighlights();
  }

  private createEntry(v: SceneView): ViewEntry {
    const group = new THREE.Group();
    const frustumMat = new THREE.LineBasicMaterial({ color: FRUSTUM_COLOR, transparent: true, opacity: 0.42, depthWrite: false });
    const frustum = new THREE.LineSegments(new THREE.BufferGeometry(), frustumMat);
    frustum.visible = this.frustumsVisible;
    const cardMat = new THREE.MeshBasicMaterial({
      color: 0xffffff,
      transparent: true,
      opacity: 0.36,
      side: THREE.DoubleSide,
      depthWrite: false,
      toneMapped: false,
    });
    const card = new THREE.Mesh(new THREE.PlaneGeometry(1, 1), cardMat);
    card.userData.viewId = v.id;
    card.visible = this.cardsVisible;
    card.renderOrder = 2;
    group.add(frustum, card);
    this.viewsGroup.add(group);
    const e: ViewEntry = { view: { ...v }, group, frustum, frustumMat, card, cardMat, texture: null, aspect: 1 };
    this.layoutView(e);
    this.loadTexture(e);
    return e;
  }

  private loadTexture(e: ViewEntry): void {
    const url = e.view.url;
    this.textureLoader.load(
      url,
      (tex) => {
        if (!this.views.has(e.view.id) || e.view.url !== url) {
          tex.dispose();
          return;
        }
        tex.colorSpace = THREE.SRGBColorSpace;
        tex.anisotropy = Math.min(8, this.renderer.capabilities.getMaxAnisotropy());
        const img = tex.image as { width?: number; height?: number } | undefined;
        e.aspect = img?.width && img?.height ? img.width / img.height : 1;
        e.texture?.dispose();
        e.texture = tex;
        e.cardMat.map = tex;
        e.cardMat.needsUpdate = true;
        this.layoutView(e);
      },
      undefined,
      () => {
        /* Missing preview image: keep the untextured card. */
      },
    );
  }

  private disposeEntry(e: ViewEntry): void {
    this.viewsGroup.remove(e.group);
    e.frustum.geometry.dispose();
    e.frustumMat.dispose();
    e.card.geometry.dispose();
    e.cardMat.dispose();
    e.texture?.dispose();
  }

  /**
   * Load a 3DGS PLY. The backend serves `?coord=yup` files in our Y-up world.
   * Spark does not re-orient PLY data (its README flips COLMAP scenes with
   * quaternion (1,0,0,0) manually), so Y-up files load with identity and
   * COLMAP files need `flipColmap = true`.
   */
  async loadSplatBytes(bytes: Uint8Array, fileName: string, flipColmap = false): Promise<SplatLoadResult | null> {
    return this.loadSplatInternal(bytes, fileName, flipColmap, ++this.splatGeneration);
  }

  private async loadSplatInternal(
    bytes: Uint8Array,
    fileName: string,
    flipColmap: boolean,
    generation: number,
  ): Promise<SplatLoadResult | null> {
    if (generation !== this.splatGeneration) return null;
    const mesh = new SplatMesh({ fileBytes: bytes, fileType: SplatFileType.PLY, fileName });
    if (flipColmap) mesh.quaternion.set(1, 0, 0, 0);
    try {
      await mesh.initialized;
    } catch (err) {
      mesh.dispose();
      throw err;
    }
    if (generation !== this.splatGeneration || this.disposed) {
      mesh.dispose();
      return null;
    }
    const previous = this.splat;
    this.scene.add(mesh);
    this.splat = mesh;
    if (previous) {
      this.scene.remove(previous);
      previous.dispose();
    }
    const numSplats = mesh.packedSplats?.numSplats ?? 0;
    return { numSplats };
  }

  async loadSplatUrl(url: string, flipColmap = false): Promise<SplatLoadResult | null> {
    // Claim the token up front so a later load (e.g. final after snapshot) always wins.
    const generation = ++this.splatGeneration;
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) throw new Error(`PLY konnte nicht geladen werden (${res.status})`);
    const buf = new Uint8Array(await res.arrayBuffer());
    // A newer load started (or clear was called) while we were downloading.
    if (generation !== this.splatGeneration) return null;
    const name = url.split("?")[0].split("/").pop() || "scene.ply";
    return this.loadSplatInternal(buf, name, flipColmap, generation);
  }

  /** Rotate the current splat 180° about X (COLMAP Y-down -> our Y-up), or back. */
  setSplatFlip(on: boolean): void {
    if (!this.splat) return;
    if (on) this.splat.quaternion.set(1, 0, 0, 0);
    else this.splat.quaternion.identity();
  }

  clearSplat(): void {
    this.splatGeneration++;
    if (this.splat) {
      this.scene.remove(this.splat);
      this.splat.dispose();
      this.splat = null;
    }
  }

  get hasSplat(): boolean {
    return this.splat !== null;
  }

  dispose(): void {
    this.disposed = true;
    this.renderer.setAnimationLoop(null);
    this.resizeObserver.disconnect();
    const canvas = this.renderer.domElement;
    canvas.removeEventListener("pointermove", this.handlePointerMove);
    canvas.removeEventListener("pointerleave", this.handlePointerLeave);
    canvas.removeEventListener("pointerdown", this.handlePointerDown);
    canvas.removeEventListener("click", this.handleClick);
    this.clearSplat();
    this.setCameraPath([], [], false);
    this.markerGeo.dispose();
    this.markerMat.dispose();
    this.markerActiveMat.dispose();
    this.pathMat.dispose();
    for (const e of this.views.values()) this.disposeEntry(e);
    this.views.clear();
    this.gizmo.detachControls();
    this.gizmo.dispose();
    this.controls.dispose();
    this.spark.dispose();
    this.scene.traverse((obj) => {
      const o = obj as THREE.Mesh;
      if (o.geometry) o.geometry.dispose();
    });
    this.renderer.dispose();
    canvas.remove();
  }
}
