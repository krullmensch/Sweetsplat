/**
 * Contract between the studio UI, the training Web Worker and the Rust/WASM
 * trainer (`brush-wasm`, built with Brush + Burn + WebGPU).
 *
 * This file is the single source of truth. The Rust crate deserialises
 * `WasmViewInput` / `TrainSettings` and serialises `TrainPlan`, `StepReport`
 * and `Metrics` with exactly these field names (serde-wasm-bindgen, camelCase).
 * See brush-wasm/CONTRACT.md for the Rust side.
 */

// ---------------------------------------------------------------------------
// Settings & presets (mirror src/multiview_splat/jobs.py QUALITY_PRESETS and
// config.py defaults; keep in sync).
// ---------------------------------------------------------------------------

export type Quality = "fast" | "standard" | "high";
export type Style = "staggered" | "hybrid" | "shell";
export type BgMode = "any" | "fixed";
export type PlyCoord = "yup" | "colmap";

export interface StageSpec {
  resolution: number;
  steps: number;
}

export interface QualityPreset {
  stages: StageSpec[];
  numSplats: number;
  previewResolution: number;
}

export const QUALITY_PRESETS: Record<Quality, QualityPreset> = {
  fast: {
    stages: [
      { resolution: 96, steps: 60 },
      { resolution: 160, steps: 80 },
    ],
    numSplats: 3000,
    previewResolution: 256,
  },
  standard: {
    stages: [
      { resolution: 128, steps: 200 },
      { resolution: 256, steps: 300 },
    ],
    numSplats: 8000,
    previewResolution: 384,
  },
  high: {
    stages: [
      { resolution: 128, steps: 250 },
      { resolution: 256, steps: 350 },
      { resolution: 320, steps: 200 },
    ],
    numSplats: 10000,
    previewResolution: 384,
  },
};

/** Settings passed to `Trainer.create`. All fields required (UI fills defaults). */
export interface TrainSettings {
  stages: StageSpec[];
  numSplats: number; // 16..100_000
  shDegree: number; // 0..3
  style: Style;
  depthSpread: number; // 0..1
  bgMode: BgMode;
  bgColor: [number, number, number]; // linear 0..1, used when bgMode === "fixed"
  /** null = auto: 0.12 if any view has no alpha channel, else disabled. */
  bgKeyThreshold: number | null;
  seed: number;
  previewResolution: number;
}

export const DEFAULT_SETTINGS: Omit<TrainSettings, "stages" | "numSplats" | "previewResolution"> = {
  shDegree: 3,
  style: "staggered",
  depthSpread: 0.92,
  bgMode: "any",
  bgColor: [0, 0, 0],
  bgKeyThreshold: null,
  seed: 42,
};

export function settingsForQuality(
  quality: Quality,
  overrides: Partial<TrainSettings> = {},
): TrainSettings {
  const p = QUALITY_PRESETS[quality];
  return {
    ...DEFAULT_SETTINGS,
    stages: p.stages,
    numSplats: p.numSplats,
    previewResolution: p.previewResolution,
    ...overrides,
  };
}

// ---------------------------------------------------------------------------
// Rust/WASM boundary (what the worker passes to / gets from `mvsplat_wasm`).
// ---------------------------------------------------------------------------

/** One target view. Pixels are decoded in the worker (straight, not premultiplied RGBA8). */
export interface WasmViewInput {
  name: string;
  width: number;
  height: number;
  rgba: Uint8Array; // length = width * height * 4
  hasAlpha: boolean; // true if any pixel has alpha < 255
  yawDeg: number;
  pitchDeg: number;
  distance: number;
  fovDeg: number;
  weight: number;
}

export interface DeviceInfo {
  adapter: string; // e.g. "Apple M2 Pro"
  backend: string; // "WebGPU" in the browser, "Metal"/"Vulkan"/... natively
}

export interface TrainPlan {
  stages: StageSpec[];
  totalSteps: number;
  numSplats: number; // after visual-hull init
}

export interface StepReport {
  globalStep: number; // steps done so far, 0..totalSteps
  totalSteps: number;
  stageIndex: number; // 0-based
  numStages: number;
  stageStep: number; // steps done in current stage
  stageSteps: number;
  resolution: number;
  loss: number; // total loss of the last step
  lossParts: Record<string, number>; // e.g. { l1, ssim, alphaFg, alphaBg, scaleReg, ... }
  numSplats: number;
  /** true exactly once, on the report where a stage (not the last) just finished. */
  stageFinished: boolean;
  done: boolean;
}

export interface PerViewMetric {
  name: string;
  psnr: number | null;
  ssim: number | null;
  maskIou: number | null;
  bgLeak: number | null;
}

export interface RenderedImage {
  width: number;
  height: number;
  rgba: Uint8Array;
}

export interface Metrics {
  perView: PerViewMetric[];
  numSplats: number;
  elapsedMs: number;
  /** Cross-talk matrix; absent when it could not be computed. */
  crosstalk?: CrossTalk;
  /** Sweet-spot width per input view; absent when not computed. */
  sweetSpots?: SweetSpot[];
}

/** How far the camera can yaw from an input's sweet spot (`types.rs` `SweetSpot`). */
export interface SweetSpot {
  name: string;
  yawDeg: number;
  /** False: too little interior texture to score; all widths are null. */
  reliable: boolean;
  /** Sweep offsets in degrees, applied to each side. */
  offsetsDeg: number[];
  /** Own-image visibility at yaw - offset (1 = sweet spot, 0 = like an unrelated input). */
  visibilityMinus: number[];
  visibilityPlus: number[];
  /** Offset where structure visibility drops below 0.5; null = not within the sweep. */
  halfWidthMinusDeg: number | null;
  halfWidthPlusDeg: number | null;
  /** Both sides together; null if either side is open. */
  widthDeg: number | null;
  /** Area under both curves in degrees (equivalent hard cut-off); more stable. */
  effectiveWidthDeg: number | null;
  effectiveHalfWidthMinusDeg: number | null;
  effectiveHalfWidthPlusDeg: number | null;
}

/** One rendered camera of the cross-talk matrix (`types.rs` `CrossTalkRow`). */
export interface CrossTalkRow {
  /** View name (sweet spot) or `"A|B"` (midpoint between A and B). */
  label: string;
  kind: 'sweet' | 'mid';
  yawDeg: number;
  pitchDeg: number;
  /** Raw structure score in [0, 1] against each input image, `columns` order. */
  score: number[];
  /** 0 = like an unrelated input, 1 = like the image's own sweet-spot render. */
  visibility: number[];
}

/** How strongly each input image shows up from each rendered camera. */
export interface CrossTalk {
  columns: string[];
  rows: CrossTalkRow[];
  floorScore: number[];
  /** Whether each input has enough interior texture to score. */
  usable: boolean[];
  maxLeakMid: number | null;
}

/**
 * Shape of the wasm-bindgen exports (`pkg/mvsplat_wasm.js`, built with
 * `wasm-pack build --target web`). Declared here so the worker type-checks
 * before the package is built.
 */
export interface WasmTrainer {
  plan(): TrainPlan;
  /** Run up to `n` optimisation steps; resolves after GPU work is submitted and the loss read back. */
  step(n: number): Promise<StepReport>;
  /** Binary little-endian 3DGS PLY (INRIA layout: x,y,z,nx,ny,nz,f_dc_*,f_rest_*,opacity,scale_*,rot_*). */
  exportPly(coord: PlyCoord): Promise<Uint8Array>;
  /** Render of target view `index` at `size` px on the long side; RGBA8, straight alpha, transparent background. */
  renderView(index: number, size: number): Promise<RenderedImage>;
  evaluate(): Promise<Metrics>;
  free(): void;
}

export interface WasmModule {
  default: (input?: unknown) => Promise<unknown>; // wasm-bindgen init
  initDevice(): Promise<DeviceInfo>;
  createTrainer(views: WasmViewInput[], settings: TrainSettings): Promise<WasmTrainer>;
}

// ---------------------------------------------------------------------------
// Main thread <-> worker messages.
// ---------------------------------------------------------------------------

export interface WorkerViewInput {
  name: string;
  image: Blob; // PNG/JPEG/WebP, decoded inside the worker
  yawDeg: number;
  pitchDeg: number;
  distance: number;
  fovDeg: number;
  weight: number;
}

export type ToWorker =
  | { type: "init" }
  | { type: "start"; jobId: string; views: WorkerViewInput[]; settings: TrainSettings }
  | { type: "cancel"; jobId: string };

export interface PreviewImage {
  name: string;
  png: Blob;
}

export type FromWorker =
  | { type: "ready"; device: DeviceInfo }
  | { type: "unsupported"; reason: string } // no WebGPU / adapter request failed
  | { type: "plan"; jobId: string; plan: TrainPlan }
  | { type: "progress"; jobId: string; report: StepReport; elapsedMs: number }
  | { type: "snapshot"; jobId: string; stageIndex: number; plyYup: ArrayBuffer }
  | {
      type: "done";
      jobId: string;
      plyYup: ArrayBuffer;
      plyColmap: ArrayBuffer;
      metrics: Metrics;
      previews: PreviewImage[];
    }
  | { type: "cancelled"; jobId: string }
  | { type: "error"; jobId: string | null; message: string };

/** Steps per `trainer.step(n)` call; the worker posts one `progress` per chunk and checks for cancel between chunks. */
export const STEP_CHUNK = 10;
