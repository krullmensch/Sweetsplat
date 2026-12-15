/** Typed client for the multiview-splat studio backend (proxied at /api by Vite). */

export interface Health {
  status: string;
  device: string;
  mps_available: boolean;
  cuda_available: boolean;
  native_brush_available?: boolean;
  native_brush_adapter?: string | null;
  native_brush_backend?: string | null;
  recommended_device?: string;
  desktop_mode?: boolean;
  ffmpeg_available?: boolean;
}

export interface UploadResult {
  upload_id: string;
  filename: string;
  width: number;
  height: number;
  has_alpha: boolean;
  url: string;
}

export interface DemoView extends UploadResult {
  name: string;
  yaw_deg: number;
  pitch_deg: number;
  distance: number;
  fov_deg: number;
  weight: number;
}

export interface DemoResult {
  views: DemoView[];
  prebuilt_ply_url?: string | null;
  prebuilt_yup_ply_url?: string | null;
  prebuilt_metrics?: Metrics | null;
}

export type Quality = "fast" | "standard" | "high";
export type Style = "staggered" | "hybrid" | "shell";
export type BgMode = "any" | "fixed";
export type Device = "auto" | "brush" | "mps" | "cpu";

export interface JobSettings {
  quality: Quality;
  style: Style;
  num_splats: number;
  sh_degree: number;
  depth_spread: number;
  bg_mode: BgMode;
  /** Hex "#rrggbb" or a named color; parsed by config.parse_color. */
  bg_color: string;
  device: Device;
}

export interface JobViewInput {
  upload_id: string;
  name: string;
  yaw_deg: number;
  pitch_deg: number;
  distance: number;
  fov_deg: number;
  weight: number;
}

export interface JobCreateResult {
  job_id: string;
  status: string;
}

export interface PerViewMetric {
  name?: string;
  psnr?: number | null;
  ssim?: number | null;
  mask_iou?: number | null;
  bg_leak?: number | null;
  [key: string]: unknown;
}

/** Metrics are loosely typed: the backend may add fields between releases. */
export interface Metrics {
  per_view?: PerViewMetric[] | Record<string, PerViewMetric>;
  [key: string]: unknown;
}

/** How far the camera can yaw from a view before its image stops being recognisable. */
export interface SweetSpotQuality {
  name: string;
  yaw_deg: number;
  /** False: too little interior texture to score; widths are null. */
  reliable: boolean;
  /** Area under both visibility curves (degrees); stable across runs. */
  effective_width_deg: number | null;
  /** Per-side parts of `effective_width_deg`. */
  effective_half_width_minus_deg?: number | null;
  effective_half_width_plus_deg?: number | null;
  /** Where visibility drops below 0.5 (both sides); jumpier. */
  width_deg: number | null;
  half_width_minus_deg?: number | null;
  half_width_plus_deg?: number | null;
  offsets_deg?: number[];
  visibility_minus?: (number | null)[];
  visibility_plus?: (number | null)[];
}

export interface CrossTalkRowQuality {
  label: string;
  kind: "sweet" | "mid";
  yaw_deg: number;
  pitch_deg: number;
  score: (number | null)[];
  visibility: (number | null)[];
}

/** How strongly each input image shows up from each rendered camera. */
export interface CrossTalkQuality {
  columns: string[];
  usable?: boolean[];
  floor_score?: (number | null)[];
  /** Largest in-between visibility (indicative; noise about ±0.2). */
  max_leak_mid: number | null;
  rows?: CrossTalkRowQuality[];
}

/** Sweet-spot widths and cross-talk matrix (native Brush and browser trainers). */
export interface QualityReport {
  sweet_spots?: SweetSpotQuality[] | null;
  crosstalk?: CrossTalkQuality | null;
}

export interface HistoryPoint {
  step: number;
  loss?: number | null;
  recon?: number | null;
  [key: string]: unknown;
}

export type JobStatus = "queued" | "running" | "done" | "cancelled" | "error" | string;

export interface JobState {
  job_id: string;
  status: JobStatus;
  stage?: string | null;
  step?: number | null;
  total_steps?: number | null;
  resolution?: number | null;
  loss?: number | null;
  recon?: number | null;
  num_splats?: number | null;
  elapsed_sec?: number | null;
  vh_coverage_pct?: number[] | Record<string, number> | number | null;
  metrics?: Metrics | null;
  quality?: QualityReport | null;
  error?: string | null;
  history?: HistoryPoint[] | null;
  snapshot_ply_yup_url?: string | null;
  artifacts?: Record<string, string> | null;
}

// ------------------------------------------------------------ video renders

export type RenderFormat = "mp4" | "webm" | "gif";
export type RenderQuality = "fast" | "standard" | "high";
export type RenderDevice = "auto" | "brush" | "mps" | "cpu";

/** PLY the backend renders from. Job PLYs and the demo are resolved server-side. */
export type RenderSourceSpec =
  | { kind: "demo" }
  | { kind: "job"; job_id: string; filename?: string }
  | { kind: "upload"; splat_id: string; coord?: "colmap" | "yup" };

export interface RenderKeyframeInput {
  time_sec: number;
  hold_sec: number;
  yaw_deg: number;
  pitch_deg: number;
  distance: number;
  fov_deg: number;
  easing: "spline" | "ease_in_out" | "ease_in" | "ease_out" | "linear";
  label?: string | null;
}

export interface RenderSettingsInput {
  width: number;
  height: number;
  fps: number;
  duration_sec: number;
  format: RenderFormat;
  quality: RenderQuality;
  /** Named colour, "#rrggbb" or "checker". */
  bg_color: string;
  device: RenderDevice;
}

export interface RenderJobCreateRequest {
  source: RenderSourceSpec;
  keyframes: RenderKeyframeInput[];
  interpolation: "catmull_rom" | "linear";
  loop: boolean;
  settings: RenderSettingsInput;
}

export interface RenderJobCreateResult {
  render_id: string;
  status: string;
  total_frames?: number;
}

export interface RenderJobState {
  render_id: string;
  status: JobStatus;
  stage?: string | null;
  frame?: number | null;
  total_frames?: number | null;
  progress?: number | null;
  /** "brush" | "torch" */
  engine?: string | null;
  adapter?: string | null;
  format?: RenderFormat | null;
  width?: number | null;
  height?: number | null;
  fps?: number | null;
  duration_sec?: number | null;
  elapsed_sec?: number | null;
  error?: string | null;
  size_bytes?: number | null;
  video_url?: string | null;
  download_url?: string | null;
  [key: string]: unknown;
}

export interface SplatUploadResult {
  splat_id: string;
  filename: string;
  size_bytes: number;
  [key: string]: unknown;
}

export class ApiError extends Error {
  constructor(
    message: string,
    readonly status: number,
  ) {
    super(message);
    this.name = "ApiError";
  }
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response;
  try {
    res = await fetch(path, init);
  } catch {
    throw new ApiError("Backend nicht erreichbar", 0);
  }
  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = (await res.json()) as { detail?: unknown; error?: unknown };
      const d = body.detail ?? body.error;
      if (typeof d === "string") detail = d;
      else if (d) detail = JSON.stringify(d);
    } catch {
      /* non-JSON error body */
    }
    throw new ApiError(detail || `HTTP ${res.status}`, res.status);
  }
  return (await res.json()) as T;
}

function jsonInit(method: string, body?: unknown): RequestInit {
  return {
    method,
    headers: body === undefined ? undefined : { "Content-Type": "application/json" },
    body: body === undefined ? undefined : JSON.stringify(body),
  };
}

export const api = {
  health: () => request<Health>("/api/health", { cache: "no-store" }),

  upload(file: File): Promise<UploadResult> {
    const fd = new FormData();
    fd.append("file", file);
    return request<UploadResult>("/api/uploads", { method: "POST", body: fd });
  },

  demoFruits: () => request<DemoResult>("/api/demo/fruits", jsonInit("POST")),

  createJob: (views: JobViewInput[], settings: JobSettings) =>
    request<JobCreateResult>("/api/jobs", jsonInit("POST", { views, settings })),

  job: (jobId: string) => request<JobState>(`/api/jobs/${encodeURIComponent(jobId)}`, { cache: "no-store" }),

  cancelJob: (jobId: string) =>
    request<unknown>(`/api/jobs/${encodeURIComponent(jobId)}/cancel`, jsonInit("POST")),

  artifactUrl: (jobId: string, name: string, coord?: "yup" | "colmap") =>
    `/api/jobs/${encodeURIComponent(jobId)}/artifacts/${name}${coord ? `?coord=${coord}` : ""}`,

  uploadSplat(file: File): Promise<SplatUploadResult> {
    const fd = new FormData();
    fd.append("file", file);
    return request<SplatUploadResult>("/api/splats", { method: "POST", body: fd });
  },

  createRenderJob: (body: RenderJobCreateRequest) =>
    request<RenderJobCreateResult>("/api/render/jobs", jsonInit("POST", body)),

  renderJob: (renderId: string) =>
    request<RenderJobState>(`/api/render/jobs/${encodeURIComponent(renderId)}`, { cache: "no-store" }),

  cancelRenderJob: (renderId: string) =>
    request<unknown>(`/api/render/jobs/${encodeURIComponent(renderId)}/cancel`, jsonInit("POST")),

  renderVideoUrl: (renderId: string, download = false) =>
    `/api/render/jobs/${encodeURIComponent(renderId)}/video${download ? "?download=1" : ""}`,
};

/** Ensure a PLY url is requested in our Y-up world frame. */
export function withYup(url: string): string {
  if (/[?&]coord=/.test(url)) return url.replace(/([?&]coord=)[^&]*/, "$1yup");
  return url + (url.includes("?") ? "&" : "?") + "coord=yup";
}

export type JobEventType = "progress" | "snapshot" | "done" | "cancelled" | "error";

export interface JobEventHandlers {
  onEvent: (type: JobEventType, data: Partial<JobState> & Record<string, unknown>) => void;
  /** Transport-level failure (connection lost), distinct from the backend's named `error` event. */
  onTransportError?: () => void;
}

/**
 * Subscribe to job SSE. The named `error` event collides with EventSource's
 * native error, so the two are told apart by the presence of `data`.
 * The source closes itself on `done`, `cancelled` and backend `error`.
 */
export function subscribeJob(jobId: string, handlers: JobEventHandlers): () => void {
  return subscribeEvents(`/api/jobs/${encodeURIComponent(jobId)}/events`, handlers);
}

export interface RenderEventHandlers {
  onEvent: (type: JobEventType, data: Partial<RenderJobState> & Record<string, unknown>) => void;
  onTransportError?: () => void;
}

/** Render-job SSE: `progress` events, then one terminal `done` / `cancelled` / `error`. */
export function subscribeRenderJob(renderId: string, handlers: RenderEventHandlers): () => void {
  return subscribeEvents(`/api/render/jobs/${encodeURIComponent(renderId)}/events`, handlers as JobEventHandlers);
}

function subscribeEvents(url: string, handlers: JobEventHandlers): () => void {
  const es = new EventSource(url);
  let closed = false;
  const close = () => {
    if (closed) return;
    closed = true;
    es.close();
  };
  const parse = (raw: string): Partial<JobState> & Record<string, unknown> => {
    try {
      const v = JSON.parse(raw) as unknown;
      return v && typeof v === "object" ? (v as Partial<JobState> & Record<string, unknown>) : { value: v };
    } catch {
      return { message: raw };
    }
  };
  const types: JobEventType[] = ["progress", "snapshot", "done", "cancelled"];
  for (const t of types) {
    es.addEventListener(t, (ev) => {
      handlers.onEvent(t, parse((ev as MessageEvent<string>).data));
      if (t === "done" || t === "cancelled") close();
    });
  }
  es.addEventListener("error", (ev) => {
    const data = (ev as MessageEvent<string>).data;
    if (typeof data === "string" && data.length > 0) {
      handlers.onEvent("error", parse(data));
      close();
    } else if (es.readyState === EventSource.CLOSED) {
      handlers.onTransportError?.();
      close();
    }
  });
  return close;
}
