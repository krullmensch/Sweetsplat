/**
 * Training engine abstraction: the studio talks to this interface only.
 * `ServerEngine` wraps the FastAPI backend, `BrowserEngine` runs the
 * Rust/WASM trainer (WebGPU) inside a Web Worker.
 */
import type {
  DemoResult,
  JobEventType,
  JobSettings,
  JobState,
  JobViewInput,
  UploadResult,
} from "../api/client";

export type EngineKind = "browser" | "server";

export interface EngineStatus {
  /** Engine can accept uploads and train. */
  ok: boolean;
  kind: EngineKind;
  /** True when the browser engine runs the mock instead of the real WASM trainer. */
  mock: boolean;
  /** Short chip text, e.g. "Browser · WebGPU · Apple M2" or "Server · MPS". */
  label: string;
  /** Tooltip text. */
  detail: string;
  /** German, user-facing reason when `ok` is false. */
  problem: string | null;
}

export interface JobEventHandlers {
  /**
   * Same event vocabulary as the server SSE stream. `data` is a partial
   * `JobState`; for `snapshot` it carries `snapshot_ply_yup_url`.
   */
  onEvent: (type: JobEventType, data: Partial<JobState> & Record<string, unknown>) => void;
}

export interface ResultPreview {
  name: string;
  label: string;
  url: string;
}

export type PlyFrame = "yup" | "colmap";

export interface TrainingEngine {
  readonly kind: EngineKind;
  /** Probe the engine (cheap and cached for the browser engine). Never throws. */
  status(): Promise<EngineStatus>;

  /** Register an image. Server: upload. Browser: keep the Blob and an object URL. */
  addImage(file: File): Promise<UploadResult>;
  /** Free resources of an image that left the project (revokes object URLs). */
  releaseImage(uploadId: string): void;
  loadDemo(): Promise<DemoResult>;

  start(views: JobViewInput[], settings: JobSettings, handlers: JobEventHandlers): Promise<string>;
  cancel(jobId: string): Promise<void>;
  /** Stop listening for events of the running job (does not cancel it). */
  detach(): void;
  /** Final job state after a terminal event (history, metrics, artifacts…). */
  finalize(jobId: string): Promise<JobState | null>;

  plyUrl(jobId: string, coord: PlyFrame): string;
  artifactUrl(jobId: string, name: string, coord?: PlyFrame, job?: JobState | null): string;
  previews(jobId: string): ResultPreview[];
  /** Drop result URLs of a finished job. */
  releaseJob(jobId: string): void;
  dispose(): void;
}
