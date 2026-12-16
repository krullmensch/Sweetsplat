import type {
  DemoResult,
  JobEventType,
  JobSettings,
  JobState,
  JobViewInput,
  Metrics as StudioMetrics,
  QualityReport as StudioQuality,
  UploadResult,
} from "../api/client";
import {
  settingsForQuality,
  type DeviceInfo,
  type FromWorker,
  type Metrics,
  type ToWorker,
  type TrainSettings,
  type WorkerViewInput,
} from "../wasm/protocol";
import type { EngineStatus, JobEventHandlers, PlyFrame, ResultPreview, TrainingEngine } from "./types";

const IS_MOCK = typeof __MVSPLAT_MOCK__ !== "undefined" && __MVSPLAT_MOCK__;

const DEMO_BASE = `${import.meta.env.BASE_URL}demo/fruits/`;

export const WEBGPU_MISSING =
  "WebGPU wird für das Training im Browser benötigt: Chrome/Edge 134+ unter Windows oder macOS " +
  "(Brush unterstützt Safari/Firefox noch nicht zuverlässig). " +
  "Die Seite muss über HTTPS (oder localhost) ausgeliefert werden.";

interface StoredImage {
  blob: Blob;
  url: string;
}

interface DemoViewsFile {
  views: { name: string; file: string; yaw_deg: number; pitch_deg: number; distance: number; fov_deg: number; weight: number }[];
  scene_yup?: string;
  scene_colmap?: string;
  metrics?: string;
}

interface ActiveJob {
  id: string;
  handlers: JobEventHandlers;
  views: JobViewInput[];
  total: number;
}

interface JobResult {
  state: JobState;
  urls: string[]; // object URLs to revoke
  yup?: string;
  colmap?: string;
  camerasJson?: string;
  previews: ResultPreview[];
  snapshots: string[];
}

function hexToRgb(hex: string): [number, number, number] {
  const m = /^#?([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex.trim());
  if (!m) return [0, 0, 0];
  return [parseInt(m[1], 16) / 255, parseInt(m[2], 16) / 255, parseInt(m[3], 16) / 255];
}

async function imageInfo(blob: Blob): Promise<{ width: number; height: number; hasAlpha: boolean }> {
  const bmp = await createImageBitmap(blob);
  try {
    const { width, height } = bmp;
    const canvas = new OffscreenCanvas(width, height);
    const ctx = canvas.getContext("2d", { willReadFrequently: true });
    if (!ctx) return { width, height, hasAlpha: false };
    ctx.drawImage(bmp, 0, 0);
    const px = ctx.getImageData(0, 0, width, height).data;
    let hasAlpha = false;
    for (let i = 3; i < px.length; i += 4) {
      if (px[i] < 255) {
        hasAlpha = true;
        break;
      }
    }
    return { width, height, hasAlpha };
  } finally {
    bmp.close();
  }
}

function toStudioMetrics(m: Metrics): StudioMetrics {
  const out: StudioMetrics = {};
  for (const v of m.perView) {
    out[v.name] = { psnr_fg: v.psnr, ssim: v.ssim, mask_iou: v.maskIou, bg_leak_mean: v.bgLeak };
  }
  return out;
}

/** WASM camelCase quality -> the server's snake_case `quality` block. */
function toStudioQuality(m: Metrics): StudioQuality | null {
  if (!m.sweetSpots && !m.crosstalk) return null;
  return {
    sweet_spots:
      m.sweetSpots?.map((s) => ({
        name: s.name,
        yaw_deg: s.yawDeg,
        reliable: s.reliable,
        effective_width_deg: s.effectiveWidthDeg,
        effective_half_width_minus_deg: s.effectiveHalfWidthMinusDeg,
        effective_half_width_plus_deg: s.effectiveHalfWidthPlusDeg,
        width_deg: s.widthDeg,
        half_width_minus_deg: s.halfWidthMinusDeg,
        half_width_plus_deg: s.halfWidthPlusDeg,
        offsets_deg: s.offsetsDeg,
        visibility_minus: s.visibilityMinus,
        visibility_plus: s.visibilityPlus,
      })) ?? null,
    crosstalk: m.crosstalk
      ? {
          columns: m.crosstalk.columns,
          usable: m.crosstalk.usable,
          floor_score: m.crosstalk.floorScore,
          max_leak_mid: m.crosstalk.maxLeakMid,
          rows: m.crosstalk.rows.map((r) => ({
            label: r.label,
            kind: r.kind,
            yaw_deg: r.yawDeg,
            pitch_deg: r.pitchDeg,
            score: r.score,
            visibility: r.visibility,
          })),
        }
      : null,
  };
}

/** Runs the WASM trainer in a module Web Worker. Makes no `/api` requests. */
export class BrowserEngine implements TrainingEngine {
  readonly kind = "browser" as const;
  private worker: Worker | null = null;
  private statusPromise: Promise<EngineStatus> | null = null;
  private images = new Map<string, StoredImage>();
  private active: ActiveJob | null = null;
  private results = new Map<string, JobResult>();
  private counter = 0;

  // ------------------------------------------------------------ status

  status(): Promise<EngineStatus> {
    this.statusPromise ??= this.probe();
    return this.statusPromise;
  }

  private failed(problem: string, label = "WebGPU nicht verfügbar"): EngineStatus {
    return { ok: false, kind: "browser", mock: IS_MOCK, label, detail: problem, problem };
  }

  private async probe(): Promise<EngineStatus> {
    if (!IS_MOCK && !("gpu" in navigator)) return this.failed(WEBGPU_MISSING);
    let device: DeviceInfo;
    try {
      device = await this.initWorker();
    } catch (err) {
      return this.failed(err instanceof Error ? err.message : String(err), "Trainer nicht verfügbar");
    }
    if (IS_MOCK) {
      return {
        ok: true,
        kind: "browser",
        mock: true,
        label: "Mock-Engine · kein echtes Training",
        detail: `Mock-Engine (Platzhalter ohne WASM/WebGPU-Training) · ${device.adapter}`,
        problem: null,
      };
    }
    return {
      ok: true,
      kind: "browser",
      mock: false,
      label: `Browser · ${device.backend} · ${device.adapter}`,
      detail: `Training lokal im Browser (${device.backend}, ${device.adapter}). Es werden keine Daten hochgeladen.`,
      problem: null,
    };
  }

  private initWorker(): Promise<DeviceInfo> {
    return new Promise((resolve, reject) => {
      const worker = new Worker(new URL("../wasm/trainer.worker.ts", import.meta.url), { type: "module" });
      this.worker = worker;
      let settled = false;
      worker.onmessage = (ev: MessageEvent<FromWorker>) => {
        const msg = ev.data;
        if (msg.type === "ready" && !settled) {
          settled = true;
          resolve(msg.device);
        } else if (msg.type === "unsupported" && !settled) {
          settled = true;
          reject(new Error(`${msg.reason} ${WEBGPU_MISSING}`));
        } else if (msg.type === "error" && !settled && msg.jobId === null) {
          settled = true;
          reject(new Error(msg.message));
        } else {
          this.onWorkerMessage(msg);
        }
      };
      worker.onerror = (ev) => {
        const message = ev.message || "Worker-Fehler";
        if (!settled) {
          settled = true;
          reject(new Error(message));
        } else if (this.active) {
          this.fail(message);
        }
      };
      this.post({ type: "init" });
    });
  }

  private post(msg: ToWorker): void {
    this.worker?.postMessage(msg);
  }

  // ------------------------------------------------------------ images

  async addImage(file: File): Promise<UploadResult> {
    const info = await imageInfo(file);
    const id = `local${(this.counter++).toString(36)}`;
    const url = URL.createObjectURL(file);
    this.images.set(id, { blob: file, url });
    return {
      upload_id: id,
      filename: file.name,
      width: info.width,
      height: info.height,
      has_alpha: info.hasAlpha,
      url,
    };
  }

  releaseImage(uploadId: string): void {
    const img = this.images.get(uploadId);
    if (!img) return;
    URL.revokeObjectURL(img.url);
    this.images.delete(uploadId);
  }

  async loadDemo(): Promise<DemoResult> {
    const getJson = async <T>(name: string): Promise<T> => {
      const r = await fetch(DEMO_BASE + name);
      if (!r.ok) throw new Error(`Demo-Datei fehlt: ${name} (${r.status})`);
      return (await r.json()) as T;
    };
    const meta = await getJson<DemoViewsFile>("views.json");
    const views = await Promise.all(
      meta.views.map(async (v) => {
        const r = await fetch(DEMO_BASE + v.file);
        if (!r.ok) throw new Error(`Demo-Bild fehlt: ${v.file} (${r.status})`);
        const blob = await r.blob();
        const up = await this.addImage(new File([blob], v.file, { type: blob.type || "image/png" }));
        return {
          ...up,
          name: v.name,
          yaw_deg: v.yaw_deg,
          pitch_deg: v.pitch_deg,
          distance: v.distance,
          fov_deg: v.fov_deg,
          weight: v.weight,
        };
      }),
    );
    let metrics: StudioMetrics | null = null;
    if (meta.metrics) {
      try {
        metrics = await getJson<StudioMetrics>(meta.metrics);
      } catch {
        /* metrics are optional */
      }
    }
    return {
      views,
      prebuilt_ply_url: meta.scene_colmap ? DEMO_BASE + meta.scene_colmap : null,
      prebuilt_yup_ply_url: meta.scene_yup ? DEMO_BASE + meta.scene_yup : null,
      prebuilt_metrics: metrics,
    };
  }

  // ------------------------------------------------------------ jobs

  async start(views: JobViewInput[], settings: JobSettings, handlers: JobEventHandlers): Promise<string> {
    if (this.active) throw new Error("Es läuft bereits ein Training");
    if (!this.worker) {
      const st = await this.status(); // re-creates the worker after a recycled error
      if (!st.ok || !this.worker) throw new Error(st.problem ?? "Trainer nicht bereit");
    }
    const wviews: WorkerViewInput[] = views.map((v) => {
      const img = this.images.get(v.upload_id);
      if (!img) throw new Error(`Bild für „${v.name}“ nicht mehr vorhanden`);
      return {
        name: v.name,
        image: img.blob,
        yawDeg: v.yaw_deg,
        pitchDeg: v.pitch_deg,
        distance: v.distance,
        fovDeg: v.fov_deg,
        weight: v.weight,
      };
    });
    const train: TrainSettings = settingsForQuality(settings.quality, {
      numSplats: settings.num_splats,
      shDegree: settings.sh_degree,
      style: settings.style,
      depthSpread: settings.depth_spread,
      bgMode: settings.bg_mode,
      bgColor: hexToRgb(settings.bg_color),
    });
    const jobId = `local-${Date.now().toString(36)}-${this.counter++}`;
    this.active = { id: jobId, handlers, views, total: 0 };
    this.results.set(jobId, {
      state: { job_id: jobId, status: "running" },
      urls: [],
      previews: [],
      snapshots: [],
    });
    this.post({ type: "start", jobId, views: wviews, settings: train });
    return jobId;
  }

  async cancel(jobId: string): Promise<void> {
    this.post({ type: "cancel", jobId });
  }

  detach(): void {
    this.active = null;
  }

  async finalize(jobId: string): Promise<JobState | null> {
    return this.results.get(jobId)?.state ?? null;
  }

  private emit(type: JobEventType, data: Partial<JobState> & Record<string, unknown>): void {
    this.active?.handlers.onEvent(type, data);
  }

  private fail(message: string): void {
    const job = this.active;
    if (!job) return;
    const r = this.results.get(job.id);
    if (r) r.state = { ...r.state, status: "error", error: message };
    this.emit("error", { error: message });
    this.active = null;
    this.recycleWorker();
  }

  /**
   * A Burn/cubecl panic (e.g. GPU OOM) traps the wasm instance and leaves it
   * unusable, so after any job error the worker is dropped and the next job
   * starts a fresh one (wasm reload + shader compile).
   */
  private recycleWorker(): void {
    this.worker?.terminate();
    this.worker = null;
    this.statusPromise = null;
  }

  private onWorkerMessage(msg: FromWorker): void {
    const job = this.active;
    if (msg.type === "error") {
      if (job && (msg.jobId === null || msg.jobId === job.id)) this.fail(msg.message);
      return;
    }
    if (!job || !("jobId" in msg) || msg.jobId !== job.id) return;
    const result = this.results.get(job.id);
    if (!result) return;

    switch (msg.type) {
      case "plan":
        job.total = msg.plan.totalSteps;
        this.emit("progress", {
          status: "running",
          step: 0,
          total_steps: msg.plan.totalSteps,
          num_splats: msg.plan.numSplats,
        });
        break;
      case "progress": {
        const r = msg.report;
        const data: Partial<JobState> = {
          status: "running",
          stage: `Stufe ${r.stageIndex + 1}/${r.numStages}`,
          step: r.globalStep,
          total_steps: r.totalSteps,
          resolution: r.resolution,
          loss: r.loss,
          recon: r.lossParts?.l1 ?? null,
          num_splats: r.numSplats,
          elapsed_sec: msg.elapsedMs / 1000,
        };
        result.state = { ...result.state, ...data };
        this.emit("progress", data);
        break;
      }
      case "snapshot": {
        const url = URL.createObjectURL(new Blob([msg.plyYup], { type: "application/octet-stream" }));
        result.snapshots.push(url);
        result.urls.push(url);
        this.emit("snapshot", { step: result.state.step, snapshot_ply_yup_url: url });
        break;
      }
      case "done": {
        const mk = (buf: ArrayBuffer) => {
          const u = URL.createObjectURL(new Blob([buf], { type: "application/octet-stream" }));
          result.urls.push(u);
          return u;
        };
        result.yup = mk(msg.plyYup);
        result.colmap = mk(msg.plyColmap);
        result.previews = msg.previews.map((p) => {
          const u = URL.createObjectURL(p.png);
          result.urls.push(u);
          return { name: `${p.name}.png`, label: p.name, url: u };
        });
        const metrics = toStudioMetrics(msg.metrics);
        const quality = toStudioQuality(msg.metrics);
        const cams = {
          ply_coord_system: "colmap",
          num_splats: msg.metrics.numSplats,
          views: job.views.map(({ upload_id: _u, ...v }) => v),
          metrics,
        };
        const cu = URL.createObjectURL(new Blob([JSON.stringify(cams, null, 2)], { type: "application/json" }));
        result.urls.push(cu);
        result.camerasJson = cu;
        result.state = {
          ...result.state,
          status: "done",
          step: job.total || result.state.step,
          num_splats: msg.metrics.numSplats,
          elapsed_sec: msg.metrics.elapsedMs / 1000,
          metrics,
          quality,
        };
        this.emit("done", { status: "done", metrics, quality, num_splats: msg.metrics.numSplats, elapsed_sec: msg.metrics.elapsedMs / 1000 });
        this.active = null;
        break;
      }
      case "cancelled":
        result.state = { ...result.state, status: "cancelled" };
        this.emit("cancelled", { status: "cancelled" });
        this.active = null;
        break;
      default:
        break;
    }
  }

  // ------------------------------------------------------------ results

  plyUrl(jobId: string, coord: PlyFrame): string {
    const r = this.results.get(jobId);
    return (coord === "yup" ? r?.yup : r?.colmap) ?? "";
  }

  artifactUrl(jobId: string, name: string, coord?: PlyFrame): string {
    const r = this.results.get(jobId);
    if (!r) return "#";
    if (name === "scene.ply") return this.plyUrl(jobId, coord ?? "colmap") || "#";
    if (name === "cameras.json") return r.camerasJson ?? "#";
    return r.previews.find((p) => p.name === name)?.url ?? "#";
  }

  previews(jobId: string): ResultPreview[] {
    return this.results.get(jobId)?.previews ?? [];
  }

  releaseJob(jobId: string): void {
    const r = this.results.get(jobId);
    if (!r) return;
    for (const u of r.urls) URL.revokeObjectURL(u);
    this.results.delete(jobId);
  }

  dispose(): void {
    this.active = null;
    for (const id of [...this.results.keys()]) this.releaseJob(id);
    for (const id of [...this.images.keys()]) this.releaseImage(id);
    this.worker?.terminate();
    this.worker = null;
    this.statusPromise = null;
  }
}
