import {
  ApiError,
  withYup,
  type DemoResult,
  type HistoryPoint,
  type JobEventType,
  type JobSettings,
  type JobState,
  type Metrics,
  type QualityReport,
  type PerViewMetric,
  type UploadResult,
} from "../api/client";
import { selectEngine, type EngineStatus, type ResultPreview, type TrainingEngine } from "../engine";
import type { OrbitPose } from "../scene/cameraMath";
import { wrap360 } from "../scene/cameraMath";
import type { ViewportScene } from "../scene/ViewportScene";

export interface PlacedView extends OrbitPose {
  id: string;
  upload_id: string;
  name: string;
  filename: string;
  width: number;
  height: number;
  has_alpha: boolean;
  url: string;
  weight: number;
  visible: boolean;
}

export type SplatKind = "demo" | "snapshot" | "final" | "local";

export interface SplatInfo {
  kind: SplatKind;
  label: string;
  numSplats: number;
}

/** Where the PLY shown in the viewport lives, so the backend can render it to video. */
export type SplatSource =
  | { kind: "demo" }
  | { kind: "job"; job_id: string; filename: string }
  | { kind: "upload"; splat_id: string; filename: string }
  | { kind: "local"; file: File };

export type InspectorTab = "views" | "training" | "result" | "render";

const TERMINAL = new Set(["done", "cancelled", "error"]);
const DEFAULT_POSE: OrbitPose = { yaw_deg: 0, pitch_deg: 0, distance: 2.4, fov_deg: 48 };

let idCounter = 0;
const newId = () => `v${Date.now().toString(36)}${(idCounter++).toString(36)}`;

function round(v: number, d: number): number {
  const k = 10 ** d;
  return Math.round(v * k) / k;
}

class StudioState {
  // engine (browser WASM trainer or server backend)
  engine = $state.raw<TrainingEngine | null>(null);
  status = $state<EngineStatus | null>(null);
  healthChecked = $state(false);

  // placed views
  views = $state<PlacedView[]>([]);
  activeViewId = $state<string | null>(null);
  hoverViewId = $state<string | null>(null);

  // viewport
  pose = $state<OrbitPose>({ ...DEFAULT_POSE });
  showGrid = $state(true);
  showCards = $state(true);
  showFrustums = $state(true);
  showBounds = $state(false);
  turntable = $state(false);
  flipLocalPly = $state(false);

  // splat
  splat = $state<SplatInfo | null>(null);
  splatLoading = $state<string | null>(null);
  splatSource = $state.raw<SplatSource | null>(null);

  // training
  settings = $state<JobSettings>({
    quality: "standard",
    style: "staggered",
    num_splats: 8000,
    sh_degree: 3,
    depth_spread: 0.92,
    bg_mode: "any",
    bg_color: "#000000",
    device: "auto",
  });
  jobId = $state<string | null>(null);
  job = $state<JobState | null>(null);
  history = $state<HistoryPoint[]>([]);
  starting = $state(false);

  // demo
  demo = $state<DemoResult | null>(null);

  // ui
  tab = $state<InspectorTab>("views");
  busy = $state<string | null>(null);
  notice = $state<{ kind: "info" | "error"; text: string } | null>(null);

  viewport: ViewportScene | null = null;
  private noticeTimer: ReturnType<typeof setTimeout> | null = null;
  private lastSnapshotUrl: string | null = null;

  // ------------------------------------------------------------ derived

  get running(): boolean {
    return !!this.job && !TERMINAL.has(String(this.job.status));
  }

  get online(): boolean {
    return !!this.status?.ok;
  }

  get engineKind(): "browser" | "server" | null {
    return this.engine?.kind ?? null;
  }

  get activeView(): PlacedView | undefined {
    return this.views.find((v) => v.id === this.activeViewId);
  }

  get progress(): number {
    const j = this.job;
    if (!j) return 0;
    if (j.status === "done") return 1;
    const total = j.total_steps ?? 0;
    return total > 0 ? Math.min(1, (j.step ?? 0) / total) : 0;
  }

  /** Download/preview URL of a job artifact for the active engine. */
  artifactUrl(name: string, coord?: "yup" | "colmap"): string {
    if (!this.engine || !this.jobId) return "#";
    return this.engine.artifactUrl(this.jobId, name, coord, this.job);
  }

  get previews(): ResultPreview[] {
    return this.engine && this.jobId ? this.engine.previews(this.jobId) : [];
  }

  /** Link for the header export: final job PLY first, then the demo's prebuilt PLY. */
  get exportPlyUrl(): string | null {
    if (this.jobId && this.job?.status === "done") {
      return this.artifactUrl("scene.ply");
    }
    return this.demo?.prebuilt_ply_url ?? null;
  }

  get metrics(): Metrics | null {
    return (this.job?.metrics as Metrics | null | undefined) ?? (this.jobId ? null : (this.demo?.prebuilt_metrics ?? null));
  }

  /** Sweet-spot widths and cross-talk of the finished job (none for the demo or PyTorch jobs). */
  get quality(): QualityReport | null {
    return this.job?.quality ?? null;
  }

  get perViewMetrics(): { name: string; psnr: number | null; ssim: number | null; mask_iou: number | null; bg_leak: number | null }[] {
    const m = this.metrics as Record<string, unknown> | null;
    if (!m) return [];
    const raw = (m.per_view ?? m.views ?? m.per_view_metrics) as unknown;
    let rows: [string, PerViewMetric][] = [];
    if (Array.isArray(raw)) {
      rows = raw.map((r, i) => [String((r as PerViewMetric).name ?? this.views[i]?.name ?? `view_${i}`), r as PerViewMetric]);
    } else if (raw && typeof raw === "object") {
      rows = Object.entries(raw as Record<string, PerViewMetric>);
    } else {
      // evaluate_views() shape: { [view name]: { psnr_fg, psnr_full, ssim, mask_iou, bg_leak_mean } }
      rows = Object.entries(m).filter(([, v]) => v !== null && typeof v === "object" && !Array.isArray(v)) as [string, PerViewMetric][];
    }
    const num = (o: PerViewMetric, ...keys: string[]): number | null => {
      for (const k of keys) {
        const v = o[k];
        if (typeof v === "number" && Number.isFinite(v)) return v;
      }
      return null;
    };
    return rows.map(([name, o]) => ({
      name,
      psnr: num(o, "psnr_fg", "psnr", "psnr_full", "PSNR"),
      ssim: num(o, "ssim", "SSIM"),
      mask_iou: num(o, "mask_iou", "iou", "maskIoU"),
      bg_leak: num(o, "bg_leak_mean", "bg_leak", "background_leak"),
    }));
  }

  /** Visual-hull coverage per view, matched by index or by view name. */
  coverageFor(view: PlacedView, index: number): number | null {
    const c = this.job?.vh_coverage_pct as unknown;
    if (c == null) return null;
    if (typeof c === "number") return c;
    if (Array.isArray(c)) {
      const v = c[index];
      return typeof v === "number" ? v : null;
    }
    if (typeof c === "object") {
      const rec = c as Record<string, unknown>;
      const v = rec[view.name] ?? rec[view.upload_id] ?? rec[String(index)];
      return typeof v === "number" ? v : null;
    }
    return null;
  }

  // ------------------------------------------------------------ notices

  flash(text: string, kind: "info" | "error" = "info"): void {
    this.notice = { kind, text };
    if (this.noticeTimer) clearTimeout(this.noticeTimer);
    this.noticeTimer = setTimeout(() => (this.notice = null), kind === "error" ? 7000 : 3500);
  }

  private fail(err: unknown, prefix: string): void {
    const msg = err instanceof ApiError || err instanceof Error ? err.message : String(err);
    this.flash(`${prefix}: ${msg}`, "error");
  }

  // ------------------------------------------------------------ backend

  /** Pick the engine once (VITE_ENGINE / auto) and probe it. */
  async initEngine(): Promise<void> {
    if (!this.engine) this.engine = await selectEngine();
    if (typeof window !== "undefined" && !this.downloadListener) {
      // Dispatched by the native desktop shell after it saved a file to ~/Downloads.
      this.downloadListener = (e: Event) => {
        const d = (e as CustomEvent).detail;
        const where = typeof d === "string" ? d : (d?.path ?? d?.filename ?? d?.name ?? "");
        this.flash(where ? `Gespeichert: ${where}` : "Datei in Downloads gespeichert");
      };
      window.addEventListener("mvsplat:download", this.downloadListener);
    }
    await this.refreshHealth();
  }

  async refreshHealth(): Promise<void> {
    if (!this.engine) return;
    this.status = await this.engine.status();
    this.healthChecked = true;
  }

  private downloadListener: ((e: Event) => void) | null = null;

  dispose(): void {
    if (this.downloadListener && typeof window !== "undefined") {
      window.removeEventListener("mvsplat:download", this.downloadListener);
      this.downloadListener = null;
    }
    this.stopTracking();
    this.engine?.dispose();
  }

  // ------------------------------------------------------------ views

  private placeFromUpload(u: UploadResult, pose: OrbitPose, name?: string): PlacedView {
    return {
      id: newId(),
      upload_id: u.upload_id,
      name: name ?? u.filename.replace(/\.[^.]+$/, ""),
      filename: u.filename,
      width: u.width,
      height: u.height,
      has_alpha: u.has_alpha,
      url: u.url,
      yaw_deg: round(wrap360(pose.yaw_deg), 2),
      pitch_deg: round(pose.pitch_deg, 2),
      distance: round(pose.distance, 3),
      fov_deg: round(pose.fov_deg, 2),
      weight: 1,
      visible: true,
    };
  }

  /**
   * Upload images and place them at the current camera perspective.
   * With several files the first takes the current pose and the rest are
   * spread around the orbit at 360°/N from there.
   */
  async addImages(files: File[]): Promise<void> {
    const images = files.filter((f) => /^image\/(png|jpe?g|webp|heic|heif|heic-sequence|heif-sequence)$/.test(f.type) || /\.(png|jpe?g|webp|heic|heif)$/i.test(f.name));
    if (!images.length) return;
    const base = this.viewport?.getPose() ?? this.pose;
    const step = 360 / images.length;
    const engine = this.engine;
    if (!engine) return;
    const local = engine.kind === "browser";
    this.busy = local
      ? images.length > 1 ? `${images.length} Bilder werden geladen…` : "Bild wird geladen…"
      : images.length > 1 ? `${images.length} Bilder werden hochgeladen…` : "Bild wird hochgeladen…";
    try {
      const results = await Promise.all(images.map((f) => engine.addImage(f)));
      const placed = results.map((u, i) => this.placeFromUpload(u, { ...base, yaw_deg: base.yaw_deg + i * step }));
      this.views = [...this.views, ...placed];
      this.activeViewId = placed[placed.length - 1]?.id ?? this.activeViewId;
      this.tab = "views";
      this.flash(placed.length === 1 ? `„${placed[0].name}“ bei ${placed[0].yaw_deg.toFixed(0)}° platziert` : `${placed.length} Ansichten platziert`);
    } catch (err) {
      this.fail(err, "Upload fehlgeschlagen");
    } finally {
      this.busy = null;
    }
  }

  updateView(id: string, patch: Partial<PlacedView>): void {
    this.views = this.views.map((v) => (v.id === id ? { ...v, ...patch } : v));
  }

  removeView(id: string): void {
    const v = this.views.find((x) => x.id === id);
    if (v) this.engine?.releaseImage(v.upload_id);
    this.views = this.views.filter((v) => v.id !== id);
    if (this.activeViewId === id) this.activeViewId = null;
  }

  clearViews(): void {
    for (const v of this.views) this.engine?.releaseImage(v.upload_id);
    this.views = [];
    this.activeViewId = null;
  }

  flyToView(id: string): void {
    const v = this.views.find((x) => x.id === id);
    if (!v) return;
    if (this.turntable) this.turntable = false;
    this.activeViewId = id;
    this.viewport?.flyTo({
      yaw_deg: v.yaw_deg,
      pitch_deg: v.pitch_deg,
      distance: v.distance,
      fov_deg: v.fov_deg,
    });
  }

  takeCameraPose(id: string): void {
    const p = this.viewport?.getPose() ?? this.pose;
    this.updateView(id, {
      yaw_deg: round(p.yaw_deg, 2),
      pitch_deg: round(p.pitch_deg, 2),
      distance: round(p.distance, 3),
      fov_deg: round(p.fov_deg, 2),
    });
  }

  distributeEvenly(): void {
    const n = this.views.length;
    if (!n) return;
    const start = this.views[0].yaw_deg;
    this.views = this.views.map((v, i) => ({ ...v, yaw_deg: round(wrap360(start + (i * 360) / n), 2) }));
  }

  // ------------------------------------------------------------ splats

  async loadPlyUrl(url: string, kind: SplatKind, label: string, source: SplatSource | null = null): Promise<void> {
    const vp = this.viewport;
    if (!vp) return;
    this.splatLoading = label;
    try {
      const r = await vp.loadSplatUrl(url);
      if (r) {
        this.splat = { kind, label, numSplats: r.numSplats };
        this.splatSource = source;
        this.flipLocalPly = false;
      }
    } catch (err) {
      this.fail(err, "PLY-Vorschau fehlgeschlagen");
    } finally {
      if (this.splatLoading === label) this.splatLoading = null;
    }
  }

  async loadLocalPly(file: File): Promise<void> {
    const vp = this.viewport;
    if (!vp) return;
    this.splatLoading = file.name;
    try {
      const bytes = new Uint8Array(await file.arrayBuffer());
      const r = await vp.loadSplatBytes(bytes, file.name, this.flipLocalPly);
      if (r) {
        this.splat = { kind: "local", label: file.name, numSplats: r.numSplats };
        this.splatSource = { kind: "local", file };
        this.flash(`${file.name} geladen${this.flipLocalPly ? " (COLMAP → Y-up gedreht)" : ""}`);
      }
    } catch (err) {
      this.fail(err, "PLY konnte nicht gelesen werden");
    } finally {
      if (this.splatLoading === file.name) this.splatLoading = null;
    }
  }

  toggleFlip(): void {
    this.flipLocalPly = !this.flipLocalPly;
    this.viewport?.setSplatFlip(this.flipLocalPly);
  }

  clearSplat(): void {
    this.viewport?.clearSplat();
    this.splat = null;
    this.splatSource = null;
    this.splatLoading = null;
  }

  // ------------------------------------------------------------ demo

  async loadDemo(): Promise<void> {
    if (!this.engine) return;
    this.busy = "3-Früchte-Demo wird geladen…";
    try {
      const d = await this.engine.loadDemo();
      for (const v of this.views) this.engine.releaseImage(v.upload_id);
      this.demo = d;
      this.views = d.views.map((v) => ({ ...this.placeFromUpload(v, v, v.name), weight: v.weight ?? 1 }));
      this.activeViewId = this.views[0]?.id ?? null;
      this.tab = "views";
      const yup = d.prebuilt_yup_ply_url ?? (d.prebuilt_ply_url ? withYup(d.prebuilt_ply_url) : null);
      if (yup) void this.loadPlyUrl(yup, "demo", "Demo-Splat", { kind: "demo" });
      if (this.views[0]) this.viewport?.flyTo({ ...this.views[0], distance: this.views[0].distance * 1.25 });
      this.flash(`Demo geladen: ${d.views.length} Ansichten`);
    } catch (err) {
      this.fail(err, "Demo nicht verfügbar");
    } finally {
      this.busy = null;
    }
  }

  // ------------------------------------------------------------ training

  async startTraining(): Promise<void> {
    if (this.running || this.starting) return;
    const views = this.views.filter((v) => v.visible);
    if (!views.length) {
      this.flash("Mindestens eine sichtbare Ansicht nötig", "error");
      return;
    }
    const engine = this.engine;
    if (!engine) return;
    this.starting = true;
    this.stopTracking();
    try {
      const payload = views.map((v) => ({
        upload_id: v.upload_id,
        name: v.name,
        yaw_deg: v.yaw_deg,
        pitch_deg: v.pitch_deg,
        distance: v.distance,
        fov_deg: v.fov_deg,
        weight: v.weight,
      }));
      if (this.jobId) engine.releaseJob(this.jobId);
      let jobId = "";
      jobId = await engine.start(payload, $state.snapshot(this.settings), {
        onEvent: (type, data) => this.onJobEvent(jobId, type, data),
      });
      this.jobId = jobId;
      this.job = { job_id: jobId, status: "queued" };
      this.history = [];
      this.lastSnapshotUrl = null;
    } catch (err) {
      this.fail(err, "Training konnte nicht starten");
    } finally {
      this.starting = false;
    }
  }

  async cancelTraining(): Promise<void> {
    if (!this.jobId || !this.engine) return;
    try {
      await this.engine.cancel(this.jobId);
    } catch (err) {
      this.fail(err, "Abbrechen fehlgeschlagen");
    }
  }

  private mergeJob(data: Partial<JobState>): void {
    const prev = this.job ?? { job_id: this.jobId ?? "", status: "running" };
    const next: JobState = { ...prev, ...data } as JobState;
    this.job = next;
    if (Array.isArray(data.history) && data.history.length) {
      this.history = data.history;
    } else if (typeof data.step === "number" && (typeof data.loss === "number" || typeof data.recon === "number")) {
      const last = this.history[this.history.length - 1];
      if (!last || last.step !== data.step) {
        const hist = [...this.history, { step: data.step, loss: data.loss ?? null, recon: data.recon ?? null }];
        this.history = hist.length > 2000 ? hist.slice(hist.length - 2000) : hist;
      }
    }
    const snap = data.snapshot_ply_yup_url;
    if (snap && snap !== this.lastSnapshotUrl && this.running) {
      this.lastSnapshotUrl = snap;
      void this.loadPlyUrl(
        snap.startsWith("blob:") ? snap : withYup(snap),
        "snapshot",
        `Snapshot · Schritt ${data.step ?? next.step ?? "?"}`,
        this.jobSourceFromUrl(snap),
      );
    }
  }

  private async finish(jobId: string): Promise<void> {
    try {
      const full = await this.engine?.finalize(jobId);
      if (this.jobId !== jobId) return;
      if (full) this.job = full;
      if (Array.isArray(full?.history) && full.history.length) this.history = full.history;
    } catch {
      /* keep streamed state */
    }
    if (this.jobId !== jobId) return;
    const status = this.job?.status;
    if (status === "done") {
      const source: SplatSource | null = this.engine?.kind === "server" ? { kind: "job", job_id: jobId, filename: "scene.ply" } : null;
      await this.loadPlyUrl(this.engine?.plyUrl(jobId, "yup") ?? "", "final", "Finales Modell", source);
      this.flash("Training abgeschlossen");
      this.tab = "result";
    } else if (status === "cancelled") {
      this.flash("Training abgebrochen");
    } else if (status === "error") {
      this.flash(`Training fehlgeschlagen: ${this.job?.error ?? "unbekannter Fehler"}`, "error");
    }
  }

  /** Engine events for the running job (server SSE or browser worker). */
  private onJobEvent(jobId: string, type: JobEventType, data: Partial<JobState> & Record<string, unknown>): void {
    if (this.jobId !== jobId) return;
    if (type === "error") {
      const msg = typeof data.error === "string" ? data.error : typeof data.message === "string" ? data.message : null;
      this.mergeJob({ ...data, status: "error", error: msg ?? this.job?.error ?? null });
      void this.finish(jobId);
      return;
    }
    if (type === "done" || type === "cancelled") {
      this.mergeJob({ ...data, status: type });
      void this.finish(jobId);
      return;
    }
    if (type === "snapshot" && !data.snapshot_ply_yup_url) {
      const url = data.url ?? data.ply_url ?? data.snapshot_url;
      if (typeof url === "string") data = { ...data, snapshot_ply_yup_url: url };
    }
    this.mergeJob(data);
  }

  /** Server artifact URL `/api/jobs/{id}/artifacts/{file}.ply` -> render source; blobs have none. */
  private jobSourceFromUrl(url: string): SplatSource | null {
    const m = /\/api\/jobs\/([^/?#]+)\/artifacts\/([^/?#]+\.ply)/.exec(url);
    return m ? { kind: "job", job_id: decodeURIComponent(m[1]), filename: decodeURIComponent(m[2]) } : null;
  }

  stopTracking(): void {
    this.engine?.detach();
  }
}

export const studio = new StudioState();
