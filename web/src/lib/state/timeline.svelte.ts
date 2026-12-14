import {
  api,
  ApiError,
  subscribeRenderJob,
  type JobEventType,
  type RenderDevice,
  type RenderFormat,
  type RenderJobState,
  type RenderQuality,
  type RenderSourceSpec,
} from "../api/client";
import type { OrbitPose } from "../scene/cameraMath";
import { wrap360 } from "../scene/cameraMath";
import {
  evaluateCameraPath,
  generatePreset,
  newKeyframeId,
  type Keyframe,
  type PathInterpolation,
  type PresetKind,
} from "../scene/cameraPath";
import { studio } from "./studio.svelte";

export type ResolutionPreset = "720p" | "1080p" | "square" | "portrait" | "4k" | "custom";
export type RenderBgMode = "viewport" | "black" | "white" | "checker" | "custom";

export const RESOLUTIONS: Record<Exclude<ResolutionPreset, "custom">, { width: number; height: number }> = {
  "720p": { width: 1280, height: 720 },
  "1080p": { width: 1920, height: 1080 },
  square: { width: 1080, height: 1080 },
  portrait: { width: 1080, height: 1920 },
  "4k": { width: 3840, height: 2160 },
};

const TERMINAL = new Set(["done", "cancelled", "error"]);
const POLL_MS = 1000;

function round(v: number, d = 3): number {
  const k = 10 ** d;
  return Math.round(v * k) / k;
}

function clamp(v: number, lo: number, hi: number): number {
  return Math.min(hi, Math.max(lo, v));
}

function errText(err: unknown): string {
  return err instanceof ApiError || err instanceof Error ? err.message : String(err);
}

class TimelineState {
  // path
  keyframes = $state<Keyframe[]>([]);
  durationSec = $state(8);
  interpolation = $state<PathInterpolation>("catmull_rom");
  loop = $state(true);

  // output
  fps = $state(30);
  resolutionPreset = $state<ResolutionPreset>("720p");
  width = $state(1280);
  height = $state(720);
  format = $state<RenderFormat>("mp4");
  quality = $state<RenderQuality>("standard");
  bgMode = $state<RenderBgMode>("viewport");
  bgColor = $state("#050507");
  device = $state<RenderDevice>("auto");

  // ui
  safeFrame = $state(true);
  showPath = $state(true);
  collapsed = $state(false);
  currentTime = $state(0);
  playing = $state(false);
  selectedKeyframeId = $state<string | null>(null);

  // render job
  renderId = $state<string | null>(null);
  renderJob = $state<RenderJobState | null>(null);
  renderStarting = $state(false);
  ffmpegAvailable = $state<boolean | null>(null);

  private raf = 0;
  private lastTs: number | null = null;
  private unsubscribe: (() => void) | null = null;
  private pollTimer: ReturnType<typeof setTimeout> | null = null;

  // ------------------------------------------------------------ derived

  get sorted(): Keyframe[] {
    return [...this.keyframes].sort((a, b) => a.time_sec - b.time_sec);
  }

  get selected(): Keyframe | undefined {
    return this.keyframes.find((k) => k.id === this.selectedKeyframeId);
  }

  get rendering(): boolean {
    return !!this.renderJob && !TERMINAL.has(String(this.renderJob.status));
  }

  get totalFrames(): number {
    return Math.max(2, Math.round(this.durationSec * this.fps));
  }

  /** German reason why rendering is impossible right now, or null. */
  get renderBlocker(): string | null {
    if (studio.engineKind !== "server") return "Video-Render braucht den lokalen Server (studio serve)";
    if (!studio.online) return studio.status?.problem ?? "Server nicht erreichbar";
    if (!studio.splatSource) return studio.splat ? "Dieser Splat liegt nur im Browser" : "Erst einen Splat laden";
    if (!this.keyframes.length) return "Mindestens ein Keyframe nötig";
    if (this.format !== "gif" && this.ffmpegAvailable === false) return "ffmpeg fehlt: nur GIF möglich";
    return null;
  }

  poseAt(t: number): OrbitPose {
    return evaluateCameraPath(this.keyframes, t, this.durationSec, this.interpolation, this.loop);
  }

  // ------------------------------------------------------------ setup

  /** First visit of the Render tab: seed an empty timeline with a sensible preset. */
  ensureInitialized(): void {
    void this.refreshCapabilities();
    if (this.keyframes.length) return;
    this.applyPreset(studio.views.filter((v) => v.visible).length >= 2 ? "tour" : "turntable", false);
  }

  async refreshCapabilities(): Promise<void> {
    if (studio.engineKind !== "server") return;
    try {
      const h = await api.health();
      this.ffmpegAvailable = typeof h.ffmpeg_available === "boolean" ? h.ffmpeg_available : null;
    } catch {
      /* keep last known */
    }
  }

  setResolutionPreset(p: ResolutionPreset): void {
    this.resolutionPreset = p;
    if (p !== "custom") {
      this.width = RESOLUTIONS[p].width;
      this.height = RESOLUTIONS[p].height;
    }
  }

  /** Change the duration and stretch keyframe times with it. */
  setDuration(d: number): void {
    const next = clamp(round(d, 2), 0.5, 120);
    const k = next / this.durationSec;
    this.keyframes = this.keyframes.map((kf) => ({ ...kf, time_sec: round(clamp(kf.time_sec * k, 0, next)) }));
    this.durationSec = next;
    this.currentTime = clamp(this.currentTime * k, 0, next);
  }

  // ------------------------------------------------------------ playback

  seek(t: number): void {
    this.currentTime = clamp(t, 0, this.durationSec);
    this.applyCurrentPose();
  }

  applyCurrentPose(): void {
    if (!this.keyframes.length) return;
    if (studio.turntable) studio.turntable = false;
    studio.activeViewId = null;
    studio.viewport?.setPoseImmediate(this.poseAt(this.currentTime));
  }

  play(): void {
    if (this.playing || !this.keyframes.length) return;
    if (!this.loop && this.currentTime >= this.durationSec - 1e-3) this.currentTime = 0;
    studio.turntable = false;
    studio.activeViewId = null;
    this.playing = true;
    this.lastTs = null;
    studio.viewport?.setPathPlayback(true);
    this.raf = requestAnimationFrame(this.frame);
  }

  pause(): void {
    if (!this.playing) return;
    this.playing = false;
    cancelAnimationFrame(this.raf);
    this.raf = 0;
    studio.viewport?.setPathPlayback(false);
  }

  togglePlay(): void {
    if (this.playing) this.pause();
    else this.play();
  }

  rewind(): void {
    this.seek(0);
  }

  private readonly frame = (ts: number): void => {
    if (!this.playing) return;
    const dt = this.lastTs === null ? 0 : Math.min(0.1, (ts - this.lastTs) / 1000);
    this.lastTs = ts;
    let t = this.currentTime + dt;
    if (t >= this.durationSec) {
      if (this.loop) t %= this.durationSec;
      else {
        this.currentTime = this.durationSec;
        this.applyCurrentPose();
        this.pause();
        return;
      }
    }
    this.currentTime = t;
    studio.viewport?.setPoseImmediate(this.poseAt(t));
    this.raf = requestAnimationFrame(this.frame);
  };

  // ------------------------------------------------------------ keyframes

  private cameraPose(): OrbitPose {
    return studio.viewport?.getPose() ?? studio.pose;
  }

  private poseFields(p: OrbitPose): Pick<Keyframe, "yaw_deg" | "pitch_deg" | "distance" | "fov_deg"> {
    return {
      yaw_deg: round(wrap360(p.yaw_deg), 2),
      pitch_deg: round(clamp(p.pitch_deg, -89.5, 89.5), 2),
      distance: round(clamp(p.distance, 0.3, 20)),
      fov_deg: round(clamp(p.fov_deg, 10, 110), 2),
    };
  }

  /** `K`: update the keyframe under the playhead, else insert a new one from the camera. */
  addKeyframeAtPlayhead(pose: OrbitPose = this.cameraPose(), time = this.currentTime): Keyframe {
    const t = round(clamp(time, 0, this.durationSec));
    const hit = this.keyframes.find((k) => Math.abs(k.time_sec - t) < 0.5 / this.fps);
    if (hit) {
      this.updateKeyframe(hit.id, this.poseFields(pose));
      this.selectedKeyframeId = hit.id;
      return { ...hit, ...this.poseFields(pose) };
    }
    const kf: Keyframe = { id: newKeyframeId(), time_sec: t, hold_sec: 0, easing: "spline", ...this.poseFields(pose) };
    this.keyframes = [...this.keyframes, kf];
    this.selectedKeyframeId = kf.id;
    return kf;
  }

  /** Double-click on the track: new keyframe on the current path (the path shape is kept). */
  insertKeyframeAt(time: number): void {
    const pose = this.keyframes.length ? this.poseAt(time) : this.cameraPose();
    this.addKeyframeAtPlayhead(pose, time);
    this.seek(time);
  }

  captureCameraInto(id: string): void {
    this.updateKeyframe(id, this.poseFields(this.cameraPose()));
  }

  updateKeyframe(id: string, patch: Partial<Omit<Keyframe, "id">>): void {
    this.keyframes = this.keyframes.map((k) => {
      if (k.id !== id) return k;
      // Clamp to the backend's KeyframeIn limits (views allow wider pitch / distance ranges).
      const next = { ...k, ...patch };
      next.time_sec = round(clamp(next.time_sec, 0, this.durationSec));
      next.hold_sec = round(clamp(next.hold_sec, 0, this.durationSec));
      next.pitch_deg = clamp(next.pitch_deg, -89.5, 89.5);
      next.distance = clamp(next.distance, 0.3, 20);
      next.fov_deg = clamp(next.fov_deg, 10, 110);
      return next;
    });
  }

  deleteKeyframe(id: string): void {
    this.keyframes = this.keyframes.filter((k) => k.id !== id);
    if (this.selectedKeyframeId === id) this.selectedKeyframeId = null;
  }

  duplicateKeyframe(id: string): void {
    const k = this.keyframes.find((x) => x.id === id);
    if (!k) return;
    let t = Math.min(this.durationSec, k.time_sec + 0.5);
    if (t - k.time_sec < 0.05) t = Math.max(0, k.time_sec - 0.5);
    const copy: Keyframe = { ...k, id: newKeyframeId(), time_sec: round(t) };
    this.keyframes = [...this.keyframes, copy];
    this.selectKeyframe(copy.id);
  }

  /** Even spacing; a looping path keeps one gap free for the closing segment. */
  distributeKeyframes(): void {
    const s = this.sorted;
    const n = s.length;
    if (n < 2) return;
    const step = this.loop ? this.durationSec / n : this.durationSec / (n - 1);
    const times = new Map(s.map((k, i) => [k.id, round(i * step)]));
    this.keyframes = this.keyframes.map((k) => ({ ...k, time_sec: times.get(k.id) ?? k.time_sec }));
    this.applyCurrentPose();
  }

  selectKeyframe(id: string | null, jump = true): void {
    this.selectedKeyframeId = id;
    const k = id ? this.keyframes.find((x) => x.id === id) : undefined;
    if (k && jump) {
      this.pause();
      this.seek(k.time_sec);
    }
  }

  applyPreset(kind: PresetKind, announce = true): void {
    this.pause();
    const r = generatePreset(kind, {
      views: studio.views,
      pose: this.cameraPose(),
      durationSec: this.durationSec,
    });
    this.keyframes = r.keyframes;
    this.interpolation = r.interpolation;
    this.loop = r.loop;
    this.selectedKeyframeId = null;
    this.seek(0);
    if (announce) studio.flash(`Kamerapfad: ${r.keyframes.length} Keyframes`);
  }

  // ------------------------------------------------------------ render

  private bgValue(): string {
    switch (this.bgMode) {
      case "viewport":
        return "#050507";
      case "black":
        return "black";
      case "white":
        return "white";
      case "checker":
        return "checker";
      default:
        return /^#[0-9a-f]{6}$/i.test(this.bgColor) ? this.bgColor : "black";
    }
  }

  private async resolveSource(): Promise<RenderSourceSpec | null> {
    const src = studio.splatSource;
    if (!src) return null;
    // Viewport shows local PLYs as Y-up unless the COLMAP flip is on.
    const coord = studio.flipLocalPly ? "colmap" : "yup";
    if (src.kind === "demo") return { kind: "demo" };
    if (src.kind === "job") return { kind: "job", job_id: src.job_id, filename: src.filename };
    if (src.kind === "upload") return { kind: "upload", splat_id: src.splat_id, coord };
    const up = await api.uploadSplat(src.file);
    // Cache: re-renders reuse the uploaded copy.
    if (studio.splatSource === src) studio.splatSource = { kind: "upload", splat_id: up.splat_id, filename: up.filename };
    return { kind: "upload", splat_id: up.splat_id, coord };
  }

  async startRender(): Promise<void> {
    if (this.rendering || this.renderStarting) return;
    const blocker = this.renderBlocker;
    if (blocker) {
      studio.flash(blocker, "error");
      return;
    }
    this.pause();
    this.renderStarting = true;
    this.stopTracking();
    try {
      const source = await this.resolveSource();
      if (!source) throw new Error("Kein renderbarer Splat");
      const res = await api.createRenderJob({
        source,
        keyframes: this.sorted.map((k) => ({
          time_sec: k.time_sec,
          hold_sec: k.hold_sec,
          yaw_deg: k.yaw_deg,
          pitch_deg: k.pitch_deg,
          distance: k.distance,
          fov_deg: k.fov_deg,
          easing: k.easing,
          label: k.label ?? null,
        })),
        interpolation: this.interpolation,
        loop: this.loop,
        settings: {
          width: Math.round(clamp(this.width, 64, 4096)),
          height: Math.round(clamp(this.height, 64, 4096)),
          fps: this.fps,
          duration_sec: this.durationSec,
          format: this.format,
          quality: this.quality,
          bg_color: this.bgValue(),
          device: this.device,
        },
      });
      this.renderId = res.render_id;
      this.renderJob = { render_id: res.render_id, status: res.status, total_frames: res.total_frames ?? this.totalFrames, frame: 0 };
      this.track(res.render_id);
    } catch (err) {
      studio.flash(`Render konnte nicht starten: ${errText(err)}`, "error");
    } finally {
      this.renderStarting = false;
    }
  }

  async cancelRender(): Promise<void> {
    if (!this.renderId) return;
    try {
      await api.cancelRenderJob(this.renderId);
    } catch (err) {
      studio.flash(`Abbrechen fehlgeschlagen: ${errText(err)}`, "error");
    }
  }

  private track(renderId: string): void {
    this.unsubscribe = subscribeRenderJob(renderId, {
      onEvent: (type, data) => this.onRenderEvent(renderId, type, data),
      // Stream dropped (server restart, proxy timeout): fall back to polling.
      onTransportError: () => this.poll(renderId),
    });
  }

  private onRenderEvent(renderId: string, type: JobEventType, data: Partial<RenderJobState>): void {
    if (this.renderId !== renderId) return;
    const status = type === "progress" || type === "snapshot" ? (data.status ?? this.renderJob?.status ?? "running") : type;
    this.merge({ ...data, status });
    if (TERMINAL.has(String(status))) void this.finish(renderId);
  }

  private merge(data: Partial<RenderJobState>): void {
    const prev = this.renderJob ?? { render_id: this.renderId ?? "", status: "running" };
    this.renderJob = { ...prev, ...data } as RenderJobState;
  }

  private poll(renderId: string): void {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.pollTimer = setTimeout(async () => {
      this.pollTimer = null;
      if (this.renderId !== renderId) return;
      try {
        const st = await api.renderJob(renderId);
        if (this.renderId !== renderId) return;
        this.renderJob = st;
        if (TERMINAL.has(String(st.status))) {
          void this.finish(renderId);
          return;
        }
      } catch (err) {
        // Server restarted and forgot the job: stop instead of polling forever.
        if (err instanceof ApiError && err.status === 404) {
          this.merge({ status: "error", error: "Render-Job auf dem Server nicht mehr vorhanden" });
          void this.finish(renderId);
          return;
        }
      }
      this.poll(renderId);
    }, POLL_MS);
  }

  private async finish(renderId: string): Promise<void> {
    this.stopTracking();
    try {
      const full = await api.renderJob(renderId);
      if (this.renderId === renderId) this.renderJob = full;
    } catch {
      /* keep streamed state */
    }
    const st = this.renderJob;
    if (!st || this.renderId !== renderId) return;
    if (st.status === "done") studio.flash("Video fertig gerendert");
    else if (st.status === "cancelled") studio.flash("Render abgebrochen");
    else if (st.status === "error") studio.flash(`Render fehlgeschlagen: ${st.error ?? "unbekannter Fehler"}`, "error");
  }

  stopTracking(): void {
    this.unsubscribe?.();
    this.unsubscribe = null;
    if (this.pollTimer) clearTimeout(this.pollTimer);
    this.pollTimer = null;
  }

  dispose(): void {
    this.pause();
    this.stopTracking();
  }
}

export const timeline = new TimelineState();
