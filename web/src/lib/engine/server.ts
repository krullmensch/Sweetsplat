import {
  api,
  subscribeJob,
  type DemoResult,
  type JobSettings,
  type JobState,
  type JobViewInput,
  type UploadResult,
} from "../api/client";
import type { EngineStatus, JobEventHandlers, PlyFrame, ResultPreview, TrainingEngine } from "./types";

const TERMINAL = new Set(["done", "cancelled", "error"]);

const PREVIEWS = [
  { name: "comparison_grid.png", label: "Vergleichsraster" },
  { name: "showcase_3panel.png", label: "Showcase · 3 Panels" },
  { name: "turntable.gif", label: "Turntable" },
];

/** Wraps the FastAPI backend (uploads, jobs, SSE). Behaviour matches the pre-engine studio. */
export class ServerEngine implements TrainingEngine {
  readonly kind = "server" as const;
  private unsubscribe: (() => void) | null = null;
  private pollTimer: ReturnType<typeof setInterval> | null = null;

  async status(): Promise<EngineStatus> {
    try {
      const h = await api.health();
      const d = String(h.device ?? "").toLowerCase();
      const device = d.includes("mps")
        ? "MPS"
        : d.includes("cuda")
          ? "CUDA"
          : d
            ? d.toUpperCase()
            : h.mps_available
              ? "MPS"
              : h.cuda_available
                ? "CUDA"
                : "CPU";
      if (h.native_brush_available) {
        const backend = h.native_brush_backend ?? "GPU";
        return {
          ok: true,
          kind: "server",
          mock: false,
          label: `Native · Brush (${backend})`,
          detail: `Nativer Rust/Brush-Trainer${h.native_brush_adapter ? ` auf ${h.native_brush_adapter}` : ""} (${backend}) · PyTorch-Fallback: ${device}`,
          problem: null,
        };
      }
      return {
        ok: true,
        kind: "server",
        mock: false,
        label: `Server · ${device}`,
        detail: `Backend ${h.status} · MPS ${h.mps_available ? "ja" : "nein"} · CUDA ${h.cuda_available ? "ja" : "nein"}`,
        problem: null,
      };
    } catch {
      return {
        ok: false,
        kind: "server",
        mock: false,
        label: "Offline · nur lokale PLY-Vorschau",
        detail: "Backend auf 127.0.0.1:8765 starten. Lokale .ply-Vorschau funktioniert auch offline.",
        problem: "Backend offline (127.0.0.1:8765)",
      };
    }
  }

  addImage(file: File): Promise<UploadResult> {
    return api.upload(file);
  }

  releaseImage(): void {
    /* uploads stay on the server */
  }

  loadDemo(): Promise<DemoResult> {
    return api.demoFruits();
  }

  async start(views: JobViewInput[], settings: JobSettings, handlers: JobEventHandlers): Promise<string> {
    this.detach();
    const res = await api.createJob(views, settings);
    const jobId = res.job_id;
    this.unsubscribe = subscribeJob(jobId, {
      onEvent: handlers.onEvent,
      onTransportError: () => this.poll(jobId, handlers),
    });
    return jobId;
  }

  /** Fallback when SSE drops: poll the job until it reaches a terminal state. */
  private poll(jobId: string, handlers: JobEventHandlers): void {
    this.stopPolling();
    this.pollTimer = setInterval(async () => {
      try {
        const s = await api.job(jobId);
        const status = String(s.status);
        if (TERMINAL.has(status)) {
          this.stopPolling();
          handlers.onEvent(status as "done" | "cancelled" | "error", { ...s });
        } else {
          handlers.onEvent("progress", { ...s });
        }
      } catch {
        /* backend hiccup, keep polling */
      }
    }, 1200);
  }

  private stopPolling(): void {
    if (this.pollTimer) clearInterval(this.pollTimer);
    this.pollTimer = null;
  }

  async cancel(jobId: string): Promise<void> {
    await api.cancelJob(jobId);
  }

  detach(): void {
    this.unsubscribe?.();
    this.unsubscribe = null;
    this.stopPolling();
  }

  finalize(jobId: string): Promise<JobState | null> {
    return api.job(jobId);
  }

  plyUrl(jobId: string, coord: PlyFrame): string {
    return api.artifactUrl(jobId, "scene.ply", coord);
  }

  artifactUrl(jobId: string, name: string, coord?: PlyFrame, job?: JobState | null): string {
    if (coord) return api.artifactUrl(jobId, name, coord);
    const key = name.replace(".png", "").replace(".", "_"); // scene.ply -> scene_ply
    const a = job?.artifacts as unknown;
    if (a && typeof a === "object" && !Array.isArray(a)) {
      const v = (a as Record<string, unknown>)[key] ?? (a as Record<string, unknown>)[name];
      if (typeof v === "string") return v.startsWith("/") || v.startsWith("http") ? v : api.artifactUrl(jobId, name);
    }
    return api.artifactUrl(jobId, name);
  }

  previews(jobId: string): ResultPreview[] {
    return PREVIEWS.map((p) => ({ ...p, url: api.artifactUrl(jobId, p.name) }));
  }

  releaseJob(): void {
    /* nothing client-side */
  }

  dispose(): void {
    this.detach();
  }
}
