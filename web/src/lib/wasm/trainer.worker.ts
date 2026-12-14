/// <reference lib="webworker" />
/**
 * Training worker: owns the WASM module + WebGPU device and the trainer.
 * Protocol: see ./protocol.ts. `mvsplat-wasm` is aliased by vite.config.ts to
 * the wasm-pack output (./pkg) or to ./mock.ts when the package is absent.
 */
import * as wasm from "mvsplat-wasm";
import {
  STEP_CHUNK,
  type DeviceInfo,
  type FromWorker,
  type PreviewImage,
  type ToWorker,
  type WasmTrainer,
  type WasmViewInput,
  type WorkerViewInput,
} from "./protocol";

const ctx = self as unknown as DedicatedWorkerGlobalScope;

let ready: Promise<DeviceInfo> | null = null;
let activeJob: string | null = null;
const cancelled = new Set<string>();

function post(msg: FromWorker, transfer: Transferable[] = []): void {
  ctx.postMessage(msg, transfer);
}

/** Exact-size ArrayBuffer for a wasm-returned view, avoiding transfer of unrelated memory. */
function toBuffer(u8: Uint8Array): ArrayBuffer {
  if (u8.byteOffset === 0 && u8.byteLength === u8.buffer.byteLength && u8.buffer instanceof ArrayBuffer) return u8.buffer;
  return u8.slice().buffer as ArrayBuffer;
}

function ensureDevice(): Promise<DeviceInfo> {
  ready ??= (async () => {
    await wasm.default();
    return wasm.initDevice();
  })();
  return ready;
}

async function decodeView(v: WorkerViewInput): Promise<WasmViewInput> {
  const bmp = await createImageBitmap(v.image, { premultiplyAlpha: "none", colorSpaceConversion: "none" });
  try {
    const { width, height } = bmp;
    const canvas = new OffscreenCanvas(width, height);
    const g = canvas.getContext("2d", { willReadFrequently: true });
    if (!g) throw new Error("2D-Canvas nicht verfügbar");
    g.drawImage(bmp, 0, 0);
    const data = g.getImageData(0, 0, width, height).data;
    let hasAlpha = false;
    for (let i = 3; i < data.length; i += 4) {
      if (data[i] < 255) {
        hasAlpha = true;
        break;
      }
    }
    return {
      name: v.name,
      width,
      height,
      rgba: new Uint8Array(data.buffer, data.byteOffset, data.byteLength),
      hasAlpha,
      yawDeg: v.yawDeg,
      pitchDeg: v.pitchDeg,
      distance: v.distance,
      fovDeg: v.fovDeg,
      weight: v.weight,
    };
  } finally {
    bmp.close();
  }
}

async function toPng(width: number, height: number, rgba: Uint8Array): Promise<Blob> {
  const canvas = new OffscreenCanvas(width, height);
  const g = canvas.getContext("2d");
  if (!g) throw new Error("2D-Canvas nicht verfügbar");
  const px = new Uint8ClampedArray(rgba.buffer as ArrayBuffer, rgba.byteOffset, rgba.byteLength);
  g.putImageData(new ImageData(px, width, height), 0, 0);
  return canvas.convertToBlob({ type: "image/png" });
}

async function runJob(msg: Extract<ToWorker, { type: "start" }>): Promise<void> {
  const { jobId } = msg;
  let trainer: WasmTrainer | null = null;
  try {
    await ensureDevice();
    const views: WasmViewInput[] = [];
    for (const v of msg.views) views.push(await decodeView(v));
    if (cancelled.has(jobId)) return void post({ type: "cancelled", jobId });

    trainer = await wasm.createTrainer(views, msg.settings);
    post({ type: "plan", jobId, plan: trainer.plan() });
    const t0 = performance.now();

    for (;;) {
      if (cancelled.has(jobId)) return void post({ type: "cancelled", jobId });
      const report = await trainer.step(STEP_CHUNK);
      post({ type: "progress", jobId, report, elapsedMs: performance.now() - t0 });
      if (report.done) break;
      if (report.stageFinished) {
        const ply = toBuffer(await trainer.exportPly("yup"));
        post({ type: "snapshot", jobId, stageIndex: report.stageIndex, plyYup: ply }, [ply]);
      }
    }

    const plyYup = toBuffer(await trainer.exportPly("yup"));
    const plyColmap = toBuffer(await trainer.exportPly("colmap"));
    const metrics = await trainer.evaluate();
    const previews: PreviewImage[] = [];
    for (let i = 0; i < views.length; i++) {
      const img = await trainer.renderView(i, msg.settings.previewResolution);
      previews.push({ name: views[i].name, png: await toPng(img.width, img.height, img.rgba) });
    }
    post({ type: "done", jobId, plyYup, plyColmap, metrics, previews }, [plyYup, plyColmap]);
  } catch (err) {
    post({ type: "error", jobId, message: err instanceof Error ? err.message : String(err) });
  } finally {
    trainer?.free();
    cancelled.delete(jobId);
    if (activeJob === jobId) activeJob = null;
  }
}

// A wasm panic inside a wasm-bindgen future traps outside our `await`, so the
// job promise never settles. Surface it so the engine can fail the job and
// replace this (now poisoned) worker.
ctx.addEventListener("unhandledrejection", (ev: PromiseRejectionEvent) => {
  const r = ev.reason;
  post({ type: "error", jobId: activeJob, message: r instanceof Error ? r.message : String(r) });
});

ctx.onmessage = (ev: MessageEvent<ToWorker>) => {
  const msg = ev.data;
  switch (msg.type) {
    case "init":
      ensureDevice().then(
        (device) => post({ type: "ready", device }),
        (err) => post({ type: "unsupported", reason: err instanceof Error ? err.message : String(err) }),
      );
      break;
    case "start":
      if (activeJob) {
        post({ type: "error", jobId: msg.jobId, message: "Es läuft bereits ein Training" });
        break;
      }
      activeJob = msg.jobId;
      void runJob(msg);
      break;
    case "cancel":
      if (activeJob === msg.jobId) cancelled.add(msg.jobId);
      break;
  }
};
