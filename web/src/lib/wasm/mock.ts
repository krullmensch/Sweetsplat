/**
 * MOCK trainer. Stands in for the wasm-pack package (src/lib/wasm/pkg) while
 * it is not built. It does NOT train: it emits a decaying fake loss curve and
 * returns the static demo PLY. The UI labels it "Mock-Engine".
 */
import type {
  DeviceInfo,
  Metrics,
  PlyCoord,
  RenderedImage,
  StepReport,
  TrainPlan,
  TrainSettings,
  WasmTrainer,
  WasmViewInput,
} from "./protocol";

const DEMO = `${import.meta.env.BASE_URL}demo/fruits/`;
const STEP_DELAY_MS = 25;
const sleep = (ms: number) => new Promise<void>((r) => setTimeout(r, ms));

export default async function init(_input?: unknown): Promise<unknown> {
  return undefined;
}

export async function initDevice(): Promise<DeviceInfo> {
  await sleep(150);
  return { adapter: "Mock (kein echtes Training)", backend: "Mock" };
}

/** Small but valid 3DGS PLY (INRIA layout, SH degree 0): a coloured sphere of splats. */
function tinyPly(n = 400): Uint8Array {
  const props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2", "opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"];
  const header =
    `ply\nformat binary_little_endian 1.0\nelement vertex ${n}\n` + props.map((p) => `property float ${p}\n`).join("") + "end_header\n";
  const head = new TextEncoder().encode(header);
  const out = new Uint8Array(head.length + n * props.length * 4);
  out.set(head);
  const f = new Float32Array(out.buffer, head.length, n * props.length);
  const C0 = 0.28209479;
  for (let i = 0; i < n; i++) {
    const t = Math.acos(1 - (2 * (i + 0.5)) / n);
    const p = Math.PI * (1 + Math.sqrt(5)) * i;
    const x = 0.3 * Math.sin(t) * Math.cos(p);
    const y = 0.3 * Math.sin(t) * Math.sin(p);
    const z = 0.3 * Math.cos(t);
    const o = i * props.length;
    f.set([x, y, z, 0, 0, 0, (0.5 + 2 * x - 0.5) / C0, (0.5 + 2 * y - 0.5) / C0, (0.5 + 2 * z - 0.5) / C0, 3, -4, -4, -4, 1, 0, 0, 0], o);
  }
  return out;
}

async function demoPly(coord: PlyCoord): Promise<Uint8Array> {
  try {
    const r = await fetch(DEMO + (coord === "yup" ? "scene.yup.ply" : "scene.ply"));
    if (r.ok) return new Uint8Array(await r.arrayBuffer());
  } catch {
    /* fall through */
  }
  return tinyPly();
}

class MockTrainer implements WasmTrainer {
  private done = 0;
  private readonly total: number;
  private readonly started = performance.now();
  private readonly offsets: number[] = [];

  constructor(
    private views: WasmViewInput[],
    private settings: TrainSettings,
  ) {
    this.total = settings.stages.reduce((a, s) => a + s.steps, 0);
    let acc = 0;
    for (const s of settings.stages) {
      acc += s.steps;
      this.offsets.push(acc);
    }
  }

  plan(): TrainPlan {
    return { stages: this.settings.stages, totalSteps: this.total, numSplats: this.settings.numSplats };
  }

  async step(n: number): Promise<StepReport> {
    await sleep(STEP_DELAY_MS);
    const prev = this.done;
    let stageIndex = this.offsets.findIndex((end) => prev < end);
    if (stageIndex < 0) stageIndex = this.offsets.length - 1;
    const end = this.offsets[stageIndex];
    this.done = Math.min(prev + n, end); // never cross a stage boundary
    const globalStep = this.done;
    const start = stageIndex ? this.offsets[stageIndex - 1] : 0;
    const t = globalStep / this.total;
    const loss = 0.04 + 0.5 * Math.exp(-5 * t) + 0.01 * Math.sin(globalStep * 0.7);
    const finished = globalStep >= end;
    return {
      globalStep,
      totalSteps: this.total,
      stageIndex,
      numStages: this.settings.stages.length,
      stageStep: globalStep - start,
      stageSteps: end - start,
      resolution: this.settings.stages[stageIndex].resolution,
      loss,
      lossParts: { l1: loss * 0.7, ssim: loss * 0.3 },
      numSplats: this.settings.numSplats,
      stageFinished: finished && stageIndex < this.settings.stages.length - 1,
      done: globalStep >= this.total,
    };
  }

  exportPly(coord: PlyCoord): Promise<Uint8Array> {
    return demoPly(coord);
  }

  async renderView(index: number, size: number): Promise<RenderedImage> {
    const v = this.views[index];
    const scale = size / Math.max(v.width, v.height);
    const width = Math.max(1, Math.round(v.width * scale));
    const height = Math.max(1, Math.round(v.height * scale));
    let r = 0, g = 0, b = 0, c = 0;
    for (let i = 0; i < v.rgba.length; i += 4 * 97) {
      if (v.rgba[i + 3] > 127) {
        r += v.rgba[i];
        g += v.rgba[i + 1];
        b += v.rgba[i + 2];
        c++;
      }
    }
    const k = c || 1;
    const rgba = new Uint8Array(width * height * 4);
    for (let i = 0; i < rgba.length; i += 4) {
      rgba[i] = r / k;
      rgba[i + 1] = g / k;
      rgba[i + 2] = b / k;
      rgba[i + 3] = 255;
    }
    return { width, height, rgba };
  }

  async evaluate(): Promise<Metrics> {
    return {
      perView: this.views.map((v) => ({ name: v.name, psnr: null, ssim: null, maskIou: null, bgLeak: null })),
      numSplats: this.settings.numSplats,
      elapsedMs: performance.now() - this.started,
    };
  }

  free(): void {
    /* nothing to release */
  }
}

export async function createTrainer(views: WasmViewInput[], settings: TrainSettings): Promise<WasmTrainer> {
  await sleep(200);
  return new MockTrainer(views, settings);
}
