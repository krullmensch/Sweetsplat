import { ServerEngine } from "./server";
import type { TrainingEngine } from "./types";

export type { EngineStatus, TrainingEngine, ResultPreview, PlyFrame } from "./types";

declare const __MVSPLAT_MOCK__: boolean;

type EngineChoice = "browser" | "server" | "auto";

/**
 * `VITE_ENGINE` = browser | server | auto (default).
 * server: the FastAPI backend only. `./browser` (trainer worker + wasm) is never
 *   referenced, so Vite leaves it out of the bundle (desktop/server build).
 * auto: the server if `/api/health` answers, else the browser engine (WebGPU).
 */
export async function selectEngine(): Promise<TrainingEngine> {
  const choice = ((import.meta.env.VITE_ENGINE as string | undefined) ?? "auto") as EngineChoice;
  if (choice === "server") return new ServerEngine();
  if (choice === "auto") {
    const server = new ServerEngine();
    if ((await server.status()).ok) return server;
    const hasGpu = typeof navigator !== "undefined" && "gpu" in navigator;
    const mock = typeof __MVSPLAT_MOCK__ !== "undefined" && __MVSPLAT_MOCK__;
    if (!hasGpu && !mock) return server; // offline server state: local PLY preview only
  }
  const { BrowserEngine } = await import("./browser");
  return new BrowserEngine();
}
