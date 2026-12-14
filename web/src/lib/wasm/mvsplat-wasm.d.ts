/**
 * Types for the `mvsplat-wasm` alias (vite.config.ts + tsconfig paths): resolves to
 * the wasm-pack output in ./pkg when present, else to ./mock.ts.
 * Shapes mirror `WasmModule` from ./protocol.ts.
 */
import type { DeviceInfo, TrainSettings, WasmTrainer, WasmViewInput } from "./protocol";

export default function init(input?: unknown): Promise<unknown>;
export function initDevice(): Promise<DeviceInfo>;
export function createTrainer(views: WasmViewInput[], settings: TrainSettings): Promise<WasmTrainer>;
