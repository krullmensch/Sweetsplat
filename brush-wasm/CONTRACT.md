# mvsplat-wasm contract

Rust crate that trains multi-view anamorphic 3D Gaussian Splats in the browser
(WebGPU) and natively (wgpu/Metal), on top of Brush's differentiable rasterizer.

Source of truth for all JS-visible types: `../web/src/lib/wasm/protocol.ts`.
Source of truth for the algorithm: the Python pipeline in `../src/multiview_splat/`
(`ingest.py`, `cameras.py`, `visual_hull.py`, `sh.py`, `optimize.py`, `ply_io.py`,
`preview.py` → `evaluate_views` in `optimize.py`).

## Pins
- Brush `d43bd1e6b232c4d85112bdf7ad1c317b3973915e` (git dep, Apache-2.0).
- `Cargo.lock` and `[patch]` sections copied from that Brush revision. Do not `cargo update`.
- `.cargo/config.toml` copied from Brush (getrandom `wasm_js` cfg for wasm32).
- Spike verified: `cargo build --target wasm32-unknown-unknown --release` links `brush-render`.

## Build
```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd brush-wasm
cargo test --release                       # native (Metal) correctness + parity tests
wasm-pack build --release --target web --out-dir ../web/src/lib/wasm/pkg
```
`CARGO_TARGET_DIR` stays at `brush-wasm/target` (gitignored). Disk is tight: no debug info, no extra targets.

## JS exports (wasm-bindgen, names exactly as below)

| Export | Signature (TS view) |
|---|---|
| `initDevice` | `() => Promise<DeviceInfo>` – creates/caches the WebGPU device |
| `createTrainer` | `(views: WasmViewInput[], settings: TrainSettings) => Promise<Trainer>` – ingest + cameras + visual-hull init + SH LSQ init |
| `Trainer.plan` | `() => TrainPlan` |
| `Trainer.step` | `(n: number) => Promise<StepReport>` – runs ≤ n steps, never crosses a stage boundary in one call; `stageFinished` true on the report that ends a non-final stage |
| `Trainer.exportPly` | `(coord: "yup" \| "colmap") => Promise<Uint8Array>` – byte-compatible with `ply_io.save_ply` |
| `Trainer.renderView` | `(index, size) => Promise<{width, height, rgba: Uint8Array}>` |
| `Trainer.evaluate` | `() => Promise<Metrics>` – same metric definitions as `optimize.evaluate_views` |
| `Trainer.free` | wasm-bindgen default |

Serialise with `serde-wasm-bindgen` and `#[serde(rename_all = "camelCase")]`.
Errors: `Result<_, JsError>` with readable messages.

## Native API
The same `Trainer` must be usable from Rust (non-wasm) so `cargo test` covers it
without a browser: put logic in plain Rust modules, keep `#[wasm_bindgen]` wrappers thin.
