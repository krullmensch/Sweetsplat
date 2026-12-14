# mvsplat-wasm

Rust port of the multi-view anamorphic 3DGS trainer (`../src/multiview_splat`)
on top of [Brush](https://github.com/ArthurBrussee/brush)'s differentiable
rasterizer. It runs in the browser (WebGPU, via wasm-bindgen) and natively
(wgpu/Metal) from the same code. The JS contract is in `CONTRACT.md` and
`../web/src/lib/wasm/protocol.ts`.

## Build and test

```bash
export PATH="$HOME/.cargo/bin:$PATH"
cd brush-wasm
cargo test --release            # native: unit tests, Python parity, fruits end-to-end
cargo test --release --test fruits -- --nocapture   # prints PSNR / timing
# Chrome on macOS allows only 10 storage buffers per shader stage; cap the native device the same way:
MVSPLAT_MAX_STORAGE_BUFFERS=10 cargo test --release
# After the fruits test, check its PLYs with Python's read_ply / save_ply:
(cd .. && uv run python brush-wasm/tests/scripts/check_rust_ply.py)
wasm-pack build --release --target web --out-dir ../web/src/lib/wasm/pkg
```

Fixtures (`tests/fixtures/`) come from the Python pipeline. Regenerate them, or
rerun the Python reference for the fruits demo, from the project root:

```bash
uv run python brush-wasm/tests/scripts/make_fixtures.py
uv run python brush-wasm/tests/scripts/python_fast_baseline.py
```

## Architecture

| Module | Python counterpart | Runs on |
|---|---|---|
| `ingest` | `ingest.py` (keying, crop, "height" alignment, premultiplied Pillow-Lanczos resize) | CPU |
| `cameras` | `cameras.py` (orbit cameras) + mapping to Brush's `Camera` | CPU |
| `visual_hull` | `visual_hull.py` (hull ray-marching, depth dispersion, init) | CPU |
| `sh` | `sh.py` (basis, ridge LSQ SH init) | CPU |
| `train` | `optimize.py` (losses, regularisers, Adam, pruning, stages) | GPU (Burn + Brush) |
| `metrics` | `optimize.evaluate_views`, `ssim_loss` | CPU, after one readback per view |
| `ply` | `ply_io.save_ply` / `read_ply` | CPU |
| `device` | – (wgpu setup, cached) | – |
| `wasm` | – (thin `#[wasm_bindgen]` wrappers; wasm32 only) | – |

Parameters stay on the GPU as Brush's packed tensors: `transforms [N,10]` holds
means, the quat as wxyz and log scales, then `sh [N,(d+1)^2,3]` and `opac [N]`
holds logits. Each step does the following:

1. Lifts the parameters onto the autodiff device.
2. Renders every view with `brush_render::bwd::render_splats`.
3. Sums all loss terms and calls `backward()` once.
4. Clips the global gradient norm and applies Adam on the plain device.

The loss is read back only once per `step(n)` call. `step(n)` never crosses a
stage boundary.

## Convention mapping (verified by `tests/parity.rs`)

- **World frame:** right-handed Y-up, as in Python. The COLMAP frame
  (Rx180) appears only in `exportPly("colmap")`.
- **Camera:** Python's `R_w2c` rows are (right, down, forward). That is
  OpenCV-style, which is also Brush's pinhole convention. So the Brush camera
  is `position = eye`, `rotation = quat(R_w2c^T)`,
  `fov = 2·atan(size / 2f)` and `center_uv = 0.5`.
- **Quaternions:** `[w,x,y,z]` in both.
- **Opacity:** `sigmoid(logit)` in both.
- **Scales:** `exp(log)` in both.
- **SH:** identical real-SH basis, signs and `[N, M, 3]` coefficient-major
  layout (DC first). Colour is `0.5 + Σ`.
- **Mip-Splatting:** off (`render_mip = false`, `min_scale = None`). Brush then
  uses the same 0.3 px² 2-D blur and the same 1.3·tan(fov/2) Jacobian clamp as
  `rasterizer.py`.
- **Background:** the render returns RGBA. RGB is composited over the given
  background inside the rasterizer, and alpha is `1 − T`.

Render parity with the PyTorch rasterizer on a random anisotropic SH-3 cloud
reaches 66 / 63 dB RGB and 56 / 54 dB alpha (two cameras). `save_ply` output
is byte-identical to Python for both frames.

## Deviations from the Python pipeline

- **Rasterizer details (Brush):**
  - Splats are culled at camera z < 0.01 with no far plane. Python uses a
    0.1 near plane and a 20 far plane.
  - Per-splat alpha is capped at 0.999 instead of 0.99.
  - The splat footprint is cut at alpha < 1/255 instead of a hard 3σ ellipse.
  - Front-to-back compositing stops at T ≤ 1e-4.
  - Splat colours are clamped at ≥ 0 only, not to [0, 1].
- **L1 + SSIM:** these use Brush's fused `brush-loss` kernel, with the GT
  quantised to 8 bit. The GT is composited over the step's background on the
  GPU and packed as opaque, rather than through
  `ImageLossConfig::composite_bg`. brush-loss reads out-of-image GT texels with
  alpha 0, so its in-kernel composite would pad SSIM with `bg` while the
  prediction pads with 0. Python zero-pads both.
- **Alpha loss:** the fg 1.0 / bg 3.5 weighted alpha L1 is plain Burn tensor
  ops. brush-loss's single alpha weight cannot express it.
- **RNG:** an own xoshiro256++ replaces numpy PCG64 and torch. Results are
  deterministic per seed but not bit-identical to Python. This affects init
  sampling, the random backgrounds, the mid-direction subsets and the beta
  draws.
- **SH LSQ init:** solved in f64 by Cholesky. Python uses an f32
  `torch.linalg.solve`.
- **`shDegree = 0`:** the SH regulariser is skipped. Python takes the mean of
  an empty tensor there, which is NaN.
- **Metrics:** `psnr` is Python's `psnr_fg`, matching what the studio shows.
  Predicted RGB is clamped to [0, 1] before the metrics. Values are not
  rounded.
- **`renderView`:** renders the view's orbit camera at `size × size` on a
  transparent background and un-premultiplies the result. `previewResolution`
  is ignored by the core, because the caller picks the size.

## Results (M2 Pro, fruits demo, `fast` preset, 3000 splats, 140 steps)

| View | Rust PSNR(fg) / IoU | Python PSNR(fg) / IoU (MPS · CPU) |
|---|---|---|
| Apfel  | 22.35–22.49 / 0.969 (seeds 1–4: 22.4–23.0) | 23.17 / 0.973 · 23.09 / 0.974 |
| Banane | 23.07 / 0.985 | 23.09 / 0.986 · 23.06 / 0.985 |
| Birne  | 20.22–20.25 / 0.934 | 20.35 / 0.937 · 20.33 / 0.938 |

The visual-hull coverage and per-view splat counts match Python exactly: 97.67
/ 96.28 / 93.31 % and 1191 / 1061 / 748 splats. The final loss is 0.037 in
Rust and 0.036 in Python. Native Rust takes about 16.5 ms per step once warm
and 21 ms per step overall, and the first 10-step chunk takes about 0.7 s
because of kernel compilation. Python takes 376 ms per step on MPS and 634 ms
on CPU.

## Known limits

- The browser path is not tested here. Only native wgpu/Metal is.
- The first steps include cubecl's runtime shader compilation, which is slow
  in the browser.
- The `.wasm` is large: 33.8 MB raw and 9.9 MB gzip. Most of it is the
  Burn/cubecl stack, including cubecl's default `persistence` feature (Turso).
  Thin LTO did not help.
- Device setup and GPU readback failures become rejected promises. Other
  panics inside Burn or cubecl, such as running out of memory, still trap the
  wasm instance. The worker should treat a trap as fatal.
- Ingest, visual-hull init and the SH fit run synchronously on the CPU inside
  `createTrainer`, so run it in a worker.
