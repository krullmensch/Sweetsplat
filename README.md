<p align="center">
  <img src="docs/images/logo.png" width="128" alt="Sweetsplat logo: a disc of soft coloured dots whose right half is shifted down">
</p>

<h1 align="center">Sweetsplat</h1>

<p align="center">
  <b>One 3D Gaussian Splat, several pictures. Each one appears only from its own sweet spot.</b><br>
  <a href="README.de.md">Deutsch</a> · English
</p>

<p align="center">
  <img src="docs/images/showcase_3panel.png" alt="One splat seen from six angles: apple at 0°, banana at 120°, pear at 240°, a cloud of coloured dots in between">
</p>

From the front you see an apple. Walk 120° around it and it turns into a banana, and at 240° into a pear. Every angle in between shows an unreadable cloud of coloured dots. All of this is a single `.ply` file that SuperSplat, PlayCanvas, gsplat, Blender or Octane can load like any other splat.

## Why this exists

Forced-perspective art is built for one viewpoint. Felice Varini paints shapes across walls, floors and ceilings that look like fragments until you stand on the one spot where they snap together into a circle or a square. Shigeo Fukuda welded forks, knives and spoons into a heap whose shadow is a motorcycle. Pointillism works on the same idea from the other direction: up close, a Seurat is just separate dots of colour, and only from a distance does your eye mix them into a picture.

3D Gaussian Splatting turns out to be a good medium for this. A splat scene is a cloud of soft, coloured, semi-transparent ellipsoids, and with spherical harmonics each one can change its colour depending on the direction you look from. So one cloud can show different pictures in different directions.

Normal splat trainers can't do this, because they assume all photos show the same real object and agree with each other. Here the input images contradict each other on purpose. Sweetsplat is a trainer built for exactly that case:

- You place a few cut-out images (PNG with transparency) around a virtual object, each at its own camera angle. Two to four work best.
- A visual hull (the shape all silhouettes agree on) decides where splats may live, and the splats are staggered in depth, so the in-between angles break up into a cloud instead of blending the pictures.
- The optimizer makes each image sharp and correctly coloured at its sweet spot, without a background box behind it.

The first version was a PyTorch prototype at about 376 ms per training step on Apple Silicon. Sweetsplat now trains on a Rust port of that pipeline built on [Brush](https://github.com/ArthurBrussee/brush), which takes about 16.5 ms per step natively (wgpu/Metal) and also runs in the browser through WebGPU. The PyTorch path is still there as a fallback.

## What's inside

| Part | What it does |
|---|---|
| **Sweetsplat desktop app** (`brush-wasm/studio`, Rust) | Native window (tao/wry). It starts the Python backend, shows the studio and trains on the GPU with Brush. It also has headless `train`, `render-video` and `probe` commands. |
| **Trainer core** (`brush-wasm`, Rust) | The multi-view trainer on top of Brush/Burn. It builds natively and to WebAssembly from the same code. |
| **Studio UI** (`web`, Svelte 5 + three.js + Spark) | Place images in 3D, train, look at the result and render camera flights. |
| **Backend and CLI** (`src/multiview_splat`, Python) | `mvsplat build / render / inspect / serve`, the PyTorch reference rasterizer, jobs and video rendering. |

<p align="center">
  <img src="docs/images/studio.jpg" alt="Sweetsplat studio with the fruit demo loaded: apple, banana and pear placed at 0°, 120° and 240°">
</p>

## Tutorial

### 1. Install

**Download (easiest).** Get `Sweetsplat-<version>-macos-arm64.zip` from the [latest release](https://github.com/krullmensch/Sweetsplat/releases/latest), unzip it and drag `Sweetsplat.app` into Applications. It includes Python and every dependency (about 1 GB unpacked) and needs macOS 14+ on Apple Silicon. The app is not notarized, so macOS blocks the first launch. Open it anyway under System Settings → Privacy & Security → **Open Anyway**, or run:

```bash
xattr -dr com.apple.quarantine /Applications/Sweetsplat.app
```

The first launch takes a little longer. Uploads and jobs go to `~/Library/Application Support/Sweetsplat`. Install `ffmpeg` (`brew install ffmpeg`) if you want MP4/WebM videos.

**Build from source.** You need:

- macOS on Apple Silicon for the desktop app. The `.app` build script is macOS-only. The Python backend and CLI also run with CUDA or on the CPU.
- [Rust](https://rustup.rs) (stable), [uv](https://docs.astral.sh/uv/) and Node.js 20.19+ or 22.12+
- `ffmpeg` (optional) for MP4/WebM videos. GIFs work without it.

```bash
git clone https://github.com/krullmensch/Sweetsplat.git
cd Sweetsplat
uv sync --python 3.12 --extra dev   # Python backend
./scripts/build-desktop.sh          # web UI + Rust binary + Sweetsplat.app
open Sweetsplat.app
```

The first Rust build compiles Burn, wgpu and Brush and takes a while. The build directory grows to several GB. `./scripts/build-desktop.sh --standalone` builds the self-contained download version into `dist-app/`.

### 2. Try the demo

Click **3-Früchte-Demo laden** (load the 3-fruit demo). Apple, banana and pear are placed at 0°, 120° and 240°. The studio UI is in German, so the button labels below are quoted as they appear.

### 3. Use your own pictures

1. Prepare 2 or 3 images with a **transparent background** (PNG, WebP or HEIC). Cut-outs of objects work best. The bigger the angle between them, the cleaner they separate: 90° or more is good.
2. Turn the 3D view to the angle where the first picture should appear. Drag with the mouse, or use the snap buttons `0°`, `120°`, `240°`, `Front`, `Side` and `Top`.
3. Click **Bild aus Perspektive laden** (load image from this perspective), or drop the file onto the viewport. The image is pinned to the current camera.
4. Repeat for the other pictures. **Gleichmäßig verteilen** spreads all views evenly around 360°.

### 4. Train

Open the **Training** tab:

- **Qualität** (quality): `Schnell` (fast) for a first try, then `Standard` or `Hoch` (high).
- **Stil** (style): keep `Staggered`. It gives the cloud between the views.
- **Device**: `Automatisch` (automatic) uses the native Rust/Brush trainer when it is available.

Click **3DGS Training starten** (start training). A preview appears after the first stage, and the finished splat loads into the viewport at the end.

### 5. Look at the result and export

The **Ergebnis** (result) tab shows PSNR, SSIM and mask IoU per view, plus preview renders. **PLY exportieren** (top right) or the `scene.ply` button saves the splat in COLMAP coordinates, which SuperSplat, PlayCanvas and Octane expect. The link below it saves a Y-up version for three.js or Spark.

<p align="center">
  <img src="docs/images/comparison_grid.png" width="720" alt="Per view: target image, render, alpha mask and error map">
</p>

### 6. Render a camera flight

In the **Render** tab, move the camera and add keyframes with the timeline button or the `K` key. Set length, FPS, resolution and background, then click **Video rendern** (render video) to get an MP4, WebM or GIF.

<p align="center">
  <img src="docs/images/turntable.gif" width="320" alt="Turntable: the splat turns and shows apple, banana and pear one after the other">
</p>

### Without the app

Everything also works from the command line:

```bash
uv run mvsplat build --config configs/fruits_3view.yaml --out out/fruits_3view
uv run mvsplat build --images a.png b.png --preset orthogonal --style staggered --out out/two_view
uv run mvsplat serve --open          # studio in the browser at http://127.0.0.1:8765
```

## More documentation

- [docs/REFERENCE.de.md](docs/REFERENCE.de.md): all commands, settings, tuning tips and known limits (German)
- [brush-wasm/README.md](brush-wasm/README.md): Rust trainer architecture, parity with Python, benchmarks
- [brush-wasm/CONTRACT.md](brush-wasm/CONTRACT.md): WebAssembly/JS interface

## The logo

21 soft dots form a disc: splats, and Seurat's dots. The right half sits at a different depth and slips down, so the disc only closes from one exact spot, like a Varini painting. It is generated by [`docs/images/make_logo.py`](docs/images/make_logo.py).

## Credits and license

Sweetsplat is licensed under the [Apache License 2.0](LICENSE). It builds on [Brush](https://github.com/ArthurBrussee/brush) by Arthur Brussee and on [Burn](https://github.com/tracel-ai/burn)/[CubeCL](https://github.com/tracel-ai/cubecl). Patched copies of `brush-render` and `cubecl-runtime` live in `brush-wasm/vendor/` with their original licenses (see the `VENDORED.md` files there). The studio renders splats with [Spark](https://sparkjs.dev) and [three.js](https://threejs.org).
