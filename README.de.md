<p align="center">
  <img src="docs/images/logo.png" width="128" alt="Sweetsplat-Logo: eine Scheibe aus weichen Farbpunkten, deren rechte Hälfte nach unten versetzt ist">
</p>

<h1 align="center">Sweetsplat</h1>

<p align="center">
  <b>Ein 3D Gaussian Splat, mehrere Bilder. Jedes erscheint nur an seinem Sweet Spot.</b><br>
  Deutsch · <a href="README.md">English</a>
</p>

<p align="center">
  <img src="docs/images/showcase_3panel.png" alt="Ein Splat aus sechs Winkeln: Apfel bei 0°, Banane bei 120°, Birne bei 240°, dazwischen eine Wolke aus Farbpunkten">
</p>

Von vorn sieht man einen Apfel. 120° weiter herum wird daraus eine Banane, bei 240° eine Birne. Aus allen Winkeln dazwischen sieht man nur eine Wolke aus Farbpunkten. Das Ganze ist eine einzige `.ply`-Datei, die SuperSplat, PlayCanvas, gsplat, Blender oder Octane wie jeden anderen Splat laden.

## Warum es das gibt

Forced-Perspective-Kunst ist für einen einzigen Standpunkt gebaut. Felice Varini malt Formen über Wände, Böden und Decken, die wie Bruchstücke aussehen, bis man an der einen Stelle steht, an der sie sich zu einem Kreis oder Quadrat zusammensetzen. Shigeo Fukuda hat Gabeln, Messer und Löffel zu einem Haufen verschweißt, dessen Schatten ein Motorrad ist. Der Pointillismus geht dieselbe Idee von der anderen Seite an: Aus der Nähe ist ein Seurat nur eine Menge einzelner Farbtupfer, erst mit Abstand mischt das Auge sie zu einem Bild.

3D Gaussian Splatting eignet sich dafür gut. Eine Splat-Szene ist eine Wolke aus weichen, farbigen, halbtransparenten Ellipsoiden, und mit Spherical Harmonics kann jedes davon seine Farbe je nach Blickrichtung ändern. Eine Wolke kann also aus verschiedenen Richtungen verschiedene Bilder zeigen.

Normale Splat-Trainer können das nicht, weil sie annehmen, dass alle Fotos dasselbe echte Objekt zeigen und zueinander passen. Hier widersprechen sich die Eingabebilder absichtlich. Sweetsplat ist ein Trainer für genau diesen Fall:

- Man platziert ein paar freigestellte Bilder (PNG mit Transparenz) um ein virtuelles Objekt, jedes unter seinem eigenen Kamerawinkel. Zwei bis vier funktionieren am besten.
- Eine Visual Hull (die Form, auf die sich alle Silhouetten einigen) legt fest, wo Splats liegen dürfen. Die Splats werden in der Tiefe gestaffelt, damit die Zwischenwinkel in eine Wolke zerfallen, statt die Bilder zu überblenden.
- Der Optimierer macht jedes Bild an seinem Sweet Spot scharf und farbtreu, ohne Hintergrundkasten dahinter.

Die erste Version war ein PyTorch-Prototyp mit etwa 376 ms pro Trainingsschritt auf Apple Silicon. Inzwischen trainiert Sweetsplat mit einer Rust-Portierung dieser Pipeline auf Basis von [Brush](https://github.com/ArthurBrussee/brush). Die braucht nativ (wgpu/Metal) etwa 16,5 ms pro Schritt und läuft über WebGPU auch im Browser. Der PyTorch-Weg bleibt als Fallback erhalten.

## Was drin ist

| Teil | Aufgabe |
|---|---|
| **Sweetsplat-Desktop-App** (`brush-wasm/studio`, Rust) | Natives Fenster (tao/wry). Startet das Python-Backend, zeigt das Studio und trainiert mit Brush auf der GPU. Dazu die Headless-Befehle `train`, `render-video` und `probe`. |
| **Trainer-Kern** (`brush-wasm`, Rust) | Der Multi-View-Trainer auf Brush/Burn. Wird aus demselben Code nativ und als WebAssembly gebaut. |
| **Studio-Oberfläche** (`web`, Svelte 5 + three.js + Spark) | Bilder in 3D platzieren, trainieren, Ergebnis ansehen, Kameraflüge rendern. |
| **Backend und CLI** (`src/multiview_splat`, Python) | `mvsplat build / render / inspect / serve`, der PyTorch-Referenz-Rasterizer, Jobs und Video-Rendering. |

<p align="center">
  <img src="docs/images/studio.jpg" alt="Sweetsplat-Studio mit geladener Früchte-Demo: Apfel, Banane und Birne bei 0°, 120° und 240°">
</p>

## Tutorial

### 1. Installieren

**Download (am einfachsten).** Lade `Sweetsplat-<version>-macos-arm64.zip` aus dem [neuesten Release](https://github.com/krullmensch/Sweetsplat/releases/latest), entpacke es und zieh `Sweetsplat.app` in den Programme-Ordner. Python und alle Abhängigkeiten sind enthalten (entpackt etwa 1 GB). Die App braucht macOS 14+ auf Apple Silicon. Sie ist nicht notarisiert, deshalb blockiert macOS den ersten Start. Erlauben kannst du ihn unter Systemeinstellungen → Datenschutz & Sicherheit → **Dennoch öffnen**, oder mit:

```bash
xattr -dr com.apple.quarantine /Applications/Sweetsplat.app
```

Der erste Start dauert etwas länger. Uploads und Jobs landen in `~/Library/Application Support/Sweetsplat`. Für MP4/WebM-Videos `ffmpeg` installieren (`brew install ffmpeg`).

**Aus dem Quellcode bauen.** Du brauchst:

- macOS auf Apple Silicon für die Desktop-App. Das `.app`-Build-Skript läuft nur unter macOS. Python-Backend und CLI laufen auch mit CUDA oder auf der CPU.
- [Rust](https://rustup.rs) (stable), [uv](https://docs.astral.sh/uv/) und Node.js 20.19+ oder 22.12+
- `ffmpeg` (optional) für MP4/WebM-Videos. GIFs gehen auch ohne.

```bash
git clone https://github.com/krullmensch/Sweetsplat.git
cd Sweetsplat
uv sync --python 3.12 --extra dev   # Python-Backend
./scripts/build-desktop.sh          # Web-Oberfläche + Rust-Binary + Sweetsplat.app
open Sweetsplat.app
```

Der erste Rust-Build kompiliert Burn, wgpu und Brush und dauert eine Weile. Das Build-Verzeichnis wird mehrere GB groß. `./scripts/build-desktop.sh --standalone` baut die eigenständige Download-Version nach `dist-app/`.

### 2. Demo ausprobieren

Klick auf **3-Früchte-Demo laden**. Apfel, Banane und Birne werden bei 0°, 120° und 240° platziert.

### 3. Eigene Bilder verwenden

1. Bereite 2 oder 3 Bilder mit **transparentem Hintergrund** vor (PNG, WebP oder HEIC). Freigestellte Objekte funktionieren am besten. Je größer der Winkel zwischen ihnen, desto sauberer trennen sie sich: 90° oder mehr ist gut.
2. Dreh die 3D-Ansicht auf den Winkel, unter dem das erste Bild erscheinen soll. Mit der Maus ziehen oder die Snap-Buttons `0°`, `120°`, `240°`, `Front`, `Side` und `Top` nutzen.
3. Klick auf **Bild aus Perspektive laden** oder zieh die Datei in den Viewport. Das Bild wird an der aktuellen Kamera verankert.
4. Für die anderen Bilder wiederholen. **Gleichmäßig verteilen** verteilt alle Ansichten gleichmäßig über 360°.

### 4. Trainieren

Im Tab **Training**:

- **Qualität**: `Schnell` für einen ersten Versuch, danach `Standard` oder `Hoch`.
- **Stil**: `Staggered` lassen. Das erzeugt die Wolke zwischen den Ansichten.
- **Device**: `Automatisch` nimmt den nativen Rust/Brush-Trainer, wenn er verfügbar ist.

Klick auf **3DGS Training starten**. Nach der ersten Stufe erscheint eine Vorschau, am Ende lädt der fertige Splat in den Viewport.

### 5. Ergebnis ansehen und exportieren

Der Tab **Ergebnis** zeigt PSNR, SSIM und Mask-IoU pro Ansicht sowie Vorschau-Renders. **PLY exportieren** (oben rechts) oder der Button `scene.ply` speichert den Splat in COLMAP-Koordinaten, wie SuperSplat, PlayCanvas und Octane sie erwarten. Der Link darunter speichert eine Y-up-Version für three.js oder Spark.

<p align="center">
  <img src="docs/images/comparison_grid.png" width="720" alt="Pro Ansicht: Zielbild, Render, Alpha-Maske und Fehlerbild">
</p>

### 6. Kameraflug rendern

Im Tab **Render** die Kamera bewegen und Keyframes mit dem Timeline-Button oder der Taste `K` setzen. Länge, FPS, Auflösung und Hintergrund einstellen, dann **Video rendern** klicken. Heraus kommt ein MP4, WebM oder GIF.

<p align="center">
  <img src="docs/images/turntable.gif" width="320" alt="Drehteller: der Splat dreht sich und zeigt nacheinander Apfel, Banane und Birne">
</p>

### Ohne App

Alles geht auch über die Kommandozeile:

```bash
uv run mvsplat build --config configs/fruits_3view.yaml --out out/fruits_3view
uv run mvsplat build --images a.png b.png --preset orthogonal --style staggered --out out/two_view
uv run mvsplat serve --open          # Studio im Browser unter http://127.0.0.1:8765
```

## Weitere Dokumentation

- [docs/REFERENCE.de.md](docs/REFERENCE.de.md): alle Befehle, Einstellungen, Tuning-Tipps und bekannten Grenzen
- [brush-wasm/README.md](brush-wasm/README.md): Architektur des Rust-Trainers, Parität mit Python, Benchmarks (Englisch)
- [brush-wasm/CONTRACT.md](brush-wasm/CONTRACT.md): WebAssembly/JS-Schnittstelle (Englisch)

## Das Logo

21 weiche Punkte bilden eine Scheibe: Splats und Seurats Farbtupfer zugleich. Die rechte Hälfte liegt in einer anderen Tiefe und rutscht nach unten, die Scheibe schließt sich also nur von einem bestimmten Punkt aus, wie bei Varini. Erzeugt wird es von [`docs/images/make_logo.py`](docs/images/make_logo.py).

## Credits und Lizenz

Sweetsplat steht unter der [Apache License 2.0](LICENSE). Es baut auf [Brush](https://github.com/ArthurBrussee/brush) von Arthur Brussee und auf [Burn](https://github.com/tracel-ai/burn)/[CubeCL](https://github.com/tracel-ai/cubecl) auf. Gepatchte Kopien von `brush-render` und `cubecl-runtime` liegen mit ihren Originallizenzen in `brush-wasm/vendor/` (siehe die `VENDORED.md`-Dateien dort). Das Studio rendert Splats mit [Spark](https://sparkjs.dev) und [three.js](https://threejs.org).
