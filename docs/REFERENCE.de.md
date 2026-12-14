# Sweetsplat – Technische Referenz (`mvsplat`)

CLI- und PyTorch-Pipeline zur Erzeugung **blickwinkelabhängiger 3D Gaussian Splats** (räumliche Anamorphose mit **Spherical Harmonics Grad 3** und **Visual-Hull-Tiefenstaffelung**).

Mehrere 2D-Eingabebilder (RGBA-Cutouts oder maskierte Motive) werden so in eine einzige standardkonforme `.ply`-Punktwolke optimiert, dass:
- jedes Motiv **nur an seinem definierten Sweet Spot** sauber, farbgetreu und freigestellt (ohne Hintergrundkasten) sichtbar wird,
- **alle Zwischenwinkel** in eine räumlich gestaffelte, amorphe Wolke zerfallen (analog zum Katze/Fisch-Prinzip).

---

## 0. Standalone Desktop App (`Sweetsplat.app`)

Native macOS-App: ein Rust-Fenster (`mvsplat-studio`, wry/WebView) lädt das Svelte-Studio und startet das Python-Backend (`mvsplat serve`) als Kindprozess. Das Training läuft auf dem **nativen Rust/Brush-Trainer (wgpu/Metal, ca. 16,5 ms/Schritt, ~20× schneller als PyTorch/MPS)**; PyTorch bleibt als nahtloser Fallback.

```bash
./scripts/build-desktop.sh                 # baut Studio-Frontend, Rust-Binary und "Sweetsplat.app"
open "Sweetsplat.app"                      # App starten
./brush-wasm/target/release/mvsplat-studio # oder direkt das Binary
```

| Befehl / Flag | Bedeutung |
|---|---|
| `mvsplat-studio --port <n>` | Port des lokalen Backends |
| `mvsplat-studio --dev-url <url>` | statt des Backends z. B. den Vite-Dev-Server (`http://localhost:5173`) laden |
| `mvsplat-studio --devtools` | WebView-Inspector öffnen |
| `mvsplat-studio probe` | GPU prüfen, gibt `{"ok":true,"adapter":"Apple M2","backend":"Metal"}` aus |
| `mvsplat-studio train --spec <dir>/native_spec.json` | Training headless; JSONL-Events (`init`, `progress`, `snapshot`, `done`, `cancelled`, `error`) auf stdout, `cancel` auf stdin bricht ab |

So greifen die Teile ineinander:

- `mvsplat serve` findet das Binary automatisch unter `brush-wasm/target/release/mvsplat-studio` (oder per `--native-bin <pfad>` / `$MVSPLAT_NATIVE_BIN`) und meldet es in `GET /api/health` (`native_brush_available`, `native_brush_adapter`, `native_brush_backend`, `recommended_device`, `desktop_mode`).
- Device `brush` erzwingt den nativen Trainer (Fehler, falls das Binary fehlt); `auto` nimmt ihn, sobald er verfügbar ist (keine externen Masken, `align_mode: height`), sonst MPS/CUDA/CPU über PyTorch. `mps`, `cuda` und `cpu` laufen unverändert in PyTorch.
- Der Python-Server schreibt `native_spec.json` ins Job-Verzeichnis, streamt die Events per SSE ans Studio und rendert danach Vergleichsraster, Showcase, Turntable und GIF wie gewohnt.
- Die Desktop-Shell setzt `MVSPLAT_DESKTOP=1` und `--parent-pid`/`$MVSPLAT_PARENT_PID`; das Backend beendet sich selbst, wenn die App stirbt. Downloads landen in `~/Downloads` (das Studio zeigt eine Meldung via `mvsplat:download`).
- Das Desktop-/Server-Frontend wird mit `npm run build` (`VITE_ENGINE=server`) gebaut und enthält weder Browser-Trainer noch die 32-MB-`.wasm`; `npm run build:static` baut die reine Browser-Variante.

---

## 1. Installation & Abhängigkeiten

Voraussetzung: Python `3.11–3.13` und [`uv`](https://docs.astral.sh/uv/). Läuft auf **Apple Silicon (MPS)**, **CUDA** oder **CPU** – ohne CUDA-Compiler.

```bash
uv sync --python 3.12 --extra dev
```

Abhängigkeiten (minimal gehalten in [pyproject.toml](../pyproject.toml)):
- `torch >= 2.4` (differentieller gekachelter EWA-3DGS-Rasterizer + Adam)
- `numpy >= 1.26`
- `pillow >= 10.0` (RGBA-Ingest, Premultiplied-Lanczos-Scaling, Vorschau-Grids & GIF)
- `pyyaml >= 6.0`
- `pytest >= 8.0` (nur `dev`)

Tests ausführen:

```bash
uv run pytest -q
```

---

## 2. Webapp Studio (`mvsplat serve`)

Schlichte schwarze Studio-Oberfläche zum interaktiven Platzieren von Bildern aus 3D-Kameraperspektiven und zum Live-Training mit SparkJS-Viewport.

- **Frontend-Stack:** Svelte 5 (`5.60`) + Bits UI v2 (`2.24`) + Tailwind CSS v4 + Three.js (`0.187`) + `@sparkjsdev/spark` (`2.4.0`) + `three-viewport-gizmo` (`2.2.0`)
- **Backend:** FastAPI + Uvicorn + SSE-Live-Fortschritt (`progress`, `snapshot` nach Stage 1, `done` + Artefakt-Downloads)

### Produktivstart (Backend + gebautes Frontend unter `http://127.0.0.1:8765`)

```bash
# Falls web/dist noch nicht gebaut wurde:
cd web && npm install && npm run build

# Studio-Server starten (öffnet optional den Browser):
uv run mvsplat serve --open
```

### Entwicklungsmodus (mit Vite HMR unter `http://localhost:5173`)

```bash
# Terminal 1 – Python-API (Port 8765):
uv run mvsplat serve

# Terminal 2 – Vite Dev-Server mit /api-Proxy:
cd web && npm run dev
```

### Studio-Workflow
1. **3D-Raum & Gizmo:** Kamera per Maus (Orbit) oder Rotations-Gizmo oben rechts über der Gridebene auf die gewünschte Perspektive ausrichten (alternativ über Snap-Buttons `0°`, `120°`, `240°`, `Front`, `Side`, `Top`).
2. **Bilder platzieren:** Über **„Bild aus Perspektive laden“** oder Drag & Drop auf den Viewport ein PNG, JPG/JPEG (inkl. EXIF-Ausrichtung und MPO-Fotos vom iPhone), WebP oder HEIC/HEIF ablegen (HEIC wird beim Upload serverseitig zu PNG normalisiert, Transparenz bleibt erhalten) – die Ansicht wird exakt mit aktuellem `(Yaw, Pitch, Distanz, FOV)` als Frustum + halbtransparente Referenzkarte verankert (oder **„3-Früchte-Demo“** laden).
3. **3DGS Training starten:** Im Tab **Training** Qualität (`fast`/`standard`/`high`), Stil (`staggered` für Zwischenwinkel-Matsch), Splat-Anzahl, SH-Grad (`3`) und Tiefenstreuung wählen und **„3DGS Training starten“** drücken. Nach Stage 1 erscheint automatisch der Zwischen-Snapshot und am Ende das finale `.ply`-Modell live im Viewport.
4. **Inspektion & Export:** Im Tab **Ergebnis** PSNR/SSIM/Mask-IoU und Vorschau-Renders prüfen oder `scene.ply` (`colmap` für SuperSplat/Octane bzw. `yup`) herunterladen.

### Camera-Path-Timeline & Video-Render-Studio
Aus einem fertigen Splat (Trainingsjob, Demo oder hochgeladene `.ply`) lässt sich ein Kameraflug als `mp4` / `webm` / `gif` rendern.

1. **Keyframes setzen:** In der Timeline pro Keyframe `time_sec`, `hold_sec` (Verweildauer), `yaw_deg`, `pitch_deg` (−89.5…89.5), `distance` (0.3…20), `fov_deg` (10…110) und `easing` (`spline`, `ease_in_out`, `ease_in`, `ease_out`, `linear`) wählen. Yaw wird kürzester-Weg entrollt (`350° → 10°` dreht 20°); explizit entrollte Werte (`<0` / `≥360`, z. B. `0° → 360°`) behalten ihren Sweep. Bei `loop` schließt der Pfad zyklisch (`0° → 120° → 240°` läuft weiter bis `360°`). Interpolation: `catmull_rom` (Standard) oder `linear`.
2. **Rendern:** `POST /api/render/jobs` (`202`) mit `source` (`{"kind":"job","job_id":…,"filename":"scene.ply"}` | `{"kind":"demo"}` | `{"kind":"upload","splat_id":…,"coord":"colmap"}`), `keyframes`, `interpolation`, `loop` und `settings` (`width`/`height` 64–4096, gerade bei mp4/webm; `fps` 1–120; `duration_sec` 0.2–120; max. 3600 Frames; `format`; `quality` `fast|standard|high`; `bg_color` Name/`#rrggbb`/`[r,g,b]`/`"checker"`; `device` `auto|brush|mps|cuda|cpu`). Eigene Splats vorher per `POST /api/splats` (multipart `file`, ≤ 250 MB, liefert `splat_id`) hochladen.
3. **Fortschritt & Ergebnis:** `GET /api/render/jobs/{id}/events` (SSE: `progress` → `done` | `cancelled` | `error`, Replay beim Verbinden), `GET /api/render/jobs/{id}`, `POST …/cancel`, `GET …/video[?download=true]`.

**Engine:** `device=auto|brush` nutzt – sofern gebaut (`./scripts/build-desktop.sh`) und `ffmpeg` gefunden – den nativen Brush-Renderer (`mvsplat-studio render-video --spec …`, JSONL-Events, Abbruch via stdin `cancel`). Sonst (oder bei `mps|cuda|cpu`) rendert der PyTorch-Rasterizer und streamt RGB-Frames in `ffmpeg`; `gif` funktioniert ohne `ffmpeg` über Pillow. `GET /api/health` meldet `ffmpeg_available`.

```bash
# Native CLI (Spec = ply_path, ply_coord, frames[], width, height, fps, format, quality, bg_color, bg_checker, output_path, ffmpeg_bin)
brush-wasm/target/release/mvsplat-studio render-video --spec out/web_studio/renders/<id>/render_spec.json
```

### Browser-Modus (ohne Backend, statisch hostbar)

Das Studio kann das Training komplett im Browser ausführen (Rust/WASM-Trainer auf Basis von Brush + Burn, WebGPU, in einem Web Worker). Bilder und Ergebnisse verlassen den Rechner nicht, es werden keine `/api`-Requests gestellt.

Engine-Wahl über `VITE_ENGINE` zur Build-/Dev-Zeit:

| Wert | Verhalten |
|---|---|
| `browser` | immer Browser-Engine |
| `server` | immer FastAPI-Backend (wie bisher) |
| `auto` (Standard) | Browser-Engine, wenn `navigator.gpu` existiert; sonst Server, falls `/api/health` antwortet; sonst Hinweis, dass WebGPU nötig ist |

Die aktive Engine und der GPU-Adapter stehen im Header.

```bash
# WASM-Trainer bauen (siehe brush-wasm/CONTRACT.md), Ausgabe landet in web/src/lib/wasm/pkg:
cd brush-wasm
wasm-pack build --release --target web --out-dir ../web/src/lib/wasm/pkg

# Statischen Build erzeugen (VITE_ENGINE=browser) – Ergebnis in web/dist:
cd ../web && npm install && npm run build:static
```

**Deployment auf einem VPS:** `web/dist/` auf den Server kopieren und mit einem statischen Webserver ausliefern. `web/deploy/Caddyfile` ist ein fertiges Beispiel (automatisches HTTPS, `application/wasm`, lange Caches für gehashte Assets, SPA-Fallback). HTTPS ist Pflicht, weil WebGPU nur in sicheren Kontexten verfügbar ist. COOP/COEP-Header sind nicht nötig (kein Multithreading). Die 3-Früchte-Demo liegt als statische Dateien in `web/public/demo/fruits/` (ca. 5,7 MB).

**Browser-Anforderungen:** WebGPU, d. h. Chrome/Edge 134+ unter Windows oder macOS (Brush unterstützt Safari/Firefox noch nicht zuverlässig), HTTPS oder localhost und ein Gerät mit ausreichend GPU-Speicher. Ohne WebGPU zeigt das Studio eine Fehlermeldung (die lokale PLY-Vorschau funktioniert weiter).

**Mock-Fallback:** Solange `web/src/lib/wasm/pkg/` nicht gebaut ist, löst Vite den Import `mvsplat-wasm` auf `src/lib/wasm/mock.ts` auf. Diese Mock-Engine trainiert **nicht**: sie simuliert nur eine Loss-Kurve und liefert das statische Demo-PLY. Sie ist im Header als „Mock-Engine“ gekennzeichnet. Nach dem Bauen von `pkg` den Vite-Dev-Server bzw. den Build neu starten, dann wird automatisch das echte Paket verwendet.

---

## 3. CLI-Beispielbefehle

### 3-Winkel-Früchte-Beispiel (Apfel / Banane / Birne @ 0° / 120° / 240°)

```bash
uv run mvsplat build --config configs/fruits_3view.yaml --out out/fruits_3view
```

Erzeugte Dateien in `out/fruits_3view/`:
- `scene.ply` — standardkonforme binäre Little-Endian-3DGS-`.ply` (SH Grad 3, COLMAP-Konvention `R_x(180°)` für SuperSplat, PlayCanvas, Blender, Octane)
- `cameras.json` — Kameraposen (`yup` & `colmap`), Intrinsics, Visual-Hull-Abdeckung und Metriken (`PSNR`, `SSIM`, `Mask-IoU`)
- `comparison_grid.png` — Zielbild vs. Render vs. Alpha vs. Fehler (`×3`) je Ansicht
- `showcase_3panel.png` — Sweet Spots im Wechsel mit Zwischenwinkeln (`0° | 60° | 120° | 180° | 240° | 300°`)
- `turntable_strip.png` & `turntable.gif` — 360°-Umlauf

### 2-Winkel-Wechsel (z. B. Front 0° / Seite 90° wie Katze ↔ Fisch)

```bash
uv run mvsplat build \
  --images pfad/zu/motiv_a.png pfad/zu/motiv_b.png \
  --preset orthogonal \
  --style staggered \
  --depth-spread 0.95 \
  --sh-degree 3 \
  --out out/two_view
```

### Sweet-Spot-Anamorphose (1 Hauptansicht + maximale Tiefenstreuung)

```bash
uv run mvsplat build \
  --images pfad/zu/motiv.png \
  --preset sweetspot \
  --style staggered \
  --depth-spread 0.98 \
  --num-splats 8000 \
  --out out/sweetspot
```

### Schneller Smoke-Test, Nachrendern & `.ply`-Prüfung

```bash
# Schnelldurchlauf zum Testen neuer Bildsätze
uv run mvsplat build --images a.png b.png --fast --out out/fast_test

# Vorhandene .ply-Datei neu rendern (z. B. auf neutralgrauem oder weißem Hintergrund)
uv run mvsplat render --ply out/fruits_3view/scene.ply --config configs/fruits_3view.yaml --preview-bg white --resolution 512 --out out/rerender

# .ply auf Splat-Anzahl, SH-Grad, Bounding Box und NaN/Inf prüfen
uv run mvsplat inspect --ply out/fruits_3view/scene.ply
```

### Import in externe Viewer
Die exportierte `scene.ply` nutzt Standard-Inria-Properties (`x y z nx ny nz f_dc_0..2 f_rest_0..44 opacity scale_0..2 rot_0..3`, `f_rest` channel-major) im COLMAP-Koordinatensystem (`ply_coord_system: colmap`). Direkt per Drag & Drop ladbar in **SuperSplat**, **PlayCanvas**, **gsplat** oder **Octane**. Für Y-up-Tools ohne COLMAP-Drehung kann `--coord-system yup` genutzt werden.

---

## 4. Beobachtete Ergebnisse (3-Früchte-Referenzlauf)

Mit [configs/fruits_3view.yaml](../configs/fruits_3view.yaml) (`10.000` init → `9.974` finale Splats, SH Grad 3, `bg_mode: any`, 600 Steps `128px → 256px` auf Apple Silicon MPS in `230.6 s`):

| Motiv | Winkel | Visual-Hull-Abdeckung | FG-PSNR | Full-PSNR | SSIM | Mask-IoU | BG-Alpha-Leak |
|---|---|---|---|---|---|---|---|
| **Apfel** | `0°` | `98.06%` | `26.31 dB` | `28.67 dB` | `0.9747` | `0.9864` | `0.0042` |
| **Banane** | `120°` | `96.54%` | `26.36 dB` | `32.62 dB` | `0.9879` | `0.9939` | `0.0010` |
| **Birne** | `240°` | `93.74%` | `21.36 dB` | `27.29 dB` | `0.9643` | `0.9489` | `0.0027` |

Alle Zwischenwinkel (`30°`, `60°`, `90°`, `150°`, `180°`, `270°`, `300°`, `330°`) brechen in eine räumlich gestaffelte, farbmarmorierte Wolke auf.

---

## 5. Parameter-Tuning

| Symptom | Ursache | Empfohlene Stellschrauben |
|---|---|---|
| **Ghosting / Durchscheinen anderer Motive** | SH-Grad zu klein, Winkel zu nah beieinander oder Alpha-Hintergrund-Loss zu schwach | `init.sh_degree: 3` sicherstellen; `optimize.w_alpha_bg` (`4.0 → 6.0`) erhöhen; `init.hull_margin_px` (`1.8 → 0.8`) senken; Winkelabstand ≥ 60° wählen |
| **Verwaschene Splats / fehlende Details** | Zu wenige Splats oder zu niedrige Zielauflösung | `init.num_splats` erhöhen (`10000 → 16000`); End-Stage auf `resolution: 384` setzen; `optimize.max_scale` leicht senken (`0.036 → 0.026`) |
| **Zwischenwinkel noch zu motivähnlich** | Splats driften bei Optimierung auf flache Schale zusammen | `init.style: staggered`; `init.depth_spread: 0.95..0.99`; `optimize.w_depth_anchor` (`0.035 → 0.06`) erhöhen |
| **Zwischenwinkel extrem bunt / Neon-Artefakte** | SH-Polynome schwingen zwischen Sweet Spots über `[0, 1]` hinaus | `optimize.w_mid_bounds` erhöhen (`0.05 → 0.15`) und `optimize.w_sh_reg` leicht anheben (`0.0015 → 0.004`) |
| **Kleine Nadel-Spikes an Rändern** | Einzelne Splats strecken sich stark anisotrop über Hull-Lücken | `optimize.max_anisotropy` senken (`2.5 → 1.8`), `optimize.w_scale_reg` erhöhen (`3.0 → 5.0`), `optimize.max_scale` begrenzen |
| **Abstehende Motivspitzen fehlen** (z. B. Birnenblatt) | Spitzen liegen geometrisch außerhalb der 3-Wege-Schnittmenge | Kamera-`pitch_deg` für diese Ansicht leicht variieren (z. B. `pitch_deg: 12.0` hebt Birnen-Abdeckung von ~`94%` auf ~`98.6%`), `ingest.align_mode: max_dim` testen oder `bg_mode: fixed` nutzen |

---

## 6. Bekannte Grenzen des Verfahrens

1. **Geometrische Schnittmengen-Grenze (`bg_mode: any`):** Ohne festen Hintergrund müssen *alle* sichtbaren Splats gleichzeitig in die Maske *jeder* Zielansicht passen. Dünne, weit auskragende Details ohne Gegenstück in den anderen Perspektiven (hier die äußerste obere Kante des Birnenblatts bei einheitlichem `pitch_deg: 0°`) können geometrisch nicht ohne Silhouette-Verletzung in den anderen Views abgebildet werden.
2. **Spherical-Harmonics-Bandbreite (Grad 3):** Mit `16` Basisfunktionen pro Kanal sind bis zu ~3–4 stark unterschiedliche Motive bei ausreichender Winkeltrennung (`≥ 60–90°`) sauber trennbar. Bei sehr vielen oder nah beieinanderliegenden Blickwinkeln (`< 40°`) mischt die glatte SH-Interpolation benachbarte Motive.
3. **EWA-Lowpass-Filter (`+0.3·I px²`):** Standard-3DGS-Renderer addieren einen Anti-Aliasing-Term von `0.3 px²` auf jede 2D-Kovarianz. Extrem flache/dünne Splats können deshalb in fremden Perspektiven nicht unter ~`0.55 px` schrumpfen – bei `bg_mode: any` löst das Tool dies über Geometrie (Visual Hull) statt über reine Kanten-Ausblendung.
4. **Pure-PyTorch-Rasterizer statt CUDA-Kernels:** Der gekachelte PyTorch-Rasterizer läuft zuverlässig ohne CUDA-Toolchain auf macOS MPS und CPU (`~3.8 min` für `10.000` Splats / 600 Steps), skaliert für sehr große Szenen (`> 50.000` Splats) aber entsprechend langsamer als kompilierte CUDA-Extensions (`gsplat`).