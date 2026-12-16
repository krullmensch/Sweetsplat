"""Bridge to the native Rust/wgpu Brush trainer (`mvsplat-studio`) via a JSONL subprocess protocol."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
from collections import deque
from pathlib import Path
from typing import Any, Callable

from PIL import Image

from .config import PipelineConfig
from .ingest import ensure_heif_registered, open_upright
from .optimize import TrainingCancelled

PROJECT_ROOT = Path(__file__).resolve().parents[2]
NATIVE_BIN_ENV = "MVSPLAT_NATIVE_BIN"
_BIN_NAME = "mvsplat-studio.exe" if sys.platform.startswith("win") else "mvsplat-studio"
DEFAULT_NATIVE_BIN = PROJECT_ROOT / "brush-wasm" / "target" / "release" / _BIN_NAME

PROBE_TIMEOUT_SEC = 10.0
STDERR_TAIL_LINES = 50
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_probe_cache: dict[tuple[str, int], dict[str, Any]] = {}
_probe_lock = threading.Lock()


def _usable(p: Path) -> bool:
    return p.is_file() and os.access(p, os.X_OK)


def find_native_binary(override: Path | str | None = None) -> Path | None:
    """Locate `mvsplat-studio`: explicit override, `$MVSPLAT_NATIVE_BIN`, then the cargo release dir."""
    candidates: list[Path] = []
    if override:
        candidates.append(Path(override).expanduser())
    env = os.environ.get(NATIVE_BIN_ENV)
    if env:
        candidates.append(Path(env).expanduser())
    candidates.append(DEFAULT_NATIVE_BIN)
    for c in candidates:
        if _usable(c):
            return c.resolve()
    return None


def clear_probe_cache() -> None:
    with _probe_lock:
        _probe_cache.clear()


def probe_native_brush(binary: Path | str | None = None, force: bool = False) -> dict[str, Any]:
    """Run `<bin> probe` once per (path, mtime) and report availability + GPU adapter."""
    result: dict[str, Any] = {
        "available": False,
        "binary": None,
        "adapter": None,
        "backend": None,
        "error": None,
    }
    path = find_native_binary(binary)
    if path is None:
        result["error"] = "native binary not found"
        return result
    result["binary"] = str(path)
    try:
        key = (str(path), path.stat().st_mtime_ns)
    except OSError as exc:
        result["error"] = str(exc)
        return result
    with _probe_lock:
        if not force and key in _probe_cache:
            return dict(_probe_cache[key])
    try:
        proc = subprocess.run(
            [str(path), "probe"],
            capture_output=True,
            text=True,
            timeout=PROBE_TIMEOUT_SEC,
            stdin=subprocess.DEVNULL,
            creationflags=_NO_WINDOW,
        )
        if proc.returncode != 0:
            tail = (proc.stderr or proc.stdout or "").strip().splitlines()[-1:]
            result["error"] = f"probe exited with {proc.returncode}: {' '.join(tail)}".strip()
        else:
            data: dict[str, Any] | None = None
            for line in reversed(proc.stdout.splitlines()):
                line = line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except ValueError:
                    continue
                if isinstance(parsed, dict):
                    data = parsed
                    break
            if data is None:
                result["error"] = "probe printed no JSON"
            elif not data.get("ok"):
                result["error"] = str(data.get("error") or "probe reported not ok")
            else:
                result.update(
                    available=True, adapter=data.get("adapter"), backend=data.get("backend")
                )
    except subprocess.TimeoutExpired:
        result["error"] = f"probe timed out after {PROBE_TIMEOUT_SEC:.0f}s"
    except OSError as exc:
        result["error"] = str(exc)
    with _probe_lock:
        _probe_cache[key] = dict(result)
    return result


_NEEDS_DECODE_SUFFIXES = {".heic", ".heif", ".mpo"}


def _ensure_native_readable(image_path: Path, staging_dir: Path, idx: int) -> Path:
    """
    Return a path the Rust `image` crate can read with upright orientation.

    HEIC/HEIF/MPO files and images carrying a non-trivial EXIF orientation are decoded with Pillow and
    re-saved as PNG under `staging_dir`; everything else (e.g. normalized uploads) passes through.
    """
    image_path = Path(image_path)
    ensure_heif_registered()
    needs_decode = image_path.suffix.lower() in _NEEDS_DECODE_SUFFIXES
    if not needs_decode:
        try:
            with Image.open(image_path) as probe:
                needs_decode = int(probe.getexif().get(274, 1) or 1) != 1
        except Exception:
            return image_path  # unreadable here: let the native trainer report it
    if not needs_decode:
        return image_path
    img = open_upright(image_path)
    has_alpha = img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info)
    if has_alpha:
        rgba = img.convert("RGBA")
        has_alpha = rgba.getchannel("A").getextrema()[0] < 255
        img = rgba if has_alpha else rgba.convert("RGB")
    else:
        img = img.convert("RGB")
    staging_dir = Path(staging_dir)
    staging_dir.mkdir(parents=True, exist_ok=True)
    out = staging_dir / f"{idx:03d}_{image_path.stem}.png"
    img.save(out, format="PNG")
    return out


def build_native_spec(
    cfg: PipelineConfig,
    out_dir: Path,
    progress_every: int = 5,
    staging_dir: Path | None = None,
) -> dict[str, Any]:
    """Translate a PipelineConfig into the `mvsplat-studio train --spec` JSON."""
    views = []
    for idx, v in enumerate(cfg.views):
        image = Path(v.image).resolve()
        if staging_dir is not None:
            image = _ensure_native_readable(image, staging_dir, idx).resolve()
        views.append(
            {
                "path": str(image),
                "name": v.name or Path(v.image).stem,
                "yaw_deg": float(v.yaw_deg if v.yaw_deg is not None else 0.0),
                "pitch_deg": float(v.pitch_deg if v.pitch_deg is not None else cfg.camera.pitch_deg),
                "distance": float(v.distance if v.distance is not None else cfg.camera.distance),
                "fov_deg": float(v.fov_deg if v.fov_deg is not None else cfg.camera.fov_deg),
                "weight": float(v.weight),
            }
        )
    return {
        "views": views,
        "settings": {
            "stages": [{"resolution": s.resolution, "steps": s.steps} for s in cfg.optimize.stages],
            "num_splats": cfg.init.num_splats,
            "sh_degree": cfg.init.sh_degree,
            "style": cfg.init.style,
            "depth_spread": cfg.init.depth_spread,
            "bg_mode": cfg.optimize.bg_mode,
            "bg_color": [float(c) for c in cfg.optimize.bg_color],
            "bg_key_threshold": cfg.ingest.bg_key_threshold,
            "seed": cfg.optimize.seed,
            "preview_resolution": cfg.export.preview_resolution,
        },
        "out_dir": str(Path(out_dir).resolve()),
        "progress_every": int(progress_every),
    }


Callback = Callable[[dict[str, Any]], None] | None


def run_native_brush_training(
    binary: Path,
    cfg: PipelineConfig,
    out_dir: Path,
    cancel_event: threading.Event,
    on_init: Callback = None,
    on_progress: Callback = None,
    on_snapshot: Callback = None,
    progress_every: int = 5,
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any] | None]:
    """
    Run `mvsplat-studio train` and stream its JSONL events to the callbacks.

    Returns `(init_stats, final_metrics, quality)`; `quality` holds the
    sweet-spot widths and cross-talk matrix of the `done` event (`None` from
    trainers that predate it). Raises `TrainingCancelled` on cancel and
    `RuntimeError` on trainer errors, a missing `done` event or a non-zero exit.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    spec_path = out_dir / "native_spec.json"
    spec_path.write_text(json.dumps(build_native_spec(cfg, out_dir, progress_every, staging_dir=out_dir / "_native_inputs"), indent=2), encoding="utf-8")

    proc = subprocess.Popen(
        [str(binary), "train", "--spec", str(spec_path)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
        creationflags=_NO_WINDOW,
    )

    stderr_tail: deque[str] = deque(maxlen=STDERR_TAIL_LINES)

    def drain_stderr() -> None:
        try:
            assert proc.stderr is not None
            for line in proc.stderr:
                stderr_tail.append(line.rstrip("\n"))
        except (OSError, ValueError):
            pass

    done_watching = threading.Event()

    def watch_cancel() -> None:
        while proc.poll() is None and not done_watching.is_set():
            if cancel_event.wait(0.1):
                break
        if proc.poll() is not None or done_watching.is_set() or not cancel_event.is_set():
            return
        try:
            assert proc.stdin is not None
            proc.stdin.write("cancel\n")
            proc.stdin.flush()
            proc.stdin.close()
        except (OSError, ValueError):
            pass
        try:
            proc.wait(timeout=2.0)
            return
        except subprocess.TimeoutExpired:
            pass
        proc.terminate()
        try:
            proc.wait(timeout=2.0)
        except subprocess.TimeoutExpired:
            proc.kill()

    err_thread = threading.Thread(target=drain_stderr, name="mvsplat-native-stderr", daemon=True)
    watch_thread = threading.Thread(target=watch_cancel, name="mvsplat-native-cancel", daemon=True)
    err_thread.start()
    watch_thread.start()

    init_stats: dict[str, Any] = {"backend": "native_brush"}
    final_metrics: dict[str, Any] | None = None
    quality: dict[str, Any] | None = None
    error_message: str | None = None
    cancelled = False

    try:
        assert proc.stdout is not None
        for raw in proc.stdout:
            line = raw.strip()
            if not line:
                continue
            try:
                ev = json.loads(line)
            except ValueError:
                stderr_tail.append(f"[stdout] {line[:200]}")  # partial/garbled line
                continue
            if not isinstance(ev, dict):
                continue
            kind = ev.get("event")
            if kind == "init":
                init_stats.update(
                    vh_coverage_pct=ev.get("vh_coverage_pct"),
                    adapter=ev.get("adapter"),
                    gpu_backend=ev.get("backend"),
                )
                if on_init:
                    on_init(ev)
            elif kind == "progress":
                if on_progress:
                    on_progress(ev)
            elif kind == "snapshot":
                if on_snapshot:
                    on_snapshot(ev)
            elif kind == "done":
                final_metrics = ev.get("metrics") or {}
                q = ev.get("quality")
                quality = q if isinstance(q, dict) else None
            elif kind == "cancelled":
                cancelled = True
            elif kind == "error":
                error_message = str(ev.get("message") or "unknown native trainer error")
    finally:
        done_watching.set()
        try:
            returncode = proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
            returncode = proc.wait()
        watch_thread.join(timeout=5)
        err_thread.join(timeout=5)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            try:
                if stream:
                    stream.close()
            except (OSError, ValueError):
                pass

    tail = "\n".join(stderr_tail)
    if cancelled or cancel_event.is_set():
        raise TrainingCancelled()
    if error_message is not None:
        raise RuntimeError(f"Native Brush trainer error: {error_message}" + (f"\n{tail}" if tail else ""))
    if returncode != 0:
        raise RuntimeError(f"Native Brush trainer exited with code {returncode}" + (f"\n{tail}" if tail else ""))
    if final_metrics is None:
        raise RuntimeError("Native Brush trainer finished without a 'done' event" + (f"\n{tail}" if tail else ""))
    return init_stats, final_metrics, quality
