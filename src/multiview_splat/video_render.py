"""Splat uploads and an async, single-worker video render job manager (native Brush or PyTorch + ffmpeg)."""

from __future__ import annotations

import asyncio
import json
import math
import os
import queue
import re
import shutil
import subprocess
import threading
import time
import uuid
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np
import torch
from PIL import Image

from .camera_path import INTERPOLATIONS, Keyframe, sample_camera_path
from .cameras import make_orbit_camera
from .config import parse_color
from .jobs import TERMINAL_STATUSES, JobManager, Subscription
from .native_trainer import probe_native_brush
from .optimize import TrainingCancelled
from .ply_io import read_ply
from .rasterizer import render_gaussians, select_device

MAX_SPLAT_BYTES = 250 * 1024 * 1024
_SPLAT_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_RENDER_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")
_PLY_MAGICS = (b"ply\n", b"ply\r\n")
_HEADER_SCAN_BYTES = 64 * 1024

FORMATS = ("mp4", "webm", "gif")
QUALITIES = ("fast", "standard", "high")
DEVICES = ("auto", "brush", "mps", "cuda", "cpu")
MEDIA_TYPES = {"mp4": "video/mp4", "webm": "video/webm", "gif": "image/gif"}
MIN_SIZE, MAX_SIZE = 64, 4096
MAX_TOTAL_FRAMES = 3600
PROGRESS_EVERY = 5
PUBLISH_MIN_INTERVAL_SEC = 0.1
STDERR_TAIL_LINES = 50
_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)

_FFMPEG_CANDIDATES = ("/opt/homebrew/bin/ffmpeg", "/usr/local/bin/ffmpeg", "/usr/bin/ffmpeg")
_CRF = {
    "mp4": {"fast": 24, "standard": 18, "high": 13},
    "webm": {"fast": 34, "standard": 26, "high": 18},
}
_X264_PRESET = {"fast": "veryfast", "standard": "medium", "high": "slow"}
_CHECKER_TILE_PX = 16
_CHECKER_COLORS = (0.18, 0.25)


def find_ffmpeg() -> Path | None:
    found = shutil.which("ffmpeg")
    candidates = ([found] if found else []) + list(_FFMPEG_CANDIDATES)
    for c in candidates:
        p = Path(c)
        if p.is_file() and os.access(p, os.X_OK):
            return p
    return None


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


class RenderValidationError(ValueError):
    """Bad request (settings, ids, unusable source). `status_code` is the suggested HTTP status."""

    def __init__(self, message: str, status_code: int = 422) -> None:
        super().__init__(message)
        self.status_code = status_code


class RenderNotFoundError(LookupError):
    """The referenced splat source does not exist."""


class RenderUnavailableError(RuntimeError):
    """The requested render engine/encoder is not available on this machine."""


class RenderCancelled(Exception):
    pass


class SplatTooLargeError(ValueError):
    pass


# --------------------------------------------------------------------------------------
# Splat uploads
# --------------------------------------------------------------------------------------


@dataclass
class SplatInfo:
    splat_id: str
    filename: str
    size_bytes: int
    path: Path

    def to_dict(self) -> dict[str, Any]:
        return {
            "splat_id": self.splat_id,
            "filename": self.filename,
            "size_bytes": self.size_bytes,
        }


class SplatUploadStore:
    """Stores validated `.ply` files under `<root>/splats/<splat_id>.ply`."""

    def __init__(self, storage_root: Path) -> None:
        self.dir = Path(storage_root) / "splats"
        self.dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _validate(data: bytes) -> None:
        if not data:
            raise ValueError("Empty upload.")
        if len(data) > MAX_SPLAT_BYTES:
            raise SplatTooLargeError(f"Upload exceeds {MAX_SPLAT_BYTES // (1024 * 1024)} MB limit.")
        if not data.startswith(_PLY_MAGICS):
            raise ValueError("Not a PLY file (missing 'ply' header).")
        if b"end_header" not in data[:_HEADER_SCAN_BYTES]:
            raise ValueError("Invalid PLY header (no 'end_header').")

    def save_bytes(self, data: bytes, filename: str | None) -> SplatInfo:
        self._validate(data)
        splat_id = uuid.uuid4().hex
        final = self.dir / f"{splat_id}.ply"
        tmp = self.dir / f"{splat_id}.part"
        try:
            tmp.write_bytes(data)
            os.replace(tmp, final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            final.unlink(missing_ok=True)
            raise
        name = self._clean_name(filename)
        try:
            (self.dir / f"{splat_id}.name").write_text(name, encoding="utf-8")
        except OSError:
            pass
        return SplatInfo(splat_id=splat_id, filename=name, size_bytes=len(data), path=final)

    def get(self, splat_id: str) -> SplatInfo | None:
        """Resolve an upload by id; never touches paths outside the splats directory."""
        if not isinstance(splat_id, str) or not _SPLAT_ID_RE.match(splat_id):
            return None
        path = self.dir / f"{splat_id}.ply"
        if not path.is_file():
            return None
        try:
            name = (self.dir / f"{splat_id}.name").read_text(encoding="utf-8").strip()
        except OSError:
            name = ""
        return SplatInfo(splat_id, name or "splat.ply", path.stat().st_size, path)

    @staticmethod
    def _clean_name(filename: str | None) -> str:
        base = Path((filename or "").replace("\\", "/")).name.strip()
        base = "".join(ch for ch in base if ch.isprintable())[:120]
        return base or "splat.ply"


# --------------------------------------------------------------------------------------
# Render settings / job state
# --------------------------------------------------------------------------------------


@dataclass
class RenderSettings:
    width: int = 1280
    height: int = 720
    fps: int = 30
    duration_sec: float = 6.0
    format: str = "mp4"
    quality: str = "standard"
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    bg_checker: bool = False
    device: str = "auto"
    total_frames: int = 0


@dataclass
class RenderJob:
    render_id: str
    settings: RenderSettings
    keyframes: list[Keyframe]
    interpolation: str
    loop: bool
    ply_path: Path
    ply_coord: str
    engine: str  # "brush" | "torch"
    out_dir: Path
    output_path: Path
    created_at: float = field(default_factory=time.time)
    status: str = "queued"
    stage: str = "queued"
    frame: int = 0
    started_at: float | None = None
    finished_at: float | None = None
    error: str | None = None
    size_bytes: int | None = None
    adapter: str | None = None
    cancel_event: threading.Event = field(default_factory=threading.Event)
    last_publish: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        s = self.settings
        elapsed = 0.0 if self.started_at is None else (self.finished_at or time.time()) - self.started_at
        done = self.status == "done"
        base = f"/api/render/jobs/{self.render_id}/video"
        return {
            "render_id": self.render_id,
            "status": self.status,
            "stage": self.stage,
            "frame": self.frame,
            "total_frames": s.total_frames,
            "progress": 1.0 if done else (min(1.0, self.frame / s.total_frames) if s.total_frames else 0.0),
            "engine": self.engine,
            "adapter": self.adapter,
            "format": s.format,
            "width": s.width,
            "height": s.height,
            "fps": s.fps,
            "duration_sec": s.duration_sec,
            "elapsed_sec": round(elapsed, 2),
            "error": self.error,
            "size_bytes": self.size_bytes,
            "video_url": base if done else None,
            "download_url": f"{base}?download=true" if done else None,
        }


# --------------------------------------------------------------------------------------
# Manager
# --------------------------------------------------------------------------------------


class RenderJobManager:
    """Runs one video render at a time on a background thread; fans events out to SSE queues."""

    def __init__(
        self,
        storage_root: Path,
        job_manager: JobManager,
        demo_root: Path,
        splat_store: SplatUploadStore,
        native_bin: Path | None = None,
    ) -> None:
        self.root = Path(storage_root)
        self.renders_dir = self.root / "renders"
        self.renders_dir.mkdir(parents=True, exist_ok=True)
        self.job_manager = job_manager
        self.demo_root = Path(demo_root)
        self.splat_store = splat_store
        self.native_bin = Path(native_bin) if native_bin is not None else None
        self._jobs: dict[str, RenderJob] = {}
        self._subs: dict[str, list[Subscription]] = {}
        self._lock = threading.RLock()
        self._pending: queue.Queue[str | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stopping = False

    # ---- request validation -----------------------------------------------------------

    def _resolve_source(self, source: dict[str, Any]) -> tuple[Path, str]:
        kind = source.get("kind")
        if kind == "job":
            job_id = str(source.get("job_id") or "")
            filename = str(source.get("filename") or "scene.ply")
            if not _JOB_ID_RE.match(job_id):
                raise RenderValidationError("Invalid job id.", 400)
            if "/" in filename or "\\" in filename or ".." in filename or "\x00" in filename:
                raise RenderValidationError("Invalid filename.", 400)
            if not filename.endswith(".ply"):
                raise RenderValidationError("Source file must be a .ply artifact.", 400)
            resolved = self.job_manager.resolve_artifact(job_id, filename, "colmap")
            if resolved is None:
                raise RenderNotFoundError("Unknown job or artifact.")
            return resolved[0], "colmap"  # job PLYs are stored in the colmap frame
        if kind == "demo":
            demo_dir = self.demo_root / "out" / "fruits_3view"
            ply = demo_dir / "scene.ply"
            if not ply.is_file():
                raise RenderNotFoundError("No prebuilt fruits scene available.")
            coord = "colmap"
            try:
                meta = json.loads((demo_dir / "cameras.json").read_text(encoding="utf-8"))
                coord = str(meta.get("ply_coord_system", "colmap"))
            except (OSError, ValueError, AttributeError):
                pass
            return ply, coord if coord in ("colmap", "yup") else "colmap"
        if kind == "upload":
            splat_id = str(source.get("splat_id") or "")
            if not _SPLAT_ID_RE.match(splat_id):
                raise RenderValidationError("Invalid splat id.", 400)
            info = self.splat_store.get(splat_id)
            if info is None:
                raise RenderNotFoundError("Unknown splat upload.")
            coord = str(source.get("coord") or "colmap")
            if coord not in ("colmap", "yup"):
                raise RenderValidationError("source.coord must be 'colmap' or 'yup'.")
            return info.path, coord
        raise RenderValidationError("source.kind must be 'job', 'demo' or 'upload'.", 400)

    @staticmethod
    def _parse_settings(raw: dict[str, Any]) -> RenderSettings:
        def num(key: str, default: float, cast: Callable[[Any], Any]) -> Any:
            val = raw.get(key, default)
            if val is None:
                val = default
            if isinstance(val, bool):
                raise RenderValidationError(f"{key} must be a number.")
            try:
                out = cast(val)
            except (TypeError, ValueError, OverflowError):
                raise RenderValidationError(f"{key} must be a number.") from None
            if cast is float and not math.isfinite(out):
                raise RenderValidationError(f"{key} must be finite.")
            return out

        s = RenderSettings()
        s.width = num("width", s.width, int)
        s.height = num("height", s.height, int)
        s.fps = num("fps", s.fps, int)
        s.duration_sec = num("duration_sec", s.duration_sec, float)
        s.format = str(raw.get("format") or s.format).lower()
        s.quality = str(raw.get("quality") or s.quality).lower()
        s.device = str(raw.get("device") or s.device).lower()
        for key, val in (("width", s.width), ("height", s.height)):
            if not MIN_SIZE <= val <= MAX_SIZE:
                raise RenderValidationError(f"{key} must be in [{MIN_SIZE}, {MAX_SIZE}].")
        if not 1 <= s.fps <= 120:
            raise RenderValidationError("fps must be in [1, 120].")
        if not 0.2 <= s.duration_sec <= 120.0:
            raise RenderValidationError("duration_sec must be in [0.2, 120.0].")
        if s.format not in FORMATS:
            raise RenderValidationError(f"format must be one of {', '.join(FORMATS)}.")
        if s.quality not in QUALITIES:
            raise RenderValidationError(f"quality must be one of {', '.join(QUALITIES)}.")
        if s.device not in DEVICES:
            raise RenderValidationError(f"device must be one of {', '.join(DEVICES)}.")
        if s.format in ("mp4", "webm") and (s.width % 2 or s.height % 2):
            raise RenderValidationError(f"width and height must be even for {s.format} output.")
        s.total_frames = max(2, math.floor(s.duration_sec * s.fps + 0.5))
        if s.total_frames > MAX_TOTAL_FRAMES:
            raise RenderValidationError(
                f"duration_sec * fps = {s.total_frames} frames exceeds the {MAX_TOTAL_FRAMES} frame limit."
            )
        bg = raw.get("bg_color", "black")
        if isinstance(bg, str) and bg.strip().lower() == "checker":
            s.bg_checker, s.bg_color = True, (0.0, 0.0, 0.0)
        else:
            try:
                s.bg_color = parse_color(bg if bg is not None else "black")
            except (ValueError, TypeError):
                raise RenderValidationError("Unsupported bg_color.") from None
        return s

    def _select_engine(self, s: RenderSettings) -> str:
        ffmpeg = find_ffmpeg()
        native_ok = bool(probe_native_brush(self.native_bin)["available"])
        if s.device == "brush":
            if not native_ok:
                raise RenderUnavailableError(
                    "Native Rust/Brush renderer unavailable. Run ./scripts/build-desktop.sh first."
                )
            if ffmpeg is None:
                raise RenderUnavailableError("ffmpeg not found; it is required for native video rendering.")
            return "brush"
        if s.device == "auto" and native_ok and ffmpeg is not None:
            return "brush"
        if ffmpeg is None and s.format != "gif":
            raise RenderUnavailableError(f"ffmpeg not found; it is required for {s.format} output.")
        return "torch"

    # ---- public API -------------------------------------------------------------------

    def submit(
        self,
        source: dict[str, Any],
        keyframes: list[Any],
        settings: dict[str, Any] | None = None,
        interpolation: str = "catmull_rom",
        loop: bool = True,
    ) -> RenderJob:
        s = self._parse_settings(settings or {})
        if interpolation not in INTERPOLATIONS:
            raise RenderValidationError(f"interpolation must be one of {', '.join(INTERPOLATIONS)}.")
        try:
            kfs = [k if isinstance(k, Keyframe) else Keyframe.from_dict(k) for k in keyframes]
        except (KeyError, TypeError, ValueError):
            raise RenderValidationError("Invalid keyframes.") from None
        if not kfs:
            raise RenderValidationError("At least one keyframe is required.")
        ply_path, ply_coord = self._resolve_source(source)
        engine = self._select_engine(s)
        render_id = uuid.uuid4().hex[:12]
        out_dir = self.renders_dir / render_id
        out_dir.mkdir(parents=True, exist_ok=True)
        job = RenderJob(
            render_id=render_id,
            settings=s,
            keyframes=kfs,
            interpolation=interpolation,
            loop=bool(loop),
            ply_path=ply_path,
            ply_coord=ply_coord,
            engine=engine,
            out_dir=out_dir,
            output_path=out_dir / f"video.{s.format}",
        )
        with self._lock:
            if self._stopping:
                raise RuntimeError("Render manager is shutting down.")
            self._jobs[render_id] = job
            self._ensure_worker()
        self._pending.put(render_id)
        return job

    def get(self, render_id: str) -> RenderJob | None:
        with self._lock:
            return self._jobs.get(render_id)

    def status(self, render_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(render_id)
            return job.to_dict() if job else None

    def cancel(self, render_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(render_id)
            if job is None:
                return False
            if job.status in TERMINAL_STATUSES:
                return True
            job.cancel_event.set()
            if job.status == "queued":
                self._finish(job, "cancelled")
            else:
                job.status = "cancelling"
                self._publish(job, "progress")
        return True

    def subscribe(self, render_id: str, loop: asyncio.AbstractEventLoop) -> Subscription | None:
        with self._lock:
            job = self._jobs.get(render_id)
            if job is None:
                return None
            sub = Subscription(loop=loop, queue=asyncio.Queue(), job_id=render_id)
            snap = job.to_dict()
            sub.initial.append(("progress", snap))
            if job.status in TERMINAL_STATUSES:
                sub.initial.append((job.status, snap))
            else:
                self._subs.setdefault(render_id, []).append(sub)
            return sub

    def unsubscribe(self, sub: Subscription) -> None:
        with self._lock:
            subs = self._subs.get(sub.job_id, [])
            if sub in subs:
                subs.remove(sub)

    def resolve_video(self, render_id: str) -> tuple[Path, str, str] | None:
        """`(path, media_type, extension)` of a finished render, else None."""
        if not _RENDER_ID_RE.match(render_id or ""):
            return None
        with self._lock:
            job = self._jobs.get(render_id)
            if job is None or job.status != "done" or not job.output_path.is_file():
                return None
            return job.output_path, MEDIA_TYPES[job.settings.format], job.settings.format

    def shutdown(self, timeout: float = 15.0) -> None:
        with self._lock:
            self._stopping = True
            for job in self._jobs.values():
                if job.status not in TERMINAL_STATUSES:
                    job.cancel_event.set()
            worker = self._worker
        self._pending.put(None)
        if worker is not None and worker.is_alive():
            worker.join(timeout)

    # ---- internals --------------------------------------------------------------------

    def _ensure_worker(self) -> None:
        if self._worker is None or not self._worker.is_alive():
            self._worker = threading.Thread(target=self._worker_loop, name="mvsplat-render", daemon=True)
            self._worker.start()

    def _publish(self, job: RenderJob, event: str) -> None:
        payload = job.to_dict()
        dead: list[Subscription] = []
        for sub in self._subs.get(job.render_id, []):
            try:
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, (event, payload))
            except RuntimeError:
                dead.append(sub)
        for sub in dead:
            self._subs[job.render_id].remove(sub)
        job.last_publish = time.monotonic()

    def _finish(self, job: RenderJob, status: str, error: str | None = None) -> None:
        with self._lock:
            job.status = status
            job.finished_at = time.time()
            if error is not None:
                job.error = error
            if status == "done":
                job.stage = "done"
                job.frame = job.settings.total_frames
                try:
                    job.size_bytes = job.output_path.stat().st_size
                except OSError:
                    job.size_bytes = None
            self._publish(job, status)
            self._subs.pop(job.render_id, None)

    def _set_stage(self, job: RenderJob, stage: str) -> None:
        with self._lock:
            job.stage = stage
            self._publish(job, "progress")

    def _set_frame(self, job: RenderJob, frame: int, force: bool = False) -> None:
        with self._lock:
            job.frame = max(job.frame, min(frame, job.settings.total_frames))
            if force or time.monotonic() - job.last_publish >= PUBLISH_MIN_INTERVAL_SEC:
                self._publish(job, "progress")

    def _worker_loop(self) -> None:
        while True:
            render_id = self._pending.get()
            if render_id is None:
                return
            with self._lock:
                job = self._jobs.get(render_id)
                if job is None or job.status != "queued":
                    continue
                job.status = "running"
                job.stage = "prepare"
                job.started_at = time.time()
                self._publish(job, "progress")
            try:
                if job.cancel_event.is_set():
                    raise RenderCancelled()
                if job.engine == "brush":
                    self._run_native(job)
                else:
                    self._run_torch(job)
                if job.cancel_event.is_set():
                    raise RenderCancelled()
                if not job.output_path.is_file() or job.output_path.stat().st_size == 0:
                    raise RuntimeError("Renderer finished without producing an output file.")
            except (RenderCancelled, TrainingCancelled):
                _remove_partial_outputs(job)
                self._finish(job, "cancelled")
            except Exception as exc:
                _remove_partial_outputs(job)
                self._finish(job, "error", error=f"{type(exc).__name__}: {exc}")
            else:
                self._finish(job, "done")

    def _write_spec(self, job: RenderJob, ffmpeg: Path | None) -> Path:
        s = job.settings
        frames = sample_camera_path(job.keyframes, s.duration_sec, s.fps, job.interpolation, job.loop)
        spec = {
            "ply_path": str(job.ply_path.resolve()),
            "ply_coord": job.ply_coord,
            "frames": frames,
            "width": s.width,
            "height": s.height,
            "fps": s.fps,
            "format": s.format,
            "quality": s.quality,
            "bg_color": [float(c) for c in s.bg_color],
            "bg_checker": s.bg_checker,
            "output_path": str(job.output_path.resolve()),
            "ffmpeg_bin": str(ffmpeg) if ffmpeg else None,
            "progress_every": PROGRESS_EVERY,
        }
        spec_path = job.out_dir / "render_spec.json"
        spec_path.write_text(json.dumps(spec), encoding="utf-8")
        return spec_path

    # ---- native runner ----------------------------------------------------------------

    def _run_native(self, job: RenderJob) -> None:
        binary = probe_native_brush(self.native_bin)["binary"]
        ffmpeg = find_ffmpeg()
        if binary is None or ffmpeg is None:
            raise RuntimeError("Native renderer or ffmpeg disappeared before the job started.")
        spec_path = self._write_spec(job, ffmpeg)
        proc = subprocess.Popen(
            [str(binary), "render-video", "--spec", str(spec_path)],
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

        finished = threading.Event()

        def watch_cancel() -> None:
            while proc.poll() is None and not finished.is_set():
                if job.cancel_event.wait(0.1):
                    break
            if proc.poll() is not None or finished.is_set() or not job.cancel_event.is_set():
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
            proc.terminate()  # SIGTERM
            try:
                proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                proc.kill()  # SIGKILL

        err_thread = threading.Thread(target=drain_stderr, name="mvsplat-render-stderr", daemon=True)
        watch_thread = threading.Thread(target=watch_cancel, name="mvsplat-render-cancel", daemon=True)
        err_thread.start()
        watch_thread.start()

        done = cancelled = False
        error_message: str | None = None
        try:
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                try:
                    ev = json.loads(line)
                except ValueError:
                    stderr_tail.append(f"[stdout] {line[:200]}")
                    continue
                if not isinstance(ev, dict):
                    continue
                kind = ev.get("event")
                if kind == "init":
                    with self._lock:
                        job.adapter = ev.get("adapter")
                        job.stage = "render"
                        self._publish(job, "progress")
                elif kind == "progress":
                    if job.stage != "render":
                        job.stage = "render"
                    frame = ev.get("frame", ev.get("step"))
                    if isinstance(frame, (int, float)):
                        self._set_frame(job, int(frame))
                elif kind == "done":
                    done = True
                elif kind == "cancelled":
                    cancelled = True
                elif kind == "error":
                    error_message = str(ev.get("message") or "unknown native renderer error")
        finally:
            finished.set()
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
        suffix = f"\n{tail}" if tail else ""
        if cancelled or job.cancel_event.is_set():
            raise RenderCancelled()
        if error_message is not None:
            raise RuntimeError(f"Native renderer error: {error_message}{suffix}")
        if returncode != 0:
            raise RuntimeError(f"Native renderer exited with code {returncode}{suffix}")
        if not done:
            raise RuntimeError(f"Native renderer finished without a 'done' event{suffix}")

    # ---- PyTorch fallback runner --------------------------------------------------------

    def _run_torch(self, job: RenderJob) -> None:
        s = job.settings
        ffmpeg = find_ffmpeg()
        if ffmpeg is None and s.format != "gif":
            raise RuntimeError(f"ffmpeg not found; it is required for {s.format} output.")
        device_req = "auto" if s.device == "brush" else s.device
        device, _note = select_device(device_req)
        with self._lock:
            job.adapter = str(device)
        cloud = read_ply(job.ply_path, coord_system=job.ply_coord, device=device)
        frames = sample_camera_path(job.keyframes, s.duration_sec, s.fps, job.interpolation, job.loop)
        bg = torch.tensor(s.bg_color, dtype=torch.float32, device=device)
        checker = _checker_tensor(s.width, s.height, device) if s.bg_checker else None
        self._set_stage(job, "render")

        sink = _FrameSink(job, ffmpeg)
        try:
            with torch.no_grad():
                for k, pose in enumerate(frames):
                    if job.cancel_event.is_set():
                        raise RenderCancelled()
                    cam = make_orbit_camera(
                        f"frame_{k}",
                        pose["yaw_deg"],
                        pose["pitch_deg"],
                        pose["distance"],
                        pose["fov_deg"],
                        s.width,
                        s.height,
                        near=0.05,
                        far=60.0,
                    )
                    rgb, alpha = render_gaussians(cloud, cam, torch.zeros(3, device=device) if checker is not None else bg)
                    if checker is not None:
                        rgb = rgb + (1.0 - alpha).unsqueeze(-1) * checker
                    arr = (rgb.clamp(0.0, 1.0) * 255.0 + 0.5).to(torch.uint8).cpu().numpy()
                    sink.write(np.ascontiguousarray(arr))
                    self._set_frame(job, k + 1)
            self._set_stage(job, "encode")
            sink.close(job.cancel_event)
        except BaseException:
            sink.abort()
            raise


def _remove_partial_outputs(job: RenderJob) -> None:
    """Delete the output and any `.<stem>.tmp.<ext>` a killed native child left behind."""
    job.output_path.unlink(missing_ok=True)
    for stale in job.out_dir.glob("*.tmp.*"):
        stale.unlink(missing_ok=True)


def _checker_tensor(width: int, height: int, device: torch.device) -> torch.Tensor:
    ys = torch.arange(height, device=device) // _CHECKER_TILE_PX
    xs = torch.arange(width, device=device) // _CHECKER_TILE_PX
    parity = ((ys[:, None] + xs[None, :]) % 2).float()
    lo, hi = _CHECKER_COLORS
    return (lo + (hi - lo) * parity).unsqueeze(-1).expand(height, width, 3).contiguous()


def _ffmpeg_args(ffmpeg: Path, s: RenderSettings, out: Path) -> list[str]:
    args = [
        str(ffmpeg), "-hide_banner", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{s.width}x{s.height}",
        "-r", str(s.fps), "-i", "-",
    ]  # fmt: skip
    if s.format == "mp4":
        args += [
            "-c:v", "libx264", "-preset", _X264_PRESET[s.quality], "-crf", str(_CRF["mp4"][s.quality]),
            "-pix_fmt", "yuv420p", "-movflags", "+faststart",
        ]  # fmt: skip
    elif s.format == "webm":
        args += [
            "-c:v", "libvpx-vp9", "-b:v", "0", "-crf", str(_CRF["webm"][s.quality]),
            "-pix_fmt", "yuv420p", "-row-mt", "1", "-deadline", "good", "-cpu-used", "4",
        ]  # fmt: skip
    else:
        args += [
            "-vf", "split[s0][s1];[s0]palettegen=max_colors=256:stats_mode=diff[p];[s1][p]paletteuse=dither=bayer:bayer_scale=3",
            "-loop", "0",
        ]  # fmt: skip
    args.append(str(out))
    return args


class _FrameSink:
    """Receives RGB24 frames; streams them to ffmpeg or collects them for a Pillow GIF."""

    def __init__(self, job: RenderJob, ffmpeg: Path | None) -> None:
        self.job = job
        self.proc: subprocess.Popen[bytes] | None = None
        self.gif_frames: list[Image.Image] = []
        self._stderr: deque[str] = deque(maxlen=STDERR_TAIL_LINES)
        self._err_thread: threading.Thread | None = None
        if ffmpeg is not None:
            self.proc = subprocess.Popen(
                _ffmpeg_args(ffmpeg, job.settings, job.output_path),
                stdin=subprocess.PIPE,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                creationflags=_NO_WINDOW,
            )
            self._err_thread = threading.Thread(target=self._drain, name="mvsplat-ffmpeg-stderr", daemon=True)
            self._err_thread.start()

    def _drain(self) -> None:
        try:
            assert self.proc is not None and self.proc.stderr is not None
            for line in self.proc.stderr:
                self._stderr.append(line.decode("utf-8", "replace").rstrip())
        except (OSError, ValueError):
            pass

    def write(self, rgb: np.ndarray) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            try:
                self.proc.stdin.write(rgb.tobytes())
            except (BrokenPipeError, OSError, ValueError):
                raise RuntimeError(self._ffmpeg_failure("ffmpeg stopped accepting frames")) from None
        else:
            img = Image.fromarray(rgb, mode="RGB")
            self.gif_frames.append(img.convert("P", palette=Image.Palette.ADAPTIVE, colors=256))

    def _ffmpeg_failure(self, message: str) -> str:
        if self._err_thread is not None:
            self._err_thread.join(timeout=2)
        tail = "\n".join(self._stderr)
        return f"{message}\n{tail}" if tail else message

    def close(self, cancel_event: threading.Event) -> None:
        if self.proc is not None:
            assert self.proc.stdin is not None
            try:
                self.proc.stdin.close()
            except (BrokenPipeError, OSError):
                pass
            try:
                rc = self.proc.wait(timeout=600)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                raise RuntimeError("ffmpeg timed out while encoding") from None
            if self._err_thread is not None:
                self._err_thread.join(timeout=5)
            if rc != 0:
                raise RuntimeError(self._ffmpeg_failure(f"ffmpeg exited with code {rc}"))
            return
        if cancel_event.is_set():
            raise RenderCancelled()
        first, rest = self.gif_frames[0], self.gif_frames[1:]
        first.save(
            self.job.output_path,
            format="GIF",
            save_all=True,
            append_images=rest,
            duration=max(10, int(round(1000.0 / self.job.settings.fps))),
            loop=0,
            disposal=2,
        )
        self.gif_frames.clear()

    def abort(self) -> None:
        self.gif_frames.clear()
        if self.proc is not None and self.proc.poll() is None:
            self.proc.kill()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        if self.proc is not None:
            for stream in (self.proc.stdin, self.proc.stderr):
                try:
                    if stream:
                        stream.close()
                except (OSError, ValueError):
                    pass
