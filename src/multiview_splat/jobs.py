"""Upload storage and a single-worker background job manager for the live training backend."""

from __future__ import annotations

import asyncio
import json
import os
import queue
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
from PIL import Image, ImageOps

from .cameras import build_cameras
from .config import (
    CameraConfig,
    ExportConfig,
    IngestConfig,
    InitConfig,
    OptimizeConfig,
    PipelineConfig,
    StageConfig,
    ViewConfig,
    parse_color,
    validate_config,
)
from .ingest import ensure_heif_registered, exif_orientation, load_and_prepare_views
from .native_trainer import probe_native_brush, run_native_brush_training
from .optimize import TrainingCancelled, optimize_cloud
from .ply_io import read_ply, save_ply
from .preview import render_verification_outputs
from .rasterizer import select_device
from .visual_hull import GaussianCloud, initialize_visual_hull_cloud

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_STORAGE_DIR = PROJECT_ROOT / "out" / "web_studio"

MAX_UPLOAD_BYTES = 25 * 1024 * 1024
# Pillow reports iPhone portrait .JPG files as "MPO"; HEIC/HEIF decode via pillow-heif as "HEIF".
_FORMAT_EXT = {"PNG": "png", "JPEG": "jpg", "MPO": "jpg", "WEBP": "webp", "HEIF": "heic", "HEIC": "heic"}
_EXT_MIME = {"png": "image/png", "jpg": "image/jpeg", "webp": "image/webp"}
_UPLOAD_ID_RE = re.compile(r"^[0-9a-f]{32}$")
_JOB_ID_RE = re.compile(r"^[0-9a-f]{12}$")

TERMINAL_STATUSES = ("done", "cancelled", "error")

QUALITY_PRESETS: dict[str, dict[str, Any]] = {
    "fast": {
        "stages": [StageConfig(96, 60), StageConfig(160, 80)],
        "preview_resolution": 256,
        "turntable_frames": 12,
        "num_splats": 3000,
    },
    "standard": {
        "stages": [StageConfig(128, 200), StageConfig(256, 300)],
        "preview_resolution": 384,
        "turntable_frames": 24,
        "num_splats": 8000,
    },
    "high": {
        "stages": [StageConfig(128, 250), StageConfig(256, 350), StageConfig(320, 200)],
        "preview_resolution": 384,
        "turntable_frames": 24,
        "num_splats": 10000,
    },
}

# Files a client may fetch from a job directory (strict whitelist, no directory listing).
JOB_ARTIFACT_FILES: dict[str, str] = {
    "scene.ply": "application/octet-stream",
    "snapshot_stage1.ply": "application/octet-stream",
    "comparison_grid.png": "image/png",
    "showcase_3panel.png": "image/png",
    "turntable_strip.png": "image/png",
    "turntable.gif": "image/gif",
    "cameras.json": "application/json",
    "quality.json": "application/json",
}

_ply_convert_lock = threading.Lock()


class JobValidationError(ValueError):
    """Raised when a job request references unknown uploads or invalid settings."""


# --------------------------------------------------------------------------------------
# PLY coordinate-frame helpers
# --------------------------------------------------------------------------------------


def convert_ply_cached(src: Path, src_coord: str, dst_coord: str, cache_path: Path) -> Path:
    """Return a PLY in `dst_coord` frame; converts once via read_ply + save_ply and caches."""
    if src_coord == dst_coord:
        return src
    with _ply_convert_lock:
        if cache_path.exists() and cache_path.stat().st_mtime_ns >= src.stat().st_mtime_ns:
            return cache_path
        cloud = read_ply(src, coord_system=src_coord, device=torch.device("cpu"))
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = cache_path.with_name(cache_path.name + f".{uuid.uuid4().hex[:8]}.tmp")
        save_ply(tmp, cloud, coord_system=dst_coord)
        os.replace(tmp, cache_path)
    return cache_path


# --------------------------------------------------------------------------------------
# Uploads
# --------------------------------------------------------------------------------------


@dataclass
class UploadInfo:
    upload_id: str
    filename: str
    path: Path
    width: int
    height: int
    has_alpha: bool
    media_type: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "upload_id": self.upload_id,
            "filename": self.filename,
            "width": self.width,
            "height": self.height,
            "has_alpha": self.has_alpha,
            "url": f"/api/uploads/{self.upload_id}",
        }


def _has_transparency(img: Image.Image) -> bool:
    if img.mode in ("RGBA", "LA", "PA") or (img.mode == "P" and "transparency" in img.info):
        return img.convert("RGBA").getchannel("A").getextrema()[0] < 255
    return False


def _open_validated(path: Path) -> Image.Image:
    """Verify then reopen `path`; raises ValueError for corrupt or unsupported images."""
    ensure_heif_registered()
    try:
        with Image.open(path) as probe:
            probe.verify()
        img = Image.open(path)
    except Exception as exc:  # Pillow raises many error types for corrupt files.
        raise ValueError(f"Not a valid image file: {exc}") from exc
    fmt = (img.format or "").upper()
    if fmt not in _FORMAT_EXT:
        img.close()
        raise ValueError(f"Unsupported image format {fmt or 'unknown'}; use PNG, JPG/JPEG, WebP or HEIC/HEIF.")
    return img


def _inspect_image(path: Path) -> tuple[str, int, int, bool]:
    """Validate with Pillow and return (ext, width, height, has_transparency) of the file as stored."""
    img = _open_validated(path)
    try:
        fmt = (img.format or "").upper()
        width, height = img.size
        return _FORMAT_EXT[fmt], int(width), int(height), _has_transparency(img)
    except Exception as exc:
        raise ValueError(f"Not a valid image file: {exc}") from exc
    finally:
        img.close()


def _normalize_upload(tmp: Path, dest_base: Path) -> tuple[Path, str, int, int, bool]:
    """
    Validate `tmp` and store it browser/Rust-readable at `dest_base.<ext>`.

    HEIC/HEIF -> PNG, MPO/CMYK/rotated JPEG -> upright RGB JPEG, rotated PNG/WebP -> upright re-save,
    everything else is moved unchanged. Returns (final_path, ext, width, height, has_alpha).
    """
    img = _open_validated(tmp)
    try:
        fmt = (img.format or "").upper()
        try:
            orientation = exif_orientation(img)
            has_alpha = _has_transparency(img)
            if fmt in ("HEIF", "HEIC"):
                ext = "png"
                out = ImageOps.exif_transpose(img).convert("RGBA" if has_alpha else "RGB")
                final = dest_base.with_suffix(f".{ext}")
                out.save(final, format="PNG")
            elif fmt in ("JPEG", "MPO") and (fmt == "MPO" or orientation != 1 or img.mode not in ("RGB", "L")):
                ext = "jpg"
                out = ImageOps.exif_transpose(img).convert("RGB")
                final = dest_base.with_suffix(f".{ext}")
                out.save(final, format="JPEG", quality=95)
            elif orientation != 1:
                ext = _FORMAT_EXT[fmt]
                out = ImageOps.exif_transpose(img)
                final = dest_base.with_suffix(f".{ext}")
                out.save(final, format=fmt, **({"lossless": True} if fmt == "WEBP" else {}))
            else:
                out = None
                ext = _FORMAT_EXT[fmt]
                final = dest_base.with_suffix(f".{ext}")
                width, height = img.size
        except ValueError:
            raise
        except Exception as exc:
            raise ValueError(f"Not a valid image file: {exc}") from exc
        if out is not None:
            width, height = out.size
    finally:
        img.close()
    if out is None:
        os.replace(tmp, final)
    else:
        tmp.unlink(missing_ok=True)
    return final, ext, int(width), int(height), has_alpha


class UploadStore:
    """Stores validated user images under `<root>/uploads/<upload_id>.<ext>`."""

    def __init__(self, root: Path) -> None:
        self.dir = Path(root) / "uploads"
        self.dir.mkdir(parents=True, exist_ok=True)

    def save_bytes(self, data: bytes, filename: str | None) -> UploadInfo:
        if not data:
            raise ValueError("Empty upload.")
        if len(data) > MAX_UPLOAD_BYTES:
            raise ValueError(f"Upload exceeds {MAX_UPLOAD_BYTES // (1024 * 1024)} MB limit.")
        upload_id = uuid.uuid4().hex
        tmp = self.dir / f"{upload_id}.part"
        try:
            tmp.write_bytes(data)
            final, ext, width, height, has_alpha = _normalize_upload(tmp, self.dir / upload_id)
        except BaseException:
            for leftover in self.dir.glob(f"{upload_id}.*"):  # .part and any half-written output
                leftover.unlink(missing_ok=True)
            raise
        return UploadInfo(
            upload_id=upload_id,
            filename=self._clean_name(filename, ext),
            path=final,
            width=width,
            height=height,
            has_alpha=has_alpha,
            media_type=_EXT_MIME[ext],
        )

    def register_file(self, path: Path) -> UploadInfo:
        """Copy an existing image (e.g. the bundled demo) into the store."""
        return self.save_bytes(Path(path).read_bytes(), Path(path).name)

    def get(self, upload_id: str) -> UploadInfo | None:
        """Resolve an upload by id; never touches paths outside the uploads directory."""
        if not isinstance(upload_id, str) or not _UPLOAD_ID_RE.match(upload_id):
            return None
        for ext in _EXT_MIME:
            p = self.dir / f"{upload_id}.{ext}"
            if p.is_file():
                try:
                    _, w, h, a = _inspect_image(p)
                except ValueError:
                    return None
                return UploadInfo(upload_id, p.name, p, w, h, a, _EXT_MIME[ext])
        return None

    @staticmethod
    def _clean_name(filename: str | None, ext: str) -> str:
        base = Path(filename or "").name.strip()
        return base[:120] if base else f"upload.{ext}"


# --------------------------------------------------------------------------------------
# Jobs
# --------------------------------------------------------------------------------------


@dataclass
class Job:
    job_id: str
    cfg: PipelineConfig
    out_dir: Path
    total_steps: int
    created_at: float = field(default_factory=time.time)
    status: str = "queued"
    stage: str = "queued"
    step: int = 0
    resolution: int | None = None
    loss: float | None = None
    recon: float | None = None
    num_splats: int | None = None
    started_at: float | None = None
    finished_at: float | None = None
    vh_coverage_pct: Any = None
    metrics: dict[str, Any] | None = None
    # Sweet-spot widths + cross-talk matrix (native Brush trainer only).
    quality: dict[str, Any] | None = None
    error: str | None = None
    history: list[dict[str, Any]] = field(default_factory=list)
    snapshot_ply_yup_url: str | None = None
    artifacts: dict[str, str] = field(default_factory=dict)
    cancel_event: threading.Event = field(default_factory=threading.Event)

    def to_dict(self) -> dict[str, Any]:
        if self.started_at is None:
            elapsed = 0.0
        else:
            elapsed = (self.finished_at or time.time()) - self.started_at
        return {
            "job_id": self.job_id,
            "status": self.status,
            "stage": self.stage,
            "step": self.step,
            "total_steps": self.total_steps,
            "resolution": self.resolution,
            "loss": self.loss,
            "recon": self.recon,
            "num_splats": self.num_splats,
            "elapsed_sec": round(elapsed, 2),
            "vh_coverage_pct": self.vh_coverage_pct,
            "metrics": self.metrics,
            "quality": self.quality,
            "error": self.error,
            "history": list(self.history),
            "snapshot_ply_yup_url": self.snapshot_ply_yup_url,
            "artifacts": dict(self.artifacts),
        }


@dataclass
class Subscription:
    """SSE subscriber: asyncio queue fed thread-safely from the worker thread."""

    loop: asyncio.AbstractEventLoop
    queue: asyncio.Queue
    job_id: str
    initial: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


def artifact_url(job_id: str, filename: str, coord: str | None = None) -> str:
    url = f"/api/jobs/{job_id}/artifacts/{filename}"
    return f"{url}?coord={coord}" if coord else url


def build_pipeline_config(
    views: list[dict[str, Any]],
    settings: dict[str, Any],
    uploads: UploadStore,
) -> PipelineConfig:
    """Translate a web request into a PipelineConfig (camera preset 'custom', poses 1:1)."""
    if not views:
        raise JobValidationError("At least one view is required.")
    quality = settings.get("quality") or "standard"
    if quality not in QUALITY_PRESETS:
        raise JobValidationError(f"Unknown quality {quality!r}; use one of {list(QUALITY_PRESETS)}.")
    preset = QUALITY_PRESETS[quality]

    view_cfgs: list[ViewConfig] = []
    used_names: set[str] = set()
    any_opaque = False
    for i, v in enumerate(views):
        info = uploads.get(str(v.get("upload_id", "")))
        if info is None:
            raise JobValidationError(f"views[{i}]: unknown upload_id {v.get('upload_id')!r}.")
        any_opaque = any_opaque or not info.has_alpha
        base = str(v.get("name") or f"view_{i + 1}").strip()[:40] or f"view_{i + 1}"
        name, n = base, 2
        while name in used_names:  # per-view metrics are keyed by name, so keep unique
            name, n = f"{base}_{n}", n + 1
        used_names.add(name)
        view_cfgs.append(
            ViewConfig(
                image=str(info.path),
                name=name,
                yaw_deg=float(v["yaw_deg"]),
                pitch_deg=float(v.get("pitch_deg", 0.0)),
                distance=float(v.get("distance", 2.4)),
                fov_deg=float(v.get("fov_deg", 48.0)),
                weight=float(v.get("weight", 1.0)),
            )
        )

    bg_key = settings.get("bg_key_threshold")
    if bg_key is None and any_opaque:
        bg_key = 0.12  # opaque photos: key the background from the corner colour
    optimize_kwargs: dict[str, Any] = {
        "stages": [StageConfig(s.resolution, s.steps) for s in preset["stages"]],
        "log_every": 0,
    }
    for key in ("bg_mode", "seed", "device"):
        if settings.get(key) is not None:
            optimize_kwargs[key] = settings[key]
    if settings.get("bg_color") is not None:
        optimize_kwargs["bg_color"] = parse_color(settings["bg_color"])
    init_kwargs: dict[str, Any] = {"num_splats": settings.get("num_splats") or preset["num_splats"]}
    for key in ("style", "depth_spread", "sh_degree"):
        if settings.get(key) is not None:
            init_kwargs[key] = settings[key]
    export_kwargs: dict[str, Any] = {
        "ply_coord_system": "colmap",
        "preview_resolution": preset["preview_resolution"],
        "turntable_frames": preset["turntable_frames"],
    }
    if settings.get("preview_bg") is not None:
        export_kwargs["preview_bg"] = settings["preview_bg"]

    cfg = PipelineConfig(
        views=view_cfgs,
        camera=CameraConfig(preset="custom"),
        ingest=IngestConfig(bg_key_threshold=bg_key),
        init=InitConfig(**init_kwargs),
        optimize=OptimizeConfig(**optimize_kwargs),
        export=ExportConfig(**export_kwargs),
    )
    try:
        validate_config(cfg)
    except ValueError as exc:
        raise JobValidationError(str(exc)) from exc
    return cfg


class JobManager:
    """Runs one training job at a time on a background thread; fans events out to SSE queues."""

    def __init__(self, storage_root: Path, uploads: UploadStore, native_bin: Path | None = None) -> None:
        self.native_bin = Path(native_bin) if native_bin is not None else None
        self.root = Path(storage_root)
        self.jobs_dir = self.root / "jobs"
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self.uploads = uploads
        self._jobs: dict[str, Job] = {}
        self._subs: dict[str, list[Subscription]] = {}
        self._lock = threading.RLock()
        self._pending: queue.Queue[str | None] = queue.Queue()
        self._worker: threading.Thread | None = None
        self._stopping = False

    # ---- public API -------------------------------------------------------------------

    def submit(self, views: list[dict[str, Any]], settings: dict[str, Any] | None = None) -> Job:
        cfg = build_pipeline_config(views, settings or {}, self.uploads)
        job_id = uuid.uuid4().hex[:12]
        out_dir = self.jobs_dir / job_id
        out_dir.mkdir(parents=True, exist_ok=True)
        job = Job(
            job_id=job_id,
            cfg=cfg,
            out_dir=out_dir,
            total_steps=sum(s.steps for s in cfg.optimize.stages),
        )
        with self._lock:
            if self._stopping:
                raise RuntimeError("Job manager is shutting down.")
            self._jobs[job_id] = job
            self._ensure_worker()
        self._pending.put(job_id)
        return job

    def get(self, job_id: str) -> Job | None:
        with self._lock:
            return self._jobs.get(job_id)

    def status(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.to_dict() if job else None

    def cancel(self, job_id: str) -> bool:
        """Request cancellation. Returns False if the job is unknown."""
        with self._lock:
            job = self._jobs.get(job_id)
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

    def subscribe(self, job_id: str, loop: asyncio.AbstractEventLoop) -> Subscription | None:
        """Register an SSE subscriber; `initial` holds the replay of the current state."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            sub = Subscription(loop=loop, queue=asyncio.Queue(), job_id=job_id)
            snap = job.to_dict()
            sub.initial.append(("progress", snap))
            if job.snapshot_ply_yup_url:
                sub.initial.append(("snapshot", snap))
            if job.status in TERMINAL_STATUSES:
                sub.initial.append((job.status, snap))
            else:
                self._subs.setdefault(job_id, []).append(sub)
            return sub

    def unsubscribe(self, sub: Subscription) -> None:
        with self._lock:
            subs = self._subs.get(sub.job_id, [])
            if sub in subs:
                subs.remove(sub)

    def shutdown(self, timeout: float = 30.0) -> None:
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
            self._worker = threading.Thread(target=self._worker_loop, name="mvsplat-worker", daemon=True)
            self._worker.start()

    def _publish(self, job: Job, event: str) -> None:
        """Push the job's current state to all subscribers. Caller holds the lock."""
        payload = job.to_dict()
        dead: list[Subscription] = []
        for sub in self._subs.get(job.job_id, []):
            try:
                sub.loop.call_soon_threadsafe(sub.queue.put_nowait, (event, payload))
            except RuntimeError:  # event loop already closed
                dead.append(sub)
        for sub in dead:
            self._subs[job.job_id].remove(sub)

    def _finish(self, job: Job, status: str, error: str | None = None) -> None:
        with self._lock:
            job.status = status
            job.finished_at = time.time()
            if error is not None:
                job.error = error
            self._publish(job, status)
            self._subs.pop(job.job_id, None)

    def _worker_loop(self) -> None:
        while True:
            job_id = self._pending.get()
            if job_id is None:
                return
            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job.status != "queued":  # cancelled while queued
                    continue
                job.status = "running"
                job.stage = "ingest"
                job.started_at = time.time()
                self._publish(job, "progress")
            try:
                self._run(job)
            except TrainingCancelled:
                self._finish(job, "cancelled")
            except Exception as exc:  # report any pipeline failure to the client
                self._finish(job, "error", error=f"{type(exc).__name__}: {exc}")
            else:
                self._finish(job, "done")

    def _set_stage(self, job: Job, stage: str) -> None:
        with self._lock:
            job.stage = stage
            self._publish(job, "progress")

    def _check_cancel(self, job: Job) -> None:
        if job.cancel_event.is_set():
            raise TrainingCancelled()

    def _on_progress(self, job: Job, info: dict[str, Any]) -> None:
        with self._lock:
            job.stage = info["stage"]
            job.step = info["step"]
            job.total_steps = info["total_steps"]
            job.resolution = info["resolution"]
            job.loss = info["loss"]
            job.recon = info["recon"]
            job.num_splats = info["num_splats"]
            job.history.append({**info, "elapsed_sec": round(time.time() - (job.started_at or time.time()), 2)})
            self._publish(job, "progress")

    def _on_stage_end(self, job: Job, stage_idx: int, snapshot: GaussianCloud) -> None:
        if stage_idx != 0:
            return
        save_ply(job.out_dir / "snapshot_stage1.ply", snapshot, coord_system="colmap")
        save_ply(job.out_dir / "snapshot_stage1.yup.ply", snapshot, coord_system="yup")
        with self._lock:
            job.snapshot_ply_yup_url = artifact_url(job.job_id, "snapshot_stage1.ply", "yup")
            job.artifacts["snapshot_stage1_ply"] = artifact_url(job.job_id, "snapshot_stage1.ply", "colmap")
            job.artifacts["snapshot_stage1_ply_yup"] = job.snapshot_ply_yup_url
            self._publish(job, "snapshot")

    def _use_native(self, cfg: PipelineConfig) -> bool:
        """Pick the native Rust/Brush trainer: explicit `brush`, or `auto` when it is usable."""
        dev = (cfg.optimize.device or "auto").lower()
        if dev == "brush":
            if not probe_native_brush(self.native_bin)["available"]:
                raise RuntimeError(
                    "Native Rust/Brush trainer binary unavailable. Run ./scripts/build-desktop.sh first."
                )
            return True
        return (
            dev == "auto"
            and cfg.ingest.align_mode == "height"
            and not any(v.mask for v in cfg.views)
            and bool(probe_native_brush(self.native_bin)["available"])
        )

    def _run_native(self, job: Job) -> None:
        cfg = job.cfg
        binary = probe_native_brush(self.native_bin)["binary"]
        self._set_stage(job, "init")

        def on_init(ev: dict[str, Any]) -> None:
            with self._lock:
                job.vh_coverage_pct = ev.get("vh_coverage_pct")
                if ev.get("num_splats") is not None:
                    job.num_splats = int(ev["num_splats"])
                if ev.get("total_steps"):
                    job.total_steps = int(ev["total_steps"])
                self._publish(job, "progress")

        def on_progress(ev: dict[str, Any]) -> None:
            self._on_progress(
                job,
                {
                    "stage": str(ev.get("stage", "stage_1")),
                    "step": int(ev.get("step", job.step)),
                    "total_steps": int(ev.get("total_steps", job.total_steps)),
                    "resolution": ev.get("resolution"),
                    "loss": ev.get("loss"),
                    "recon": ev.get("recon"),
                    "num_splats": ev.get("num_splats", job.num_splats),
                },
            )

        def on_snapshot(ev: dict[str, Any]) -> None:
            if ev.get("stage_index", 0) != 0:
                return
            colmap = job.out_dir / "snapshot_stage1.ply"
            if not colmap.is_file():
                return
            yup = job.out_dir / "snapshot_stage1.yup.ply"
            if not yup.is_file():
                convert_ply_cached(colmap, "colmap", "yup", yup)
            with self._lock:
                job.snapshot_ply_yup_url = artifact_url(job.job_id, "snapshot_stage1.ply", "yup")
                job.artifacts["snapshot_stage1_ply"] = artifact_url(job.job_id, "snapshot_stage1.ply", "colmap")
                job.artifacts["snapshot_stage1_ply_yup"] = job.snapshot_ply_yup_url
                self._publish(job, "snapshot")

        init_stats, final_metrics, quality = run_native_brush_training(
            Path(binary),
            cfg,
            job.out_dir,
            job.cancel_event,
            on_init=on_init,
            on_progress=on_progress,
            on_snapshot=on_snapshot,
        )
        self._check_cancel(job)

        self._set_stage(job, "export")
        prev_res = cfg.export.preview_resolution
        prev_views = load_and_prepare_views(cfg.views, cfg.ingest, prev_res)
        prev_cams = build_cameras(cfg.views, cfg.camera, prev_res)
        render_verification_outputs(
            ply_path=job.out_dir / "scene.ply",
            out_dir=job.out_dir,
            views=prev_views,
            cameras=prev_cams,
            cfg=cfg,
            metrics=final_metrics,
            init_stats=init_stats,
            device=select_device("auto")[0],
        )
        self._finalize_artifacts(job, final_metrics, quality)

    def _finalize_artifacts(self, job: Job, metrics: dict[str, Any], quality: dict[str, Any] | None = None) -> None:
        if quality is not None:
            (job.out_dir / "quality.json").write_text(json.dumps(quality, indent=2), encoding="utf-8")
        with self._lock:
            job.metrics = metrics
            job.quality = quality
            if quality is not None:
                job.artifacts["quality_json"] = artifact_url(job.job_id, "quality.json")
            job.artifacts.update(
                {
                    "scene_ply": artifact_url(job.job_id, "scene.ply", "colmap"),
                    "scene_ply_yup": artifact_url(job.job_id, "scene.ply", "yup"),
                    "comparison_grid": artifact_url(job.job_id, "comparison_grid.png"),
                    "showcase_3panel": artifact_url(job.job_id, "showcase_3panel.png"),
                    "turntable_strip": artifact_url(job.job_id, "turntable_strip.png"),
                    "turntable_gif": artifact_url(job.job_id, "turntable.gif"),
                    "cameras_json": artifact_url(job.job_id, "cameras.json"),
                }
            )
            job.stage = "done"
            job.step = job.total_steps

    def _run(self, job: Job) -> None:
        cfg = job.cfg
        if self._use_native(cfg):
            self._run_native(job)
            return
        device, _note = select_device(cfg.optimize.device)

        resolutions = sorted({s.resolution for s in cfg.optimize.stages} | {cfg.export.preview_resolution})
        views_by_res = {r: load_and_prepare_views(cfg.views, cfg.ingest, r) for r in resolutions}
        cameras_by_res = {r: build_cameras(cfg.views, cfg.camera, r) for r in resolutions}
        self._check_cancel(job)

        self._set_stage(job, "init")
        init_res = max(s.resolution for s in cfg.optimize.stages)
        cloud, init_stats = initialize_visual_hull_cloud(
            views_by_res[init_res],
            cameras_by_res[init_res],
            cfg.init,
            cfg.optimize.seed,
            device,
            alpha_threshold=cfg.ingest.alpha_threshold,
        )
        with self._lock:
            job.vh_coverage_pct = init_stats.get("vh_coverage_pct")
            job.num_splats = cloud.num_gaussians
        self._check_cancel(job)

        opt_views = {s.resolution: views_by_res[s.resolution] for s in cfg.optimize.stages}
        opt_cams = {s.resolution: cameras_by_res[s.resolution] for s in cfg.optimize.stages}
        cloud, report = optimize_cloud(
            cloud,
            opt_views,
            opt_cams,
            cfg.optimize,
            cfg.init.hull_radius,
            device,
            on_progress=lambda info: self._on_progress(job, info),
            on_stage_end=lambda idx, snap: self._on_stage_end(job, idx, snap),
            cancel_event=job.cancel_event,
        )
        self._check_cancel(job)

        self._set_stage(job, "export")
        ply_path = save_ply(job.out_dir / "scene.ply", cloud, coord_system="colmap")
        prev_res = cfg.export.preview_resolution
        render_verification_outputs(
            ply_path=ply_path,
            out_dir=job.out_dir,
            views=views_by_res[prev_res],
            cameras=cameras_by_res[prev_res],
            cfg=cfg,
            metrics=report["final_metrics"],
            init_stats=init_stats,
            device=device,
        )
        self._finalize_artifacts(job, report["final_metrics"])

    # ---- artifact access ----------------------------------------------------------------

    def resolve_artifact(self, job_id: str, filename: str, coord: str = "colmap") -> tuple[Path, str] | None:
        """
        Map (job_id, filename, coord) to a file on disk, or None if not served.

        Callers must reject names containing '..' or path separators beforehand (the
        whitelist below would 404 them anyway). PLY files are stored in the colmap frame;
        `coord='yup'` returns a cached converted copy.
        """
        if not _JOB_ID_RE.match(job_id) or filename not in JOB_ARTIFACT_FILES:
            return None
        job_dir = self.jobs_dir / job_id
        path = job_dir / filename
        if not path.is_file():
            return None
        media = JOB_ARTIFACT_FILES[filename]
        if filename.endswith(".ply") and coord == "yup":
            path = convert_ply_cached(path, "colmap", "yup", job_dir / (path.stem + ".yup.ply"))
        return path, media

