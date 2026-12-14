"""FastAPI backend for the live multiview-splat studio (uploads, training jobs, SSE, artifacts)."""

from __future__ import annotations

import asyncio
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, AsyncIterator, Literal

import torch
from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, Response, StreamingResponse
from pydantic import BaseModel, Field

from .jobs import (
    DEFAULT_STORAGE_DIR,
    MAX_UPLOAD_BYTES,
    PROJECT_ROOT,
    TERMINAL_STATUSES,
    JobManager,
    JobValidationError,
    UploadStore,
    convert_ply_cached,
)
from . import video_render
from .native_trainer import probe_native_brush
from .rasterizer import select_device
from .video_render import (
    MAX_SPLAT_BYTES,
    RenderJobManager,
    RenderNotFoundError,
    RenderUnavailableError,
    RenderValidationError,
    SplatTooLargeError,
    SplatUploadStore,
)

WEB_DIST = PROJECT_ROOT / "web" / "dist"
KEEPALIVE_SEC = 10.0

DEMO_VIEWS = (
    ("apfel", "Apfel", 0.0),
    ("banane", "Banane", 120.0),
    ("birne", "Birne", 240.0),
)


class ViewIn(BaseModel):
    upload_id: str
    name: str | None = None
    yaw_deg: float = Field(0.0, ge=-3600, le=3600)
    pitch_deg: float = Field(0.0, ge=-90, le=90)
    distance: float = Field(2.4, gt=0.1, le=50)
    fov_deg: float = Field(48.0, gt=1, lt=170)
    weight: float = Field(1.0, gt=0, le=100)


class SettingsIn(BaseModel):
    quality: Literal["fast", "standard", "high"] = "standard"
    num_splats: int | None = Field(None, ge=16, le=100_000)
    sh_degree: int | None = Field(None, ge=0, le=3)
    style: Literal["staggered", "shell", "hybrid"] | None = None
    depth_spread: float | None = Field(None, ge=0.0, le=1.0)
    bg_mode: Literal["any", "fixed"] | None = None
    bg_color: str | list[float] | None = None
    preview_bg: Literal["checker", "black", "grey", "white"] | None = None
    device: Literal["auto", "brush", "mps", "cuda", "cpu"] | None = None
    seed: int | None = None
    bg_key_threshold: float | None = Field(None, ge=0.0, le=2.0)


class JobIn(BaseModel):
    views: list[ViewIn] = Field(..., min_length=1)
    settings: SettingsIn = Field(default_factory=SettingsIn)


class KeyframeIn(BaseModel):
    time_sec: float = Field(..., ge=0.0, le=3600.0)
    hold_sec: float = Field(0.0, ge=0.0, le=3600.0)
    yaw_deg: float = Field(0.0, ge=-36000.0, le=36000.0)
    pitch_deg: float = Field(0.0, ge=-89.5, le=89.5)
    distance: float = Field(2.4, ge=0.3, le=20.0)
    fov_deg: float = Field(48.0, ge=10.0, le=110.0)
    easing: Literal["spline", "ease_in_out", "ease_in", "ease_out", "linear"] = "spline"
    label: str | None = Field(None, max_length=120)


class RenderSourceIn(BaseModel):
    kind: Literal["job", "demo", "upload"]
    job_id: str | None = Field(None, max_length=64)
    filename: str | None = Field(None, max_length=128)
    splat_id: str | None = Field(None, max_length=64)
    coord: Literal["colmap", "yup"] | None = None


class RenderSettingsIn(BaseModel):
    width: int = Field(1280, ge=64, le=4096)
    height: int = Field(720, ge=64, le=4096)
    fps: int = Field(30, ge=1, le=120)
    duration_sec: float = Field(6.0, ge=0.2, le=120.0)
    format: Literal["mp4", "webm", "gif"] = "mp4"
    quality: Literal["fast", "standard", "high"] = "standard"
    bg_color: str | list[float] = "black"  # named colour, "#rrggbb", [r, g, b] or "checker"
    device: Literal["auto", "brush", "mps", "cuda", "cpu"] = "auto"


class RenderJobIn(BaseModel):
    source: RenderSourceIn
    keyframes: list[KeyframeIn] = Field(..., min_length=1, max_length=256)
    interpolation: Literal["catmull_rom", "linear"] = "catmull_rom"
    loop: bool = True
    settings: RenderSettingsIn = Field(default_factory=RenderSettingsIn)


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def _reject_bad_filename(name: str) -> None:
    if ".." in name or "/" in name or "\\" in name or "\x00" in name:
        raise HTTPException(status_code=400, detail="Invalid filename.")


def create_app(
    storage_dir: Path | None = None,
    demo_dir: Path | None = None,
    native_bin: Path | None = None,
) -> FastAPI:
    """
    Build the app.

    storage_dir: runtime root holding `uploads/` and `jobs/` (default out/web_studio).
    demo_dir: project root holding `examples/fruits/*.png` and, optionally, a prebuilt
      `out/fruits_3view/{scene.ply,cameras.json}` (default: the project root).
    native_bin: path to the native Rust/Brush trainer `mvsplat-studio` (default: auto-detect).
    """
    storage = Path(storage_dir) if storage_dir is not None else DEFAULT_STORAGE_DIR
    storage.mkdir(parents=True, exist_ok=True)
    demo_root = Path(demo_dir) if demo_dir is not None else PROJECT_ROOT
    uploads = UploadStore(storage)
    manager = JobManager(storage, uploads, native_bin=native_bin)
    splats = SplatUploadStore(storage)
    renders = RenderJobManager(storage, manager, demo_root, splats, native_bin=native_bin)
    device_cache: dict[str, str] = {}
    demo_uploads: dict[str, str] = {}

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        yield
        await asyncio.to_thread(renders.shutdown)
        await asyncio.to_thread(manager.shutdown)

    app = FastAPI(title="multiview-splat studio", lifespan=lifespan)
    app.add_middleware(
        CORSMiddleware, allow_origins=["*"], allow_methods=["*"], allow_headers=["*"]
    )
    app.state.job_manager = manager
    app.state.upload_store = uploads
    app.state.splat_store = splats
    app.state.render_manager = renders

    # ---- health ---------------------------------------------------------------------------

    @app.get("/api/health")
    def health() -> dict[str, Any]:
        if "device" not in device_cache:
            device_cache["device"] = str(select_device("auto")[0])
        native = probe_native_brush(native_bin)
        native_ok = bool(native["available"])
        return {
            "status": "ok",
            "device": device_cache["device"],
            "mps_available": bool(torch.backends.mps.is_available()),
            "cuda_available": bool(torch.cuda.is_available()),
            "native_brush_available": native_ok,
            "native_brush_adapter": native["adapter"] if native_ok else None,
            "native_brush_backend": native["backend"] if native_ok else None,
            "recommended_device": "brush" if native_ok else device_cache["device"],
            "ffmpeg_available": video_render.find_ffmpeg() is not None,
            "desktop_mode": os.environ.get("MVSPLAT_DESKTOP") == "1",
        }

    # ---- uploads --------------------------------------------------------------------------

    @app.post("/api/uploads")
    async def upload_image(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read(MAX_UPLOAD_BYTES + 1)
        try:
            info = uploads.save_bytes(data, file.filename)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return info.to_dict()

    @app.get("/api/uploads/{upload_id}")
    def get_upload(upload_id: str) -> FileResponse:
        info = uploads.get(upload_id)
        if info is None:
            raise HTTPException(status_code=404, detail="Unknown upload.")
        return FileResponse(info.path, media_type=info.media_type)

    @app.post("/api/splats")
    async def upload_splat(file: UploadFile = File(...)) -> dict[str, Any]:
        data = await file.read(MAX_SPLAT_BYTES + 1)
        try:
            info = await asyncio.to_thread(splats.save_bytes, data, file.filename)
        except SplatTooLargeError as exc:
            raise HTTPException(status_code=413, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return info.to_dict()

    # ---- demo -----------------------------------------------------------------------------

    prebuilt_dir = demo_root / "out" / "fruits_3view"
    prebuilt_ply = prebuilt_dir / "scene.ply"
    prebuilt_cams = prebuilt_dir / "cameras.json"

    def _prebuilt_meta() -> dict[str, Any] | None:
        if not (prebuilt_ply.is_file() and prebuilt_cams.is_file()):
            return None
        try:
            return json.loads(prebuilt_cams.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return None

    @app.post("/api/demo/fruits")
    def demo_fruits() -> dict[str, Any]:
        views: list[dict[str, Any]] = []
        for stem, name, yaw in DEMO_VIEWS:
            src = demo_root / "examples" / "fruits" / f"{stem}.png"
            if not src.is_file():
                raise HTTPException(status_code=404, detail=f"Demo image missing: {src.name}")
            info = uploads.get(demo_uploads.get(stem, ""))
            if info is None:
                info = uploads.register_file(src)
                demo_uploads[stem] = info.upload_id
            views.append(
                {
                    **info.to_dict(),
                    "name": name,
                    "yaw_deg": yaw,
                    "pitch_deg": 0.0,
                    "distance": 2.4,
                    "fov_deg": 48.0,
                    "weight": 1.0,
                }
            )
        meta = _prebuilt_meta()
        return {
            "views": views,
            "prebuilt_ply_url": "/api/demo/fruits/scene.ply?coord=colmap" if meta else None,
            "prebuilt_yup_ply_url": "/api/demo/fruits/scene.ply?coord=yup" if meta else None,
            "prebuilt_metrics": meta.get("metrics") if meta else None,
        }

    @app.get("/api/demo/fruits/scene.ply")
    def demo_scene(coord: Literal["colmap", "yup"] = "colmap") -> FileResponse:
        meta = _prebuilt_meta()
        if meta is None:
            raise HTTPException(status_code=404, detail="No prebuilt fruits scene available.")
        src_coord = meta.get("ply_coord_system", "colmap")
        cache = storage / "demo_cache" / f"fruits_scene_{src_coord}_to_{coord}.ply"
        path = convert_ply_cached(prebuilt_ply, src_coord, coord, cache)
        return FileResponse(path, media_type="application/octet-stream", filename="scene.ply")

    # ---- jobs -----------------------------------------------------------------------------

    @app.post("/api/jobs", status_code=202)
    def create_job(body: JobIn) -> dict[str, Any]:
        try:
            job = manager.submit(
                [v.model_dump() for v in body.views], body.settings.model_dump(exclude_none=True)
            )
        except JobValidationError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"job_id": job.job_id, "status": job.status}

    @app.get("/api/jobs/{job_id}")
    def job_status(job_id: str) -> dict[str, Any]:
        status = manager.status(job_id)
        if status is None:
            raise HTTPException(status_code=404, detail="Unknown job.")
        return status

    @app.get("/api/jobs/{job_id}/events")
    async def job_events(job_id: str) -> StreamingResponse:
        sub = manager.subscribe(job_id, asyncio.get_running_loop())
        if sub is None:
            raise HTTPException(status_code=404, detail="Unknown job.")

        async def stream() -> AsyncIterator[str]:
            try:
                for event, data in sub.initial:
                    yield _sse(event, data)
                    if event in TERMINAL_STATUSES:
                        return
                while True:
                    try:
                        event, data = await asyncio.wait_for(sub.queue.get(), KEEPALIVE_SEC)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield _sse(event, data)
                    if event in TERMINAL_STATUSES:
                        return
            finally:
                manager.unsubscribe(sub)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/jobs/{job_id}/cancel")
    def cancel_job(job_id: str) -> dict[str, Any]:
        if not manager.cancel(job_id):
            raise HTTPException(status_code=404, detail="Unknown job.")
        return {"job_id": job_id, "status": "cancelling"}

    @app.get("/api/jobs/{job_id}/artifacts/{filename}")
    def job_artifact(
        job_id: str, filename: str, coord: Literal["colmap", "yup"] = "colmap"
    ) -> FileResponse:
        _reject_bad_filename(filename)
        resolved = manager.resolve_artifact(job_id, filename, coord)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Artifact not found.")
        path, media = resolved
        return FileResponse(path, media_type=media)

    # ---- video renders --------------------------------------------------------------------

    @app.post("/api/render/jobs", status_code=202)
    def create_render_job(body: RenderJobIn) -> dict[str, Any]:
        try:
            job = renders.submit(
                body.source.model_dump(exclude_none=True),
                [k.model_dump() for k in body.keyframes],
                body.settings.model_dump(),
                interpolation=body.interpolation,
                loop=body.loop,
            )
        except RenderValidationError as exc:
            raise HTTPException(status_code=exc.status_code, detail=str(exc)) from exc
        except RenderNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except (RenderUnavailableError, RuntimeError) as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return {"render_id": job.render_id, "status": job.status, "total_frames": job.settings.total_frames}

    @app.get("/api/render/jobs/{render_id}")
    def render_status(render_id: str) -> dict[str, Any]:
        status = renders.status(render_id)
        if status is None:
            raise HTTPException(status_code=404, detail="Unknown render job.")
        return status

    @app.get("/api/render/jobs/{render_id}/events")
    async def render_events(render_id: str) -> StreamingResponse:
        sub = renders.subscribe(render_id, asyncio.get_running_loop())
        if sub is None:
            raise HTTPException(status_code=404, detail="Unknown render job.")

        async def stream() -> AsyncIterator[str]:
            try:
                for event, data in sub.initial:
                    yield _sse(event, data)
                    if event in TERMINAL_STATUSES:
                        return
                while True:
                    try:
                        event, data = await asyncio.wait_for(sub.queue.get(), KEEPALIVE_SEC)
                    except asyncio.TimeoutError:
                        yield ": keepalive\n\n"
                        continue
                    yield _sse(event, data)
                    if event in TERMINAL_STATUSES:
                        return
            finally:
                renders.unsubscribe(sub)

        return StreamingResponse(
            stream(),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    @app.post("/api/render/jobs/{render_id}/cancel")
    def cancel_render(render_id: str) -> dict[str, Any]:
        if not renders.cancel(render_id):
            raise HTTPException(status_code=404, detail="Unknown render job.")
        return {"render_id": render_id, "status": "cancelling"}

    @app.get("/api/render/jobs/{render_id}/video")
    def render_video(render_id: str, download: bool = False) -> FileResponse:
        resolved = renders.resolve_video(render_id)
        if resolved is None:
            raise HTTPException(status_code=404, detail="Video not available.")
        path, media, ext = resolved
        if download:
            return FileResponse(path, media_type=media, filename=f"splat-render-{render_id}.{ext}")
        return FileResponse(path, media_type=media)

    # ---- static frontend (registered last so /api routes win) -----------------------------

    index_html = WEB_DIST / "index.html"
    if index_html.is_file():
        from fastapi.staticfiles import StaticFiles

        if (WEB_DIST / "assets").is_dir():
            app.mount("/assets", StaticFiles(directory=WEB_DIST / "assets"), name="assets")

        @app.get("/{full_path:path}", include_in_schema=False)
        def spa(full_path: str) -> Response:
            if full_path == "api" or full_path.startswith("api/"):
                raise HTTPException(status_code=404, detail="Not found.")
            candidate = (WEB_DIST / full_path).resolve()
            if full_path and candidate.is_file() and WEB_DIST.resolve() in candidate.parents:
                return FileResponse(candidate)
            return FileResponse(index_html)

    return app
