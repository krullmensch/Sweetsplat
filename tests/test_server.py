"""TestClient tests for the live training backend (uploads, demo, jobs, SSE, artifacts)."""

from __future__ import annotations

import io
import json
import os
import stat
import sys
import textwrap
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image, ImageDraw

from multiview_splat import native_trainer
from multiview_splat.cli import start_parent_watchdog
from multiview_splat.jobs import QUALITY_PRESETS, UploadStore, build_pipeline_config
from multiview_splat.ply_io import read_ply, save_ply
from multiview_splat.server import create_app
from multiview_splat.visual_hull import GaussianCloud


def _disc_png(color: tuple[int, int, int], size: int = 64, opaque_bg: bool = False) -> bytes:
    arr = np.zeros((size, size, 4), dtype=np.uint8)
    if opaque_bg:
        arr[..., 3] = 255
    yy, xx = np.ogrid[:size, :size]
    mask = (xx - size // 2) ** 2 + (yy - size // 2) ** 2 <= (size * 0.3) ** 2
    arr[mask] = (*color, 255)
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGBA").save(buf, format="PNG")
    return buf.getvalue()


def _tiny_cloud(n: int = 8) -> GaussianCloud:
    torch.manual_seed(0)
    return GaussianCloud(
        xyz=torch.randn((n, 3)),
        log_scale=torch.full((n, 3), -3.0),
        quat=torch.nn.functional.normalize(torch.randn((n, 4)), dim=-1),
        logit_opacity=torch.randn((n,)),
        sh_dc=torch.randn((n, 1, 3)),
        sh_rest=torch.randn((n, 15, 3)),
        sh_degree=3,
    )


def _upload(client: TestClient, data: bytes, name: str = "x.png", mime: str = "image/png") -> dict[str, Any]:
    r = client.post("/api/uploads", files={"file": (name, data, mime)})
    assert r.status_code == 200, r.text
    return r.json()


def _wait_status(client: TestClient, job_id: str, wanted: set[str], timeout: float = 240.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    st: dict[str, Any] = {}
    while time.time() < deadline:
        st = client.get(f"/api/jobs/{job_id}").json()
        if st["status"] in wanted:
            return st
        time.sleep(0.2)
    raise AssertionError(f"job {job_id} stuck: {st}")


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        if not lines:
            continue
        ev = next(ln[7:] for ln in lines if ln.startswith("event: "))
        data = next(ln[6:] for ln in lines if ln.startswith("data: "))
        events.append((ev, json.loads(data)))
    return events


@pytest.fixture(autouse=True)
def _isolate_native_binary(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Never pick up a real mvsplat-studio build: tests opt in via create_app(native_bin=...)."""
    monkeypatch.delenv(native_trainer.NATIVE_BIN_ENV, raising=False)
    monkeypatch.setattr(native_trainer, "DEFAULT_NATIVE_BIN", tmp_path / "no-such-binary")
    native_trainer.clear_probe_cache()


@pytest.fixture()
def demo_root(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    (root / "examples" / "fruits").mkdir(parents=True)
    for stem, color in [("apfel", (220, 40, 40)), ("banane", (240, 220, 40)), ("birne", (120, 200, 60))]:
        (root / "examples" / "fruits" / f"{stem}.png").write_bytes(_disc_png(color))
    out = root / "out" / "fruits_3view"
    out.mkdir(parents=True)
    save_ply(out / "scene.ply", _tiny_cloud(), coord_system="colmap")
    (out / "cameras.json").write_text(
        json.dumps({"ply_coord_system": "colmap", "metrics": {"Apfel": {"psnr_fg": 26.3}}}),
        encoding="utf-8",
    )
    return root


@pytest.fixture()
def client(tmp_path: Path, demo_root: Path):
    app = create_app(storage_dir=tmp_path / "studio", demo_dir=demo_root)
    with TestClient(app) as c:  # context manager runs lifespan -> worker shutdown
        yield c


def test_health(client: TestClient) -> None:
    body = client.get("/api/health").json()
    assert body["status"] == "ok"
    assert isinstance(body["device"], str) and body["device"]
    assert isinstance(body["mps_available"], bool)
    assert isinstance(body["cuda_available"], bool)
    assert body["native_brush_available"] is False
    assert body["native_brush_adapter"] is None and body["native_brush_backend"] is None
    assert body["recommended_device"] == body["device"]
    assert body["desktop_mode"] is False
    assert client.headers  # sanity
    r = client.options(
        "/api/health", headers={"Origin": "http://x.test", "Access-Control-Request-Method": "GET"}
    )
    assert r.headers.get("access-control-allow-origin") == "*"


def test_upload_roundtrip_and_validation(client: TestClient) -> None:
    png = _disc_png((10, 200, 30), size=48)
    info = _upload(client, png, "disc.png")
    assert (info["width"], info["height"]) == (48, 48)
    assert info["has_alpha"] is True
    assert info["url"] == f"/api/uploads/{info['upload_id']}"

    got = client.get(info["url"])
    assert got.status_code == 200
    assert got.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(got.content)).size == (48, 48)

    buf = io.BytesIO()
    Image.new("RGB", (20, 10), (1, 2, 3)).save(buf, format="JPEG")
    jpg = _upload(client, buf.getvalue(), "p.jpg", "image/jpeg")
    assert (jpg["width"], jpg["height"], jpg["has_alpha"]) == (20, 10, False)

    assert client.post("/api/uploads", files={"file": ("a.png", b"not an image", "image/png")}).status_code == 400
    assert client.get("/api/uploads/" + "0" * 32).status_code == 404
    assert client.get("/api/uploads/..%2F..%2Fetc%2Fpasswd").status_code == 404
    assert client.get("/api/uploads/not-hex").status_code == 404


def _heif_bytes(img: Image.Image, fmt: str = "HEIF") -> bytes:
    import pillow_heif

    pillow_heif.register_heif_opener()
    buf = io.BytesIO()
    img.save(buf, format=fmt, quality=95)
    return buf.getvalue()


def _rotated_jpeg_6() -> bytes:
    """30x20 landscape JPEG storing a red-top-left block + EXIF Orientation=6 (display: 20x30)."""
    src = Image.new("RGB", (30, 20), (0, 0, 255))
    src.paste((255, 0, 0), (0, 0, 10, 10))
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    src.save(buf, format="JPEG", quality=100, exif=exif)
    return buf.getvalue()


@pytest.mark.parametrize("name", ["shot.jpg", "SHOT.JPG"])
def test_upload_jpeg_exif_orientation_is_normalized(client: TestClient, name: str) -> None:
    info = _upload(client, _rotated_jpeg_6(), name, "image/jpeg")
    assert (info["width"], info["height"], info["has_alpha"]) == (20, 30, False)
    assert info["filename"] == name
    got = client.get(info["url"])
    assert got.headers["content-type"] == "image/jpeg"
    out = Image.open(io.BytesIO(got.content))
    assert out.size == (20, 30) and out.getexif().get(274, 1) == 1
    # Orientation 6 = rotate 90deg CW: the source top-left block ends up top-right.
    r, g, b = out.convert("RGB").getpixel((17, 3))
    assert r > 200 and g < 60 and b < 60
    r, g, b = out.convert("RGB").getpixel((2, 3))
    assert b > 200 and r < 60


def test_upload_cmyk_and_mpo_jpeg_become_rgb_jpeg(client: TestClient) -> None:
    buf = io.BytesIO()
    Image.new("CMYK", (16, 12), (0, 255, 255, 0)).save(buf, format="JPEG")
    cmyk = _upload(client, buf.getvalue(), "print.jpeg", "image/jpeg")
    assert (cmyk["width"], cmyk["height"]) == (16, 12)
    out = Image.open(io.BytesIO(client.get(cmyk["url"]).content))
    assert out.format == "JPEG" and out.mode == "RGB"

    base = Image.new("RGB", (24, 16), (10, 120, 200))
    mpo_buf = io.BytesIO()
    base.save(mpo_buf, format="MPO", save_all=True, append_images=[base])
    assert Image.open(io.BytesIO(mpo_buf.getvalue())).format == "MPO"
    mpo = _upload(client, mpo_buf.getvalue(), "IMG_0002.JPG", "image/jpeg")
    assert (mpo["width"], mpo["height"], mpo["has_alpha"]) == (24, 16, False)
    got = client.get(mpo["url"])
    assert got.headers["content-type"] == "image/jpeg"
    assert Image.open(io.BytesIO(got.content)).format == "JPEG"


def test_upload_rotated_webp_is_normalized(client: TestClient) -> None:
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    Image.new("RGB", (30, 20), (5, 5, 5)).save(buf, format="WEBP", exif=exif)
    info = _upload(client, buf.getvalue(), "w.webp", "image/webp")
    assert (info["width"], info["height"]) == (20, 30)
    assert client.get(info["url"]).headers["content-type"] == "image/webp"


@pytest.mark.parametrize(("name", "fmt"), [("photo.heic", "HEIF"), ("photo.heif", "HEIF")])
def test_upload_heic_opaque_roundtrip(client: TestClient, name: str, fmt: str) -> None:
    pytest.importorskip("pillow_heif")
    data = _heif_bytes(Image.new("RGB", (40, 24), (200, 30, 30)), fmt)
    info = _upload(client, data, name, "image/heic")
    assert (info["width"], info["height"], info["has_alpha"]) == (40, 24, False)
    assert info["filename"] == name
    got = client.get(info["url"])
    assert got.status_code == 200 and got.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(got.content))
    assert out.format == "PNG" and out.mode == "RGB"
    assert out.getpixel((20, 12))[0] > 150


def test_upload_heic_transparent_roundtrip(client: TestClient) -> None:
    pytest.importorskip("pillow_heif")
    rgba = Image.new("RGBA", (32, 32), (0, 0, 0, 0))
    rgba.paste((30, 200, 30, 255), (8, 8, 24, 24))
    info = _upload(client, _heif_bytes(rgba), "cutout.HEIC", "image/heic")
    assert info["has_alpha"] is True and (info["width"], info["height"]) == (32, 32)
    got = client.get(info["url"])
    assert got.headers["content-type"] == "image/png"
    out = Image.open(io.BytesIO(got.content))
    assert out.mode == "RGBA"
    assert out.getpixel((16, 16))[3] > 200 and out.getpixel((2, 2))[3] < 30


def test_upload_failures_leave_no_files(client: TestClient, tmp_path: Path) -> None:
    uploads = tmp_path / "studio" / "uploads"
    r = client.post("/api/uploads", files={"file": ("a.bmp", _bmp_bytes(), "image/bmp")})
    assert r.status_code == 400 and "PNG, JPG/JPEG, WebP or HEIC/HEIF" in r.text
    assert client.post("/api/uploads", files={"file": ("a.heic", b"garbage", "image/heic")}).status_code == 400
    assert list(uploads.iterdir()) == []


def _bmp_bytes() -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (4, 4)).save(buf, format="BMP")
    return buf.getvalue()


def _photo(size: tuple[int, int], color: tuple[int, int, int]) -> Image.Image:
    """Opaque photo-like image: white backdrop with a coloured disc (corner keying leaves a foreground)."""
    img = Image.new("RGB", size, (255, 255, 255))
    ImageDraw.Draw(img).ellipse((size[0] * 0.25, size[1] * 0.2, size[0] * 0.75, size[1] * 0.8), fill=color)
    return img


def test_job_end_to_end_with_heic_and_rotated_jpg(client: TestClient) -> None:
    pytest.importorskip("pillow_heif")
    heic = _upload(client, _heif_bytes(_photo((48, 48), (220, 60, 60))), "a.heic", "image/heic")
    exif = Image.Exif()
    exif[274] = 6
    buf = io.BytesIO()
    _photo((60, 40), (40, 60, 220)).save(buf, format="JPEG", quality=95, exif=exif)
    jpg = _upload(client, buf.getvalue(), "b.jpg", "image/jpeg")
    assert (jpg["width"], jpg["height"]) == (40, 60)
    r = client.post(
        "/api/jobs",
        json={
            "views": [
                {"upload_id": heic["upload_id"], "name": "A", "yaw_deg": 0},
                {"upload_id": jpg["upload_id"], "name": "B", "yaw_deg": 90},
            ],
            "settings": {"quality": "fast", "num_splats": 200, "device": "cpu"},
        },
    )
    assert r.status_code == 202, r.text
    st = _wait_status(client, r.json()["job_id"], {"done", "error", "cancelled"})
    assert st["status"] == "done", st.get("error")
    assert set(st["metrics"]) == {"A", "B"}


def test_demo_fruits_and_prebuilt_scene(client: TestClient) -> None:
    body = client.post("/api/demo/fruits").json()
    assert [v["name"] for v in body["views"]] == ["Apfel", "Banane", "Birne"]
    assert [v["yaw_deg"] for v in body["views"]] == [0.0, 120.0, 240.0]
    for v in body["views"]:
        assert (v["pitch_deg"], v["distance"], v["fov_deg"], v["weight"]) == (0.0, 2.4, 48.0, 1.0)
        assert client.get(v["url"]).status_code == 200
    assert body["prebuilt_metrics"] == {"Apfel": {"psnr_fg": 26.3}}
    assert body["prebuilt_ply_url"].endswith("coord=colmap")
    assert body["prebuilt_yup_ply_url"].endswith("coord=yup")

    colmap = client.get("/api/demo/fruits/scene.ply?coord=colmap")
    yup = client.get("/api/demo/fruits/scene.ply?coord=yup")
    assert colmap.status_code == yup.status_code == 200
    assert colmap.content[:3] == yup.content[:3] == b"ply"
    assert colmap.content != yup.content  # y/z flipped
    # idempotent registration
    again = client.post("/api/demo/fruits").json()
    assert [v["upload_id"] for v in again["views"]] == [v["upload_id"] for v in body["views"]]


def test_demo_without_prebuilt(tmp_path: Path, demo_root: Path) -> None:
    (demo_root / "out" / "fruits_3view" / "scene.ply").unlink()
    with TestClient(create_app(storage_dir=tmp_path / "s2", demo_dir=demo_root)) as c:
        body = c.post("/api/demo/fruits").json()
        assert body["prebuilt_ply_url"] is None and body["prebuilt_metrics"] is None
        assert c.get("/api/demo/fruits/scene.ply").status_code == 404


def test_quality_presets_are_exact() -> None:
    def spec(q: str) -> tuple[list[tuple[int, int]], int, int]:
        p = QUALITY_PRESETS[q]
        return [(s.resolution, s.steps) for s in p["stages"]], p["preview_resolution"], p["turntable_frames"]

    assert spec("fast") == ([(96, 60), (160, 80)], 256, 12)
    assert spec("standard") == ([(128, 200), (256, 300)], 384, 24)
    assert spec("high") == ([(128, 250), (256, 350), (320, 200)], 384, 24)


def test_job_validation(client: TestClient) -> None:
    assert client.post("/api/jobs", json={"views": [], "settings": {}}).status_code == 422
    r = client.post("/api/jobs", json={"views": [{"upload_id": "0" * 32, "yaw_deg": 0}]})
    assert r.status_code == 400
    assert client.get("/api/jobs/doesnotexist").status_code == 404
    assert client.get("/api/jobs/doesnotexist/events").status_code == 404
    assert client.post("/api/jobs/doesnotexist/cancel").status_code == 404


def test_job_end_to_end_fast_two_views(client: TestClient) -> None:
    a = _upload(client, _disc_png((230, 50, 50)), "a.png")
    b = _upload(client, _disc_png((40, 200, 220)), "b.png")
    payload = {
        "views": [
            {"upload_id": a["upload_id"], "name": "A", "yaw_deg": 0, "pitch_deg": 5,
             "distance": 2.2, "fov_deg": 50, "weight": 1.0},
            {"upload_id": b["upload_id"], "name": "B", "yaw_deg": 90, "pitch_deg": 0,
             "distance": 2.4, "fov_deg": 48, "weight": 2.0},
        ],
        "settings": {"quality": "fast", "num_splats": 300, "device": "cpu"},
    }
    r = client.post("/api/jobs", json=payload)
    assert r.status_code == 202
    job_id = r.json()["job_id"]
    assert r.json()["status"] == "queued"

    st = _wait_status(client, job_id, {"done", "error", "cancelled"})
    assert st["status"] == "done", st.get("error")
    assert st["step"] == st["total_steps"] == 140
    assert st["metrics"] and set(st["metrics"]) == {"A", "B"}
    assert st["vh_coverage_pct"] is not None
    assert st["history"] and st["history"][-1]["stage"] == "stage_2"
    assert st["elapsed_sec"] > 0
    assert st["snapshot_ply_yup_url"] == f"/api/jobs/{job_id}/artifacts/snapshot_stage1.ply?coord=yup"
    for key in ("scene_ply", "scene_ply_yup", "comparison_grid", "showcase_3panel",
                "turntable_strip", "turntable_gif", "cameras_json"):
        assert key in st["artifacts"], key

    # Poses are passed through 1:1 (custom camera preset).
    cams = client.get(st["artifacts"]["cameras_json"]).json()
    assert cams["config"]["camera"]["preset"] == "custom"
    got = {c["name"]: c for c in cams["cameras"]}
    assert (got["A"]["yaw_deg"], got["A"]["pitch_deg"], got["A"]["distance"], got["A"]["fov_deg"]) == (0.0, 5.0, 2.2, 50.0)
    assert (got["B"]["yaw_deg"], got["B"]["weight"]) == (90.0, 2.0)

    # Artifacts: PLY in both frames, images.
    colmap = client.get(st["artifacts"]["scene_ply"])
    yup = client.get(st["artifacts"]["scene_ply_yup"])
    assert colmap.status_code == yup.status_code == 200 and colmap.content[:3] == b"ply"
    c_dir = Path(client.app.state.job_manager.jobs_dir) / job_id
    c_cloud = read_ply(c_dir / "scene.ply", coord_system="colmap")
    y_cloud = read_ply(c_dir / "scene.yup.ply", coord_system="yup")
    assert torch.allclose(c_cloud.xyz, y_cloud.xyz, atol=1e-5)
    assert colmap.content != yup.content

    snap = client.get(st["snapshot_ply_yup_url"])
    assert snap.status_code == 200 and snap.content[:3] == b"ply"
    assert client.get(f"/api/jobs/{job_id}/artifacts/snapshot_stage1.ply?coord=colmap").status_code == 200

    grid = client.get(st["artifacts"]["comparison_grid"])
    assert grid.status_code == 200 and grid.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(grid.content)).width == 4 * 256
    assert client.get(st["artifacts"]["turntable_gif"]).headers["content-type"] == "image/gif"

    # SSE replay for a finished job: progress, snapshot, then terminal 'done', stream ends.
    ev = client.get(f"/api/jobs/{job_id}/events")
    assert ev.status_code == 200
    assert ev.headers["content-type"].startswith("text/event-stream")
    names = [n for n, _ in _parse_sse(ev.text)]
    assert names[0] == "progress" and "snapshot" in names and names[-1] == "done"
    assert _parse_sse(ev.text)[-1][1]["job_id"] == job_id

    # Cancelling a finished job is a harmless no-op.
    assert client.post(f"/api/jobs/{job_id}/cancel").json() == {"job_id": job_id, "status": "cancelling"}
    assert client.get(f"/api/jobs/{job_id}").json()["status"] == "done"


def test_cancel_running_and_queued(client: TestClient) -> None:
    a = _upload(client, _disc_png((230, 50, 50)), "a.png")
    views = [{"upload_id": a["upload_id"], "yaw_deg": 0}]
    settings = {"quality": "high", "num_splats": 300, "device": "cpu"}
    j1 = client.post("/api/jobs", json={"views": views, "settings": settings}).json()["job_id"]
    j2 = client.post("/api/jobs", json={"views": views, "settings": settings}).json()["job_id"]

    # queued job cancels immediately and never runs
    r = client.post(f"/api/jobs/{j2}/cancel")
    assert r.status_code == 200 and r.json() == {"job_id": j2, "status": "cancelling"}
    assert client.get(f"/api/jobs/{j2}").json()["status"] == "cancelled"

    _wait_status(client, j1, {"running", "cancelling"}, timeout=60)
    client.post(f"/api/jobs/{j1}/cancel")
    st = _wait_status(client, j1, {"cancelled", "done", "error"}, timeout=120)
    assert st["status"] == "cancelled", st
    assert st["step"] < st["total_steps"]
    names = [n for n, _ in _parse_sse(client.get(f"/api/jobs/{j1}/events").text)]
    assert names[-1] == "cancelled"


def test_path_traversal_rejected(client: TestClient, tmp_path: Path) -> None:
    a = _upload(client, _disc_png((230, 50, 50)), "a.png")
    secret = Path(client.app.state.upload_store.dir).parent / "secret.txt"
    secret.write_text("nope")
    job_id = "0123456789ab"
    for bad in ("..", "../uploads", "..%2Fsecret.txt", "%2e%2e%2fsecret.txt", "a/b.png", "..\\secret.txt"):
        r = client.get(f"/api/jobs/{job_id}/artifacts/{bad}")
        assert r.status_code in (400, 404), (bad, r.status_code)
        assert b"nope" not in r.content
    # unknown-but-clean names and non-job ids are 404
    assert client.get(f"/api/jobs/{job_id}/artifacts/scene.ply").status_code == 404
    assert client.get(f"/api/jobs/..%2F{a['upload_id']}/artifacts/scene.ply").status_code in (400, 404)
    assert client.get("/api/jobs/../artifacts/x").status_code in (400, 404)
    assert client.get("/api/jobs/" + "z" * 12 + "/artifacts/secret.txt").status_code in (400, 404)


def test_settings_sh_degree_and_bg_color_forwarding(client: TestClient) -> None:
    a = _upload(client, _disc_png((230, 50, 50)), "a.png")
    store: UploadStore = client.app.state.upload_store
    cfg = build_pipeline_config(
        [{"upload_id": a["upload_id"], "yaw_deg": 0.0}],
        {"quality": "fast", "sh_degree": 2, "bg_mode": "fixed", "bg_color": [0.1, 0.2, 0.3]},
        store,
    )
    assert cfg.init.sh_degree == 2
    assert cfg.optimize.bg_mode == "fixed"
    assert cfg.optimize.bg_color == pytest.approx((0.1, 0.2, 0.3))

    r = client.post(
        "/api/jobs",
        json={
            "views": [{"upload_id": a["upload_id"], "yaw_deg": 0}],
            "settings": {"quality": "fast", "sh_degree": 3, "bg_mode": "fixed", "bg_color": [0.2, 0.3, 0.4]},
        },
    )
    assert r.status_code == 202
    client.post(f"/api/jobs/{r.json()['job_id']}/cancel")


# --------------------------------------------------------------------------------------
# Native Rust/Brush trainer (fake `mvsplat-studio` speaking the JSONL contract)
# --------------------------------------------------------------------------------------

FAKE_BINARY = """\
#!{python}
import json, os, sys, threading, time
import torch
from multiview_splat.ply_io import save_ply
from multiview_splat.visual_hull import GaussianCloud

def emit(**ev):
    print(json.dumps(ev), flush=True)

def cloud(n=8):
    torch.manual_seed(0)
    return GaussianCloud(
        xyz=torch.randn((n, 3)) * 0.2,
        log_scale=torch.full((n, 3), -3.0),
        quat=torch.nn.functional.normalize(torch.randn((n, 4)), dim=-1),
        logit_opacity=torch.randn((n,)),
        sh_dc=torch.randn((n, 1, 3)),
        sh_rest=torch.randn((n, 15, 3)),
        sh_degree=3,
    )

if sys.argv[1:] == ["probe"]:
    emit(ok=True, adapter="Fake GPU", backend="Metal")
    sys.exit(0)

assert sys.argv[1] == "train" and sys.argv[2] == "--spec"
spec = json.load(open(sys.argv[3]))
out = spec["out_dir"]
stages = spec["settings"]["stages"]
total = sum(s["steps"] for s in stages)
sleep = float(os.environ.get("FAKE_STEP_SLEEP", "0"))
cancelled = threading.Event()

def read_stdin():
    for line in sys.stdin:
        if line.strip() == "cancel":
            cancelled.set()
            return
threading.Thread(target=read_stdin, daemon=True).start()

names = [v["name"] for v in spec["views"]]
emit(event="init", adapter="Fake GPU", backend="Metal", num_splats=8, total_steps=total,
     vh_coverage_pct={{n: 90.0 for n in names}})
step = 0
for si, st in enumerate(stages):
    for _ in range(st["steps"]):
        step += 1
        if cancelled.is_set():
            emit(event="cancelled", step=step)
            sys.exit(0)
        time.sleep(sleep)
        emit(event="progress", stage=f"stage_{{si + 1}}", step=step, total_steps=total,
             resolution=st["resolution"], loss=0.5 / step, recon=0.4 / step, num_splats=8)
    if si == 0:
        save_ply(out + "/snapshot_stage1.ply", cloud(), coord_system="colmap")
        emit(event="snapshot", stage_index=0, step=step, colmap="snapshot_stage1.ply",
             yup="snapshot_stage1.yup.ply")
save_ply(out + "/scene.ply", cloud(), coord_system="colmap")
emit(event="done", num_splats=8, elapsed_ms=12.5,
     metrics={{n: {{"psnr_fg": 25.0, "ssim": 0.9, "mask_iou": 0.95, "bg_leak_mean": 0.01}} for n in names}},
     quality={{"sweet_spots": [{{"name": n, "yaw_deg": 0.0, "reliable": True, "effective_width_deg": 30.0,
                                "width_deg": 28.0}} for n in names],
              "crosstalk": {{"columns": names, "max_leak_mid": 0.1, "rows": []}}}})
"""


@pytest.fixture()
def fake_native(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    body = FAKE_BINARY.format(python=sys.executable)
    if os.name == "nt":
        py_path = bin_dir / "mvsplat-studio.py"
        py_path.write_text(body, encoding="utf-8")
        cmd_path = bin_dir / "mvsplat-studio.cmd"
        cmd_path.write_text(f'@echo off\r\n"{sys.executable}" "%~dp0mvsplat-studio.py" %*\r\n', encoding="utf-8")
        return cmd_path
    path = bin_dir / "mvsplat-studio"
    path.write_text(body, encoding="utf-8")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


@pytest.fixture()
def native_client(tmp_path: Path, demo_root: Path, fake_native: Path):
    app = create_app(storage_dir=tmp_path / "studio_native", demo_dir=demo_root, native_bin=fake_native)
    with TestClient(app) as c:
        yield c


def test_find_and_probe_native_binary(fake_native: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert native_trainer.find_native_binary() is None
    assert native_trainer.find_native_binary(tmp_path / "missing") is None
    assert native_trainer.find_native_binary(fake_native) == fake_native.resolve()
    monkeypatch.setenv(native_trainer.NATIVE_BIN_ENV, str(fake_native))
    assert native_trainer.find_native_binary() == fake_native.resolve()
    monkeypatch.delenv(native_trainer.NATIVE_BIN_ENV)

    info = native_trainer.probe_native_brush(fake_native)
    assert info == {
        "available": True,
        "binary": str(fake_native.resolve()),
        "adapter": "Fake GPU",
        "backend": "Metal",
        "error": None,
    }
    missing = native_trainer.probe_native_brush(tmp_path / "missing")
    assert missing["available"] is False and missing["error"]

    if os.name == "nt":
        broken = tmp_path / "broken.cmd"
        broken.write_text("@exit /b 3\r\n", encoding="utf-8")
    else:
        broken = tmp_path / "broken"
        broken.write_text("#!/bin/sh\nexit 3\n", encoding="utf-8")
        broken.chmod(0o755)
    bad = native_trainer.probe_native_brush(broken)
    assert bad["available"] is False and "3" in bad["error"]


def test_health_reports_native_brush(native_client: TestClient) -> None:
    body = native_client.get("/api/health").json()
    assert body["native_brush_available"] is True
    assert body["native_brush_adapter"] == "Fake GPU"
    assert body["native_brush_backend"] == "Metal"
    assert body["recommended_device"] == "brush"
    assert body["device"] and isinstance(body["mps_available"], bool)


def test_desktop_mode_env(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("MVSPLAT_DESKTOP", "1")
    assert client.get("/api/health").json()["desktop_mode"] is True


def _two_views(client: TestClient) -> list[dict[str, Any]]:
    a = _upload(client, _disc_png((230, 50, 50)), "a.png")
    b = _upload(client, _disc_png((40, 200, 220)), "b.png")
    return [
        {"upload_id": a["upload_id"], "name": "A", "yaw_deg": 0},
        {"upload_id": b["upload_id"], "name": "B", "yaw_deg": 90},
    ]


@pytest.mark.parametrize("device", ["brush", "auto"])
def test_native_job_end_to_end(native_client: TestClient, device: str) -> None:
    r = native_client.post(
        "/api/jobs",
        json={"views": _two_views(native_client), "settings": {"quality": "fast", "num_splats": 300, "device": device}},
    )
    assert r.status_code == 202, r.text
    job_id = r.json()["job_id"]
    st = _wait_status(native_client, job_id, {"done", "error", "cancelled"}, timeout=120)
    assert st["status"] == "done", st.get("error")
    assert st["step"] == st["total_steps"] == 140
    assert st["vh_coverage_pct"] == {"A": 90.0, "B": 90.0}
    assert st["num_splats"] == 8
    assert set(st["metrics"]) == {"A", "B"} and st["metrics"]["A"]["psnr_fg"] == 25.0
    assert [s["name"] for s in st["quality"]["sweet_spots"]] == ["A", "B"]
    assert st["quality"]["crosstalk"]["max_leak_mid"] == 0.1
    q = native_client.get(st["artifacts"]["quality_json"])
    assert q.status_code == 200 and q.json()["sweet_spots"][0]["effective_width_deg"] == 30.0
    assert st["history"] and st["history"][-1]["stage"] == "stage_2"
    assert st["history"][-1]["resolution"] == 160
    assert st["snapshot_ply_yup_url"] == f"/api/jobs/{job_id}/artifacts/snapshot_stage1.ply?coord=yup"
    for key in ("scene_ply", "scene_ply_yup", "comparison_grid", "showcase_3panel",
                "turntable_strip", "turntable_gif", "cameras_json"):
        assert key in st["artifacts"], key

    job_dir = native_client.app.state.job_manager.jobs_dir / job_id
    spec = json.loads((job_dir / "native_spec.json").read_text())
    assert [v["name"] for v in spec["views"]] == ["A", "B"]
    assert spec["settings"]["stages"] == [{"resolution": 96, "steps": 60}, {"resolution": 160, "steps": 80}]
    assert spec["settings"]["num_splats"] == 300 and spec["out_dir"] == str(job_dir.resolve())
    assert (job_dir / "snapshot_stage1.yup.ply").is_file()  # converted when the trainer omits it

    grid = native_client.get(st["artifacts"]["comparison_grid"])
    assert grid.status_code == 200 and Image.open(io.BytesIO(grid.content)).width == 4 * 256
    gif = native_client.get(st["artifacts"]["turntable_gif"])
    assert gif.status_code == 200 and gif.headers["content-type"] == "image/gif"
    assert native_client.get(st["snapshot_ply_yup_url"]).content[:3] == b"ply"

    names = [n for n, _ in _parse_sse(native_client.get(f"/api/jobs/{job_id}/events").text)]
    assert names[0] == "progress" and "snapshot" in names and names[-1] == "done"


def test_native_job_cancel(native_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_STEP_SLEEP", "0.05")  # inherited by the spawned fake trainer
    r = native_client.post(
        "/api/jobs",
        json={"views": _two_views(native_client)[:1], "settings": {"quality": "high", "device": "brush"}},
    )
    job_id = r.json()["job_id"]
    deadline = time.time() + 60
    while time.time() < deadline and native_client.get(f"/api/jobs/{job_id}").json()["step"] < 3:
        time.sleep(0.1)
    native_client.post(f"/api/jobs/{job_id}/cancel")
    st = _wait_status(native_client, job_id, {"cancelled", "done", "error"}, timeout=30)
    assert st["status"] == "cancelled", st
    assert st["step"] < st["total_steps"]
    names = [n for n, _ in _parse_sse(native_client.get(f"/api/jobs/{job_id}/events").text)]
    assert names[-1] == "cancelled"


def test_brush_device_without_binary_errors(client: TestClient) -> None:
    r = client.post(
        "/api/jobs",
        json={"views": _two_views(client)[:1], "settings": {"quality": "fast", "device": "brush"}},
    )
    assert r.status_code == 202
    st = _wait_status(client, r.json()["job_id"], {"error", "done", "cancelled"}, timeout=30)
    assert st["status"] == "error" and "build-desktop.sh" in st["error"]


def test_run_native_training_reports_trainer_errors(tmp_path: Path) -> None:
    if os.name == "nt":
        script = tmp_path / "failing.cmd"
        script.write_text(
            '@echo {"event":"error","message":"boom"}\r\n@echo oops 1>&2\r\n@exit /b 1\r\n',
            encoding="utf-8",
        )
    else:
        script = tmp_path / "failing"
        script.write_text(
            "#!/bin/sh\necho '{\"event\":\"error\",\"message\":\"boom\"}'\necho oops >&2\nexit 1\n",
            encoding="utf-8",
        )
        script.chmod(0o755)
    from multiview_splat.config import parse_config_dict

    cfg = parse_config_dict({"views": [{"image": "a.png", "yaw_deg": 0, "pitch_deg": 0}], "camera": {"preset": "custom"}})
    with pytest.raises(RuntimeError, match="boom"):
        native_trainer.run_native_brush_training(script, cfg, tmp_path / "out", threading.Event())


def test_ensure_native_readable_converts_heic_and_rotated(tmp_path: Path) -> None:
    pytest.importorskip("pillow_heif")
    staging = tmp_path / "stage"
    heic = tmp_path / "p.heic"
    heic.write_bytes(_heif_bytes(Image.new("RGB", (16, 8), (1, 2, 3))))
    out = native_trainer._ensure_native_readable(heic, staging, 0)
    assert out.suffix == ".png" and out.parent == staging and Image.open(out).size == (16, 8)

    rotated = tmp_path / "r.jpg"
    rotated.write_bytes(_rotated_jpeg_6())
    out = native_trainer._ensure_native_readable(rotated, staging, 1)
    assert out != rotated and Image.open(out).size == (20, 30)

    plain = tmp_path / "plain.png"
    plain.write_bytes(_disc_png((1, 2, 3)))
    assert native_trainer._ensure_native_readable(plain, staging, 2) == plain


def test_parent_watchdog_fires_on_dead_pid() -> None:
    import subprocess

    proc = subprocess.Popen([sys.executable, "-c", "pass"])
    proc.wait()
    fired = threading.Event()
    t = start_parent_watchdog(proc.pid, on_parent_dead=fired.set, poll_interval=0.05)
    assert t.daemon
    assert fired.wait(5.0)
    t.join(2.0)
    assert not t.is_alive()


def test_parent_watchdog_stays_quiet_for_live_pid() -> None:
    fired = threading.Event()
    start_parent_watchdog(os.getpid(), on_parent_dead=fired.set, poll_interval=0.05)
    assert not fired.wait(0.4)


def test_parent_watchdog_default_action_terminates_child() -> None:
    import subprocess

    dead = subprocess.Popen([sys.executable, "-c", "pass"])
    dead.wait()
    child = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import time; "
                "from multiview_splat.cli import start_parent_watchdog; "
                f"start_parent_watchdog({dead.pid}, poll_interval=0.05); "
                "time.sleep(10)"
            ),
        ],
        timeout=5.0,
    )
    if os.name == "nt":
        assert child.returncode == 0
    else:
        assert child.returncode in (0, -15)
