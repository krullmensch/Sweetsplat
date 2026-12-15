"""Camera-path math, splat uploads and the async video render job API."""

from __future__ import annotations

import io
import json
import stat
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient
from PIL import Image

from multiview_splat import native_trainer, video_render
from multiview_splat.camera_path import (
    Keyframe,
    angle_delta,
    evaluate_camera_path,
    sample_camera_path,
    unwrap_keyframes,
    wrap360,
)
from multiview_splat.ply_io import save_ply
from multiview_splat.server import create_app
from multiview_splat.video_render import SplatTooLargeError, SplatUploadStore
from multiview_splat.visual_hull import GaussianCloud


def kf(t: float, yaw: float, **kw: Any) -> Keyframe:
    return Keyframe(time_sec=t, yaw_deg=yaw, **kw)


# --------------------------------------------------------------------------------------
# camera_path
# --------------------------------------------------------------------------------------


def test_wrap_and_angle_delta() -> None:
    assert wrap360(-10) == 350
    assert wrap360(360) == 0
    assert wrap360(725) == 5
    assert 0.0 <= wrap360(-1e-20) < 360.0
    assert angle_delta(350, 10) == 20
    assert angle_delta(10, 350) == -20
    assert angle_delta(0, 180) == 180  # range is (-180, 180]
    assert angle_delta(180, 0) == 180
    assert angle_delta(0, 540) == 180


def test_empty_and_single_keyframe() -> None:
    assert evaluate_camera_path([], 1.0, 4.0) == (0.0, 0.0, 2.4, 48.0)
    one = [kf(1.0, 370.0, pitch_deg=95.0, distance=50.0, fov_deg=5.0)]
    assert evaluate_camera_path(one, 0.0, 4.0) == (10.0, 89.5, 20.0, 10.0)
    assert evaluate_camera_path(one, 99.0, 4.0) == (10.0, 89.5, 20.0, 10.0)


def test_yaw_unwraps_across_zero() -> None:
    pts, step = unwrap_keyframes([kf(0, 350), kf(1, 10)], loop=False, duration_sec=1.0)
    assert [p.yaw for p in pts] == [350, 370]
    assert step == 0.0
    # shortest way 350 -> 10 passes through 0/360 and never sweeps back through 180
    for t in (0.25, 0.5, 0.75):
        yaw = evaluate_camera_path([kf(0, 350), kf(1, 10)], t, 1.0, "linear", loop=False).yaw_deg
        assert yaw >= 350 or yaw <= 10


def test_loop_closes_through_full_turn() -> None:
    kfs = [kf(0, 0), kf(1, 120), kf(2, 240)]
    pts, step = unwrap_keyframes(kfs, loop=True, duration_sec=3.0)
    assert len(pts) == 4 and pts[-1].is_closing
    assert pts[-1].yaw == 360.0 and step == 360.0
    assert pts[-1].time_sec == 3.0
    assert (pts[-1].pitch, pts[-1].distance, pts[-1].fov) == (pts[0].pitch, pts[0].distance, pts[0].fov)
    yaws = [evaluate_camera_path(kfs, t, 3.0, "linear", True).yaw_deg for t in (0.0, 1.0, 2.0, 2.5)]
    assert yaws == pytest.approx([0.0, 120.0, 240.0, 300.0])  # 240 -> 360 advances, no backward snap


def test_loop_closes_backwards_sweep_and_small_wobble() -> None:
    pts, step = unwrap_keyframes([kf(0, 240), kf(1, 120), kf(2, 0)], loop=True, duration_sec=3.0)
    assert pts[-1].yaw == pytest.approx(-120.0) and step == pytest.approx(-360.0)
    pts, step = unwrap_keyframes([kf(0, 0), kf(1, 5)], loop=True, duration_sec=2.0)  # |sweep| <= 10
    assert pts[-1].yaw == pytest.approx(0.0) and step == pytest.approx(0.0)


def test_loop_without_time_left_adds_no_closing_point() -> None:
    pts, step = unwrap_keyframes([kf(0, 0), kf(2, 90)], loop=True, duration_sec=2.0)
    assert len(pts) == 2 and step == 0.0


def test_explicit_unwrapped_turntable_keeps_sweep() -> None:
    kfs = [kf(0, 0), kf(4, 360)]
    pts, _ = unwrap_keyframes(kfs, loop=True, duration_sec=4.0)
    assert [p.yaw for p in pts] == [0, 360]
    mid = evaluate_camera_path(kfs, 2.0, 4.0, "linear", loop=True).yaw_deg
    assert mid == pytest.approx(180.0)  # would be 0 / undefined if the sweep were re-wrapped
    q = evaluate_camera_path(kfs, 1.0, 4.0, "linear", loop=True).yaw_deg
    assert q == pytest.approx(90.0)


def test_hold_dwells_exactly_at_keyframe() -> None:
    kfs = [kf(0, 0, hold_sec=1.0), kf(3, 90)]
    for t in (0.0, 0.5, 1.0):
        assert evaluate_camera_path(kfs, t, 3.0, "linear", False) == (0.0, 0.0, 2.4, 48.0)
    assert evaluate_camera_path(kfs, 1.5, 3.0, "linear", False).yaw_deg > 0.0
    assert evaluate_camera_path(kfs, 3.0, 3.0, "linear", False).yaw_deg == pytest.approx(90.0)
    # hold longer than the segment never moves, and never produces NaN
    long_hold = [kf(0, 0, hold_sec=10.0), kf(1, 90)]
    assert evaluate_camera_path(long_hold, 0.99, 1.0, "catmull_rom", False).yaw_deg == 0.0


def test_easing_curves() -> None:
    def mid(easing: str, t: float = 0.25) -> float:
        k = [kf(0, 0, easing=easing), kf(1, 100)]
        return evaluate_camera_path(k, t, 1.0, "linear", False).yaw_deg

    assert mid("linear") == pytest.approx(25.0)
    assert mid("ease_in") == pytest.approx(100 * 0.25**3)
    assert mid("ease_out") == pytest.approx(100 * (1 - 0.75**3))
    assert mid("ease_in_out") == pytest.approx(100 * 4 * 0.25**3)
    assert mid("ease_in_out", 0.75) == pytest.approx(100 * (1 - ((-2 * 0.75 + 2) ** 3) / 2))
    assert mid("spline") == pytest.approx(25.0)  # no holds -> identity
    held = [kf(0, 0), kf(1, 100, hold_sec=0.2)]
    assert evaluate_camera_path(held, 0.25, 1.0, "linear", False).yaw_deg == pytest.approx(
        100 * 4 * 0.25**3
    )  # a hold on either end switches spline to ease_in_out


def test_catmull_rom_passes_keyframes_and_is_continuous() -> None:
    kfs = [
        kf(0, 0, pitch_deg=0, distance=2.0, fov_deg=40),
        kf(1, 90, pitch_deg=30, distance=3.0, fov_deg=60),
        kf(2, 180, pitch_deg=-10, distance=2.5, fov_deg=50),
        kf(3, 270, pitch_deg=20, distance=4.0, fov_deg=45),
    ]
    for loop in (False, True):
        dur = 4.0
        for k in kfs:
            pose = evaluate_camera_path(kfs, k.time_sec, dur, "catmull_rom", loop)
            assert pose.yaw_deg == pytest.approx(k.yaw_deg % 360, abs=1e-9)
            assert pose.pitch_deg == pytest.approx(k.pitch_deg, abs=1e-9)
            assert pose.distance == pytest.approx(k.distance, abs=1e-9)
        # C0: tiny time steps move the pose a tiny amount, including across keyframes and the loop seam
        prev = evaluate_camera_path(kfs, 0.0, dur, "catmull_rom", loop)
        n = 800
        for i in range(1, n + 1):
            pose = evaluate_camera_path(kfs, dur * i / n - (1e-9 if i == n else 0.0), dur, "catmull_rom", loop)
            dyaw = abs(angle_delta(prev.yaw_deg, pose.yaw_deg))
            assert dyaw < 3.0 and abs(pose.pitch_deg - prev.pitch_deg) < 2.0
            prev = pose
        # endpoint bounds hold everywhere even where the spline overshoots
        for i in range(0, n + 1):
            pose = evaluate_camera_path(kfs, dur * i / n, dur, "catmull_rom", loop)
            assert -89.5 <= pose.pitch_deg <= 89.5 and 0.3 <= pose.distance <= 20.0
            assert 10.0 <= pose.fov_deg <= 110.0 and 0.0 <= pose.yaw_deg < 360.0


def test_looping_spline_is_seamless_at_the_seam() -> None:
    kfs = [kf(0, 0), kf(1, 120), kf(2, 240)]
    first = evaluate_camera_path(kfs, 0.0, 3.0, "catmull_rom", True)
    end = evaluate_camera_path(kfs, 3.0, 3.0, "catmull_rom", True)
    assert first.yaw_deg == pytest.approx(0.0)
    assert end.yaw_deg == pytest.approx(0.0, abs=1e-9) or end.yaw_deg == pytest.approx(360.0)
    # constant angular velocity across the closing segment (equal spacing -> cyclic spline is linear in yaw)
    before = evaluate_camera_path(kfs, 2.99, 3.0, "catmull_rom", True).yaw_deg
    after = evaluate_camera_path(kfs, 0.01, 3.0, "catmull_rom", True).yaw_deg
    assert angle_delta(before, after) == pytest.approx(2.4, abs=0.05)  # 0.02 s * 120 deg/s


def test_sample_camera_path_counts_and_times() -> None:
    kfs = [kf(0, 0), kf(2, 90)]
    frames = sample_camera_path(kfs, 2.0, 10, "linear", loop=False)
    assert len(frames) == 20
    assert set(frames[0]) == {"yaw_deg", "pitch_deg", "distance", "fov_deg"}
    assert frames[0]["yaw_deg"] == 0.0 and frames[-1]["yaw_deg"] == pytest.approx(90.0)  # includes endpoint
    looped = sample_camera_path([kf(0, 0), kf(1, 120), kf(2, 240)], 3.0, 4, "linear", loop=True)
    assert len(looped) == 12
    assert looped[1]["yaw_deg"] == pytest.approx(30.0)  # t = 1/12 * 3 = 0.25 s -> 30 deg
    assert looped[-1]["yaw_deg"] == pytest.approx(330.0)  # last frame stops one step before the seam
    assert len(sample_camera_path(kfs, 0.2, 1, "linear", loop=False)) == 2  # min 2 frames
    assert len(sample_camera_path([], 1.0, 5)) == 5  # empty path -> default pose frames


# --------------------------------------------------------------------------------------
# SplatUploadStore
# --------------------------------------------------------------------------------------


def _tiny_cloud(n: int = 12) -> GaussianCloud:
    torch.manual_seed(0)
    return GaussianCloud(
        xyz=torch.randn((n, 3)) * 0.2,
        log_scale=torch.full((n, 3), -3.0),
        quat=torch.nn.functional.normalize(torch.randn((n, 4)), dim=-1),
        logit_opacity=torch.randn((n,)) + 2.0,
        sh_dc=torch.randn((n, 1, 3)),
        sh_rest=torch.randn((n, 15, 3)),
        sh_degree=3,
    )


def _ply_bytes(tmp_path: Path, coord: str = "colmap") -> bytes:
    p = tmp_path / "t.ply"
    save_ply(p, _tiny_cloud(), coord_system=coord)
    return p.read_bytes()


def test_checker_tensor_matches_rust_and_preview() -> None:
    t = video_render._checker_tensor(33, 17, torch.device("cpu"))
    assert t.shape == (17, 33, 3)
    assert t[0, 0, 0].item() == pytest.approx(0.18)
    assert t[0, 16, 0].item() == pytest.approx(0.25)
    assert t[0, 32, 0].item() == pytest.approx(0.18)
    assert t[16, 0, 0].item() == pytest.approx(0.25)
    assert t[16, 16, 0].item() == pytest.approx(0.18)


def test_ffmpeg_args_match_native_renderer(tmp_path: Path) -> None:
    def args(fmt: str, quality: str) -> list[str]:
        s = video_render.RenderSettings(width=64, height=64, fps=10, duration_sec=1.0, format=fmt, quality=quality)
        return video_render._ffmpeg_args(Path("/ffmpeg"), s, tmp_path / f"o.{fmt}")

    for quality, crf in (("fast", "24"), ("standard", "18"), ("high", "13")):
        a = args("mp4", quality)
        assert a[a.index("-crf") + 1] == crf
    for quality, crf in (("fast", "34"), ("standard", "26"), ("high", "18")):
        a = args("webm", quality)
        assert a[a.index("-crf") + 1] == crf
    gif = args("gif", "standard")
    assert "palettegen=max_colors=256:stats_mode=diff" in gif[gif.index("-vf") + 1]
    assert gif[gif.index("-vf") + 1].endswith("paletteuse=dither=bayer:bayer_scale=3")


def test_remove_partial_outputs_cleans_stale_tmp(tmp_path: Path) -> None:
    from types import SimpleNamespace

    out = tmp_path / "video.mp4"
    out.write_bytes(b"x")
    stale = tmp_path / ".video.tmp.mp4"
    stale.write_bytes(b"x")
    spec = tmp_path / "render_spec.json"
    spec.write_text("{}")
    video_render._remove_partial_outputs(SimpleNamespace(output_path=out, out_dir=tmp_path))  # type: ignore[arg-type]
    assert not out.exists() and not stale.exists() and spec.exists()


def test_splat_store_roundtrip_and_validation(tmp_path: Path) -> None:
    store = SplatUploadStore(tmp_path)
    data = _ply_bytes(tmp_path)
    info = store.save_bytes(data, "../../evil/model.ply")
    assert len(info.splat_id) == 32
    assert info.filename == "model.ply"  # path components stripped
    assert info.size_bytes == len(data)
    assert info.path == tmp_path / "splats" / f"{info.splat_id}.ply"
    assert info.path.read_bytes() == data
    got = store.get(info.splat_id)
    assert got is not None and got.filename == "model.ply" and got.size_bytes == len(data)

    crlf = b"ply\r\nformat ascii 1.0\nend_header\n"
    assert store.save_bytes(crlf, None).filename == "splat.ply"

    for bad in (b"", b"PLY\nend_header\n", b"hello", b"ply\nformat ascii 1.0\ncomment no end\n" + b"x" * 100):
        with pytest.raises(ValueError):
            store.save_bytes(bad, "x.ply")
    n_before = len(list((tmp_path / "splats").iterdir()))
    with pytest.raises(ValueError):
        store.save_bytes(b"nope", "x.ply")
    assert len(list((tmp_path / "splats").iterdir())) == n_before  # nothing left behind


def test_splat_store_rejects_traversal_and_oversize(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    store = SplatUploadStore(tmp_path)
    (tmp_path / "secret.ply").write_bytes(b"ply\nend_header\n")
    for evil in ("../secret", "..%2Fsecret", "0" * 31, "0" * 33, "G" * 32, "", "../" + "0" * 29):
        assert store.get(evil) is None
    assert store.get("0" * 32) is None
    monkeypatch.setattr(video_render, "MAX_SPLAT_BYTES", 64)
    with pytest.raises(SplatTooLargeError):
        store.save_bytes(b"ply\nend_header\n" + b"0" * 100, "big.ply")


# --------------------------------------------------------------------------------------
# API
# --------------------------------------------------------------------------------------

FAKE_RENDER_BINARY = """\
#!{python}
import json, os, sys, threading, time

def emit(**ev):
    print(json.dumps(ev), flush=True)

if sys.argv[1:] == ["probe"]:
    emit(ok=True, adapter="Fake GPU", backend="Metal")
    sys.exit(0)

assert sys.argv[1] == "render-video" and sys.argv[2] == "--spec"
spec = json.load(open(sys.argv[3]))
total = len(spec["frames"])
sleep = float(os.environ.get("FAKE_FRAME_SLEEP", "0"))
cancelled = threading.Event()

def read_stdin():
    for line in sys.stdin:
        if line.strip() == "cancel":
            cancelled.set()
            return
threading.Thread(target=read_stdin, daemon=True).start()

emit(event="init", adapter="Fake GPU", backend="Metal", total_frames=total)
for i in range(total):
    if cancelled.is_set():
        emit(event="cancelled", frame=i)
        sys.exit(0)
    time.sleep(sleep)
    if (i + 1) % spec["progress_every"] == 0 or i + 1 == total:
        emit(event="progress", frame=i + 1, total_frames=total)
open(spec["output_path"], "wb").write(b"FAKE-" + spec["format"].encode())
emit(event="done", frames=total, elapsed_ms=1.0)
"""

PATH = [
    {"time_sec": 0.0, "yaw_deg": 0.0},
    {"time_sec": 1.0, "yaw_deg": 120.0},
    {"time_sec": 2.0, "yaw_deg": 240.0},
]


@pytest.fixture(autouse=True)
def _isolate(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv(native_trainer.NATIVE_BIN_ENV, raising=False)
    monkeypatch.setattr(native_trainer, "DEFAULT_NATIVE_BIN", tmp_path / "no-such-binary")
    native_trainer.clear_probe_cache()


@pytest.fixture()
def demo_root(tmp_path: Path) -> Path:
    root = tmp_path / "demo"
    out = root / "out" / "fruits_3view"
    out.mkdir(parents=True)
    save_ply(out / "scene.ply", _tiny_cloud(), coord_system="colmap")
    (out / "cameras.json").write_text(json.dumps({"ply_coord_system": "colmap"}), encoding="utf-8")
    return root


@pytest.fixture()
def fake_render_bin(tmp_path: Path) -> Path:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    body = FAKE_RENDER_BINARY.format(python=sys.executable)
    if sys.platform == "win32":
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
def client(tmp_path: Path, demo_root: Path):
    with TestClient(create_app(storage_dir=tmp_path / "studio", demo_dir=demo_root)) as c:
        yield c


@pytest.fixture()
def native_client(tmp_path: Path, demo_root: Path, fake_render_bin: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(video_render, "find_ffmpeg", lambda: Path(sys.executable))  # only passed through
    app = create_app(storage_dir=tmp_path / "studio_native", demo_dir=demo_root, native_bin=fake_render_bin)
    with TestClient(app) as c:
        yield c


def _body(**overrides: Any) -> dict[str, Any]:
    settings = {"width": 320, "height": 180, "fps": 10, "duration_sec": 2.0, "format": "mp4"}
    settings.update(overrides.pop("settings", {}))
    body = {"source": {"kind": "demo"}, "keyframes": PATH, "settings": settings}
    body.update(overrides)
    return body


def _wait(client: TestClient, render_id: str, wanted: set[str], timeout: float = 120.0) -> dict[str, Any]:
    deadline = time.time() + timeout
    st: dict[str, Any] = {}
    while time.time() < deadline:
        st = client.get(f"/api/render/jobs/{render_id}").json()
        if st["status"] in wanted:
            return st
        time.sleep(0.05)
    raise AssertionError(f"render {render_id} stuck: {st}")


def _parse_sse(text: str) -> list[tuple[str, dict[str, Any]]]:
    events = []
    for block in text.split("\n\n"):
        lines = [ln for ln in block.split("\n") if ln and not ln.startswith(":")]
        if lines:
            ev = next(ln[7:] for ln in lines if ln.startswith("event: "))
            data = next(ln[6:] for ln in lines if ln.startswith("data: "))
            events.append((ev, json.loads(data)))
    return events


def test_health_reports_ffmpeg(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    assert isinstance(client.get("/api/health").json()["ffmpeg_available"], bool)
    monkeypatch.setattr(video_render, "find_ffmpeg", lambda: None)
    assert client.get("/api/health").json()["ffmpeg_available"] is False


def test_find_ffmpeg_prefers_path(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    fake = tmp_path / "ffmpeg"
    fake.write_text("#!/bin/sh\n", encoding="utf-8")
    fake.chmod(0o755)
    monkeypatch.setattr(video_render.shutil, "which", lambda _n: str(fake))
    assert video_render.find_ffmpeg() == fake


def test_splat_upload_endpoint(client: TestClient, tmp_path: Path) -> None:
    data = _ply_bytes(tmp_path)
    r = client.post("/api/splats", files={"file": ("my scene.ply", data, "application/octet-stream")})
    assert r.status_code == 200, r.text
    info = r.json()
    assert info["filename"] == "my scene.ply" and info["size_bytes"] == len(data)
    assert len(info["splat_id"]) == 32
    bad = client.post("/api/splats", files={"file": ("x.ply", b"not a ply", "application/octet-stream")})
    assert bad.status_code == 400


def test_native_render_job_sse_replay_and_video(native_client: TestClient, tmp_path: Path) -> None:
    r = native_client.post("/api/render/jobs", json=_body())
    assert r.status_code == 202, r.text
    render_id = r.json()["render_id"]
    assert r.json()["total_frames"] == 20
    st = _wait(native_client, render_id, {"done", "error", "cancelled"})
    assert st["status"] == "done", st
    assert st["engine"] == "brush" and st["adapter"] == "Fake GPU"
    assert st["frame"] == st["total_frames"] == 20 and st["progress"] == 1.0
    assert st["video_url"] == f"/api/render/jobs/{render_id}/video"

    spec = json.loads((tmp_path / "studio_native" / "renders" / render_id / "render_spec.json").read_text())
    assert len(spec["frames"]) == 20 and spec["progress_every"] == 5
    assert (spec["width"], spec["height"], spec["fps"], spec["format"]) == (320, 180, 10, "mp4")
    assert spec["ply_coord"] == "colmap" and spec["bg_checker"] is False and spec["bg_color"] == [0, 0, 0]
    assert spec["ffmpeg_bin"] and Path(spec["output_path"]).name == "video.mp4"
    assert set(spec["frames"][0]) == {"yaw_deg", "pitch_deg", "distance", "fov_deg"}

    with native_client.stream("GET", f"/api/render/jobs/{render_id}/events") as resp:
        assert resp.headers["content-type"].startswith("text/event-stream")
        events = _parse_sse("".join(resp.iter_text()))
    assert [e for e, _ in events] == ["progress", "done"]  # replay of current state, then terminal
    assert events[-1][1]["status"] == "done" and events[-1][1]["frame"] == 20

    vid = native_client.get(f"/api/render/jobs/{render_id}/video")
    assert vid.status_code == 200 and vid.content == b"FAKE-mp4"
    assert vid.headers["content-type"] == "video/mp4"
    assert "attachment" not in vid.headers.get("content-disposition", "")
    dl = native_client.get(f"/api/render/jobs/{render_id}/video?download=true")
    assert dl.headers["content-disposition"].startswith("attachment")
    assert render_id in dl.headers["content-disposition"] and ".mp4" in dl.headers["content-disposition"]


def test_native_render_checker_background_and_formats(native_client: TestClient, tmp_path: Path) -> None:
    ids = {}
    for fmt, media in (("webm", "video/webm"), ("gif", "image/gif")):
        r = native_client.post(
            "/api/render/jobs",
            json=_body(settings={"format": fmt, "bg_color": "checker", "device": "brush"}),
        )
        assert r.status_code == 202, r.text
        ids[fmt] = r.json()["render_id"]
        assert _wait(native_client, ids[fmt], {"done", "error"})["status"] == "done"
        assert native_client.get(f"/api/render/jobs/{ids[fmt]}/video").headers["content-type"] == media
    spec = json.loads((tmp_path / "studio_native" / "renders" / ids["gif"] / "render_spec.json").read_text())
    assert spec["bg_checker"] is True and spec["bg_color"] == [0.0, 0.0, 0.0]


def test_native_render_cancel(native_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("FAKE_FRAME_SLEEP", "0.05")
    r = native_client.post("/api/render/jobs", json=_body(settings={"duration_sec": 10.0}))  # 100 frames, 5 s
    render_id = r.json()["render_id"]
    deadline = time.time() + 30
    while native_client.get(f"/api/render/jobs/{render_id}").json()["frame"] < 5 and time.time() < deadline:
        time.sleep(0.05)
    c = native_client.post(f"/api/render/jobs/{render_id}/cancel")
    assert c.status_code == 200 and c.json()["status"] == "cancelling"
    st = _wait(native_client, render_id, {"cancelled", "done", "error"}, timeout=30)
    assert st["status"] == "cancelled", st
    assert native_client.get(f"/api/render/jobs/{render_id}/video").status_code == 404
    with native_client.stream("GET", f"/api/render/jobs/{render_id}/events") as resp:
        assert [e for e, _ in _parse_sse("".join(resp.iter_text()))][-1] == "cancelled"


def test_native_render_error_is_reported(native_client: TestClient, tmp_path: Path, demo_root: Path) -> None:
    app = native_client.app
    bin_path = Path(app.state.render_manager.native_bin)
    script_path = bin_path.with_suffix(".py") if bin_path.suffix.lower() == ".cmd" else bin_path
    script_path.write_text(
        script_path.read_text(encoding="utf-8").replace(
            'assert sys.argv[1] == "render-video"',
            'if sys.argv[1] == "render-video":\n    emit(event="error", message="boom")\n    sys.exit(3)\nassert sys.argv[1] == "render-video"',
        ),
        encoding="utf-8",
    )
    native_trainer.clear_probe_cache()
    r = native_client.post("/api/render/jobs", json=_body())
    assert r.status_code == 202, r.text
    st = _wait(native_client, r.json()["render_id"], {"error", "done"})
    assert st["status"] == "error" and "boom" in st["error"]


@pytest.mark.parametrize("use_ffmpeg", [True, False], ids=["ffmpeg", "pillow"])
def test_torch_fallback_gif_end_to_end(
    client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_ffmpeg: bool
) -> None:
    if use_ffmpeg:
        if video_render.find_ffmpeg() is None:
            pytest.skip("ffmpeg not installed")
    else:
        monkeypatch.setattr(video_render, "find_ffmpeg", lambda: None)
    up = client.post(
        "/api/splats", files={"file": ("tiny.ply", _ply_bytes(tmp_path), "application/octet-stream")}
    ).json()
    body = _body(
        source={"kind": "upload", "splat_id": up["splat_id"], "coord": "colmap"},
        settings={
            "width": 64, "height": 64, "fps": 4, "duration_sec": 1.0, "format": "gif",
            "device": "cpu", "bg_color": "checker",
        },
    )  # fmt: skip
    r = client.post("/api/render/jobs", json=body)
    assert r.status_code == 202, r.text
    render_id = r.json()["render_id"]
    st = _wait(client, render_id, {"done", "error", "cancelled"})
    assert st["status"] == "done", st
    assert st["engine"] == "torch" and st["frame"] == 4
    vid = client.get(f"/api/render/jobs/{render_id}/video")
    assert vid.headers["content-type"] == "image/gif"
    gif = Image.open(io.BytesIO(vid.content))
    assert gif.format == "GIF" and gif.size == (64, 64) and getattr(gif, "n_frames", 1) == 4
    # the splats are really rendered: frames are not just the flat checker
    gif.seek(0)
    assert len(np.unique(np.asarray(gif.convert("RGB")).reshape(-1, 3), axis=0)) > 2


def test_torch_fallback_mp4_with_real_ffmpeg(client: TestClient, tmp_path: Path) -> None:
    ffmpeg = video_render.find_ffmpeg()
    if ffmpeg is None:
        pytest.skip("ffmpeg not installed")
    enc = __import__("subprocess").run([str(ffmpeg), "-hide_banner", "-encoders"], capture_output=True, text=True)
    if "libx264" not in enc.stdout:
        pytest.skip("ffmpeg lacks libx264")
    up = client.post(
        "/api/splats", files={"file": ("tiny.ply", _ply_bytes(tmp_path), "application/octet-stream")}
    ).json()
    body = _body(
        source={"kind": "upload", "splat_id": up["splat_id"]},
        settings={"width": 96, "height": 64, "fps": 4, "duration_sec": 1.0, "device": "cpu", "bg_color": "#203040"},
    )
    st = _wait(client, client.post("/api/render/jobs", json=body).json()["render_id"], {"done", "error"})
    assert st["status"] == "done", st
    data = client.get(st["video_url"]).content
    assert data[4:8] == b"ftyp" and st["size_bytes"] == len(data)


def test_torch_fallback_cancel(client: TestClient, tmp_path: Path) -> None:
    up = client.post(
        "/api/splats", files={"file": ("tiny.ply", _ply_bytes(tmp_path), "application/octet-stream")}
    ).json()
    body = _body(
        source={"kind": "upload", "splat_id": up["splat_id"]},
        settings={"width": 256, "height": 256, "fps": 30, "duration_sec": 60.0, "format": "gif", "device": "cpu"},
    )
    render_id = client.post("/api/render/jobs", json=body).json()["render_id"]
    deadline = time.time() + 60
    while client.get(f"/api/render/jobs/{render_id}").json()["frame"] < 1 and time.time() < deadline:
        time.sleep(0.05)
    assert client.post(f"/api/render/jobs/{render_id}/cancel").status_code == 200
    assert _wait(client, render_id, {"cancelled", "done", "error"}, timeout=60)["status"] == "cancelled"


def test_bad_requests(client: TestClient, tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def post(**kw: Any) -> Any:
        return client.post("/api/render/jobs", json=_body(**kw))

    assert post(settings={"width": 321}).status_code == 422  # odd size with mp4
    assert post(settings={"width": 321, "format": "gif", "device": "cpu"}).status_code == 202  # gif may be odd
    assert post(settings={"width": 32}).status_code == 422
    assert post(settings={"height": 5000}).status_code == 422
    assert post(settings={"fps": 0}).status_code == 422
    assert post(settings={"fps": 121}).status_code == 422
    assert post(settings={"duration_sec": 0.1}).status_code == 422
    assert post(settings={"duration_sec": 120.5}).status_code == 422
    too_many = post(settings={"duration_sec": 100.0, "fps": 60, "format": "gif", "device": "cpu"})
    assert too_many.status_code == 422 and "3600" in too_many.text
    assert post(settings={"format": "avi"}).status_code == 422
    assert post(settings={"bg_color": "chartreuse"}).status_code == 422
    assert post(keyframes=[]).status_code == 422
    assert post(keyframes=[{"time_sec": 0, "yaw_deg": 0, "pitch_deg": 90}]).status_code == 422
    assert post(keyframes=[{"time_sec": 0, "yaw_deg": 0, "distance": 0.1}]).status_code == 422
    assert post(keyframes=[{"time_sec": 0, "yaw_deg": 0, "fov_deg": 120}]).status_code == 422
    assert post(keyframes=[{"time_sec": -1, "yaw_deg": 0}]).status_code == 422
    assert post(keyframes=[{"time_sec": 0, "yaw_deg": 0, "easing": "bounce"}]).status_code == 422
    assert post(interpolation="bezier").status_code == 422

    assert post(source={"kind": "job", "job_id": "../../etc"}).status_code == 400
    assert post(source={"kind": "job", "job_id": "0" * 12, "filename": "../scene.ply"}).status_code == 400
    assert post(source={"kind": "job", "job_id": "0" * 12, "filename": "cameras.json"}).status_code == 400
    assert post(source={"kind": "job", "job_id": "0" * 12}).status_code == 404
    assert post(source={"kind": "upload", "splat_id": "nope"}).status_code == 400
    assert post(source={"kind": "upload", "splat_id": "0" * 32}).status_code == 404
    assert post(source={"kind": "bogus"}).status_code == 422

    assert post(settings={"device": "brush"}).status_code == 503  # no native binary
    monkeypatch.setattr(video_render, "find_ffmpeg", lambda: None)
    nf = post(settings={"device": "cpu"})
    assert nf.status_code == 503 and "ffmpeg" in nf.text  # mp4 needs ffmpeg
    assert post(settings={"device": "cpu", "format": "gif"}).status_code == 202  # Pillow GIF still works

    for path in ("", "/events", "/video"):
        assert client.get(f"/api/render/jobs/{'0' * 12}{path}").status_code == 404
    assert client.post(f"/api/render/jobs/{'0' * 12}/cancel").status_code == 404
    assert client.get("/api/render/jobs/..%2F..%2Fx/video").status_code == 404


def test_job_source_resolves_training_artifact(client: TestClient, tmp_path: Path) -> None:
    job_id = "abcdef012345"
    job_dir = tmp_path / "studio" / "jobs" / job_id
    job_dir.mkdir(parents=True)
    save_ply(job_dir / "scene.ply", _tiny_cloud(), coord_system="colmap")
    body = _body(
        source={"kind": "job", "job_id": job_id},
        settings={"width": 64, "height": 64, "fps": 2, "duration_sec": 1.0, "format": "gif", "device": "cpu"},
    )
    r = client.post("/api/render/jobs", json=body)
    assert r.status_code == 202, r.text
    assert _wait(client, r.json()["render_id"], {"done", "error"})["status"] == "done"
