"""Load the PLYs written by `cargo test --release --test fruits` with Python's
`ply_io.read_ply` and check that the yup and colmap exports describe the same
cloud, and that `save_ply` reproduces the Rust bytes.

    uv run python brush-wasm/tests/scripts/check_rust_ply.py
"""

from __future__ import annotations

import tempfile
from pathlib import Path

import torch

from multiview_splat.ply_io import inspect_ply, read_ply, save_ply

OUT = Path(__file__).resolve().parents[2] / "target" / "test-out"


def main() -> None:
    yup_path, colmap_path = OUT / "fruits_fast_yup.ply", OUT / "fruits_fast_colmap.ply"
    a = read_ply(yup_path, coord_system="yup")
    b = read_ply(colmap_path, coord_system="colmap")
    for field in ("xyz", "log_scale", "quat", "logit_opacity", "sh_dc", "sh_rest"):
        d = float((getattr(a, field) - getattr(b, field)).abs().max())
        print(f"{field:14s} max |yup - colmap| = {d:.2e}")
        assert d < 1e-5, field
    assert torch.isfinite(a.xyz).all()
    with tempfile.TemporaryDirectory() as tmp:
        for coord, path in (("yup", yup_path), ("colmap", colmap_path)):
            again = save_ply(Path(tmp) / f"{coord}.ply", a, coord_system=coord).read_bytes()
            same = again == path.read_bytes()
            print(f"save_ply({coord}) reproduces Rust bytes: {same}")
            assert same, coord
    print(inspect_ply(yup_path))


if __name__ == "__main__":
    main()
