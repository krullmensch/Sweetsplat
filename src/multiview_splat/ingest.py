"""Image ingestion, alpha matting, tight cropping, and aspect-preserving alignment."""

from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

from .config import IngestConfig, ViewConfig

_heif_lock = threading.Lock()
_heif_registered: bool | None = None


def ensure_heif_registered() -> bool:
    """Register the HEIC/HEIF opener with Pillow once (idempotent); False if pillow-heif is unavailable."""
    global _heif_registered
    if _heif_registered is not None:
        return _heif_registered
    with _heif_lock:
        if _heif_registered is None:
            try:
                import pillow_heif

                pillow_heif.register_heif_opener()
                _heif_registered = True
            except Exception:  # missing wheel / broken libheif: HEIC just stays unsupported
                _heif_registered = False
    return _heif_registered


def exif_orientation(img: Image.Image) -> int:
    """EXIF orientation tag (1 when absent or unreadable)."""
    try:
        return int(img.getexif().get(274, 1) or 1)
    except Exception:
        return 1


def open_upright(path: Path | str) -> Image.Image:
    """Open any supported image (incl. HEIC/MPO) with EXIF orientation applied; the result is fully loaded."""
    ensure_heif_registered()
    with Image.open(path) as raw:
        upright = ImageOps.exif_transpose(raw)
        upright.load()
        return upright


@dataclass
class TargetViewData:
    """Normalized RGBA target view at a specific training/preview resolution."""

    name: str
    rgba: np.ndarray  # float32 (H, W, 4) in [0, 1]
    rgb: np.ndarray  # float32 (H, W, 3) in [0, 1]
    alpha: np.ndarray  # float32 (H, W) in [0, 1]
    orig_size: tuple[int, int]  # (W, H)
    crop_bbox: tuple[int, int, int, int]  # (x0, y0, x1, y1)


def _resize_float_channel(arr: np.ndarray, size: tuple[int, int]) -> np.ndarray:
    """Resize a 2D float32 array cleanly with Pillow Lanczos in mode 'F'."""
    img = Image.fromarray(arr.astype(np.float32, copy=False), mode="F")
    resized = img.resize(size, Image.Resampling.LANCZOS)
    return np.asarray(resized, dtype=np.float32)


def _resize_premultiplied_rgba(rgba: np.ndarray, target_wh: tuple[int, int]) -> np.ndarray:
    """Resize RGBA in premultiplied space to prevent dark/white edge halos."""
    alpha = np.clip(rgba[..., 3], 0.0, 1.0)
    premul = rgba[..., :3] * alpha[..., None]

    out_a = np.clip(_resize_float_channel(alpha, target_wh), 0.0, 1.0)
    out_rgb = np.zeros((target_wh[1], target_wh[0], 3), dtype=np.float32)
    for c in range(3):
        ch = np.clip(_resize_float_channel(premul[..., c], target_wh), 0.0, 1.0)
        out_rgb[..., c] = ch

    valid = out_a > 1e-3
    safe_a = np.maximum(out_a[..., None], 1e-4)
    unpremul = np.where(valid[..., None], np.clip(out_rgb / safe_a, 0.0, 1.0), 0.0)
    return np.concatenate([unpremul, out_a[..., None]], axis=-1).astype(np.float32)


def _load_single_rgba(view: ViewConfig, ingest_cfg: IngestConfig) -> np.ndarray:
    img_path = Path(view.image)
    if not img_path.exists():
        raise FileNotFoundError(f"View image not found: {img_path}")
    pil = open_upright(img_path).convert("RGBA")
    arr = np.asarray(pil, dtype=np.float32) / 255.0

    if view.mask is not None:
        mask_path = Path(view.mask)
        if not mask_path.exists():
            raise FileNotFoundError(f"Mask image not found: {mask_path}")
        m_img = open_upright(mask_path).convert("L")
        if m_img.size != pil.size:
            m_img = m_img.resize(pil.size, Image.Resampling.BILINEAR)
        arr[..., 3] = np.asarray(m_img, dtype=np.float32) / 255.0
    elif ingest_cfg.bg_key_threshold is not None and float(arr[..., 3].min()) > 0.98:
        # Optional chroma/corner-color keying when opaque photos are supplied.
        corners = np.stack([arr[0, 0, :3], arr[0, -1, :3], arr[-1, 0, :3], arr[-1, -1, :3]])
        bg_est = np.median(corners, axis=0)
        dist = np.linalg.norm(arr[..., :3] - bg_est[None, None, :], axis=-1)
        thr = float(ingest_cfg.bg_key_threshold)
        soft = np.clip((dist - 0.85 * thr) / max(0.30 * thr, 1e-4), 0.0, 1.0)
        arr[..., 3] = soft.astype(np.float32)

    # Zero RGB strictly outside alpha support so premultiply/sampling never picks up hidden junk.
    arr[..., :3] = np.where(arr[..., 3:4] > 1e-3, arr[..., :3], 0.0)
    return arr


def _tight_alpha_bbox(alpha: np.ndarray, min_alpha: float = 0.05) -> tuple[int, int, int, int]:
    ys, xs = np.where(alpha >= min_alpha)
    if len(xs) == 0:
        raise ValueError("Foreground alpha mask is empty; nothing to reconstruct.")
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    return (x0, y0, x1, y1)


def load_and_prepare_views(
    views: list[ViewConfig],
    ingest_cfg: IngestConfig,
    resolution: int,
) -> list[TargetViewData]:
    """Load all view images, crop to alpha bbox, and place cleanly onto square canvases."""
    raw_list: list[tuple[ViewConfig, np.ndarray, tuple[int, int], tuple[int, int, int, int]]] = []
    cropped_sizes: list[tuple[int, int]] = []

    for idx, view in enumerate(views):
        rgba = _load_single_rgba(view, ingest_cfg)
        h_orig, w_orig = rgba.shape[:2]
        if ingest_cfg.align_mode == "none":
            bbox = (0, 0, w_orig, h_orig)
        else:
            bbox = _tight_alpha_bbox(rgba[..., 3])
        x0, y0, x1, y1 = bbox
        crop = rgba[y0:y1, x0:x1]
        raw_list.append((view, crop, (w_orig, h_orig), bbox))
        cropped_sizes.append((x1 - x0, y1 - y0))

    usable = max(8.0, resolution * (1.0 - 2.0 * ingest_cfg.padding_frac))
    max_aspect = max(1.0, max(w / max(h, 1) for w, h in cropped_sizes))

    prepared: list[TargetViewData] = []
    for idx, ((view, crop, orig_size, bbox), (cw, ch)) in enumerate(zip(raw_list, cropped_sizes)):
        if ingest_cfg.align_mode == "height":
            # Isotropic scaling so every motif shares identical vertical span while preserving true aspect.
            target_h = usable / max_aspect
            scale = target_h / max(ch, 1)
        elif ingest_cfg.align_mode == "max_dim":
            scale = usable / max(cw, ch, 1)
        else:
            scale = min(usable / max(cw, 1), usable / max(ch, 1))

        nw = max(1, min(resolution, int(round(cw * scale))))
        nh = max(1, min(resolution, int(round(ch * scale))))
        resized = _resize_premultiplied_rgba(crop, (nw, nh))

        canvas = np.zeros((resolution, resolution, 4), dtype=np.float32)
        ox = (resolution - nw) // 2
        oy = (resolution - nh) // 2
        canvas[oy : oy + nh, ox : ox + nw] = resized

        name = view.name or f"view_{idx}"
        prepared.append(
            TargetViewData(
                name=name,
                rgba=canvas,
                rgb=canvas[..., :3].copy(),
                alpha=canvas[..., 3].copy(),
                orig_size=orig_size,
                crop_bbox=bbox,
            )
        )

    return prepared
