"""Configuration schema, defaults, and YAML/JSON loading for multiview-splat."""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Literal

import yaml

NAMED_COLORS: dict[str, tuple[float, float, float]] = {
    "black": (0.0, 0.0, 0.0),
    "white": (1.0, 1.0, 1.0),
    "grey": (0.4666667, 0.4666667, 0.4666667),
    "gray": (0.4666667, 0.4666667, 0.4666667),
}


@dataclass
class ViewConfig:
    """Single target image and optional pose/mask overrides."""

    image: str
    name: str | None = None
    mask: str | None = None
    yaw_deg: float | None = None
    pitch_deg: float | None = None
    distance: float | None = None
    fov_deg: float | None = None
    weight: float = 1.0


@dataclass
class CameraConfig:
    """Camera rig geometry around the scene origin."""

    preset: Literal["azimuth", "orthogonal", "sweetspot", "custom"] = "azimuth"
    distance: float = 2.4
    fov_deg: float = 48.0
    pitch_deg: float = 0.0
    yaw_offset_deg: float = 0.0
    near: float = 0.1
    far: float = 20.0


@dataclass
class IngestConfig:
    """Image loading, matting, cropping, and aspect-preserving alignment."""

    align_mode: Literal["height", "max_dim", "none"] = "height"
    padding_frac: float = 0.10
    alpha_threshold: float = 0.5
    bg_key_threshold: float | None = None


@dataclass
class InitConfig:
    """3D Visual-Hull ray marching and depth-dispersed initialization."""

    num_splats: int = 8000
    style: Literal["staggered", "shell", "hybrid"] = "staggered"
    depth_spread: float = 0.92
    ray_depth_samples: int = 96
    hull_radius: float = 1.35
    hull_margin_px: float = 1.0
    min_views_hit: int | None = None
    sh_degree: int = 3
    sh_init_ridge: float = 1e-2
    initial_opacity: float = 0.78
    scale_factor: float = 1.15


@dataclass
class StageConfig:
    """Single coarse-to-fine optimization stage."""

    resolution: int
    steps: int


@dataclass
class OptimizeConfig:
    """Training schedule, learning rates, and regularization weights."""

    stages: list[StageConfig] = field(
        default_factory=lambda: [StageConfig(128, 250), StageConfig(256, 350)]
    )
    bg_mode: Literal["any", "fixed"] = "any"
    bg_color: tuple[float, float, float] = (0.0, 0.0, 0.0)
    lr_xyz: float = 0.0022
    lr_scale: float = 0.008
    lr_rot: float = 0.005
    lr_opacity: float = 0.045
    lr_sh_dc: float = 0.012
    lr_sh_rest: float = 0.005
    w_l1: float = 0.8
    w_ssim: float = 0.2
    w_alpha_fg: float = 1.0
    w_alpha_bg: float = 3.5
    w_scale_reg: float = 3.0
    max_scale: float = 0.038
    min_scale: float = 0.003
    max_anisotropy: float = 2.6
    w_sh_reg: float = 0.0015
    w_mid_bounds: float = 0.05
    w_opacity_crisp: float = 0.004
    w_depth_anchor: float = 0.025
    prune_every: int = 150
    prune_opacity_thresh: float = 0.02
    log_every: int = 50
    seed: int = 42
    device: str = "auto"


@dataclass
class ExportConfig:
    """PLY export and rendered visual verification settings."""

    ply_coord_system: Literal["colmap", "yup"] = "colmap"
    preview_resolution: int = 384
    preview_bg: Literal["checker", "black", "grey", "white"] = "checker"
    turntable_frames: int = 24
    turntable_fps: int = 8


@dataclass
class PipelineConfig:
    """Complete end-to-end configuration."""

    views: list[ViewConfig]
    camera: CameraConfig = field(default_factory=CameraConfig)
    ingest: IngestConfig = field(default_factory=IngestConfig)
    init: InitConfig = field(default_factory=InitConfig)
    optimize: OptimizeConfig = field(default_factory=OptimizeConfig)
    export: ExportConfig = field(default_factory=ExportConfig)


def parse_color(val: Any) -> tuple[float, float, float]:
    """Parse an RGB color from a named string, hex string, or 3-element sequence."""
    if isinstance(val, str):
        key = val.strip().lower()
        if key in NAMED_COLORS:
            return NAMED_COLORS[key]
        if key.startswith("#") and len(key) == 7:
            r = int(key[1:3], 16) / 255.0
            g = int(key[3:5], 16) / 255.0
            b = int(key[5:7], 16) / 255.0
            return (r, g, b)
        raise ValueError(f"Unsupported color string: {val!r}")
    if isinstance(val, (list, tuple)) and len(val) == 3:
        rgb = tuple(float(c) for c in val)
        if any(c > 1.0 for c in rgb):
            rgb = tuple(c / 255.0 for c in rgb)  # type: ignore[assignment]
        return (rgb[0], rgb[1], rgb[2])
    raise ValueError(f"Expected 3-tuple or color name, got {val!r}")


def _resolve_path(path_str: str, base_dir: Path | None) -> str:
    p = Path(path_str)
    if not p.is_absolute() and base_dir is not None:
        return str((base_dir / p).resolve())
    return str(p)


def parse_config_dict(raw: dict[str, Any], base_dir: Path | None = None) -> PipelineConfig:
    """Build and validate PipelineConfig from a raw mapping."""
    if "views" not in raw or not isinstance(raw["views"], list) or len(raw["views"]) == 0:
        raise ValueError("Config must define a non-empty 'views' list.")

    views: list[ViewConfig] = []
    for i, v in enumerate(raw["views"]):
        if isinstance(v, str):
            v_dict: dict[str, Any] = {"image": v}
        elif isinstance(v, dict):
            v_dict = dict(v)
        else:
            raise ValueError(f"views[{i}] must be a path string or mapping.")
        if "image" not in v_dict:
            raise ValueError(f"views[{i}] is missing required field 'image'.")
        v_dict["image"] = _resolve_path(str(v_dict["image"]), base_dir)
        if v_dict.get("mask"):
            v_dict["mask"] = _resolve_path(str(v_dict["mask"]), base_dir)
        if not v_dict.get("name"):
            v_dict["name"] = Path(v_dict["image"]).stem
        views.append(ViewConfig(**v_dict))

    camera = CameraConfig(**raw.get("camera", {}))
    ingest = IngestConfig(**raw.get("ingest", {}))
    init = InitConfig(**raw.get("init", {}))

    opt_raw = dict(raw.get("optimize", {}))
    if "stages" in opt_raw:
        opt_raw["stages"] = [
            StageConfig(**s) if isinstance(s, dict) else s for s in opt_raw["stages"]
        ]
    if "bg_color" in opt_raw:
        opt_raw["bg_color"] = parse_color(opt_raw["bg_color"])
    optimize = OptimizeConfig(**opt_raw)

    export = ExportConfig(**raw.get("export", {}))
    cfg = PipelineConfig(
        views=views,
        camera=camera,
        ingest=ingest,
        init=init,
        optimize=optimize,
        export=export,
    )
    validate_config(cfg)
    return cfg


def validate_config(cfg: PipelineConfig) -> None:
    """Check numeric ranges and mode compatibility."""
    n_views = len(cfg.views)
    if n_views < 1:
        raise ValueError("At least 1 view is required.")
    if cfg.camera.preset == "sweetspot" and n_views != 1:
        raise ValueError("camera.preset='sweetspot' expects exactly 1 view.")
    if cfg.camera.preset in ("azimuth", "orthogonal") and n_views < 2:
        raise ValueError(f"camera.preset={cfg.camera.preset!r} requires at least 2 views.")
    if cfg.camera.preset == "orthogonal" and n_views not in (2, 3):
        raise ValueError("camera.preset='orthogonal' supports 2 or 3 views.")
    if cfg.camera.preset == "custom":
        for i, v in enumerate(cfg.views):
            if v.yaw_deg is None or v.pitch_deg is None:
                raise ValueError(
                    f"views[{i}] must specify yaw_deg and pitch_deg for preset='custom'."
                )
    if not (0 <= cfg.init.sh_degree <= 3):
        raise ValueError(f"init.sh_degree must be in 0..3, got {cfg.init.sh_degree}.")
    if cfg.init.num_splats < 16:
        raise ValueError("init.num_splats must be >= 16.")
    if not (0.0 <= cfg.init.depth_spread <= 1.0):
        raise ValueError("init.depth_spread must be in [0, 1].")
    if cfg.init.min_views_hit is not None and not (1 <= cfg.init.min_views_hit <= n_views):
        raise ValueError(f"init.min_views_hit must be in 1..{n_views}.")
    if not cfg.optimize.stages:
        raise ValueError("optimize.stages must not be empty.")
    for s in cfg.optimize.stages:
        if s.resolution < 16 or s.steps < 1:
            raise ValueError(f"Invalid stage {s}; resolution >= 16 and steps >= 1 required.")


def load_config(path: str | Path) -> PipelineConfig:
    """Load YAML or JSON configuration file."""
    cfg_path = Path(path).resolve()
    text = cfg_path.read_text(encoding="utf-8")
    if cfg_path.suffix.lower() == ".json":
        raw = json.loads(text)
    else:
        raw = yaml.safe_load(text)
    if not isinstance(raw, dict):
        raise ValueError(f"Config file {cfg_path} must deserialize to a mapping.")
    return parse_config_dict(raw, base_dir=cfg_path.parent)


def config_to_dict(cfg: PipelineConfig) -> dict[str, Any]:
    """Serialize PipelineConfig into JSON-compatible nested dicts."""
    return asdict(cfg)
