//! Types shared with JavaScript. Field names mirror
//! `web/src/lib/wasm/protocol.ts` exactly (camelCase via serde).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

/// One stage of the coarse-to-fine schedule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct StageSpec {
    pub resolution: u32,
    pub steps: u32,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Style {
    Staggered,
    Hybrid,
    Shell,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum BgMode {
    Any,
    Fixed,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum PlyCoord {
    Yup,
    Colmap,
}

/// `TrainSettings` from protocol.ts. All fields required.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainSettings {
    pub stages: Vec<StageSpec>,
    pub num_splats: u32,
    pub sh_degree: u32,
    pub style: Style,
    pub depth_spread: f32,
    pub bg_mode: BgMode,
    pub bg_color: [f32; 3],
    /// `None` = auto: 0.12 if any view has no alpha channel, else disabled.
    pub bg_key_threshold: Option<f32>,
    pub seed: u64,
    pub preview_resolution: u32,
}

impl TrainSettings {
    /// Settings of the `fast` quality preset with `DEFAULT_SETTINGS`.
    pub fn fast() -> Self {
        Self {
            stages: vec![
                StageSpec {
                    resolution: 96,
                    steps: 60,
                },
                StageSpec {
                    resolution: 160,
                    steps: 80,
                },
            ],
            num_splats: 3000,
            sh_degree: 3,
            style: Style::Staggered,
            depth_spread: 0.92,
            bg_mode: BgMode::Any,
            bg_color: [0.0; 3],
            bg_key_threshold: None,
            seed: 42,
            preview_resolution: 256,
        }
    }

    /// Range checks mirroring `config.validate_config` and the server's limits.
    pub fn validate(&self, n_views: usize) -> Result<(), String> {
        if n_views == 0 {
            return Err("At least 1 view is required.".into());
        }
        if self.stages.is_empty() {
            return Err("stages must not be empty.".into());
        }
        for s in &self.stages {
            if s.resolution < 16 || s.steps < 1 {
                return Err(format!(
                    "Invalid stage {s:?}; resolution >= 16 and steps >= 1 required."
                ));
            }
            if s.resolution > 4096 {
                return Err(format!("Stage resolution {} is too large.", s.resolution));
            }
        }
        if !(16..=100_000).contains(&self.num_splats) {
            return Err(format!("numSplats must be in 16..100000, got {}.", self.num_splats));
        }
        if self.sh_degree > 3 {
            return Err(format!("shDegree must be in 0..3, got {}.", self.sh_degree));
        }
        if !self.depth_spread.is_finite() || !(0.0..=1.0).contains(&self.depth_spread) {
            return Err("depthSpread must be in [0, 1].".into());
        }
        if !self.bg_color.iter().all(|c| c.is_finite()) {
            return Err("bgColor channels must be finite.".into());
        }
        if let Some(t) = self.bg_key_threshold
            && (!t.is_finite() || !(0.0..=2.0).contains(&t))
        {
            return Err("bgKeyThreshold must be in [0, 2].".into());
        }
        Ok(())
    }
}

/// One target view as handed over by the worker (straight RGBA8).
#[derive(Debug, Clone)]
pub struct ViewInput {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
    pub has_alpha: bool,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub distance: f32,
    pub fov_deg: f32,
    pub weight: f32,
}

impl ViewInput {
    /// Finite, in-range orbit pose and weight (would otherwise panic or
    /// produce NaN cameras downstream).
    pub fn validate(&self) -> Result<(), String> {
        let ok = self.yaw_deg.is_finite()
            && self.pitch_deg.is_finite()
            && self.distance.is_finite()
            && self.distance > 0.1
            && self.fov_deg.is_finite()
            && self.fov_deg > 1.0
            && self.fov_deg < 170.0
            && self.weight.is_finite()
            && self.weight > 0.0;
        if ok {
            Ok(())
        } else {
            Err(format!(
                "View {:?}: invalid pose (yaw/pitch finite, distance > 0.1, fov in (1, 170), weight > 0 required).",
                self.name
            ))
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct DeviceInfo {
    pub adapter: String,
    pub backend: String,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct TrainPlan {
    pub stages: Vec<StageSpec>,
    pub total_steps: u32,
    pub num_splats: u32,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct StepReport {
    pub global_step: u32,
    pub total_steps: u32,
    pub stage_index: u32,
    pub num_stages: u32,
    pub stage_step: u32,
    pub stage_steps: u32,
    pub resolution: u32,
    pub loss: f32,
    pub loss_parts: BTreeMap<String, f32>,
    pub num_splats: u32,
    pub stage_finished: bool,
    pub done: bool,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct PerViewMetric {
    pub name: String,
    pub psnr: Option<f32>,
    pub ssim: Option<f32>,
    pub mask_iou: Option<f32>,
    pub bg_leak: Option<f32>,
}

#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Metrics {
    pub per_view: Vec<PerViewMetric>,
    pub num_splats: u32,
    pub elapsed_ms: f64,
    /// Cross-talk matrix (renders at sweet spots and in-between angles vs.
    /// every input image). `None` when it could not be computed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub crosstalk: Option<CrossTalk>,
    /// Sweet-spot width per input view (yaw sweep). `None` when not computed.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub sweet_spots: Option<Vec<SweetSpot>>,
}

/// How far the camera can yaw away from an input's sweet spot before the
/// image stops being recognisable (structure visibility below
/// `metrics::SWEET_SPOT_THRESHOLD`).
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct SweetSpot {
    pub name: String,
    pub yaw_deg: f32,
    /// False when the image has too little interior texture to score, or its
    /// sweet-spot render barely beats an unrelated image; all widths are then `None`.
    pub reliable: bool,
    /// Sweep offsets (degrees), applied to each side.
    pub offsets_deg: Vec<f32>,
    /// Own-image visibility at `yaw - offset` (1 = as at the sweet spot,
    /// 0 = like an unrelated input).
    pub visibility_minus: Vec<f32>,
    /// Own-image visibility at `yaw + offset`.
    pub visibility_plus: Vec<f32>,
    /// Offset where visibility drops below the threshold; `None` = not within the sweep.
    pub half_width_minus_deg: Option<f32>,
    pub half_width_plus_deg: Option<f32>,
    /// Total angular width (both sides); `None` if either side is open.
    /// Jumps between runs when the curve plateaus near the threshold.
    pub width_deg: Option<f32>,
    /// Area under both visibility curves (degrees): width of an equivalent
    /// hard cut-off. More stable than `width_deg`; bounded by the sweep.
    pub effective_width_deg: Option<f32>,
    /// Per-side parts of `effective_width_deg`.
    pub effective_half_width_minus_deg: Option<f32>,
    pub effective_half_width_plus_deg: Option<f32>,
}

/// Where a cross-talk row was rendered from.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "camelCase")]
pub enum CrossTalkKind {
    /// Exactly at an input view's camera.
    Sweet,
    /// Halfway along the arc between two neighbouring input views.
    Mid,
}

/// One rendered camera of the cross-talk matrix.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CrossTalkRow {
    /// View name for sweet rows, `"A|B"` for the midpoint between A and B.
    pub label: String,
    pub kind: CrossTalkKind,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    /// Raw `metrics::structure_score` of this render against each input image
    /// (`columns` order), in [0, 1].
    pub score: Vec<f32>,
    /// `score` rescaled per column: 0 = as similar as an unrelated input image
    /// is, 1 = as similar as that image's own sweet-spot render. Can leave [0, 1].
    pub visibility: Vec<f32>,
}

/// How strongly each input image shows up from each rendered camera.
#[derive(Debug, Clone, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct CrossTalk {
    /// Input view names (matrix columns).
    pub columns: Vec<String>,
    pub rows: Vec<CrossTalkRow>,
    /// Per column: mean structure score of the other input images against
    /// this one — the "unrelated" floor of `visibility`.
    pub floor_score: Vec<f32>,
    /// Per column: whether the input has enough interior texture to score
    /// (`metrics::StructureTarget::usable`). Unusable columns read ~0 always.
    pub usable: Vec<bool>,
    /// Largest `visibility` at any in-between angle over usable columns.
    /// Indicative only: the score finds interior structure even when shifted,
    /// foreshortened or mirrored and ignores colour/silhouette, but on the
    /// fruits demo unrelated cells scatter by about ±0.2, and it ignores
    /// amplitude (a faint ghost scores like a solid one).
    pub max_leak_mid: Option<f32>,
}

/// RGBA8 image, straight alpha.
#[derive(Debug, Clone)]
pub struct RenderedImage {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}
