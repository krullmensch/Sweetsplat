//! The trainer (port of `optimize.py`): coarse-to-fine multi-view optimisation
//! on Brush's differentiable rasterizer with every loss term and regulariser of
//! the Python pipeline, pruning, per-stage Adam, plus PLY export, preview
//! renders and evaluation.
//!
//! Parameters live on the plain (non-autodiff) device between steps as Brush's
//! packed tensors: `transforms [N, 10]` = means(3) + quat wxyz(4) + log
//! scales(3), `sh [N, M, 3]`, `opac [N]` (logits). Each step lifts them onto
//! the autodiff device, renders every view, sums all losses, backprops once
//! and applies Adam on the plain device.

use std::collections::BTreeMap;

use brush_loss::{ImageLossConfig, image_loss};
use brush_render::camera::Camera;
use brush_render::gaussian_splats::{Splats, TextureMode, render_splats};
use burn::module::{Param, ParamId};
use burn::tensor::{Device, Int, Tensor, TensorData, activation::relu, activation::sigmoid, s};

use crate::cameras::OrbitCamera;
use crate::cloud::HostCloud;
use crate::ingest::{self, CroppedView, TargetView};
use crate::metrics;
use crate::ply;
use crate::rng::Rng;
use crate::sh::{eval_bases, num_bases};
use crate::types::{
    BgMode, CrossTalkKind, Metrics, PlyCoord, RenderedImage, StepReport, TrainPlan, TrainSettings,
    ViewInput,
};
use crate::visual_hull::{self, InitConfig, InitStats};

/// `OptimizeConfig` defaults from `config.py` (stages / bg / seed come from settings).
#[derive(Debug, Clone)]
pub struct OptimizeConfig {
    pub lr_xyz: f32,
    pub lr_scale: f32,
    pub lr_rot: f32,
    pub lr_opacity: f32,
    pub lr_sh_dc: f32,
    pub lr_sh_rest: f32,
    pub w_l1: f32,
    pub w_ssim: f32,
    pub w_alpha_fg: f32,
    pub w_alpha_bg: f32,
    pub w_scale_reg: f32,
    pub max_scale: f32,
    pub min_scale: f32,
    pub max_anisotropy: f32,
    pub w_sh_reg: f32,
    pub w_mid_bounds: f32,
    pub w_opacity_crisp: f32,
    pub w_depth_anchor: f32,
    pub prune_every: u32,
    pub prune_opacity_thresh: f32,
}

impl Default for OptimizeConfig {
    fn default() -> Self {
        Self {
            lr_xyz: 0.0022,
            lr_scale: 0.008,
            lr_rot: 0.005,
            lr_opacity: 0.045,
            lr_sh_dc: 0.012,
            lr_sh_rest: 0.005,
            w_l1: 0.8,
            w_ssim: 0.2,
            w_alpha_fg: 1.0,
            w_alpha_bg: 3.5,
            w_scale_reg: 3.0,
            max_scale: 0.038,
            min_scale: 0.003,
            max_anisotropy: 2.6,
            w_sh_reg: 0.0015,
            w_mid_bounds: 0.05,
            w_opacity_crisp: 0.004,
            w_depth_anchor: 0.025,
            prune_every: 150,
            prune_opacity_thresh: 0.02,
        }
    }
}

/// Names of the reported loss parts, in the order they are packed for readback.
const PART_NAMES: [&str; 9] = [
    "l1",
    "ssim",
    "alphaFg",
    "alphaBg",
    "scaleReg",
    "shReg",
    "midBounds",
    "opacityCrisp",
    "depthAnchor",
];

/// Wall-clock milliseconds (monotonic natively, `Date.now()` in the browser).
pub fn now_ms() -> f64 {
    #[cfg(target_family = "wasm")]
    {
        js_sys::Date::now()
    }
    #[cfg(not(target_family = "wasm"))]
    {
        use std::sync::OnceLock;
        static START: OnceLock<std::time::Instant> = OnceLock::new();
        START.get_or_init(std::time::Instant::now).elapsed().as_secs_f64() * 1000.0
    }
}

/// One target view of the current stage, uploaded to the GPU.
struct GpuTarget {
    camera: Camera,
    /// `[H, W, 3]` premultiplied target colour `rgb * a` (plain device).
    gt_premul: Tensor<3>,
    /// `[H, W, 1]` `1 - a` (plain device), to composite the target over a bg.
    gt_inv_alpha: Tensor<3>,
    /// `[H, W, 1]` target alpha (autodiff device, constant).
    alpha: Tensor<3>,
    /// `[H, W, 1]` per-pixel weights of the fg / bg alpha terms, already
    /// divided by `H * W` so a plain sum gives Python's masked mean.
    w_fg: Tensor<3>,
    w_bg: Tensor<3>,
    /// Normalised view weight.
    w_norm: f32,
}

/// Adam moments of one parameter tensor.
struct Moments<const D: usize> {
    m: Tensor<D>,
    v: Tensor<D>,
}

/// Adam state (`torch.optim.Adam(eps=1e-15)`, one per-element LR tensor per
/// packed parameter instead of torch's parameter groups — equivalent because
/// Adam is elementwise).
struct AdamState {
    step: i32,
    transforms: Option<Moments<2>>,
    sh: Option<Moments<3>>,
    opac: Option<Moments<1>>,
}

impl AdamState {
    fn new() -> Self {
        Self {
            step: 0,
            transforms: None,
            sh: None,
            opac: None,
        }
    }
}

const BETA1: f32 = 0.9;
const BETA2: f32 = 0.999;
const EPS: f32 = 1e-15;

/// One Adam update; `lr` broadcasts against `param`.
fn adam_update<const D: usize>(
    param: Tensor<D>,
    grad: Tensor<D>,
    lr: Tensor<D>,
    state: &mut Option<Moments<D>>,
    step: i32,
) -> Tensor<D> {
    let g2 = grad.clone().powi_scalar(2);
    let (m, v) = match state.take() {
        Some(st) => (
            st.m * BETA1 + grad * (1.0 - BETA1),
            st.v * BETA2 + g2 * (1.0 - BETA2),
        ),
        None => (grad * (1.0 - BETA1), g2 * (1.0 - BETA2)),
    };
    let bc1 = 1.0 - BETA1.powi(step);
    let bc2_sqrt = (1.0 - BETA2.powi(step)).sqrt();
    let denom = (v.clone().sqrt() / bc2_sqrt).add_scalar(EPS);
    let update = (m.clone() / bc1) / denom * lr;
    *state = Some(Moments { m, v });
    param - update
}

fn make_splats(transforms: Tensor<2>, sh: Tensor<3>, opac: Tensor<1>) -> Splats {
    Splats {
        transforms: Param::initialized(ParamId::new(), transforms),
        sh_coeffs: Param::initialized(ParamId::new(), sh),
        raw_opacities: Param::initialized(ParamId::new(), opac),
        render_mip: false,
        min_scale: None,
    }
}

/// GPU -> host readback. Errors (e.g. a lost device) are returned rather than
/// panicking, because a panic inside a wasm future never settles its promise.
async fn read_f32<const D: usize>(t: Tensor<D>) -> Result<Vec<f32>, String> {
    t.into_data_async()
        .await
        .map_err(|e| format!("GPU readback failed: {e:?}"))?
        .try_to_vec::<f32>()
        .map_err(|e| format!("GPU readback failed: {e:?}"))
}

/// Python's `tgt_comp = rgb * a + bg * (1 - a)`, quantised and packed into
/// brush-loss's opaque `[r g b 255]` u8 layout (as i32, like Brush does).
///
/// Compositing happens here rather than via `ImageLossConfig::composite_bg`:
/// brush-loss reads out-of-image GT texels as `a = 0`, so its in-kernel
/// composite puts `bg` into the SSIM zero padding while `pred` pads with 0,
/// which biases SSIM along the image border. Packing an opaque composite
/// keeps both paddings at zero, as in Python's `F.conv2d(padding=5)`.
fn packed_composite(target: &GpuTarget, bg: glam::Vec3) -> Tensor<2, Int> {
    let device = target.gt_premul.device();
    let [h, w, _] = target.gt_premul.dims();
    let bg = Tensor::<1>::from_floats([bg.x, bg.y, bg.z], &device).reshape([1, 1, 3]);
    let comp = target.gt_premul.clone() + target.gt_inv_alpha.clone() * bg;
    let q = comp.clamp(0.0, 1.0).mul_scalar(255.0).round().int();
    let channel = |c: usize| q.clone().slice(s![.., .., c..c + 1]);
    // r | g << 8 | b << 16 | 255 << 24, in wrapping i32 arithmetic.
    (channel(0) + channel(1).mul_scalar(256) + channel(2).mul_scalar(65536))
        .add_scalar(-16_777_216)
        .reshape([h, w])
}

/// `_sample_intermediate_dirs`: unit view directions at least 22° away from
/// every target camera, used to keep SH colours bounded between views.
fn sample_intermediate_dirs(cams: &[OrbitCamera], n_dirs: usize, rng: &mut Rng) -> Vec<[f32; 3]> {
    let cam_dirs: Vec<[f64; 3]> = cams
        .iter()
        .map(|c| {
            let n = (c.eye[0].powi(2) + c.eye[1].powi(2) + c.eye[2].powi(2)).sqrt().max(1e-6);
            [-c.eye[0] / n, -c.eye[1] / n, -c.eye[2] / n]
        })
        .collect();
    let cos_lim = 22f64.to_radians().cos();
    let mut picked = Vec::new();
    for _ in 0..n_dirs * 6 {
        let yaw = rng.uniform_range(0.0, 2.0 * std::f64::consts::PI);
        let pitch = rng.uniform_range(-0.45, 0.45);
        let ray = [
            -(pitch.cos() * yaw.sin()),
            -pitch.sin(),
            -(pitch.cos() * yaw.cos()),
        ];
        let max_dot = cam_dirs
            .iter()
            .map(|d| d[0] * ray[0] + d[1] * ray[1] + d[2] * ray[2])
            .fold(f64::NEG_INFINITY, f64::max);
        if max_dot < cos_lim {
            picked.push([ray[0] as f32, ray[1] as f32, ray[2] as f32]);
            if picked.len() >= n_dirs {
                break;
            }
        }
    }
    if picked.is_empty() {
        picked.push([0.0, 1.0, 0.0]);
    }
    picked
}

/// Pose of a view as given by the worker.
#[derive(Debug, Clone)]
struct ViewPose {
    name: String,
    yaw_deg: f64,
    pitch_deg: f64,
    distance: f64,
    fov_deg: f64,
    weight: f64,
}

impl ViewPose {
    fn camera(&self, res: u32) -> OrbitCamera {
        OrbitCamera::new(
            &self.name,
            self.yaw_deg,
            self.pitch_deg,
            self.distance,
            self.fov_deg,
            res,
            res,
            self.weight,
        )
    }
}

/// Cameras of the cross-talk matrix: every input view (sweet spot) plus the
/// midpoint of each arc between yaw-neighbouring views (wrapping at 360°, so
/// two views give two midpoints, one per arc). Pitch, distance and FOV are
/// averaged between the two neighbours. Arcs under 1° are skipped.
fn crosstalk_poses(poses: &[ViewPose]) -> Vec<(ViewPose, CrossTalkKind)> {
    let mut out: Vec<(ViewPose, CrossTalkKind)> =
        poses.iter().map(|p| (p.clone(), CrossTalkKind::Sweet)).collect();
    let mut order: Vec<usize> = (0..poses.len()).collect();
    let norm = |y: f64| y.rem_euclid(360.0);
    order.sort_by(|&a, &b| norm(poses[a].yaw_deg).total_cmp(&norm(poses[b].yaw_deg)));
    for (k, &a) in order.iter().enumerate() {
        let b = order[(k + 1) % order.len()];
        let (pa, pb) = (&poses[a], &poses[b]);
        let mut arc = norm(pb.yaw_deg) - norm(pa.yaw_deg);
        if k + 1 == order.len() {
            arc += 360.0; // closing arc from the largest yaw back to the smallest
        }
        if arc < 1.0 {
            continue;
        }
        let mid = ViewPose {
            name: format!("{}|{}", pa.name, pb.name),
            yaw_deg: norm(norm(pa.yaw_deg) + arc / 2.0),
            pitch_deg: (pa.pitch_deg + pb.pitch_deg) / 2.0,
            distance: (pa.distance + pb.distance) / 2.0,
            fov_deg: (pa.fov_deg + pb.fov_deg) / 2.0,
            weight: 0.0,
        };
        out.push((mid, CrossTalkKind::Mid));
    }
    out
}

pub struct Trainer {
    device: Device,
    ad_device: Device,
    settings: TrainSettings,
    cfg: OptimizeConfig,
    hull_radius: f32,
    poses: Vec<ViewPose>,
    /// CPU canvases per stage resolution (index = stage index).
    stage_views: Vec<Vec<TargetView>>,
    pub init_stats: InitStats,

    transforms: Tensor<2>,
    sh: Tensor<3>,
    opac: Tensor<1>,
    anchor: Tensor<2>,
    num_splats: usize,

    adam: AdamState,
    rng: Rng,
    stage_idx: usize,
    stage_step: u32,
    global_step: u32,
    stage_started: bool,
    targets: Vec<GpuTarget>,
    mid_dirs: Vec<[f32; 3]>,
    lr_mul: f32,
    /// Per-stage learning-rate tensors, built in `start_stage`.
    stage_lrs: Option<(Tensor<2>, Tensor<3>, Tensor<1>)>,
    last_loss: f32,
    last_parts: BTreeMap<String, f32>,
    /// Scalars of the last reported step, packed `[total, parts...]`, read
    /// back once per `step(n)` call.
    pending_parts: Option<Tensor<1>>,
    elapsed_ms: f64,
}

impl Trainer {
    /// Ingest, cameras, visual-hull init and SH LSQ init (`createTrainer`).
    pub async fn new(
        device: Device,
        views: &[ViewInput],
        settings: TrainSettings,
    ) -> Result<Self, String> {
        let t0 = now_ms();
        settings.validate(views.len())?;
        for v in views {
            v.validate()?;
        }
        let bg_key = ingest::resolve_bg_key(settings.bg_key_threshold, views);
        let crops: Vec<CroppedView> = views
            .iter()
            .map(|v| ingest::load_and_crop(v, bg_key))
            .collect::<Result<_, _>>()?;
        let poses: Vec<ViewPose> = views
            .iter()
            .map(|v| ViewPose {
                name: v.name.clone(),
                yaw_deg: v.yaw_deg as f64,
                pitch_deg: v.pitch_deg as f64,
                distance: v.distance as f64,
                fov_deg: v.fov_deg as f64,
                weight: v.weight as f64,
            })
            .collect();
        let stage_views: Vec<Vec<TargetView>> = settings
            .stages
            .iter()
            .map(|s| ingest::prepare_views(&crops, s.resolution as usize))
            .collect();

        // Visual hull + SH init at the highest stage resolution.
        let init_stage = (0..settings.stages.len())
            .max_by_key(|&i| settings.stages[i].resolution)
            .unwrap_or(0);
        let init_res = settings.stages[init_stage].resolution;
        let init_cams: Vec<OrbitCamera> = poses.iter().map(|p| p.camera(init_res)).collect();
        let init_cfg = InitConfig {
            num_splats: settings.num_splats as usize,
            style: settings.style,
            depth_spread: settings.depth_spread as f64,
            sh_degree: settings.sh_degree,
            ..Default::default()
        };
        let (cloud, init_stats) =
            visual_hull::initialize(&stage_views[init_stage], &init_cams, &init_cfg, settings.seed)?;

        let ad_device = device.clone().autodiff();
        let (transforms, sh, opac) = upload_packed(&device, &cloud);
        let mut trainer = Self {
            device: device.clone(),
            ad_device,
            cfg: OptimizeConfig::default(),
            hull_radius: init_cfg.hull_radius as f32,
            poses,
            stage_views,
            init_stats,
            transforms,
            sh,
            opac,
            anchor: Tensor::from_data(TensorData::new(cloud.xyz.clone(), [cloud.len(), 3]), &device),
            num_splats: cloud.len(),
            adam: AdamState::new(),
            rng: Rng::new(settings.seed ^ 0x5EED_0F_0B71),
            stage_idx: 0,
            stage_step: 0,
            global_step: 0,
            stage_started: false,
            targets: Vec::new(),
            mid_dirs: Vec::new(),
            lr_mul: 1.0,
            stage_lrs: None,
            last_loss: f32::NAN,
            last_parts: BTreeMap::new(),
            pending_parts: None,
            elapsed_ms: 0.0,
            settings,
        };
        trainer.elapsed_ms = now_ms() - t0;
        Ok(trainer)
    }

    /// Replace the GPU parameters with `cloud` (also resets the depth anchor).
    pub fn upload_cloud(&mut self, cloud: &HostCloud) {
        let n = cloud.len();
        let d = &self.device;
        (self.transforms, self.sh, self.opac) = upload_packed(d, cloud);
        self.anchor = Tensor::from_data(TensorData::new(cloud.xyz.clone(), [n, 3]), d);
        self.num_splats = n;
        self.adam = AdamState::new();
    }

    /// Current parameters as a host cloud (quats normalised, as exported).
    pub async fn download_cloud(&self) -> Result<HostCloud, String> {
        let t = read_f32(self.transforms.clone()).await?;
        let sh = read_f32(self.sh.clone()).await?;
        let op = read_f32(self.opac.clone()).await?;
        let n = op.len();
        let m = num_bases(self.settings.sh_degree);
        if t.len() != n * 10 || sh.len() != n * m * 3 {
            return Err(format!(
                "GPU readback size mismatch: transforms {} (expected {}), sh {} (expected {}).",
                t.len(),
                n * 10,
                sh.len(),
                n * m * 3
            ));
        }
        let mut cloud = HostCloud {
            sh_degree: self.settings.sh_degree,
            sh,
            logit_opacity: op,
            ..Default::default()
        };
        for row in t.chunks_exact(10).take(n) {
            cloud.xyz.extend_from_slice(&row[0..3]);
            let q = &row[3..7];
            let norm = q.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-12);
            cloud.quat.extend(q.iter().map(|v| v / norm));
            cloud.log_scale.extend_from_slice(&row[7..10]);
        }
        Ok(cloud)
    }

    pub fn plan(&self) -> TrainPlan {
        TrainPlan {
            stages: self.settings.stages.clone(),
            total_steps: self.total_steps(),
            num_splats: self.num_splats as u32,
        }
    }

    pub fn total_steps(&self) -> u32 {
        self.settings.stages.iter().map(|s| s.steps).sum()
    }

    pub fn num_splats(&self) -> usize {
        self.num_splats
    }

    pub fn view_names(&self) -> Vec<String> {
        self.poses.iter().map(|p| p.name.clone()).collect()
    }

    fn is_done(&self) -> bool {
        let last = self.settings.stages.len() - 1;
        self.stage_idx == last && self.stage_step >= self.settings.stages[last].steps
    }

    /// Upload the stage's targets and rebuild the optimiser (fresh moments).
    fn start_stage(&mut self, idx: usize) {
        let stage = self.settings.stages[idx];
        let res = stage.resolution as usize;
        let w_sum: f64 = self.poses.iter().map(|p| p.weight).sum();
        let w_sum = if w_sum == 0.0 { 1.0 } else { w_sum };
        let cams: Vec<OrbitCamera> = self.poses.iter().map(|p| p.camera(stage.resolution)).collect();
        let inv_px = 1.0 / (res * res) as f32;
        self.targets = self.stage_views[idx]
            .iter()
            .zip(&cams)
            .map(|(view, cam)| {
                let bg: Vec<f32> = view.alpha.iter().map(|&a| (a < 0.05) as u8 as f32).collect();
                let w_fg: Vec<f32> = bg.iter().map(|b| (1.0 - b) * self.cfg.w_alpha_fg * inv_px).collect();
                let w_bg: Vec<f32> = bg.iter().map(|b| b * self.cfg.w_alpha_bg * inv_px).collect();
                let ad = &self.ad_device;
                let premul: Vec<f32> = (0..res * res * 3).map(|k| view.rgb[k] * view.alpha[k / 3]).collect();
                let inv_a: Vec<f32> = view.alpha.iter().map(|a| 1.0 - a).collect();
                GpuTarget {
                    camera: cam.to_brush(),
                    gt_premul: Tensor::from_data(TensorData::new(premul, [res, res, 3]), &self.device),
                    gt_inv_alpha: Tensor::from_data(TensorData::new(inv_a, [res, res, 1]), &self.device),
                    alpha: Tensor::from_data(TensorData::new(view.alpha.clone(), [res, res, 1]), ad),
                    w_fg: Tensor::from_data(TensorData::new(w_fg, [res, res, 1]), ad),
                    w_bg: Tensor::from_data(TensorData::new(w_bg, [res, res, 1]), ad),
                    w_norm: (cam.weight / w_sum) as f32,
                }
            })
            .collect();
        self.lr_mul = if idx == 0 { 1.0 } else { 0.72 };
        self.stage_lrs = Some(self.learning_rates(num_bases(self.settings.sh_degree)));
        self.adam = AdamState::new();
        self.mid_dirs = sample_intermediate_dirs(&cams, 6, &mut self.rng);
        self.stage_idx = idx;
        self.stage_step = 0;
        self.stage_started = true;
    }

    /// Run up to `n` steps without crossing a stage boundary.
    pub async fn step(&mut self, n: u32) -> Result<StepReport, String> {
        let t0 = now_ms();
        if !self.stage_started {
            self.start_stage(0);
        } else if !self.is_done()
            && self.stage_step >= self.settings.stages[self.stage_idx].steps
        {
            self.start_stage(self.stage_idx + 1);
        }
        let stage_steps = self.settings.stages[self.stage_idx].steps;
        let todo = n.min(stage_steps - self.stage_step);
        for i in 0..todo {
            let report = i + 1 == todo;
            self.train_step(report).await?;
        }
        if todo > 0 {
            self.read_report_parts().await?;
        }
        self.elapsed_ms += now_ms() - t0;
        Ok(self.report(todo > 0))
    }

    /// Progress report; `stage_finished` is only set by the call that ran the
    /// stage's last step.
    fn report(&self, ran_steps: bool) -> StepReport {
        let stage = self.settings.stages[self.stage_idx];
        let last = self.stage_idx + 1 == self.settings.stages.len();
        let stage_done = self.stage_started && self.stage_step >= stage.steps;
        StepReport {
            global_step: self.global_step,
            total_steps: self.total_steps(),
            stage_index: self.stage_idx as u32,
            num_stages: self.settings.stages.len() as u32,
            stage_step: self.stage_step,
            stage_steps: stage.steps,
            resolution: stage.resolution,
            loss: self.last_loss,
            loss_parts: self.last_parts.clone(),
            num_splats: self.num_splats as u32,
            stage_finished: ran_steps && stage_done && !last,
            done: stage_done && last,
        }
    }
}

impl Trainer {
    /// One optimisation step over all views (`optimize_cloud` loop body).
    async fn train_step(&mut self, report: bool) -> Result<(), String> {
        self.global_step += 1;
        self.stage_step += 1;
        let cfg = self.cfg.clone();
        let stage = self.settings.stages[self.stage_idx];
        let res = stage.resolution;
        let n = self.num_splats;
        let m = num_bases(self.settings.sh_degree);
        let ad = self.ad_device.clone();

        let t_ad = Tensor::from_inner(self.transforms.clone()).require_grad();
        let sh_ad = Tensor::from_inner(self.sh.clone()).require_grad();
        let op_ad = Tensor::from_inner(self.opac.clone()).require_grad();

        // ---- Reconstruction: every view, its own background. ----
        let mut recon: Option<Tensor<1>> = None;
        let mut view_parts: Option<[Tensor<1>; 4]> = None; // l1, ssim, alphaFg, alphaBg
        for target in &self.targets {
            let bg = match self.settings.bg_mode {
                BgMode::Any => glam::vec3(
                    self.rng.uniform() as f32,
                    self.rng.uniform() as f32,
                    self.rng.uniform() as f32,
                ),
                BgMode::Fixed => glam::Vec3::from_array(self.settings.bg_color),
            };
            let splats = make_splats(t_ad.clone(), sh_ad.clone(), op_ad.clone());
            let out = brush_render::bwd::render_splats(splats, &target.camera, glam::uvec2(res, res), bg)
                .await;
            let img = out.img; // [H, W, 4], rgb composited over `bg`, alpha straight

            // w_l1 * L1 + w_ssim * (1 - SSIM); the constant w_ssim is added
            // to the reported loss only (no gradient).
            let gt = packed_composite(target, bg);
            let rgb_cfg = ImageLossConfig {
                l1_weight: cfg.w_l1,
                ssim_weight: -cfg.w_ssim,
                composite_bg: None,
                mask: false,
                alpha_weight: 0.0,
            };
            let rgb_loss = image_loss(img.clone(), gt.clone(), rgb_cfg);

            // Weighted fg / bg alpha L1 (bg = target alpha < 0.05).
            let err = (img.clone().slice(s![.., .., 3..4]) - target.alpha.clone()).abs();
            let a_fg = (err.clone() * target.w_fg.clone()).sum();
            let a_bg = (err * target.w_bg.clone()).sum();

            let view_loss = (rgb_loss.clone() + a_fg.clone() + a_bg.clone()) * target.w_norm;
            recon = Some(match recon {
                Some(r) => r + view_loss,
                None => view_loss,
            });

            if report {
                // Split L1 / SSIM for the progress report (forward only).
                let l1_cfg = ImageLossConfig {
                    ssim_weight: 0.0,
                    ..rgb_cfg
                };
                let l1 = image_loss(img.inner(), gt, l1_cfg);
                let ssim = rgb_loss.inner().add_scalar(cfg.w_ssim) - l1.clone();
                let w = target.w_norm;
                let new = [l1 * w, ssim * w, a_fg.inner() * w, a_bg.inner() * w];
                view_parts = Some(match view_parts {
                    Some(old) => {
                        let [a, b, c, d] = old;
                        let [e, f, g, h] = new;
                        [a + e, b + f, c + g, d + h]
                    }
                    None => new,
                });
            }
        }
        let recon = recon.expect("at least one view");

        // ---- Structural & SH regularisers. ----
        let min_log_s = cfg.min_scale.max(1e-5).ln();
        let max_log_s = cfg.max_scale.max(cfg.min_scale + 1e-4).ln();
        let max_aniso_log = cfg.max_anisotropy.max(1.01).ln();
        let ls = t_ad.clone().slice(s![.., 7..10]);
        let over = relu(ls.clone().sub_scalar(max_log_s)).powi_scalar(2).mean();
        let under = relu(ls.clone().neg().add_scalar(min_log_s)).powi_scalar(2).mean();
        let aniso = ls.clone().max_dim(1) - ls.min_dim(1);
        let aniso_over = relu(aniso.sub_scalar(max_aniso_log)).powi_scalar(2).mean();
        let loss_scale = (over + under + aniso_over * 0.5) * cfg.w_scale_reg;

        let zero = || Tensor::<1>::zeros([1], &ad);
        let loss_sh = if m > 1 {
            sh_ad.clone().slice(s![.., 1..m, ..]).powi_scalar(2).mean() * cfg.w_sh_reg
        } else {
            zero()
        };

        // Keep SH colours inside [0, 1] at an intermediate viewing direction.
        let loss_mid = if cfg.w_mid_bounds > 0.0 && n > 0 {
            let k = n.min(512);
            let idx: Vec<i32> = self.rng.choose_distinct(n, k).into_iter().map(|i| i as i32).collect();
            let idx = Tensor::<1, Int>::from_data(TensorData::new(idx, [k]), &ad);
            let dir = self.mid_dirs[self.rng.below(self.mid_dirs.len())];
            let basis: Vec<f32> = eval_bases(self.settings.sh_degree, dir)[..m].to_vec();
            let basis = Tensor::<3>::from_data(TensorData::new(basis, [1, m, 1]), &ad);
            let raw = (sh_ad.clone().select(0, idx) * basis).sum_dim(1).add_scalar(0.5);
            (relu(raw.clone().sub_scalar(1.0)).powi_scalar(2).mean()
                + relu(raw.neg()).powi_scalar(2).mean())
                * cfg.w_mid_bounds
        } else {
            zero()
        };

        // Crisp (binary) opacities.
        let sig = sigmoid(op_ad.clone());
        let loss_op = (sig.clone() * sig.neg().add_scalar(1.0)).mean() * cfg.w_opacity_crisp;

        // Depth anchor keeps the staggered cloud from collapsing.
        let anchor = Tensor::from_inner(self.anchor.clone());
        let loss_anchor = if cfg.w_depth_anchor > 0.0 {
            (t_ad.clone().slice(s![.., 0..3]) - anchor).powi_scalar(2).mean() * cfg.w_depth_anchor
        } else {
            zero()
        };

        let total = recon
            + loss_scale.clone()
            + loss_sh.clone()
            + loss_mid.clone()
            + loss_op.clone()
            + loss_anchor.clone();

        if report {
            let [l1, ssim, a_fg, a_bg] = view_parts.expect("parts");
            self.pending_parts = Some(Tensor::cat(
                vec![
                    total.clone().inner().add_scalar(cfg.w_ssim),
                    l1,
                    ssim,
                    a_fg,
                    a_bg,
                    loss_scale.inner(),
                    loss_sh.inner(),
                    loss_mid.inner(),
                    loss_op.inner(),
                    loss_anchor.inner(),
                ],
                0,
            ));
        }

        // ---- Backward, global grad-norm clip (5.0), Adam. ----
        let mut grads = total.backward();
        let g_t = t_ad.grad_remove(&mut grads).unwrap_or_else(|| self.transforms.zeros_like());
        let g_sh = sh_ad.grad_remove(&mut grads).unwrap_or_else(|| self.sh.zeros_like());
        let g_op = op_ad.grad_remove(&mut grads).unwrap_or_else(|| self.opac.zeros_like());
        let norm = (g_t.clone().powi_scalar(2).sum()
            + g_sh.clone().powi_scalar(2).sum()
            + g_op.clone().powi_scalar(2).sum())
        .sqrt();
        let coef = norm.add_scalar(1e-6).recip().mul_scalar(5.0).clamp_max(1.0);
        let g_t = g_t * coef.clone().reshape([1, 1]);
        let g_sh = g_sh * coef.clone().reshape([1, 1, 1]);
        let g_op = g_op * coef;

        let (lr_t, lr_sh, lr_op) = self
            .stage_lrs
            .clone()
            .ok_or("train_step called before start_stage")?;
        self.adam.step += 1;
        let step = self.adam.step;
        let transforms = adam_update(
            self.transforms.clone(),
            g_t,
            lr_t,
            &mut self.adam.transforms,
            step,
        );
        self.sh = adam_update(self.sh.clone(), g_sh, lr_sh, &mut self.adam.sh, step);
        self.opac = adam_update(self.opac.clone(), g_op, lr_op, &mut self.adam.opac, step);

        // Clamp log-scales, renormalise quaternions.
        let means = transforms.clone().slice(s![.., 0..3]);
        let q = transforms.clone().slice(s![.., 3..7]);
        let q = q.clone() / q.powi_scalar(2).sum_dim(1).sqrt().clamp_min(1e-12);
        let ls = transforms
            .slice(s![.., 7..10])
            .clamp(min_log_s - 0.5, max_log_s + 0.5);
        self.transforms = Tensor::cat(vec![means, q, ls], 1);

        // Periodic pruning of dead / far-outlier splats.
        let last_stage = self.stage_idx + 1 == self.settings.stages.len();
        let is_final_step = last_stage && self.stage_step == stage.steps;
        if cfg.prune_every > 0
            && self.global_step.is_multiple_of(cfg.prune_every)
            && !is_final_step
            && self.num_splats > 256
        {
            self.prune().await?;
        }
        Ok(())
    }

    /// Per-element learning rates (`_build_optimizer` groups x stage multiplier).
    fn learning_rates(&self, m: usize) -> (Tensor<2>, Tensor<3>, Tensor<1>) {
        let c = &self.cfg;
        let k = self.lr_mul;
        let (x, r, s) = (c.lr_xyz * k, c.lr_rot * k, c.lr_scale * k);
        let lr_t = Tensor::<1>::from_floats([x, x, x, r, r, r, r, s, s, s], &self.device).reshape([1, 10]);
        let sh: Vec<f32> = (0..m)
            .map(|i| if i == 0 { c.lr_sh_dc } else { c.lr_sh_rest } * k)
            .collect();
        let lr_sh = Tensor::<1>::from_floats(sh.as_slice(), &self.device).reshape([1, m, 1]);
        let lr_op = Tensor::<1>::from_floats([c.lr_opacity * k], &self.device);
        (lr_t, lr_sh, lr_op)
    }

    /// Drop splats with opacity < threshold or outside 1.6 x hull radius
    /// (and reset Adam, as Python rebuilds the optimiser).
    async fn prune(&mut self) -> Result<(), String> {
        let op = read_f32(sigmoid(self.opac.clone())).await?;
        let means = read_f32(self.transforms.clone().slice(s![.., 0..3])).await?;
        let max_r = 1.6 * self.hull_radius;
        let keep: Vec<i32> = (0..self.num_splats)
            .filter(|&i| {
                let p = &means[i * 3..i * 3 + 3];
                let r = (p[0] * p[0] + p[1] * p[1] + p[2] * p[2]).sqrt();
                op[i] >= self.cfg.prune_opacity_thresh && r <= max_r
            })
            .map(|i| i as i32)
            .collect();
        if keep.len() >= 128 && keep.len() < self.num_splats {
            let k = keep.len();
            let idx = Tensor::<1, Int>::from_data(TensorData::new(keep, [k]), &self.device);
            self.transforms = self.transforms.clone().select(0, idx.clone());
            self.sh = self.sh.clone().select(0, idx.clone());
            self.opac = self.opac.clone().select(0, idx.clone());
            self.anchor = self.anchor.clone().select(0, idx);
            self.num_splats = k;
            self.adam = AdamState::new();
        }
        Ok(())
    }

    async fn read_report_parts(&mut self) -> Result<(), String> {
        if let Some(parts) = self.pending_parts.take() {
            let v = read_f32(parts).await?;
            self.last_loss = v[0];
            self.last_parts = PART_NAMES
                .iter()
                .zip(&v[1..])
                .map(|(k, val)| (k.to_string(), *val))
                .collect();
        }
        Ok(())
    }

    /// Lower a test's pruning interval (the presets never reach 150 steps fast).
    pub fn set_prune_every(&mut self, every: u32) {
        self.cfg.prune_every = every;
    }

    /// Binary PLY of the current parameters (`ply_io.save_ply`).
    pub async fn export_ply(&self, coord: PlyCoord) -> Result<Vec<u8>, String> {
        Ok(ply::save_ply(&self.download_cloud().await?, coord))
    }

    /// Float `[size, size, 4]` render of a view's camera on a black background
    /// (rgb premultiplied, alpha straight).
    pub async fn render_raw(&self, index: usize, size: u32) -> Result<Vec<f32>, String> {
        if index >= self.poses.len() {
            return Err(format!("View index {index} out of range."));
        }
        self.render_pose(&self.poses[index], size).await
    }

    /// Float `[H, W, 4]` render (black background) with view `index`'s
    /// distance and FOV but the given yaw/pitch (diagnostics, sweet-spot sweeps).
    pub async fn render_orbit(&self, index: usize, yaw_deg: f64, pitch_deg: f64, size: u32) -> Result<Vec<f32>, String> {
        let base = self.poses.get(index).ok_or_else(|| format!("View index {index} out of range."))?;
        let pose = ViewPose { yaw_deg, pitch_deg, ..base.clone() };
        self.render_pose(&pose, size).await
    }

    /// Float `[H, W, 4]` render (black background) from an arbitrary pose.
    async fn render_pose(&self, pose: &ViewPose, size: u32) -> Result<Vec<f32>, String> {
        let cam = pose.camera(size).to_brush();
        let splats = make_splats(self.transforms.clone(), self.sh.clone(), self.opac.clone());
        let (img, _) = render_splats(
            splats,
            &cam,
            glam::uvec2(size, size),
            glam::Vec3::ZERO,
            None,
            TextureMode::Float,
        )
        .await;
        read_f32(img).await
    }

    /// RGBA8 render (straight alpha, transparent background) of view `index`.
    pub async fn render_view(&self, index: usize, size: u32) -> Result<RenderedImage, String> {
        if index >= self.poses.len() {
            return Err(format!("View index {index} out of range."));
        }
        if !(1..=4096).contains(&size) {
            return Err(format!("Render size {size} out of range."));
        }
        let px = self.render_raw(index, size).await?;
        let rgba = px
            .chunks_exact(4)
            .flat_map(|p| {
                let a = p[3];
                let un = |c: f32| if a > 1e-4 { c / a } else { 0.0 };
                [quantize(un(p[0])), quantize(un(p[1])), quantize(un(p[2])), quantize(a)]
            })
            .collect();
        Ok(RenderedImage {
            width: size,
            height: size,
            rgba,
        })
    }

    /// `evaluate_views` at the last stage's resolution, black background.
    pub async fn evaluate(&self) -> Result<Metrics, String> {
        let last = self.settings.stages.len() - 1;
        let res = self.settings.stages[last].resolution;
        let targets = &self.stage_views[last];
        let mut renders = Vec::new();
        for (pose, kind) in crosstalk_poses(&self.poses) {
            let pixels = self.render_pose(&pose, res).await?;
            renders.push(metrics::CrossTalkRender {
                label: pose.name.clone(),
                kind,
                yaw_deg: pose.yaw_deg as f32,
                pitch_deg: pose.pitch_deg as f32,
                pixels,
            });
        }
        // `crosstalk_poses` lists the sweet spots first, in input order.
        let per_view = targets
            .iter()
            .zip(&renders)
            .map(|(target, r)| metrics::evaluate_view(&r.pixels, target))
            .collect();
        let sweet_index: Vec<usize> = (0..targets.len()).collect();
        let st: Vec<metrics::StructureTarget> = targets.iter().map(metrics::StructureTarget::new).collect();
        let floor = metrics::structure_floor(targets, &st);
        let crosstalk = Some(metrics::crosstalk_with(&renders, &sweet_index, targets, &st, &floor));

        let offsets = metrics::SWEEP_OFFSETS_DEG;
        let mut sweet_spots = Vec::with_capacity(targets.len());
        for (i, target) in targets.iter().enumerate() {
            let p = &self.poses[i];
            let (mut minus, mut plus) = (Vec::new(), Vec::new());
            for d in offsets {
                minus.push(self.render_orbit(i, p.yaw_deg - d as f64, p.pitch_deg, res).await?);
                plus.push(self.render_orbit(i, p.yaw_deg + d as f64, p.pitch_deg, res).await?);
            }
            sweet_spots.push(metrics::sweet_spot(
                target,
                &st[i],
                p.yaw_deg as f32,
                floor[i],
                &renders[i].pixels,
                &offsets,
                &minus,
                &plus,
            ));
        }
        Ok(Metrics {
            per_view,
            num_splats: self.num_splats as u32,
            elapsed_ms: self.elapsed_ms,
            crosstalk,
            sweet_spots: Some(sweet_spots),
        })
    }

    /// Prepared target canvases at a given stage (for tests / previews).
    pub fn stage_targets(&self, stage: usize) -> &[TargetView] {
        &self.stage_views[stage]
    }
}

/// Pack a host cloud into Brush's tensors on `device`: `transforms [N, 10]`
/// (means, quat wxyz, log scales), `sh [N, M, 3]`, `opac [N]` (logits).
fn upload_packed(device: &Device, cloud: &HostCloud) -> (Tensor<2>, Tensor<3>, Tensor<1>) {
    let n = cloud.len();
    let m = cloud.num_bases();
    let mut packed = Vec::with_capacity(n * 10);
    for i in 0..n {
        packed.extend_from_slice(&cloud.xyz[i * 3..i * 3 + 3]);
        packed.extend_from_slice(&cloud.quat[i * 4..i * 4 + 4]);
        packed.extend_from_slice(&cloud.log_scale[i * 3..i * 3 + 3]);
    }
    (
        Tensor::from_data(TensorData::new(packed, [n, 10]), device),
        Tensor::from_data(TensorData::new(cloud.sh.clone(), [n, m, 3]), device),
        Tensor::from_data(TensorData::new(cloud.logit_opacity.clone(), [n]), device),
    )
}

/// Checkerboard tile size of `preview.py`'s `_make_background_image`.
pub const CHECKER_TILE: usize = 16;

/// `[0, 1]` float -> `u8`, clamped and rounded (as `preview.py`'s `_to_pil`).
fn quantize(v: f32) -> u8 {
    (v.clamp(0.0, 1.0) * 255.0).round() as u8
}

/// Float `[H, W, 4]` render -> row-major RGB24 (alpha dropped).
pub fn rgba_f32_to_rgb24(px: &[f32]) -> Vec<u8> {
    px.chunks_exact(4).flat_map(|p| [quantize(p[0]), quantize(p[1]), quantize(p[2])]).collect()
}

/// Composite a black-background (premultiplied) `[H, W, 4]` render over
/// `preview.py`'s 16 px neutral checkerboard and quantise to RGB24.
pub fn composite_checker_rgb24(px: &[f32], width: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(px.len() / 4 * 3);
    for (i, p) in px.chunks_exact(4).enumerate() {
        let (x, y) = (i % width, i / width);
        let bg = if ((y / CHECKER_TILE) + (x / CHECKER_TILE)) & 1 == 0 { 0.18 } else { 0.25 };
        let inv = 1.0 - p[3];
        out.extend([quantize(p[0] + bg * inv), quantize(p[1] + bg * inv), quantize(p[2] + bg * inv)]);
    }
    out
}

/// A host cloud uploaded to the GPU once, rendered from many cameras (video).
pub struct CloudRenderer {
    transforms: Tensor<2>,
    sh: Tensor<3>,
    opac: Tensor<1>,
    num_splats: usize,
}

impl CloudRenderer {
    pub fn new(device: &Device, cloud: &HostCloud) -> Self {
        let (transforms, sh, opac) = upload_packed(device, cloud);
        Self {
            transforms,
            sh,
            opac,
            num_splats: cloud.len(),
        }
    }

    pub fn num_splats(&self) -> usize {
        self.num_splats
    }

    /// Float `[H, W, 4]` render over `bg` (rgb composited over `bg`, straight alpha).
    pub async fn render_f32(&self, cam: &OrbitCamera, bg: [f32; 3]) -> Result<Vec<f32>, String> {
        let splats = make_splats(self.transforms.clone(), self.sh.clone(), self.opac.clone());
        let (img, _) = render_splats(
            splats,
            &cam.to_brush(),
            glam::uvec2(cam.width, cam.height),
            glam::Vec3::from_array(bg),
            None,
            TextureMode::Float,
        )
        .await;
        read_f32(img).await
    }

    /// One video frame as row-major RGB24 (`W * H * 3` bytes), over a solid
    /// `bg` or (if `checker`) `preview.py`'s 16 px checkerboard.
    pub async fn render_frame_rgb24(
        &self,
        cam: &OrbitCamera,
        bg: [f32; 3],
        checker: bool,
    ) -> Result<Vec<u8>, String> {
        let expected = cam.width as usize * cam.height as usize * 4;
        let px = self.render_f32(cam, if checker { [0.0; 3] } else { bg }).await?;
        if px.len() != expected {
            return Err(format!("render returned {} floats, expected {expected}", px.len()));
        }
        Ok(if checker {
            composite_checker_rgb24(&px, cam.width as usize)
        } else {
            rgba_f32_to_rgb24(&px)
        })
    }
}

/// Render a host cloud from an orbit camera over `bg` on `device`; returns the
/// float `[H, W, 4]` image (rgb composited over `bg`, straight alpha).
pub async fn render_cloud(
    device: &Device,
    cloud: &HostCloud,
    cam: &OrbitCamera,
    bg: [f32; 3],
) -> Result<Vec<f32>, String> {
    CloudRenderer::new(device, cloud).render_f32(cam, bg).await
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rgb24_clamps_and_rounds() {
        let px = [0.0, 0.5, 1.2, 1.0, -0.1, 0.999, 0.002, 0.0];
        assert_eq!(rgba_f32_to_rgb24(&px), vec![0, 128, 255, 0, 255, 1]);
    }

    #[test]
    fn checker_composite_matches_preview_py() {
        // 33 x 1 transparent row: tiles 0, 1, 2 alternate 0.18 / 0.25 / 0.18.
        let w = 33;
        let px = vec![0.0f32; w * 4];
        let out = composite_checker_rgb24(&px, w);
        assert_eq!(out.len(), w * 3);
        let dark = quantize(0.18);
        let light = quantize(0.25);
        assert_eq!(&out[0..3], &[dark; 3]);
        assert_eq!(&out[15 * 3..15 * 3 + 3], &[dark; 3]);
        assert_eq!(&out[16 * 3..16 * 3 + 3], &[light; 3]);
        assert_eq!(&out[32 * 3..32 * 3 + 3], &[dark; 3]);
        // Second tile row flips the parity.
        let px2 = vec![0.0f32; w * 17 * 4];
        let out2 = composite_checker_rgb24(&px2, w);
        assert_eq!(&out2[(16 * w) * 3..(16 * w) * 3 + 3], &[light; 3]);
        // Opaque premultiplied pixel ignores the board; half alpha blends.
        let opaque = composite_checker_rgb24(&[0.6, 0.2, 1.0, 1.0], 1);
        assert_eq!(opaque, vec![153, 51, 255]);
        let half = composite_checker_rgb24(&[0.3, 0.0, 0.0, 0.5], 1);
        assert_eq!(half, vec![quantize(0.3 + 0.09), quantize(0.09), quantize(0.09)]);
    }
}

#[cfg(test)]
mod crosstalk_pose_tests {
    use super::*;

    fn pose(name: &str, yaw: f64, pitch: f64) -> ViewPose {
        ViewPose { name: name.into(), yaw_deg: yaw, pitch_deg: pitch, distance: 2.4, fov_deg: 48.0, weight: 1.0 }
    }

    fn mids(poses: &[ViewPose]) -> Vec<(String, f64, f64)> {
        crosstalk_poses(poses)
            .into_iter()
            .filter(|(_, k)| *k == CrossTalkKind::Mid)
            .map(|(p, _)| (p.name, p.yaw_deg, p.pitch_deg))
            .collect()
    }

    #[test]
    fn three_views_wrap_around() {
        let p = [pose("A", 0.0, 0.0), pose("B", 240.0, 0.0), pose("C", 120.0, 0.0)];
        let all = crosstalk_poses(&p);
        // Sweet spots first, in input order.
        assert_eq!(all.iter().take(3).map(|(p, _)| p.name.as_str()).collect::<Vec<_>>(), ["A", "B", "C"]);
        let m = mids(&p);
        assert_eq!(m.len(), 3);
        assert_eq!((m[0].0.as_str(), m[0].1), ("A|C", 60.0));
        assert_eq!((m[1].0.as_str(), m[1].1), ("C|B", 180.0));
        assert_eq!((m[2].0.as_str(), m[2].1), ("B|A", 300.0));
    }

    #[test]
    fn two_views_give_both_arcs_and_average_pitch() {
        let m = mids(&[pose("A", -30.0, 0.0), pose("B", 60.0, 20.0)]);
        assert_eq!(m.len(), 2);
        assert_eq!((m[0].0.as_str(), m[0].1, m[0].2), ("B|A", 195.0, 10.0));
        assert_eq!((m[1].0.as_str(), m[1].1, m[1].2), ("A|B", 15.0, 10.0));
    }

    #[test]
    fn coincident_yaws_are_skipped() {
        let m = mids(&[pose("A", 0.0, 0.0), pose("Top", 0.0, 80.0)]);
        assert_eq!(m.len(), 1);
        assert_eq!(m[0].1, 180.0);
    }
}
