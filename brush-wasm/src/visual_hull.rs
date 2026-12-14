//! Visual-hull initialisation (port of `visual_hull.py`): march foreground
//! rays through a bounding sphere, keep samples inside every silhouette,
//! place splats along those segments with the chosen depth dispersion, and fit
//! SH colours in closed form. Runs on the CPU.

use crate::cameras::{FAR, NEAR, OrbitCamera};
use crate::cloud::HostCloud;
use crate::ingest::{ALPHA_THRESHOLD, TargetView};
use crate::rng::Rng;
use crate::sh::{num_bases, solve_lsq};
use crate::types::Style;

/// `InitConfig` (defaults from `config.py`, overridable fields from settings).
#[derive(Debug, Clone)]
pub struct InitConfig {
    pub num_splats: usize,
    pub style: Style,
    pub depth_spread: f64,
    pub ray_depth_samples: usize,
    pub hull_radius: f64,
    pub hull_margin_px: f64,
    pub min_views_hit: Option<usize>,
    pub sh_degree: u32,
    pub sh_init_ridge: f32,
    pub initial_opacity: f64,
    pub scale_factor: f64,
}

impl Default for InitConfig {
    fn default() -> Self {
        Self {
            num_splats: 8000,
            style: Style::Staggered,
            depth_spread: 0.92,
            ray_depth_samples: 96,
            hull_radius: 1.35,
            hull_margin_px: 1.0,
            min_views_hit: None,
            sh_degree: 3,
            sh_init_ridge: 1e-2,
            initial_opacity: 0.78,
            scale_factor: 1.15,
        }
    }
}

/// Init statistics (mirrors the Python `stats` dict).
#[derive(Debug, Clone)]
pub struct InitStats {
    pub min_views_hit: usize,
    pub coverage_pct: Vec<f64>,
    pub counts_per_view: Vec<usize>,
}

/// Per-view sampling data: straight RGB and the dilated binary silhouette.
struct ViewSampler<'a> {
    cam: &'a OrbitCamera,
    rgb: &'a [f32],
    mask: Vec<f32>,
    res: usize,
}

impl ViewSampler<'_> {
    /// Project a world point: pixel coords `(u, v)` if in front and in frame.
    fn project(&self, p: [f32; 3]) -> Option<(f32, f32)> {
        let c = self.cam.to_cam(p);
        if !(c[2] as f64 > NEAR) {
            return None;
        }
        let z = c[2].max(1e-4);
        let u = self.cam.fx as f32 * (c[0] / z) + self.cam.cx as f32;
        let v = self.cam.fy as f32 * (c[1] / z) + self.cam.cy as f32;
        let gx = u / self.cam.width as f32 * 2.0 - 1.0;
        let gy = v / self.cam.height as f32 * 2.0 - 1.0;
        ((-1.0..=1.0).contains(&gx) && (-1.0..=1.0).contains(&gy)).then_some((u, v))
    }

    /// `F.grid_sample(..., bilinear, zeros, align_corners=False)` at pixel
    /// coords `(u, v)`: texel centres sit at integer + 0.5.
    fn bilinear<const C: usize>(&self, img: &[f32], u: f32, v: f32) -> [f32; C] {
        let (x, y) = (u - 0.5, v - 0.5);
        let (x0, y0) = (x.floor(), y.floor());
        let (fx, fy) = (x - x0, y - y0);
        let mut out = [0.0f32; C];
        for (dy, wy) in [(0, 1.0 - fy), (1, fy)] {
            for (dx, wx) in [(0, 1.0 - fx), (1, fx)] {
                let (xi, yi) = (x0 as i64 + dx, y0 as i64 + dy);
                if xi < 0 || yi < 0 || xi >= self.res as i64 || yi >= self.res as i64 {
                    continue;
                }
                let base = (yi as usize * self.res + xi as usize) * C;
                for c in 0..C {
                    out[c] += wx * wy * img[base + c];
                }
            }
        }
        out
    }

    fn hit(&self, p: [f32; 3]) -> bool {
        self.project(p)
            .is_some_and(|(u, v)| self.bilinear::<1>(&self.mask, u, v)[0] >= 0.5)
    }

    fn hit_and_colour(&self, p: [f32; 3]) -> Option<[f32; 3]> {
        let (u, v) = self.project(p)?;
        (self.bilinear::<1>(&self.mask, u, v)[0] >= 0.5).then(|| self.bilinear::<3>(self.rgb, u, v))
    }
}

/// Binary silhouette dilated by a square max filter (`F.max_pool2d`).
fn dilated_mask(alpha: &[f32], res: usize, radius_px: f64) -> Vec<f32> {
    let bin: Vec<f32> = alpha
        .iter()
        .map(|&a| if a >= ALPHA_THRESHOLD { 1.0 } else { 0.0 })
        .collect();
    if radius_px < 0.5 {
        return bin;
    }
    let r = (radius_px.round() as i64).max(1);
    let mut out = vec![0.0f32; res * res];
    for y in 0..res as i64 {
        for x in 0..res as i64 {
            let mut m = 0.0f32;
            for yy in (y - r).max(0)..=(y + r).min(res as i64 - 1) {
                for xx in (x - r).max(0)..=(x + r).min(res as i64 - 1) {
                    m = m.max(bin[(yy * res as i64 + xx) as usize]);
                }
            }
            out[(y * res as i64 + x) as usize] = m;
        }
    }
    out
}

/// Hamilton largest-remainder apportionment.
fn allocate_counts(weights: &[f64], total: usize) -> Vec<usize> {
    let mut w = weights.to_vec();
    let mut w_sum: f64 = w.iter().sum();
    if w_sum <= 0.0 {
        w = vec![1.0; w.len()];
        w_sum = w.len() as f64;
    }
    let raw: Vec<f64> = w.iter().map(|x| total as f64 * x / w_sum).collect();
    let mut counts: Vec<usize> = raw.iter().map(|x| x.floor() as usize).collect();
    let rem = total - counts.iter().sum::<usize>();
    let mut order: Vec<usize> = (0..w.len()).collect();
    // Stable sort, descending fractional part (Python `sorted(..., reverse=True)`).
    order.sort_by(|&a, &b| (raw[b] - counts[b] as f64).total_cmp(&(raw[a] - counts[a] as f64)));
    for &i in order.iter().take(rem) {
        counts[i] += 1;
    }
    counts
}

/// Foreground rays of one view that cross the visual hull.
struct ViewCandidates {
    n_fg: usize,
    eye: [f32; 3],
    /// Per covered ray: world direction, its depth samples and hull flags.
    dirs: Vec<[f32; 3]>,
    t: Vec<f32>,
    vh: Vec<bool>,
    weight: f64,
}

fn normalize3(v: [f32; 3]) -> [f32; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-12);
    [v[0] / n, v[1] / n, v[2] / n]
}

/// Build the initial cloud (`initialize_visual_hull_cloud`).
pub fn initialize(
    views: &[TargetView],
    cameras: &[OrbitCamera],
    cfg: &InitConfig,
    seed: u64,
) -> Result<(HostCloud, InitStats), String> {
    let k_views = views.len();
    let min_hits = cfg.min_views_hit.unwrap_or(k_views).clamp(1, k_views);
    let samplers: Vec<ViewSampler> = views
        .iter()
        .zip(cameras)
        .map(|(v, c)| ViewSampler {
            cam: c,
            rgb: &v.rgb,
            mask: dilated_mask(&v.alpha, v.res, cfg.hull_margin_px),
            res: v.res,
        })
        .collect();
    let in_hull = |p: [f32; 3]| samplers.iter().filter(|s| s.hit(p)).count() >= min_hits;

    let mut rng = Rng::new(seed);
    let s_steps = cfg.ray_depth_samples.max(8);
    let fracs: Vec<f32> = (0..s_steps)
        .map(|i| (0.02 + 0.96 * i as f64 / (s_steps - 1) as f64) as f32)
        .collect();
    let radius = cfg.hull_radius as f32;

    let mut candidates = Vec::with_capacity(k_views);
    let mut coverage = Vec::with_capacity(k_views);
    for (view, cam) in views.iter().zip(cameras) {
        let res = view.res;
        let eye = cam.eye_f32();
        let eye_sq = eye[0] * eye[0] + eye[1] * eye[1] + eye[2] * eye[2];
        let mut n_fg = 0usize;
        let (mut ok_dirs, mut ok_t, mut ok_vh) = (Vec::new(), Vec::new(), Vec::new());
        let mut covered = 0usize;
        for y in 0..res {
            for x in 0..res {
                if view.alpha[y * res + x] < ALPHA_THRESHOLD {
                    continue;
                }
                n_fg += 1;
                let dc = normalize3([
                    ((x as f64 + 0.5 - cam.cx) / cam.fx) as f32,
                    ((y as f64 + 0.5 - cam.cy) / cam.fy) as f32,
                    1.0,
                ]);
                let d = cam.dir_to_world(dc);
                // Ray / bounding-sphere intersection.
                let b = d[0] * eye[0] + d[1] * eye[1] + d[2] * eye[2];
                let disc = b * b - (eye_sq - radius * radius);
                let sq = disc.max(0.0).sqrt();
                let t0 = (-b - sq).clamp(NEAR as f32, FAR as f32);
                let t1 = (-b + sq).clamp(NEAR as f32, FAR as f32);
                if !(disc > 0.0 && t1 > t0 + 1e-4) {
                    continue;
                }
                let ts: Vec<f32> = fracs.iter().map(|f| t0 + f * (t1 - t0)).collect();
                let vh: Vec<bool> = ts
                    .iter()
                    .map(|&t| in_hull([eye[0] + t * d[0], eye[1] + t * d[1], eye[2] + t * d[2]]))
                    .collect();
                covered += vh.iter().any(|&h| h) as usize;
                ok_dirs.push(d);
                ok_t.extend(ts);
                ok_vh.extend(vh);
            }
        }
        if n_fg == 0 {
            return Err(format!("View {:?} has zero foreground pixels.", view.name));
        }
        if ok_dirs.is_empty() {
            return Err(format!(
                "No foreground rays intersect hull_radius={}.",
                cfg.hull_radius
            ));
        }
        coverage.push(100.0 * covered as f64 / n_fg as f64);

        // Keep covered rays; if none, fall back to all rays inside the sphere.
        let keep: Vec<usize> = if covered > 0 {
            (0..ok_dirs.len())
                .filter(|&i| ok_vh[i * s_steps..(i + 1) * s_steps].iter().any(|&h| h))
                .collect()
        } else {
            ok_vh.iter_mut().for_each(|h| *h = true);
            (0..ok_dirs.len()).collect()
        };
        candidates.push(ViewCandidates {
            n_fg,
            eye,
            dirs: keep.iter().map(|&i| ok_dirs[i]).collect(),
            t: keep
                .iter()
                .flat_map(|&i| ok_t[i * s_steps..(i + 1) * s_steps].iter().copied())
                .collect(),
            vh: keep
                .iter()
                .flat_map(|&i| ok_vh[i * s_steps..(i + 1) * s_steps].iter().copied())
                .collect(),
            weight: cam.weight,
        });
    }

    // Splats per view proportional to covered pixel area x view weight.
    let alloc: Vec<f64> = candidates.iter().map(|c| c.dirs.len() as f64 * c.weight).collect();
    let counts = allocate_counts(&alloc, cfg.num_splats);
    let total_splats: usize = counts.iter().sum();

    let mut xyz: Vec<f32> = Vec::with_capacity(total_splats * 3);
    let mut sigmas: Vec<f32> = Vec::with_capacity(total_splats);
    for ((vc, &n_k), cam) in candidates.iter().zip(&counts).zip(cameras) {
        if n_k == 0 {
            continue;
        }
        let m_cov = vc.dirs.len();
        let perm: Vec<usize> = if n_k <= m_cov {
            rng.choose_distinct(m_cov, n_k)
        } else {
            let mut p: Vec<usize> = (0..n_k / m_cov).flat_map(|_| 0..m_cov).collect();
            p.extend(rng.choose_distinct(m_cov, n_k % m_cov));
            p
        };

        // Depth dispersion along the valid hull segment of each ray.
        let a = (1.0 - 0.72 * cfg.depth_spread).max(0.28);
        let u_depth: Vec<f64> = match cfg.style {
            Style::Shell => (0..n_k).map(|_| rng.uniform_range(0.0, 0.16)).collect(),
            Style::Hybrid => {
                let half = n_k / 2;
                let mut u: Vec<f64> = (0..half).map(|_| rng.uniform_range(0.0, 0.16)).collect();
                u.extend((half..n_k).map(|_| rng.beta(a, a)));
                rng.shuffle(&mut u);
                u
            }
            Style::Staggered => (0..n_k).map(|_| rng.beta(a, a)).collect(),
        };

        let px_spacing = ((vc.n_fg.max(1)) as f64 / total_splats.max(1) as f64).sqrt();
        for (j, &ray) in perm.iter().enumerate() {
            let vh = &vc.vh[ray * s_steps..(ray + 1) * s_steps];
            let ts = &vc.t[ray * s_steps..(ray + 1) * s_steps];
            let valid_cnt = vh.iter().filter(|&&h| h).count().max(1);
            let rank = (((u_depth[j] as f32 * valid_cnt as f32).floor() as usize).min(s_steps - 1) + 1)
                .min(valid_cnt);
            // First sample whose running count of hull hits equals `rank`.
            let mut cum = 0usize;
            let mut chosen = 0usize;
            for (s, &h) in vh.iter().enumerate() {
                cum += h as usize;
                if h && cum == rank {
                    chosen = s;
                    break;
                }
            }
            let t_chosen = ts[chosen];
            let dt = (ts[1] - ts[0]).max(1e-4);
            let t = t_chosen + rng.uniform_range(-0.4, 0.4) as f32 * dt;
            let d = vc.dirs[ray];
            for k in 0..3 {
                xyz.push(vc.eye[k] + t * d[k] + (rng.normal() * 1.5e-3) as f32);
            }
            let sigma = cfg.scale_factor * (t_chosen as f64 / cam.fx) * px_spacing;
            sigmas.push(sigma.clamp(0.004, 0.05) as f32);
        }
    }
    let n_total = sigmas.len();

    // Slightly randomised rotations so anisotropic optimisation has clean gradients.
    let mut quat = Vec::with_capacity(n_total * 4);
    for _ in 0..n_total {
        let mut q = [0.0f32; 4];
        for v in &mut q {
            *v = (rng.normal() * 0.05) as f32;
        }
        q[0] += 1.0;
        let n = (q.iter().map(|v| v * v).sum::<f32>()).sqrt().max(1e-12);
        quat.extend(q.iter().map(|v| v / n));
    }
    let op = cfg.initial_opacity.clamp(0.02, 0.98);
    let logit = (op / (1.0 - op)).ln() as f32;

    // Closed-form SH fit from every view that sees each splat.
    let m = num_bases(cfg.sh_degree);
    let mut sh = Vec::with_capacity(n_total * m * 3);
    for i in 0..n_total {
        let p = [xyz[i * 3], xyz[i * 3 + 1], xyz[i * 3 + 2]];
        let samples: Vec<([f32; 3], [f32; 3])> = samplers
            .iter()
            .filter_map(|s| {
                s.hit_and_colour(p).map(|col| {
                    let e = s.cam.eye_f32();
                    (normalize3([p[0] - e[0], p[1] - e[1], p[2] - e[2]]), col)
                })
            })
            .collect();
        sh.extend(solve_lsq(cfg.sh_degree, &samples, cfg.sh_init_ridge));
    }

    let cloud = HostCloud {
        xyz,
        log_scale: sigmas.iter().flat_map(|s| [s.ln(); 3]).collect(),
        quat,
        logit_opacity: vec![logit; n_total],
        sh,
        sh_degree: cfg.sh_degree,
    };
    Ok((
        cloud,
        InitStats {
            min_views_hit: min_hits,
            coverage_pct: coverage,
            counts_per_view: counts,
        },
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hamilton() {
        assert_eq!(allocate_counts(&[1.0, 1.0, 1.0], 10), vec![4, 3, 3]);
        assert_eq!(allocate_counts(&[0.0, 0.0], 5), vec![3, 2]);
    }
}
