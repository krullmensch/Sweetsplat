//! Per-view evaluation metrics on the CPU (port of `optimize.evaluate_views`
//! and `ssim_loss`).

use crate::ingest::TargetView;
use crate::types::{CrossTalk, CrossTalkKind, CrossTalkRow, PerViewMetric, SweetSpot};

fn gaussian_taps() -> [f64; 11] {
    let mut w = [0.0f64; 11];
    for (i, v) in w.iter_mut().enumerate() {
        let x = i as f64 - 5.0;
        *v = (-(x * x) / (2.0 * 1.5 * 1.5)).exp();
    }
    let s: f64 = w.iter().sum();
    w.map(|v| v / s)
}

/// Separable 11x11 Gaussian blur with zero padding (`F.conv2d(padding=5)`).
fn blur(img: &[f64], w: usize, h: usize) -> Vec<f64> {
    let taps = gaussian_taps();
    let mut tmp = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (k, t) in taps.iter().enumerate() {
                let xx = x as i64 + k as i64 - 5;
                if (0..w as i64).contains(&xx) {
                    s += t * img[y * w + xx as usize];
                }
            }
            tmp[y * w + x] = s;
        }
    }
    let mut out = vec![0.0; w * h];
    for y in 0..h {
        for x in 0..w {
            let mut s = 0.0;
            for (k, t) in taps.iter().enumerate() {
                let yy = y as i64 + k as i64 - 5;
                if (0..h as i64).contains(&yy) {
                    s += t * tmp[yy as usize * w + x];
                }
            }
            out[y * w + x] = s;
        }
    }
    out
}

/// Mean SSIM of two `[H, W, 3]` images (window 11, sigma 1.5, zero padding).
pub fn ssim(a: &[f32], b: &[f32], w: usize, h: usize) -> f64 {
    let (c1, c2) = (0.01f64.powi(2), 0.03f64.powi(2));
    let mut total = 0.0;
    for c in 0..3 {
        let x: Vec<f64> = (0..w * h).map(|i| a[i * 3 + c] as f64).collect();
        let y: Vec<f64> = (0..w * h).map(|i| b[i * 3 + c] as f64).collect();
        let mu1 = blur(&x, w, h);
        let mu2 = blur(&y, w, h);
        let xx = blur(&x.iter().map(|v| v * v).collect::<Vec<_>>(), w, h);
        let yy = blur(&y.iter().map(|v| v * v).collect::<Vec<_>>(), w, h);
        let xy = blur(&x.iter().zip(&y).map(|(p, q)| p * q).collect::<Vec<_>>(), w, h);
        for i in 0..w * h {
            let (m1, m2) = (mu1[i], mu2[i]);
            let s1 = xx[i] - m1 * m1;
            let s2 = yy[i] - m2 * m2;
            let s12 = xy[i] - m1 * m2;
            let num = (2.0 * m1 * m2 + c1) * (2.0 * s12 + c2);
            let den = ((m1 * m1 + m2 * m2 + c1) * (s1 + s2 + c2)).max(1e-12);
            total += num / den;
        }
    }
    total / (3 * w * h) as f64
}

fn psnr(mse: f64) -> f64 {
    20.0 * (1.0 / mse.sqrt().max(1e-6)).log10()
}

/// Metrics of one view. `pred` is the `[H, W, 4]` render on a black
/// background (rgb premultiplied, alpha straight).
pub fn evaluate_view(pred: &[f32], target: &TargetView) -> PerViewMetric {
    let n = target.res * target.res;
    let pred_rgb: Vec<f32> = (0..n * 3).map(|i| pred[(i / 3) * 4 + i % 3].clamp(0.0, 1.0)).collect();
    let pred_a: Vec<f32> = (0..n).map(|i| pred[i * 4 + 3]).collect();
    let tgt_comp: Vec<f32> = (0..n * 3).map(|i| target.rgb[i] * target.alpha[i / 3]).collect();

    // `psnr` in the protocol is Python's `psnr_fg` (what the studio shows).
    let fg: Vec<usize> = (0..n).filter(|&i| target.alpha[i] >= 0.5).collect();
    let psnr_fg = if fg.is_empty() {
        0.0
    } else {
        let se: f64 = fg
            .iter()
            .flat_map(|&i| (0..3).map(move |c| i * 3 + c))
            .map(|k| ((pred_rgb[k] - target.rgb[k]) as f64).powi(2))
            .sum();
        psnr(se / (fg.len() * 3) as f64)
    };

    let ssim_val = ssim(&pred_rgb, &tgt_comp, target.res, target.res);

    let (mut inter, mut union) = (0usize, 0usize);
    let (mut leak_sum, mut leak_n) = (0.0f64, 0usize);
    for i in 0..n {
        let (p, t) = (pred_a[i] >= 0.5, target.alpha[i] >= 0.5);
        inter += (p && t) as usize;
        union += (p || t) as usize;
        if target.alpha[i] < 0.05 {
            leak_sum += pred_a[i] as f64;
            leak_n += 1;
        }
    }
    PerViewMetric {
        name: target.name.clone(),
        psnr: Some(psnr_fg as f32),
        ssim: Some(ssim_val as f32),
        mask_iou: Some((inter as f64 / union.max(1) as f64) as f32),
        bg_leak: Some(if leak_n > 0 { (leak_sum / leak_n as f64) as f32 } else { 0.0 }),
    }
}

/// Per input: mean [`structure_score`] of the *other* input images
/// (premultiplied on black) against it — the score of an unrelated image.
/// With a single input, 0.
pub fn structure_floor(targets: &[TargetView], st: &[StructureTarget]) -> Vec<f64> {
    let k = targets.len();
    let res = targets.first().map_or(0, |t| t.res);
    let inputs: Vec<Vec<f32>> = targets
        .iter()
        .map(|t| {
            (0..res * res)
                .flat_map(|i| {
                    let a = t.alpha[i];
                    [t.rgb[i * 3] * a, t.rgb[i * 3 + 1] * a, t.rgb[i * 3 + 2] * a, a]
                })
                .collect()
        })
        .collect();
    (0..k)
        .map(|j| {
            let others: Vec<f64> =
                (0..k).filter(|&i| i != j).map(|i| structure_score(&inputs[i], res, &st[j]) as f64).collect();
            if others.is_empty() { 0.0 } else { others.iter().sum::<f64>() / others.len() as f64 }
        })
        .collect()
}

/// Yaw offsets (degrees, applied to each side) of the sweet-spot sweep.
pub const SWEEP_OFFSETS_DEG: [f32; 10] = [1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0, 45.0];
/// Visibility at which the sweet spot ends (half-width).
pub const SWEET_SPOT_THRESHOLD: f32 = 0.5;

/// Structure visibility of a target in black-background `[H, W, 4]` renders:
/// 0 = like an unrelated input (`floor`), 1 = like `ceil`.
fn visibility_curve(renders: &[Vec<f32>], res: usize, st: &StructureTarget, floor: f64, ceil: f64) -> Vec<f32> {
    renders
        .iter()
        .map(|px| ((structure_score(px, res, st) as f64 - floor) / (ceil - floor).max(1e-6)) as f32)
        .collect()
}

/// First offset where `vis` (starting at 1.0 at offset 0) drops below
/// `threshold`, linearly interpolated; `None` if it never does.
fn half_width(offsets: &[f32], vis: &[f32], threshold: f32) -> Option<f32> {
    let (mut x0, mut y0) = (0.0f32, 1.0f32);
    for (&x1, &y1) in offsets.iter().zip(vis) {
        if y1 < threshold {
            let t = if (y0 - y1).abs() > 1e-6 { (y0 - threshold) / (y0 - y1) } else { 0.0 };
            return Some(x0 + t.clamp(0.0, 1.0) * (x1 - x0));
        }
        (x0, y0) = (x1, y1);
    }
    None
}

/// Area under the visibility curve (clamped to [0, 1], trapezoids from
/// (0, 1)), in degrees: the half-width of an equivalent hard cut-off. Less
/// jumpy than the threshold crossing when the curve has plateaus.
fn effective_half_width(offsets: &[f32], vis: &[f32]) -> f32 {
    let (mut x0, mut y0, mut area) = (0.0f32, 1.0f32, 0.0f32);
    for (&x1, &y1) in offsets.iter().zip(vis) {
        let y1 = y1.clamp(0.0, 1.0);
        area += (x1 - x0) * (y0 + y1) * 0.5;
        (x0, y0) = (x1, y1);
    }
    area
}

/// Sweet-spot width of input `target`: how recognisable it stays (structure
/// visibility) when the camera yaws away from `yaw_deg`. `sweet` is the
/// render at the sweet spot (the ceiling), `minus`/`plus` the renders at
/// `-offsets`/`+offsets`, `floor` from [`structure_floor`].
#[allow(clippy::too_many_arguments)]
pub fn sweet_spot(
    target: &TargetView,
    st: &StructureTarget,
    yaw_deg: f32,
    floor: f64,
    sweet: &[f32],
    offsets: &[f32],
    minus: &[Vec<f32>],
    plus: &[Vec<f32>],
) -> SweetSpot {
    let res = target.res;
    let ceil = structure_score(sweet, res, st) as f64;
    let reliable = st.usable() && ceil - floor >= MIN_SCORE_RANGE;
    let vis_minus = visibility_curve(minus, res, st, floor, ceil);
    let vis_plus = visibility_curve(plus, res, st, floor, ceil);
    let pick = |v: Option<f32>| if reliable { v } else { None };
    let (hm, hp) = (
        pick(half_width(offsets, &vis_minus, SWEET_SPOT_THRESHOLD)),
        pick(half_width(offsets, &vis_plus, SWEET_SPOT_THRESHOLD)),
    );
    let (em, ep) = (
        pick(Some(effective_half_width(offsets, &vis_minus))),
        pick(Some(effective_half_width(offsets, &vis_plus))),
    );
    SweetSpot {
        name: target.name.clone(),
        yaw_deg,
        reliable,
        offsets_deg: offsets.to_vec(),
        visibility_minus: vis_minus,
        visibility_plus: vis_plus,
        half_width_minus_deg: hm,
        half_width_plus_deg: hp,
        width_deg: hm.zip(hp).map(|(a, b)| a + b),
        effective_width_deg: em.zip(ep).map(|(a, b)| a + b),
        effective_half_width_minus_deg: em,
        effective_half_width_plus_deg: ep,
    }
}

/// One render for [`crosstalk`]: label, kind, pose and the `[H, W, 4]` render
/// on a black background (as `evaluate_view` expects).
pub struct CrossTalkRender {
    pub label: String,
    pub kind: CrossTalkKind,
    pub yaw_deg: f32,
    pub pitch_deg: f32,
    pub pixels: Vec<f32>,
}

/// Cross-talk matrix: [`structure_score`] of every render against every
/// input image, rescaled per column between the "unrelated input" floor
/// (mean score of the other inputs) and the ceiling (the image's own
/// sweet-spot render). `sweet_index[j]` is the row index of input `j`'s
/// sweet-spot render. All renders must have the targets' resolution.
pub fn crosstalk(renders: &[CrossTalkRender], sweet_index: &[usize], targets: &[TargetView]) -> CrossTalk {
    let st: Vec<StructureTarget> = targets.iter().map(StructureTarget::new).collect();
    let floor = structure_floor(targets, &st);
    crosstalk_with(renders, sweet_index, targets, &st, &floor)
}

/// [`crosstalk`] with precomputed structure targets and floor.
pub fn crosstalk_with(
    renders: &[CrossTalkRender],
    sweet_index: &[usize],
    targets: &[TargetView],
    st: &[StructureTarget],
    floor: &[f64],
) -> CrossTalk {
    let k = targets.len();
    let res = targets.first().map_or(0, |t| t.res);
    let score: Vec<Vec<f64>> = renders
        .iter()
        .map(|r| st.iter().map(|t| structure_score(&r.pixels, res, t) as f64).collect())
        .collect();
    let ceil: Vec<f64> = (0..k).map(|j| score[sweet_index[j]][j]).collect();

    let rows: Vec<CrossTalkRow> = renders
        .iter()
        .zip(&score)
        .map(|(r, p)| CrossTalkRow {
            label: r.label.clone(),
            kind: r.kind,
            yaw_deg: r.yaw_deg,
            pitch_deg: r.pitch_deg,
            score: p.iter().map(|&v| v as f32).collect(),
            visibility: (0..k)
                .map(|j| ((p[j] - floor[j]) / (ceil[j] - floor[j]).max(1e-6)) as f32)
                .collect(),
        })
        .collect();

    let max_of = |it: &mut dyn Iterator<Item = f32>| it.fold(None, |m: Option<f32>, v| Some(m.map_or(v, |m| m.max(v))));
    let max_leak_mid = max_of(&mut rows.iter().filter(|r| r.kind == CrossTalkKind::Mid).flat_map(|r| {
        r.visibility.iter().enumerate().filter(|&(j, _)| st[j].usable()).map(|(_, &v)| v)
    }));

    CrossTalk {
        columns: targets.iter().map(|t| t.name.clone()).collect(),
        rows,
        floor_score: floor.iter().map(|&v| v as f32).collect(),
        usable: st.iter().map(StructureTarget::usable).collect(),
        max_leak_mid,
    }
}

/// Working resolution (long side) of [`structure_score`].
const STRUCT_RES: usize = 32;
/// Horizontal scales searched by [`structure_score`] (foreshortening by cos φ).
const STRUCT_SCALES: [f32; 6] = [1.0, 0.85, 0.7, 0.55, 0.4, 0.3];
/// Horizontal / vertical shift search radius in `STRUCT_RES` pixels.
const STRUCT_DX: i32 = 6;
const STRUCT_DY: i32 = 1;
/// [`StructureTarget::usable`] thresholds.
const STRUCT_MIN_POINTS: usize = 30;
const STRUCT_MIN_GRAD: f32 = 0.005;
/// Minimum ceiling - floor gap for a meaningful sweet-spot curve.
const MIN_SCORE_RANGE: f64 = 0.15;

/// Area-resample a `res x res` single-channel image to `STRUCT_RES` (box
/// average; nearest sample when `res` is smaller).
fn downsample(img: &[f32], res: usize) -> (Vec<f32>, usize) {
    let d = STRUCT_RES;
    let mut out = vec![0.0f32; d * d];
    let span = |o: usize| -> (usize, usize) {
        let lo = o * res / d;
        (lo, ((o + 1) * res / d).max(lo + 1).min(res))
    };
    for y in 0..d {
        let (y0, y1) = span(y);
        for x in 0..d {
            let (x0, x1) = span(x);
            let mut acc = 0.0;
            for yy in y0..y1 {
                for xx in x0..x1 {
                    acc += img[yy * res + xx];
                }
            }
            out[y * d + x] = acc / ((y1 - y0) * (x1 - x0)) as f32;
        }
    }
    (out, d)
}

fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.299 * r + 0.587 * g + 0.114 * b
}

/// Precomputed target side of [`structure_score`]: luminance gradients at the
/// interior of the target mask (silhouette outline excluded, so a flat blob
/// of the right shape and colour scores 0).
pub struct StructureTarget {
    d: usize,
    /// Interior pixels `(x, y)` and the target gradient there.
    pts: Vec<(usize, usize, f32, f32)>,
    norm: f32,
}

impl StructureTarget {
    pub fn new(target: &TargetView) -> Self {
        let res = target.res;
        let lum: Vec<f32> = (0..res * res)
            .map(|i| target.alpha[i] * luma(target.rgb[i * 3], target.rgb[i * 3 + 1], target.rgb[i * 3 + 2]))
            .collect();
        let (lum, d) = downsample(&lum, res);
        let (alpha, _) = downsample(&target.alpha, res);
        // Interior: fully opaque and all 8 neighbours fully opaque.
        let solid = |x: i64, y: i64| -> bool {
            x >= 0 && y >= 0 && (x as usize) < d && (y as usize) < d && alpha[y as usize * d + x as usize] >= 0.99
        };
        let mut pts = Vec::new();
        let mut norm = 0.0f32;
        for y in 1..d - 1 {
            for x in 1..d - 1 {
                let (xi, yi) = (x as i64, y as i64);
                if !(-1..=1).all(|dy| (-1..=1).all(|dx| solid(xi + dx, yi + dy))) {
                    continue;
                }
                let gx = (lum[y * d + x + 1] - lum[y * d + x - 1]) * 0.5;
                let gy = (lum[(y + 1) * d + x] - lum[(y - 1) * d + x]) * 0.5;
                norm += gx * gx + gy * gy;
                pts.push((x, y, gx, gy));
            }
        }
        Self { d, pts, norm: norm.sqrt() }
    }

    /// Enough interior texture to score at all: at least
    /// `STRUCT_MIN_POINTS` interior pixels and a mean gradient above
    /// `STRUCT_MIN_GRAD`. Flat fills, logos and thin shapes fail this.
    pub fn usable(&self) -> bool {
        self.pts.len() >= STRUCT_MIN_POINTS && self.norm / (self.pts.len() as f32).sqrt() >= STRUCT_MIN_GRAD
    }
}

/// How much of the target's interior *structure* (luminance gradients) a
/// black-background `[H, W, 4]` render contains, in [0, 1]: the best
/// normalised gradient correlation over horizontal scale (foreshortening),
/// mirroring (seen from behind) and small shifts. Colour and silhouette alone
/// score ~0; a shifted, squashed or mirrored copy of the image scores high.
pub fn structure_score(render: &[f32], res: usize, t: &StructureTarget) -> f32 {
    if t.pts.is_empty() || t.norm <= 1e-8 {
        return 0.0;
    }
    let lum: Vec<f32> = render.chunks_exact(4).map(|p| luma(p[0], p[1], p[2])).collect();
    let (lum, d) = downsample(&lum, res);
    if d != t.d {
        return 0.0;
    }
    let c = (d as f32 - 1.0) / 2.0;
    let mut best = 0.0f32;
    let mut warped = vec![0.0f32; d * d];
    for s in STRUCT_SCALES {
        for m in [1.0f32, -1.0] {
            for dx in -STRUCT_DX..=STRUCT_DX {
                // Horizontal resample once per (scale, mirror, shift); the
                // vertical shift is then an index offset.
                for x in 0..d {
                    let sx = c + m * s * (x as f32 - c) + dx as f32;
                    let x0 = sx.floor();
                    let f = sx - x0;
                    let col = |xi: f32| -> Option<usize> { (xi >= 0.0 && xi < d as f32).then_some(xi as usize) };
                    let (c0, c1) = (col(x0), col(x0 + 1.0));
                    for y in 0..d {
                        let row = y * d;
                        let v0 = c0.map_or(0.0, |i| lum[row + i]);
                        let v1 = c1.map_or(0.0, |i| lum[row + i]);
                        warped[row + x] = v0 * (1.0 - f) + v1 * f;
                    }
                }
                let at = |x: usize, y: i64| -> f32 {
                    if y < 0 || y >= d as i64 { 0.0 } else { warped[y as usize * d + x] }
                };
                for dy in -STRUCT_DY..=STRUCT_DY {
                    let (mut dot, mut rn) = (0.0f32, 0.0f32);
                    for &(x, y, gtx, gty) in &t.pts {
                        let yy = y as i64 + dy as i64;
                        let gx = (at(x + 1, yy) - at(x - 1, yy)) * 0.5;
                        let gy = (at(x, yy + 1) - at(x, yy - 1)) * 0.5;
                        dot += gx * gtx + gy * gty;
                        rn += gx * gx + gy * gy;
                    }
                    if rn > 1e-8 {
                        best = best.max(dot / (rn.sqrt() * t.norm));
                    }
                }
            }
        }
    }
    best
}

/// Plain PSNR between two equally sized float buffers.
pub fn psnr_between(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    psnr(mse)
}

#[cfg(test)]
mod crosstalk_tests {
    use super::*;

    const RES: usize = 64;

    /// Textured disc target: `stripes` = horizontal stripes, else a checker.
    fn target(name: &str, stripes: bool) -> TargetView {
        let n = RES * RES;
        let c = RES as f32 / 2.0;
        let alpha: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y) = ((i % RES) as f32 - c, (i / RES) as f32 - c);
                if x * x + y * y < (0.42 * RES as f32).powi(2) { 1.0 } else { 0.0 }
            })
            .collect();
        let rgb = (0..n * 3)
            .map(|k| {
                let i = k / 3;
                let (x, y) = (i % RES, i / RES);
                let v = if stripes { ((y / 4) % 2) as f32 } else { (((x / 6) + (y / 6)) % 2) as f32 };
                (0.2 + 0.6 * v) * alpha[i]
            })
            .collect();
        TargetView { name: name.into(), res: RES, rgb, alpha }
    }

    /// Black-background `[H, W, 4]` render of `t` sampled at `f(x, y)`.
    fn render_with(t: &TargetView, f: impl Fn(usize, usize) -> Option<(usize, usize)>) -> Vec<f32> {
        (0..RES * RES)
            .flat_map(|i| match f(i % RES, i / RES) {
                Some((x, y)) => {
                    let j = y * RES + x;
                    let a = t.alpha[j];
                    [t.rgb[j * 3] * a, t.rgb[j * 3 + 1] * a, t.rgb[j * 3 + 2] * a, a]
                }
                None => [0.0; 4],
            })
            .collect()
    }

    fn row(label: &str, kind: CrossTalkKind, pixels: Vec<f32>) -> CrossTalkRender {
        CrossTalkRender { label: label.into(), kind, yaw_deg: 0.0, pitch_deg: 0.0, pixels }
    }

    #[test]
    fn structure_ignores_colour_blobs_and_finds_warped_ghosts() {
        let (a, b) = (target("A", true), target("B", false));
        let same = |x, y| Some((x, y));
        let squashed = |x: usize, y| {
            // A at 60% width, shifted right by 5 px.
            let xs = RES as f32 / 2.0 + (x as f32 - 5.0 - RES as f32 / 2.0) / 0.6;
            (xs >= 0.0 && xs < RES as f32).then_some((xs as usize, y))
        };
        let blob: Vec<f32> = (0..RES * RES).flat_map(|i| { let al = a.alpha[i]; [0.5 * al, 0.5 * al, 0.5 * al, al] }).collect();
        let renders = [
            row("A", CrossTalkKind::Sweet, render_with(&a, same)),
            row("B", CrossTalkKind::Sweet, render_with(&b, same)),
            row("ghostA", CrossTalkKind::Mid, render_with(&a, squashed)),
            row("blob", CrossTalkKind::Mid, blob),
            row("black", CrossTalkKind::Mid, vec![0.0; RES * RES * 4]),
        ];
        let ct = crosstalk(&renders, &[0, 1], &[a, b]);
        assert_eq!(ct.columns, ["A", "B"]);
        let v = |r: usize, j: usize| ct.rows[r].visibility[j];
        assert!((v(0, 0) - 1.0).abs() < 1e-4 && (v(1, 1) - 1.0).abs() < 1e-4);
        assert!(v(2, 0) > 0.8, "squashed, shifted ghost of A: {}", v(2, 0));
        assert!(v(2, 1) < 0.3, "ghost of A is not B: {}", v(2, 1));
        assert!(v(3, 0) < 0.2 && v(3, 1) < 0.2, "flat blob: {:?}", ct.rows[3].visibility);
        assert!(v(4, 0) <= 0.0 && v(4, 1) <= 0.0);
        assert!(ct.max_leak_mid.unwrap() > 0.8);
    }

    #[test]
    fn half_width_interpolates_and_reports_open_sweeps() {
        let off = [2.0, 5.0, 10.0];
        assert_eq!(half_width(&off, &[0.8, 0.6, 0.4], 0.5), Some(7.5));
        // Drops below right after the sweet spot: interpolate from (0, 1).
        assert_eq!(half_width(&off, &[0.0, 0.0, 0.0], 0.5), Some(1.0));
        assert_eq!(half_width(&off, &[0.9, 0.8, 0.7], 0.5), None);
    }

    #[test]
    fn flat_inputs_are_unusable_and_give_no_width() {
        let n = RES * RES;
        let c = RES as f32 / 2.0;
        let alpha: Vec<f32> = (0..n)
            .map(|i| {
                let (x, y) = ((i % RES) as f32 - c, (i / RES) as f32 - c);
                if x * x + y * y < (0.42 * RES as f32).powi(2) { 1.0 } else { 0.0 }
            })
            .collect();
        let rgb = (0..n * 3).map(|k| 0.7 * alpha[k / 3]).collect();
        let flat = TargetView { name: "flat".into(), res: RES, rgb, alpha };
        let st = StructureTarget::new(&flat);
        assert!(!st.usable());
        let px = render_with(&flat, |x, y| Some((x, y)));
        let sp = sweet_spot(&flat, &st, 0.0, 0.0, &px, &[5.0], &[px.clone()], &[px.clone()]);
        assert!(!sp.reliable && sp.width_deg.is_none() && sp.effective_width_deg.is_none());
        assert!(StructureTarget::new(&target("A", true)).usable());
    }

    #[test]
    fn effective_half_width_is_area_under_curve() {
        // 1 -> 1 over [0, 10], then 1 -> 0 over [10, 20]: area 10 + 5.
        assert!((effective_half_width(&[10.0, 20.0, 30.0], &[1.0, 0.0, -0.3]) - 15.0).abs() < 1e-5);
    }
}
