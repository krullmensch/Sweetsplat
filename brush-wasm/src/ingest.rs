//! Image ingestion (port of `ingest.py`): alpha / corner-colour keying, tight
//! alpha crop, aspect-preserving "height" alignment with padding, and
//! premultiplied Lanczos resize onto square per-stage canvases.

use crate::types::ViewInput;

/// `IngestConfig` defaults used by the studio (`align_mode="height"`).
pub const PADDING_FRAC: f64 = 0.10;
pub const ALPHA_THRESHOLD: f32 = 0.5;
/// Auto bg-key threshold when any view is an opaque photo (`jobs.py`).
pub const AUTO_BG_KEY: f32 = 0.12;

/// A view after keying and cropping, before resizing. Straight RGBA in [0, 1].
#[derive(Clone)]
pub struct CroppedView {
    pub name: String,
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<f32>,
}

/// A view placed on a square `res x res` canvas.
#[derive(Clone)]
pub struct TargetView {
    pub name: String,
    pub res: usize,
    /// Straight RGB, `[res * res * 3]`, zero where alpha is zero.
    pub rgb: Vec<f32>,
    /// `[res * res]`.
    pub alpha: Vec<f32>,
}

/// Resolve the bg-key rule: explicit value, else 0.12 if any view lacks alpha.
pub fn resolve_bg_key(explicit: Option<f32>, views: &[ViewInput]) -> Option<f32> {
    explicit.or_else(|| views.iter().any(|v| !v.has_alpha).then_some(AUTO_BG_KEY))
}

/// `_load_single_rgba` + `_tight_alpha_bbox` + crop.
pub fn load_and_crop(view: &ViewInput, bg_key: Option<f32>) -> Result<CroppedView, String> {
    let (w, h) = (view.width as usize, view.height as usize);
    let expected = w.checked_mul(h).and_then(|n| n.checked_mul(4));
    if w == 0 || h == 0 || expected != Some(view.rgba.len()) {
        return Err(format!(
            "View {:?}: rgba length {} does not match {}x{}x4.",
            view.name,
            view.rgba.len(),
            w,
            h
        ));
    }
    let mut arr: Vec<f32> = view.rgba.iter().map(|&b| b as f32 / 255.0).collect();

    let min_alpha = arr.chunks_exact(4).map(|p| p[3]).fold(f32::INFINITY, f32::min);
    if let Some(thr) = bg_key
        && min_alpha > 0.98
    {
        // Corner-colour keying for opaque photos: median of the 4 corners.
        let corner = |x: usize, y: usize| {
            let i = (y * w + x) * 4;
            [arr[i], arr[i + 1], arr[i + 2]]
        };
        let cs = [corner(0, 0), corner(w - 1, 0), corner(0, h - 1), corner(w - 1, h - 1)];
        let mut bg = [0.0f32; 3];
        for (c, b) in bg.iter_mut().enumerate() {
            let mut v = [cs[0][c], cs[1][c], cs[2][c], cs[3][c]];
            v.sort_by(f32::total_cmp);
            *b = 0.5 * (v[1] + v[2]);
        }
        let denom = (0.30 * thr).max(1e-4);
        for p in arr.chunks_exact_mut(4) {
            let d = ((p[0] - bg[0]).powi(2) + (p[1] - bg[1]).powi(2) + (p[2] - bg[2]).powi(2)).sqrt();
            p[3] = ((d - 0.85 * thr) / denom).clamp(0.0, 1.0);
        }
    }
    // Zero RGB strictly outside alpha support.
    for p in arr.chunks_exact_mut(4) {
        if p[3] <= 1e-3 {
            p[0] = 0.0;
            p[1] = 0.0;
            p[2] = 0.0;
        }
    }

    // Tight bbox of alpha >= 0.05.
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        for x in 0..w {
            if arr[(y * w + x) * 4 + 3] >= 0.05 {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x + 1);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 == usize::MAX {
        return Err(format!(
            "View {:?}: foreground alpha mask is empty; nothing to reconstruct.",
            view.name
        ));
    }
    let (cw, ch) = (x1 - x0, y1 - y0);
    let mut rgba = Vec::with_capacity(cw * ch * 4);
    for y in y0..y1 {
        rgba.extend_from_slice(&arr[(y * w + x0) * 4..(y * w + x1) * 4]);
    }
    Ok(CroppedView {
        name: view.name.clone(),
        width: cw,
        height: ch,
        rgba,
    })
}

/// `load_and_prepare_views` for one resolution (align mode "height").
pub fn prepare_views(crops: &[CroppedView], res: usize) -> Vec<TargetView> {
    let usable = (res as f64 * (1.0 - 2.0 * PADDING_FRAC)).max(8.0);
    let max_aspect = crops
        .iter()
        .map(|c| c.width as f64 / c.height.max(1) as f64)
        .fold(1.0f64, f64::max);
    crops
        .iter()
        .map(|c| {
            let target_h = usable / max_aspect;
            let scale = target_h / c.height.max(1) as f64;
            let nw = ((c.width as f64 * scale).round_ties_even() as usize).clamp(1, res);
            let nh = ((c.height as f64 * scale).round_ties_even() as usize).clamp(1, res);
            let resized = resize_premultiplied_rgba(&c.rgba, c.width, c.height, nw, nh);
            let (ox, oy) = ((res - nw) / 2, (res - nh) / 2);
            let mut rgb = vec![0.0f32; res * res * 3];
            let mut alpha = vec![0.0f32; res * res];
            for y in 0..nh {
                for x in 0..nw {
                    let s = (y * nw + x) * 4;
                    let d = (y + oy) * res + (x + ox);
                    rgb[d * 3..d * 3 + 3].copy_from_slice(&resized[s..s + 3]);
                    alpha[d] = resized[s + 3];
                }
            }
            TargetView {
                name: c.name.clone(),
                res,
                rgb,
                alpha,
            }
        })
        .collect()
}

/// `_resize_premultiplied_rgba`: resize premultiplied colour + alpha, then
/// un-premultiply (prevents dark/white edge halos).
fn resize_premultiplied_rgba(rgba: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let n = w * h;
    let alpha: Vec<f32> = (0..n).map(|i| rgba[i * 4 + 3].clamp(0.0, 1.0)).collect();
    let out_a: Vec<f32> = resize_lanczos(&alpha, w, h, nw, nh)
        .into_iter()
        .map(|v| v.clamp(0.0, 1.0))
        .collect();
    let mut out = vec![0.0f32; nw * nh * 4];
    for c in 0..3 {
        let premul: Vec<f32> = (0..n).map(|i| rgba[i * 4 + c] * alpha[i]).collect();
        let ch = resize_lanczos(&premul, w, h, nw, nh);
        for i in 0..nw * nh {
            let a = out_a[i];
            out[i * 4 + c] = if a > 1e-3 {
                (ch[i].clamp(0.0, 1.0) / a.max(1e-4)).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
    }
    for i in 0..nw * nh {
        out[i * 4 + 3] = out_a[i];
    }
    out
}

/// Pillow's Lanczos (a = 3) filter.
fn lanczos(x: f64) -> f64 {
    fn sinc(x: f64) -> f64 {
        if x == 0.0 {
            1.0
        } else {
            let x = x * std::f64::consts::PI;
            x.sin() / x
        }
    }
    if (-3.0..3.0).contains(&x) {
        sinc(x) * sinc(x / 3.0)
    } else {
        0.0
    }
}

/// Pillow `precompute_coeffs`: per output sample the first input index and
/// normalised weights (filter widened by the downscale factor).
fn coeffs(in_size: usize, out_size: usize) -> Vec<(usize, Vec<f64>)> {
    let scale = in_size as f64 / out_size as f64;
    let filterscale = scale.max(1.0);
    let support = 3.0 * filterscale;
    (0..out_size)
        .map(|xx| {
            let center = (xx as f64 + 0.5) * scale;
            let ss = 1.0 / filterscale;
            let xmin = ((center - support + 0.5) as i64).max(0) as usize;
            let xmax = ((center + support + 0.5) as i64).min(in_size as i64) as usize;
            let mut k: Vec<f64> = (xmin..xmax)
                .map(|x| lanczos((x as f64 - center + 0.5) * ss))
                .collect();
            let ww: f64 = k.iter().sum();
            if ww != 0.0 {
                k.iter_mut().for_each(|v| *v /= ww);
            }
            (xmin, k)
        })
        .collect()
}

/// Separable Lanczos resize of a single float channel, matching
/// `PIL.Image.resize(..., LANCZOS)` in mode "F" (horizontal pass first,
/// f64 accumulation, f32 storage between passes).
pub fn resize_lanczos(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let horiz = if nw != w {
        let k = coeffs(w, nw);
        let mut tmp = vec![0.0f32; nw * h];
        for y in 0..h {
            let row = &src[y * w..(y + 1) * w];
            for (xx, (xmin, kk)) in k.iter().enumerate() {
                let s: f64 = kk
                    .iter()
                    .enumerate()
                    .map(|(i, wgt)| row[xmin + i] as f64 * wgt)
                    .sum();
                tmp[y * nw + xx] = s as f32;
            }
        }
        tmp
    } else {
        src.to_vec()
    };
    if nh == h {
        return horiz;
    }
    let k = coeffs(h, nh);
    let mut out = vec![0.0f32; nw * nh];
    for (yy, (ymin, kk)) in k.iter().enumerate() {
        for x in 0..nw {
            let s: f64 = kk
                .iter()
                .enumerate()
                .map(|(i, wgt)| horiz[(ymin + i) * nw + x] as f64 * wgt)
                .sum();
            out[yy * nw + x] = s as f32;
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn python_round() {
        assert_eq!(2.5_f64.round_ties_even(), 2.0);
        assert_eq!(3.5_f64.round_ties_even(), 4.0);
        assert_eq!(2.4_f64.round_ties_even(), 2.0);
        assert_eq!(2.6_f64.round_ties_even(), 3.0);
    }

    #[test]
    fn resize_preserves_constant() {
        let src = vec![0.25f32; 37 * 23];
        let out = resize_lanczos(&src, 37, 23, 11, 17);
        assert!(out.iter().all(|v| (v - 0.25).abs() < 1e-6));
    }
}
