//! Per-view evaluation metrics on the CPU (port of `optimize.evaluate_views`
//! and `ssim_loss`).

use crate::ingest::TargetView;
use crate::types::PerViewMetric;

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

/// Plain PSNR between two equally sized float buffers.
pub fn psnr_between(a: &[f32], b: &[f32]) -> f64 {
    let mse = a.iter().zip(b).map(|(x, y)| ((x - y) as f64).powi(2)).sum::<f64>() / a.len() as f64;
    psnr(mse)
}
