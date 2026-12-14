//! Real spherical harmonics (degree 0..3, Inria 3DGS convention) and the
//! closed-form SH initialisation (port of `sh.py`). Brush evaluates the same
//! basis with the same `[N, (deg+1)^2, 3]` coefficient layout.

pub const C0: f32 = 0.282_094_8;
const C1: f32 = 0.488_602_5;
const C2: [f32; 5] = [1.092_548_4, -1.092_548_4, 0.315_391_57, -1.092_548_4, 0.546_274_2];
const C3: [f32; 7] = [
    -0.590_043_6,
    2.890_611_4,
    -0.457_045_8,
    0.373_176_33,
    -0.457_045_8,
    1.445_305_7,
    -0.590_043_6,
];

/// Sign of each SH basis under a 180° rotation about X: (x, y, z) -> (x, -y, -z).
pub const SH_FLIP_YZ_SIGNS: [f32; 16] = [
    1.0, -1.0, -1.0, 1.0, -1.0, 1.0, 1.0, -1.0, 1.0, -1.0, 1.0, -1.0, -1.0, 1.0, -1.0, 1.0,
];

pub const fn num_bases(deg: u32) -> usize {
    ((deg + 1) * (deg + 1)) as usize
}

/// Basis values for unit direction `d`; only the first `num_bases(deg)` are set.
pub fn eval_bases(deg: u32, d: [f32; 3]) -> [f32; 16] {
    let [x, y, z] = d;
    let mut b = [0.0f32; 16];
    b[0] = C0;
    if deg >= 1 {
        b[1] = -C1 * y;
        b[2] = C1 * z;
        b[3] = -C1 * x;
    }
    if deg >= 2 {
        let (xx, yy, zz) = (x * x, y * y, z * z);
        b[4] = C2[0] * x * y;
        b[5] = C2[1] * y * z;
        b[6] = C2[2] * (2.0 * zz - xx - yy);
        b[7] = C2[3] * x * z;
        b[8] = C2[4] * (xx - yy);
    }
    if deg >= 3 {
        let (xx, yy, zz) = (x * x, y * y, z * z);
        b[9] = C3[0] * y * (3.0 * xx - yy);
        b[10] = C3[1] * x * y * z;
        b[11] = C3[2] * y * (4.0 * zz - xx - yy);
        b[12] = C3[3] * z * (2.0 * zz - 3.0 * xx - 3.0 * yy);
        b[13] = C3[4] * x * (4.0 * zz - xx - yy);
        b[14] = C3[5] * z * (xx - yy);
        b[15] = C3[6] * x * (xx - 3.0 * yy);
    }
    b
}

/// Ridge-regularised least squares SH fit for one splat (`solve_sh_lsq`).
///
/// `samples` are `(direction, rgb)` pairs from the views that see the splat.
/// Returns `num_bases(deg) * 3` coefficients, basis-major / channel-minor.
pub fn solve_lsq(deg: u32, samples: &[([f32; 3], [f32; 3])], ridge: f32) -> Vec<f32> {
    let m = num_bases(deg);
    // Band-weighted ridge: DC unpenalised, higher bands damped more.
    let mut reg = [0.0f64; 16];
    for (i, r) in reg.iter_mut().enumerate().take(m) {
        let band_w = match i {
            0 => 0.0,
            1..=3 => 0.25,
            4..=8 => 1.0,
            _ => 2.0,
        };
        *r = band_w * ridge as f64 + 1e-6;
    }
    let mut a = [[0.0f64; 16]; 16];
    let mut rhs = [[0.0f64; 3]; 16];
    for (dir, col) in samples {
        let b = eval_bases(deg, *dir);
        for i in 0..m {
            for j in 0..m {
                a[i][j] += b[i] as f64 * b[j] as f64;
            }
            for c in 0..3 {
                rhs[i][c] += b[i] as f64 * (col[c] as f64 - 0.5);
            }
        }
    }
    for (i, r) in reg.iter().enumerate().take(m) {
        a[i][i] += r;
    }
    let sol = cholesky_solve(&mut a, &mut rhs, m);
    let mut out = vec![0.0f32; m * 3];
    for i in 0..m {
        for c in 0..3 {
            out[i * 3 + c] = sol[i][c] as f32;
        }
    }
    out
}

/// Solve the SPD system `a x = rhs` (3 right-hand sides) in place.
fn cholesky_solve(a: &mut [[f64; 16]; 16], rhs: &mut [[f64; 3]; 16], m: usize) -> [[f64; 3]; 16] {
    // Lower-triangular factor stored in `a`.
    for j in 0..m {
        let mut d = a[j][j];
        for k in 0..j {
            d -= a[j][k] * a[j][k];
        }
        let d = d.max(1e-12).sqrt();
        a[j][j] = d;
        for i in (j + 1)..m {
            let mut s = a[i][j];
            for k in 0..j {
                s -= a[i][k] * a[j][k];
            }
            a[i][j] = s / d;
        }
    }
    // Forward then backward substitution.
    let mut y = [[0.0f64; 3]; 16];
    for i in 0..m {
        for c in 0..3 {
            let mut s = rhs[i][c];
            for k in 0..i {
                s -= a[i][k] * y[k][c];
            }
            y[i][c] = s / a[i][i];
        }
    }
    let mut x = [[0.0f64; 3]; 16];
    for i in (0..m).rev() {
        for c in 0..3 {
            let mut s = y[i][c];
            for k in (i + 1)..m {
                s -= a[k][i] * x[k][c];
            }
            x[i][c] = s / a[i][i];
        }
    }
    x
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lsq_recovers_constant_colour() {
        let dirs = [[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let samples: Vec<_> = dirs.iter().map(|d| (*d, [0.7f32, 0.2, 0.5])).collect();
        let c = solve_lsq(3, &samples, 1e-2);
        for d in dirs {
            let b = eval_bases(3, d);
            for ch in 0..3 {
                let v: f32 = 0.5 + (0..16).map(|i| b[i] * c[i * 3 + ch]).sum::<f32>();
                assert!((v - samples[0].1[ch]).abs() < 0.05, "{v}");
            }
        }
    }
}
