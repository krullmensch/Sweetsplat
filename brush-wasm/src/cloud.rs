//! Host-side Gaussian cloud (Python `GaussianCloud`), Y-up world frame.

/// Flat, row-major parameter arrays. `quat` is `[w, x, y, z]`; `sh` holds
/// `num_bases(sh_degree)` coefficients per splat, basis-major / channel-minor
/// (DC first), i.e. Brush's `[N, M, 3]` layout and Python's
/// `cat([sh_dc, sh_rest], dim=1)`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HostCloud {
    pub xyz: Vec<f32>,
    pub log_scale: Vec<f32>,
    pub quat: Vec<f32>,
    pub logit_opacity: Vec<f32>,
    pub sh: Vec<f32>,
    pub sh_degree: u32,
}

impl HostCloud {
    pub fn len(&self) -> usize {
        self.logit_opacity.len()
    }

    pub fn is_empty(&self) -> bool {
        self.logit_opacity.is_empty()
    }

    pub fn num_bases(&self) -> usize {
        crate::sh::num_bases(self.sh_degree)
    }
}
