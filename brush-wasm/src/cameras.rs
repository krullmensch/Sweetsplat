//! Orbit cameras (port of `cameras.py`).
//!
//! World space is right-handed **Y-up**, exactly as in the Python pipeline;
//! the COLMAP frame only appears at PLY export. A camera's local frame is
//! OpenCV-style (x right, y down, z forward), which is also what Brush's
//! pinhole projection expects, so the Brush camera is simply
//! `position = eye`, `rotation = R_w2c^T` (camera-to-world).

use brush_render::camera::Camera;
use brush_render::kernels::camera_model::CameraModel;

pub const NEAR: f64 = 0.1;
pub const FAR: f64 = 20.0;

#[derive(Debug, Clone)]
pub struct OrbitCamera {
    pub name: String,
    pub width: u32,
    pub height: u32,
    pub eye: [f64; 3],
    /// World-to-camera rotation, rows: right, down, forward.
    pub r_w2c: [[f64; 3]; 3],
    pub fx: f64,
    pub fy: f64,
    pub cx: f64,
    pub cy: f64,
    pub weight: f64,
}

fn normalize(v: [f64; 3]) -> [f64; 3] {
    let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt();
    assert!(n >= 1e-12, "Cannot normalize zero-length vector.");
    [v[0] / n, v[1] / n, v[2] / n]
}

fn cross(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

impl OrbitCamera {
    /// `make_orbit_camera`: look at the origin from (yaw, pitch, distance).
    #[allow(clippy::too_many_arguments)]
    pub fn new(
        name: &str,
        yaw_deg: f64,
        pitch_deg: f64,
        distance: f64,
        fov_deg: f64,
        width: u32,
        height: u32,
        weight: f64,
    ) -> Self {
        let (yaw, pitch) = (yaw_deg.to_radians(), pitch_deg.to_radians());
        let dir = [pitch.cos() * yaw.sin(), pitch.sin(), pitch.cos() * yaw.cos()];
        let eye = [distance * dir[0], distance * dir[1], distance * dir[2]];
        let forward = normalize([-eye[0], -eye[1], -eye[2]]);
        let mut world_up = [0.0, 1.0, 0.0];
        if forward[1].abs() > 0.999 {
            // Pole fallback, as in Python.
            world_up = [0.0, 0.0, -1.0];
        }
        let right = normalize(cross(forward, world_up));
        let down = normalize(cross(forward, right));
        let fy = height as f64 / (2.0 * (fov_deg.to_radians() * 0.5).tan());
        Self {
            name: name.to_string(),
            width,
            height,
            eye,
            r_w2c: [right, down, forward],
            fx: fy,
            fy,
            cx: width as f64 * 0.5,
            cy: height as f64 * 0.5,
            weight,
        }
    }

    /// World point -> camera space.
    pub fn to_cam(&self, p: [f32; 3]) -> [f32; 3] {
        let d = [
            p[0] as f64 - self.eye[0],
            p[1] as f64 - self.eye[1],
            p[2] as f64 - self.eye[2],
        ];
        let r = &self.r_w2c;
        [
            (r[0][0] * d[0] + r[0][1] * d[1] + r[0][2] * d[2]) as f32,
            (r[1][0] * d[0] + r[1][1] * d[1] + r[1][2] * d[2]) as f32,
            (r[2][0] * d[0] + r[2][1] * d[1] + r[2][2] * d[2]) as f32,
        ]
    }

    /// Camera-space direction -> world direction (`d_cam @ R_w2c`).
    pub fn dir_to_world(&self, d: [f32; 3]) -> [f32; 3] {
        let r = &self.r_w2c;
        let (x, y, z) = (d[0] as f64, d[1] as f64, d[2] as f64);
        [
            (x * r[0][0] + y * r[1][0] + z * r[2][0]) as f32,
            (x * r[0][1] + y * r[1][1] + z * r[2][1]) as f32,
            (x * r[0][2] + y * r[1][2] + z * r[2][2]) as f32,
        ]
    }

    pub fn eye_f32(&self) -> [f32; 3] {
        [self.eye[0] as f32, self.eye[1] as f32, self.eye[2] as f32]
    }

    /// Equivalent Brush camera (pinhole, principal point at the centre).
    pub fn to_brush(&self) -> Camera {
        let r = &self.r_w2c;
        // Columns of camera-to-world are the rows of R_w2c.
        let c2w = glam::DMat3::from_cols(
            glam::DVec3::from_array(r[0]),
            glam::DVec3::from_array(r[1]),
            glam::DVec3::from_array(r[2]),
        );
        let rotation = glam::DQuat::from_mat3(&c2w).normalize().as_quat();
        let fov_x = 2.0 * (self.width as f64 / (2.0 * self.fx)).atan();
        let fov_y = 2.0 * (self.height as f64 / (2.0 * self.fy)).atan();
        Camera::new(
            glam::DVec3::from_array(self.eye).as_vec3(),
            rotation,
            fov_x,
            fov_y,
            glam::vec2(
                (self.cx / self.width as f64) as f32,
                (self.cy / self.height as f64) as f32,
            ),
            CameraModel::Pinhole,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn brush_camera_matches_python_projection() {
        let cam = OrbitCamera::new("c", 35.0, 20.0, 2.4, 48.0, 128, 128, 1.0);
        let b = cam.to_brush();
        let w2l = b.world_to_local();
        for p in [[0.1f32, 0.2, -0.3], [0.0, 0.0, 0.0], [-0.4, 0.3, 0.2]] {
            let ours = cam.to_cam(p);
            let theirs = w2l.transform_point3(glam::Vec3::from_array(p));
            for k in 0..3 {
                assert!((ours[k] - theirs[k]).abs() < 1e-5, "{ours:?} vs {theirs:?}");
            }
        }
        let focal = b.focal(glam::uvec2(128, 128));
        assert!((focal.x as f64 - cam.fx).abs() < 1e-3 && (focal.y as f64 - cam.fy).abs() < 1e-3);
    }
}
