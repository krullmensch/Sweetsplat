//! mvsplat-wasm: trains multi-view anamorphic 3D Gaussian Splats in the
//! browser (WebGPU) and natively (wgpu/Metal) on Brush's differentiable
//! rasterizer. The algorithm is a port of the Python pipeline in
//! `src/multiview_splat`; see README.md for deviations.
//!
//! All logic lives in plain Rust modules; `wasm` only adds thin bindings.

pub mod cameras;
pub mod cloud;
pub mod device;
pub mod ingest;
pub mod metrics;
pub mod ply;
pub mod rng;
pub mod sh;
pub mod train;
pub mod types;
pub mod visual_hull;

#[cfg(target_family = "wasm")]
mod wasm;

pub use train::Trainer;
