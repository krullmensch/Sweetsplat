# Vendored cubecl-runtime

Upstream: https://github.com/ArthurBrussee/cubecl branch `brush/fixes-68fff47`,
commit `303a491e6901907e5310fb84fb67b42d287630fd` (the cubecl Brush d43bd1e pins).
License: MIT OR Apache-2.0 (LICENSE-MIT, LICENSE-APACHE).

Changes:
1. `Cargo.toml`: workspace-inherited keys resolved to concrete values; sibling
   cubecl crates point at the same git branch.
2. `src/tune/tuner.rs` (`process_request`): if no autotune candidate produced a
   measurement but at least one ran (`AutotuneError::NotMeasured`), pick the
   first one that ran instead of panicking with "At least one kernel has to
   succeed". In Chrome's WebGPU the profiled window of reduce kernels comes back
   without timestamps, which crashed training on the first step.
