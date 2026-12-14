# Vendored brush-render

Copied from Brush (https://github.com/ArthurBrussee/brush), `crates/brush-render` at
rev `d43bd1e6b232c4d85112bdf7ad1c317b3973915e`, Apache-2.0 (`LICENSE` is Brush's).
`brush-wasm/Cargo.toml` patches the git source with this path, so `brush-loss`
uses it too. `brush-cube`, `brush-scan` and `brush-sort` stay git deps at that rev.

Why: Chrome on macOS exposes WebGPU `maxStorageBuffersPerShaderStage = 10`.
`project_forward_kernel` bound 12 storage buffers and `project_backwards_kernel`
11 (tensor args plus cubecl's info buffer), so pipeline creation failed in the
browser. Both now bind 10. Reproduce natively with
`MVSPLAT_MAX_STORAGE_BUFFERS=10 cargo test --release`.

## Changes

- `Cargo.toml`: workspace-inherited keys resolved to the values in Brush's root
  manifest at that rev; `brush-cube`/`brush-scan`/`brush-sort` path deps turned
  into git deps at the same rev; `readme` and `[lints] workspace = true` dropped.
- `src/kernels/project_forward.rs`: `num_visible` + `num_intersections` packed into
  one 2-element atomic `counts` buffer (`[0]` visible, `[1]` intersections);
  `opacities` + `depths` packed into one `opacities_depths` buffer (opacities at
  `[global_gid]`, depths at `[depths_offset + write_id]`); new scalar arg
  `depths_offset`.
- `src/render.rs`: new `packed_second_offset` helper; allocates and launches with
  the packed buffers, reads both counts from one buffer, and slices `opacities`
  and the depths back out. The depths offset is padded to the buffer-offset
  alignment so the `opacities` slice is a view, not an extra copy kernel. The
  depths slice (`0..num_visible` upstream) keeps upstream's alignment behaviour.
- `src/bwd/kernels/project_backwards.rs`: `v_raw_opac` + `v_refine_weight` packed
  into one `v_opac_refine` buffer (refine weights at `[refine_offset + row]`),
  also in `write_zero_row`; new scalar arg `refine_offset`.
- `src/bwd/render_bwd.rs`: allocates the packed buffer (refine offset padded the
  same way, so both slices are views) and slices it back into `v_raw_opac` /
  `v_refine_weight`, so `SplatGrads` and the fusion glue are unchanged.

No math changed.
