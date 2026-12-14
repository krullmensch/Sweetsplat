//! Convention parity against the Python reference (fixtures from
//! `tests/scripts/make_fixtures.py`): render parity with the PyTorch
//! rasterizer and PLY byte compatibility with `ply_io.save_ply`.

use mvsplat_wasm::{
    cameras::OrbitCamera, device::init_device, metrics::psnr_between, ply, train::render_cloud,
    types::PlyCoord,
};

const FIX: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");

fn fixture(name: &str) -> Vec<u8> {
    std::fs::read(format!("{FIX}/{name}")).unwrap_or_else(|e| panic!("{name}: {e} (run make_fixtures.py)"))
}

fn f32s(bytes: &[u8]) -> Vec<f32> {
    bytes.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect()
}

/// Mirrors `parity.json`: (yaw, pitch, distance, fov), 128 px, bg.
const CAMS: [(f64, f64, f64, f64); 2] = [(35.0, 20.0, 2.4, 48.0), (-120.0, -35.0, 2.0, 40.0)];
const SIZE: u32 = 128;
const BG: [f32; 3] = [0.2, 0.35, 0.5];

#[tokio::test]
async fn render_parity_with_python() {
    let (device, _) = init_device().await.unwrap();
    let cloud = ply::read_ply(&fixture("parity_cloud.ply"), PlyCoord::Yup).unwrap();
    for (k, &(yaw, pitch, dist, fov)) in CAMS.iter().enumerate() {
        let cam = OrbitCamera::new("c", yaw, pitch, dist, fov, SIZE, SIZE, 1.0);
        let ours = render_cloud(&device, &cloud, &cam, BG).await.unwrap();
        let theirs = f32s(&fixture(&format!("parity_{k}.f32")));
        assert_eq!(ours.len(), theirs.len());
        let split = |v: &[f32]| -> (Vec<f32>, Vec<f32>) {
            let rgb = v.chunks_exact(4).flat_map(|p| [p[0], p[1], p[2]]).collect();
            let a = v.chunks_exact(4).map(|p| p[3]).collect();
            (rgb, a)
        };
        let (o_rgb, o_a) = split(&ours);
        let (t_rgb, t_a) = split(&theirs);
        let (p_rgb, p_a) = (psnr_between(&o_rgb, &t_rgb), psnr_between(&o_a, &t_a));
        // Sanity: the cloud must actually cover a good part of the frame.
        let cover = t_a.iter().filter(|&&a| a > 0.5).count() as f64 / t_a.len() as f64;
        eprintln!("camera {k}: PSNR rgb {p_rgb:.2} dB, alpha {p_a:.2} dB (coverage {:.0}%)", cover * 100.0);
        assert!(cover > 0.1, "fixture too sparse");
        assert!(p_rgb >= 35.0 && p_a >= 35.0, "parity too low: rgb {p_rgb:.2}, alpha {p_a:.2}");
    }
}

#[test]
fn ply_bytes_match_python() {
    let yup = fixture("parity_cloud.ply");
    let colmap = fixture("parity_cloud_colmap.ply");
    let cloud = ply::read_ply(&yup, PlyCoord::Yup).unwrap();
    assert_eq!(cloud.len(), 400);
    // yup: identical bytes.
    assert!(ply::save_ply(&cloud, PlyCoord::Yup) == yup, "yup PLY differs from Python");
    // colmap: identical header and values (float32 normalisation may differ by an ulp).
    let ours = ply::save_ply(&cloud, PlyCoord::Colmap);
    assert_eq!(ours.len(), colmap.len());
    let hdr = colmap.windows(11).position(|w| w == b"end_header\n").unwrap() + 11;
    assert_eq!(ours[..hdr], colmap[..hdr]);
    let (a, b) = (f32s(&ours[hdr..]), f32s(&colmap[hdr..]));
    let max_diff = a.iter().zip(&b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    let exact = a.iter().zip(&b).filter(|(x, y)| x == y).count();
    eprintln!("colmap PLY: {exact}/{} floats bit-identical, max abs diff {max_diff:e}", a.len());
    assert!(max_diff < 1e-6);
    // Reading the colmap file back gives the yup cloud.
    let back = ply::read_ply(&colmap, PlyCoord::Colmap).unwrap();
    let d = back.xyz.iter().zip(&cloud.xyz).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max);
    assert!(d == 0.0);
}
