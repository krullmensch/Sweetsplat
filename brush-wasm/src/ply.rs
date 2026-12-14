//! Binary little-endian 3DGS PLY, byte-compatible with `ply_io.save_ply`
//! (INRIA layout, channel-major `f_rest_*`), plus a reader for the same layout.

use std::fmt::Write as _;

use crate::cloud::HostCloud;
use crate::sh::{SH_FLIP_YZ_SIGNS, num_bases};
use crate::types::PlyCoord;

/// Exact 180° rotation about X, `(x, y, z) -> (x, -y, -z)`, converting between
/// the internal Y-up frame and COLMAP's Y-down frame (`_apply_rx180_to_cloud`).
fn apply_rx180(cloud: &HostCloud, inverse: bool) -> HostCloud {
    let mut out = cloud.clone();
    for p in out.xyz.chunks_exact_mut(3) {
        p[1] = -p[1];
        p[2] = -p[2];
    }
    for q in out.quat.chunks_exact_mut(4) {
        let [w, x, y, z] = [q[0], q[1], q[2], q[3]];
        let r = if inverse { [x, -w, z, -y] } else { [-x, w, -z, y] };
        // float32 norm, as numpy computes it for a float32 array.
        let n = (((r[0] * r[0] + r[1] * r[1]) + r[2] * r[2]) + r[3] * r[3])
            .sqrt()
            .max(1e-12);
        for k in 0..4 {
            q[k] = r[k] / n;
        }
    }
    let m = num_bases(cloud.sh_degree);
    for coeffs in out.sh.chunks_exact_mut(m * 3) {
        for (i, c) in coeffs.iter_mut().enumerate() {
            *c *= SH_FLIP_YZ_SIGNS[i / 3];
        }
    }
    out
}

/// Serialise `cloud` (internal Y-up frame) as a PLY in the requested frame.
pub fn save_ply(cloud: &HostCloud, coord: PlyCoord) -> Vec<u8> {
    let converted;
    let c = match coord {
        PlyCoord::Colmap => {
            converted = apply_rx180(cloud, false);
            &converted
        }
        PlyCoord::Yup => cloud,
    };
    let n = c.len();
    let m = c.num_bases();
    let k_rest = m - 1;
    let n_props = 9 + 3 * k_rest + 8;
    let mut header = String::with_capacity(256 + n_props * 24);
    header.push_str("ply\nformat binary_little_endian 1.0\n");
    let _ = writeln!(header, "element vertex {n}");
    for name in ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"] {
        let _ = writeln!(header, "property float {name}");
    }
    for i in 0..3 * k_rest {
        let _ = writeln!(header, "property float f_rest_{i}");
    }
    for name in ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"] {
        let _ = writeln!(header, "property float {name}");
    }
    header.push_str("end_header\n");

    let mut out = Vec::with_capacity(header.len() + n * n_props * 4);
    out.extend_from_slice(header.as_bytes());
    let mut push = |v: f32| out.extend_from_slice(&v.to_le_bytes());
    for i in 0..n {
        for k in 0..3 {
            push(c.xyz[i * 3 + k]);
        }
        for _ in 0..3 {
            push(0.0); // normals
        }
        let sh = &c.sh[i * m * 3..(i + 1) * m * 3];
        for ch in 0..3 {
            push(sh[ch]);
        }
        // Channel-major rest: [R_1..R_k, G_1..G_k, B_1..B_k].
        for ch in 0..3 {
            for b in 1..m {
                push(sh[b * 3 + ch]);
            }
        }
        push(c.logit_opacity[i]);
        for k in 0..3 {
            push(c.log_scale[i * 3 + k]);
        }
        for k in 0..4 {
            push(c.quat[i * 4 + k]);
        }
    }
    out
}

/// Parsed PLY header: vertex count, vertex property names, payload offset.
struct PlyHeader {
    n: usize,
    props: Vec<String>,
    data_offset: usize,
}

/// Scan the header line by line (LF or CRLF; non-UTF-8 lines are decoded
/// lossily so odd `comment`s don't reject a valid file).
fn parse_header(bytes: &[u8]) -> Result<PlyHeader, String> {
    let mut pos = 0usize;
    let mut first = true;
    let mut have_format = false;
    let mut n: Option<usize> = None;
    let mut props: Vec<String> = Vec::new();
    let mut active_vertex = false;
    let mut non_vertex_before = false;
    loop {
        let rest = &bytes[pos..];
        let nl = rest
            .iter()
            .position(|&b| b == b'\n')
            .ok_or("PLY header missing 'end_header'.")?;
        let raw = &rest[..nl];
        pos += nl + 1;
        let line = String::from_utf8_lossy(raw);
        let line = line.trim();
        if first {
            first = false;
            if line != "ply" {
                return Err("Not a PLY file (missing 'ply' magic).".into());
            }
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        match parts.as_slice() {
            ["end_header"] => break,
            ["format", fmt, ..] => {
                if *fmt != "binary_little_endian" {
                    return Err(format!("Only binary_little_endian PLY supported, got: {line}"));
                }
                have_format = true;
            }
            ["element", name, count] => {
                active_vertex = *name == "vertex";
                if active_vertex {
                    if n.is_some() {
                        return Err("PLY has duplicate 'vertex' element.".into());
                    }
                    n = Some(count.parse::<usize>().map_err(|e| format!("Bad vertex count: {e}"))?);
                } else if n.is_none() {
                    // Its payload would precede the vertex rows.
                    non_vertex_before = true;
                }
            }
            ["property", rest @ ..] if active_vertex => match rest {
                [ty, name] if *ty == "float" || *ty == "float32" => props.push(name.to_string()),
                [ty, _] => return Err(format!("Unsupported property type {ty}")),
                _ => return Err(format!("Unsupported vertex property: {line}")),
            },
            _ => {}
        }
    }
    if !have_format {
        return Err("PLY header missing 'format binary_little_endian'.".into());
    }
    let n = n.ok_or("PLY file missing vertex element.")?;
    if non_vertex_before {
        return Err("PLY elements before 'vertex' are not supported.".into());
    }
    Ok(PlyHeader { n, props, data_offset: pos })
}

/// Read a float-only binary little-endian 3DGS PLY back into the internal frame.
pub fn read_ply(bytes: &[u8], coord: PlyCoord) -> Result<HostCloud, String> {
    let PlyHeader { n, props, data_offset } = parse_header(bytes)?;
    let stride = props.len();
    let total_bytes = stride
        .checked_mul(4)
        .and_then(|row| n.checked_mul(row))
        .ok_or("PLY data size overflow.")?;
    let data = &bytes[data_offset..];
    if data.len() < total_bytes {
        return Err("PLY data truncated.".into());
    }
    let idx = |name: &str| props.iter().position(|p| p == name).ok_or(format!("missing {name}"));
    let n_rest = props.iter().filter(|p| p.starts_with("f_rest_")).count();
    if n_rest % 3 != 0 {
        return Err(format!("f_rest_* count {n_rest} is not a multiple of 3."));
    }
    let m = n_rest / 3 + 1;
    let sh_degree = match m {
        1 => 0,
        4 => 1,
        9 => 2,
        16 => 3,
        _ => return Err(format!("Unsupported SH basis count {m}")),
    };
    let get = |i: usize, p: usize| {
        let o = (i * stride + p) * 4;
        f32::from_le_bytes([data[o], data[o + 1], data[o + 2], data[o + 3]])
    };
    let cols = |names: &[&str]| -> Result<Vec<usize>, String> { names.iter().map(|s| idx(s)).collect() };
    let xyz_i = cols(&["x", "y", "z"])?;
    let sc_i = cols(&["scale_0", "scale_1", "scale_2"])?;
    let rot_i = cols(&["rot_0", "rot_1", "rot_2", "rot_3"])?;
    let dc_i = cols(&["f_dc_0", "f_dc_1", "f_dc_2"])?;
    let op_i = idx("opacity")?;
    let rest_i: Vec<usize> = (0..n_rest)
        .map(|k| idx(&format!("f_rest_{k}")))
        .collect::<Result<_, _>>()?;
    let mut cloud = HostCloud {
        sh_degree,
        ..Default::default()
    };
    for i in 0..n {
        cloud.xyz.extend(xyz_i.iter().map(|&p| get(i, p)));
        cloud.log_scale.extend(sc_i.iter().map(|&p| get(i, p)));
        cloud.quat.extend(rot_i.iter().map(|&p| get(i, p)));
        cloud.logit_opacity.push(get(i, op_i));
        cloud.sh.extend(dc_i.iter().map(|&p| get(i, p)));
        for b in 1..m {
            for ch in 0..3 {
                cloud.sh.push(get(i, rest_i[ch * (m - 1) + (b - 1)]));
            }
        }
    }
    Ok(match coord {
        PlyCoord::Colmap => apply_rx180(&cloud, true),
        PlyCoord::Yup => cloud,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn vertex_props(n_rest: usize) -> Vec<String> {
        let mut v: Vec<String> = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        v.extend((0..n_rest).map(|i| format!("f_rest_{i}")));
        v.extend(
            ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
                .iter()
                .map(|s| s.to_string()),
        );
        v
    }

    fn one_splat(sh_degree: u32) -> HostCloud {
        let m = num_bases(sh_degree);
        HostCloud {
            sh_degree,
            xyz: vec![0.1, 0.2, 0.3],
            quat: vec![1.0, 0.0, 0.0, 0.0],
            log_scale: vec![-1.0, -2.0, -3.0],
            logit_opacity: vec![0.5],
            sh: (0..m * 3).map(|i| i as f32 * 0.01).collect(),
        }
    }

    /// Hand-built PLY: custom header text + `n` rows of `stride` floats.
    fn build(header: &str, n_floats: usize) -> Vec<u8> {
        let mut b = header.as_bytes().to_vec();
        b.extend((0..n_floats).flat_map(|i| (i as f32).to_le_bytes()));
        b
    }

    fn hdr(eol: &str, extra_comment: &str, n: usize, props: &[String]) -> String {
        let mut h = format!("ply{eol}format binary_little_endian 1.0{eol}{extra_comment}element vertex {n}{eol}");
        for p in props {
            h.push_str(&format!("property float {p}{eol}"));
        }
        h.push_str(&format!("end_header{eol}"));
        h
    }

    #[test]
    fn roundtrip_all_degrees() {
        for deg in 0..=3 {
            let c = one_splat(deg);
            for coord in [PlyCoord::Yup, PlyCoord::Colmap] {
                let r = read_ply(&save_ply(&c, coord), coord).unwrap();
                assert_eq!(r.sh_degree, deg);
                assert_eq!(r.sh.len(), c.sh.len());
                assert_eq!(r.logit_opacity, c.logit_opacity);
                for (a, b) in r.xyz.iter().zip(&c.xyz) {
                    assert!((a - b).abs() < 1e-6);
                }
            }
        }
    }

    #[test]
    fn save_header_layout() {
        let bytes = save_ply(&one_splat(1), PlyCoord::Yup);
        let end = bytes.windows(11).position(|w| w == b"end_header\n").unwrap();
        let head = std::str::from_utf8(&bytes[..end]).unwrap();
        assert!(head.starts_with("ply\nformat binary_little_endian 1.0\nelement vertex 1\n"));
        assert_eq!(head.matches("property float").count(), 9 + 9 + 8);
        assert!(head.contains("property float f_rest_8\n"));
        assert_eq!(bytes.len() - end - 11, (9 + 9 + 8) * 4);
    }

    #[test]
    fn crlf_header() {
        let props = vertex_props(0);
        let h = hdr("\r\n", "", 1, &props);
        let mut bytes = build(&h, props.len());
        // quaternion rot_0 = 1 so the read is well-formed (values are arbitrary otherwise)
        let c = read_ply(&bytes, PlyCoord::Yup).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c.sh_degree, 0);
        // Payload must start right after "end_header\r\n": first float is 0, x = 0.
        assert_eq!(c.xyz, vec![0.0, 1.0, 2.0]);
        bytes.truncate(bytes.len() - 1);
        assert!(read_ply(&bytes, PlyCoord::Yup).unwrap_err().contains("truncated"));
    }

    #[test]
    fn non_utf8_and_embedded_end_header_comment() {
        let props = vertex_props(0);
        let mut bytes = b"ply\nformat binary_little_endian 1.0\ncomment caf\xe9 end_header\ncomment end_header \n".to_vec();
        // Second comment line has trailing space and starts with "comment": must not terminate.
        bytes.extend(
            format!("element vertex 1\n{}end_header\n", props.iter().map(|p| format!("property float {p}\n")).collect::<String>())
                .as_bytes(),
        );
        bytes.extend((0..props.len()).flat_map(|i| (i as f32).to_le_bytes()));
        let c = read_ply(&bytes, PlyCoord::Yup).unwrap();
        assert_eq!(c.len(), 1);
        assert_eq!(c.xyz, vec![0.0, 1.0, 2.0]);
    }

    #[test]
    fn trailing_non_vertex_element_ignored() {
        let props = vertex_props(0);
        let mut h = hdr("\n", "", 2, &props);
        h = h.replace(
            "end_header\n",
            "element camera 1\nproperty int id\nproperty list uchar int idx\nend_header\n",
        );
        let mut bytes = build(&h, props.len() * 2);
        bytes.extend_from_slice(&[7u8; 9]); // trailing camera payload
        let c = read_ply(&bytes, PlyCoord::Yup).unwrap();
        assert_eq!(c.len(), 2);
        assert_eq!(c.xyz[3..6], [props.len() as f32, props.len() as f32 + 1.0, props.len() as f32 + 2.0]);
    }

    #[test]
    fn element_before_vertex_rejected() {
        let props = vertex_props(0);
        let h = hdr("\n", "", 1, &props).replace("element vertex", "element camera 1\nproperty int id\nelement vertex");
        let bytes = build(&h, props.len());
        assert!(read_ply(&bytes, PlyCoord::Yup).unwrap_err().contains("before"));
    }

    #[test]
    fn missing_or_wrong_format() {
        let props = vertex_props(0);
        let h = hdr("\n", "", 1, &props).replace("format binary_little_endian 1.0\n", "");
        assert!(read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err().contains("format"));
        let h = hdr("\n", "", 1, &props).replace("binary_little_endian", "ascii");
        assert!(read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err().contains("binary_little_endian"));
    }

    #[test]
    fn duplicate_vertex_element_rejected() {
        let props = vertex_props(0);
        let h = hdr("\n", "", 1, &props).replace("end_header\n", "element vertex 1\nend_header\n");
        assert!(read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err().contains("duplicate"));
    }

    #[test]
    fn huge_vertex_count_is_error_not_wrap() {
        let props = vertex_props(0);
        let h = hdr("\n", "", usize::MAX / 2, &props);
        let err = read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err();
        assert!(err.contains("overflow") || err.contains("truncated"), "{err}");
        let h = hdr("\n", "", 1usize << 40, &props);
        let err = read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err();
        assert!(err.contains("overflow") || err.contains("truncated"), "{err}");
    }

    #[test]
    fn bad_rest_count_rejected() {
        let props = vertex_props(4); // 4 % 3 != 0
        let h = hdr("\n", "", 1, &props);
        let err = read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err();
        assert!(err.contains("multiple of 3"), "{err}");
        let props = vertex_props(6); // m = 3, not a valid SH basis count
        let h = hdr("\n", "", 1, &props);
        assert!(read_ply(&build(&h, props.len()), PlyCoord::Yup).is_err());
    }

    #[test]
    fn non_float_vertex_property_rejected() {
        let props = vertex_props(0);
        let h = hdr("\n", "", 1, &props).replace("property float x\n", "property int x\n");
        assert!(read_ply(&build(&h, props.len()), PlyCoord::Yup).unwrap_err().contains("Unsupported"));
    }

    #[test]
    fn no_end_header_and_bad_magic() {
        assert!(read_ply(b"ply\nformat binary_little_endian 1.0\n", PlyCoord::Yup).is_err());
        assert!(read_ply(b"nope\nend_header\n", PlyCoord::Yup).unwrap_err().contains("magic"));
    }
}
