//! 3D-to-UV directional shadow sweep and contour-hybrid signed distance field baker.
//!
//! Rasterizes primary `[0, 1]^2` UV texels to world-space surface positions, normals, and optional
//! per-corner bias, sweeps directional illumination across `[0, 180]` degrees in a reference frame
//! with optional BVH raycast occlusion and authored 2D contour keyframes, computes exact 2D
//! Felzenszwalb-Huttenlocher signed Euclidean distance fields with optional masked Gaussian
//! smoothing, interpolates smooth zero-crossings into a `[0, 1]` threshold map compatible with
//! directional threshold shading, and supports exact bilateral UV mirroring and Voronoi dilation.

use glam::DVec3;
use rayon::prelude::*;
use serde::Serialize;

use crate::mesh::vertex_normals;
use crate::rays::Rays;
use crate::threshold_map::{FrameDistance, MonotonicMode, signed_distance_edt};
use crate::uv_raster;

const FRAME_ORTHO_TOL: f64 = 1e-3;
const FRAME_MIN_NORM: f64 = 1e-6;
const MIN_RAY_BIAS: f64 = 1e-6;
const ANGLE_MATCH_EPS: f64 = 1e-6;

/// How authored 2D contour keyframes combine with the 3D directional sweep.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum KeyframeMode {
    /// Replace the 3D sweep mask at matching angles strictly with the authored keyframe
    /// (ignoring `keyframe_blend` and skipping 3D raycasts).
    Replace,
    /// Blend the exact 2D signed distance fields of the 3D sweep and the authored keyframe
    /// by `keyframe_blend` (`0.0` = 3D sweep only, `1.0` = keyframe only).
    Blend,
}

impl KeyframeMode {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "replace" => Ok(Self::Replace),
            "blend" => Ok(Self::Blend),
            _ => Err(format!("unknown keyframe_mode {name:?}; expected 'replace' or 'blend'")),
        }
    }
}

/// Target mesh whose primary `[0, 1]^2` UV tile receives the baked directional shadow threshold map.
pub struct SdfMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub corner_points: &'a [u32],
    pub corner_uvs: &'a [[f32; 2]],
    pub corner_triangles: &'a [[u32; 3]],
    pub corner_normals: Option<&'a [[f32; 3]]>,
    pub use_geometric_normals: bool,
    pub corner_bias: Option<&'a [f32]>,
}

/// Optional external occluder geometry for BVH shadow raycasting.
pub struct SdfOccluder<'a> {
    pub positions: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
}

/// Optional authored 2D binary keyframe mask (`0` = shadowed, nonzero = lit) at a sweep angle in `[0, 180]` deg.
pub struct KeyframeMask<'a> {
    pub angle_deg: f64,
    pub mask: &'a [u8],
}

/// Orthonormal reference basis (`right`, `up`, `forward`) in which directional light yaw is measured.
///
/// Matches the directional threshold shader convention:
/// - `0 deg` points along `+forward`
/// - `+90 deg` points along `+right`
/// - `180 deg` points along `-forward`
#[derive(Clone, Copy, Debug)]
pub struct ReferenceFrame {
    pub right: [f64; 3],
    pub up: [f64; 3],
    pub forward: [f64; 3],
}

impl Default for ReferenceFrame {
    fn default() -> Self {
        Self {
            right: [1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        }
    }
}

/// Configuration for `bake_shadow_sdf`.
#[derive(Clone, Debug)]
pub struct ShadowSdfOptions {
    pub width: u32,
    pub height: u32,
    pub angles_deg: Vec<f64>,
    pub elevation_deg: f64,
    pub frame: ReferenceFrame,
    pub self_shadow: bool,
    pub shadow_bias_m: f64,
    pub keyframe_mode: KeyframeMode,
    pub keyframe_blend: f64,
    pub smooth_sigma_px: f64,
    pub monotonic: MonotonicMode,
    pub mirror_u: bool,
    pub bleed_px: u32,
}

/// Pure deterministic diagnostic report emitted alongside the baked shadow threshold map.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct ShadowSdfReport {
    pub width: u32,
    pub height: u32,
    pub total_texels: usize,
    pub baked_texels: usize,
    pub coverage_ratio: f64,
    pub angle_steps: usize,
    pub angles_deg: Vec<f64>,
    pub min_threshold: f64,
    pub max_threshold: f64,
    pub mean_threshold: f64,
    pub non_monotonic_pixels: usize,
    pub occluded_fraction: f64,
    pub mirror_u: bool,
    pub raw_symmetry_max_error: Option<f64>,
    pub symmetry_max_error: Option<f64>,
    pub keyframe_angles_deg: Vec<f64>,
}

/// Baked float32 threshold map (`[0, 1]`), primary-tile coverage mask, and deterministic diagnostics.
pub struct ShadowSdfOutput {
    pub thresholds: Vec<f32>,
    pub mask: Vec<u8>,
    pub report: ShadowSdfReport,
}

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn clamp_pixel_bound(value: f64, upper: usize) -> usize {
    if value <= 0.0 {
        0
    } else if value >= usize_to_f64(upper) {
        upper
    } else {
        value as usize
    }
}

fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax).mul_add(py - ay, -(by - ay) * (px - ax))
}

#[derive(Clone, Copy)]
struct UnitFrame {
    right: DVec3,
    up: DVec3,
    forward: DVec3,
}

fn validate_and_normalize_frame(frame: ReferenceFrame) -> Result<UnitFrame, String> {
    let parse_axis = |arr: [f64; 3], name: &str| -> Result<DVec3, String> {
        if !arr.iter().all(|v| v.is_finite()) {
            return Err(format!("reference_frame.{name} must contain only finite values"));
        }
        let v = DVec3::from(arr);
        let len = v.length();
        if !len.is_finite() || len <= FRAME_MIN_NORM {
            return Err(format!("reference_frame.{name} must have nonzero length"));
        }
        Ok(v / len)
    };
    let right = parse_axis(frame.right, "right")?;
    let up = parse_axis(frame.up, "up")?;
    let forward = parse_axis(frame.forward, "forward")?;

    if right.dot(up).abs() > FRAME_ORTHO_TOL
        || right.dot(forward).abs() > FRAME_ORTHO_TOL
        || up.dot(forward).abs() > FRAME_ORTHO_TOL
    {
        return Err("reference_frame axes (right, up, forward) must be mutually orthogonal".to_owned());
    }
    let det = right.cross(up).dot(forward);
    if det <= 0.0 {
        return Err("reference_frame axes (right, up, forward) must be right-handed".to_owned());
    }
    if det < 1.0 - FRAME_ORTHO_TOL {
        return Err("reference_frame axes are degenerate or coplanar".to_owned());
    }
    Ok(UnitFrame { right, up, forward })
}

fn validate_options(options: &ShadowSdfOptions) -> Result<(usize, UnitFrame), String> {
    if options.width == 0 || options.height == 0 {
        return Err("width and height must be positive".to_owned());
    }
    let pixel_count = (options.width as usize)
        .checked_mul(options.height as usize)
        .ok_or_else(|| "image dimensions overflow".to_owned())?;

    if options.angles_deg.len() < 2 {
        return Err(format!(
            "angles_deg must contain at least 2 sweep angles, got {}",
            options.angles_deg.len()
        ));
    }
    for (idx, &a) in options.angles_deg.iter().enumerate() {
        if !a.is_finite() || !(0.0..=180.0).contains(&a) {
            return Err(format!("angles_deg[{idx}]={a} must be finite and within [0, 180]"));
        }
        if idx > 0 && a <= options.angles_deg[idx - 1] {
            return Err(format!(
                "angles_deg must be strictly increasing; got angles_deg[{}]={} >= angles_deg[{idx}]={a}",
                idx - 1,
                options.angles_deg[idx - 1]
            ));
        }
    }
    if !(options.elevation_deg.is_finite() && -90.0 < options.elevation_deg && options.elevation_deg < 90.0) {
        return Err(format!(
            "elevation_deg must be finite and strictly within (-90, 90); got {}",
            options.elevation_deg
        ));
    }
    if !options.shadow_bias_m.is_finite() || options.shadow_bias_m < 0.0 {
        return Err(format!(
            "shadow_bias_m must be finite and >= 0; got {}",
            options.shadow_bias_m
        ));
    }
    if !options.keyframe_blend.is_finite() || !(0.0..=1.0).contains(&options.keyframe_blend) {
        return Err(format!(
            "keyframe_blend must be finite and within [0, 1]; got {}",
            options.keyframe_blend
        ));
    }
    if !options.smooth_sigma_px.is_finite() || options.smooth_sigma_px < 0.0 {
        return Err(format!(
            "smooth_sigma_px must be finite and >= 0; got {}",
            options.smooth_sigma_px
        ));
    }
    let unit_frame = validate_and_normalize_frame(options.frame)?;
    Ok((pixel_count, unit_frame))
}

fn validate_mesh_and_occluder(mesh: &SdfMesh<'_>, occluder: Option<&SdfOccluder<'_>>) -> Result<(), String> {
    if mesh.corner_points.len() != mesh.corner_uvs.len() {
        return Err(format!(
            "corner_points length ({}) does not match corner_uvs length ({})",
            mesh.corner_points.len(),
            mesh.corner_uvs.len()
        ));
    }
    if let Some(norms) = mesh.corner_normals
        && norms.len() != mesh.corner_uvs.len()
    {
        return Err(format!(
            "corner_normals length ({}) does not match corner_uvs length ({})",
            norms.len(),
            mesh.corner_uvs.len()
        ));
    }
    if let Some(biases) = mesh.corner_bias
        && biases.len() != mesh.corner_uvs.len()
    {
        return Err(format!(
            "corner_bias length ({}) does not match corner_uvs length ({})",
            biases.len(),
            mesh.corner_uvs.len()
        ));
    }
    if mesh.positions.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
        return Err("positions must contain only finite values".to_owned());
    }
    if mesh.corner_uvs.iter().any(|uv| !uv.iter().all(|v| v.is_finite())) {
        return Err("corner_uvs must contain only finite values".to_owned());
    }
    if let Some(norms) = mesh.corner_normals
        && norms.iter().any(|n| !n.iter().all(|v| v.is_finite()))
    {
        return Err("corner_normals must contain only finite values".to_owned());
    }
    if let Some(biases) = mesh.corner_bias
        && biases.iter().any(|v| !v.is_finite())
    {
        return Err("corner_bias must contain only finite values".to_owned());
    }
    if let Some(&bad) = mesh.corner_points.iter().find(|&&p| p as usize >= mesh.positions.len()) {
        return Err(format!(
            "corner_points reference vertex {bad}; valid vertices are 0..{}",
            mesh.positions.len()
        ));
    }
    if let Some(&bad) = mesh
        .corner_triangles
        .as_flattened()
        .iter()
        .find(|&&c| c as usize >= mesh.corner_uvs.len())
    {
        return Err(format!(
            "corner_triangles reference corner {bad}; valid corners are 0..{}",
            mesh.corner_uvs.len()
        ));
    }
    if let Some(occ) = occluder {
        if occ.positions.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
            return Err("occluder positions must contain only finite values".to_owned());
        }
        if let Some(&bad) = occ
            .triangles
            .as_flattened()
            .iter()
            .find(|&&v| v as usize >= occ.positions.len())
        {
            return Err(format!(
                "occluder triangles reference vertex {bad}; valid vertices are 0..{}",
                occ.positions.len()
            ));
        }
    }
    Ok(())
}

fn validate_keyframes(keyframes: &[KeyframeMask<'_>], pixel_count: usize) -> Result<(), String> {
    for (idx, kf) in keyframes.iter().enumerate() {
        if !kf.angle_deg.is_finite() || !(0.0..=180.0).contains(&kf.angle_deg) {
            return Err(format!(
                "keyframe_masks[{idx}] angle {} must be finite and within [0, 180]",
                kf.angle_deg
            ));
        }
        if kf.mask.len() != pixel_count {
            return Err(format!(
                "keyframe_masks[{idx}] length ({}) does not match width*height ({pixel_count})",
                kf.mask.len()
            ));
        }
    }
    for i in 0..keyframes.len() {
        for j in (i + 1)..keyframes.len() {
            if (keyframes[i].angle_deg - keyframes[j].angle_deg).abs() <= ANGLE_MATCH_EPS {
                return Err(format!(
                    "duplicate keyframe angle {} deg in keyframe_masks",
                    keyframes[i].angle_deg
                ));
            }
        }
    }
    Ok(())
}

fn validate_inputs(
    mesh: &SdfMesh<'_>,
    occluder: Option<&SdfOccluder<'_>>,
    keyframes: &[KeyframeMask<'_>],
    options: &ShadowSdfOptions,
) -> Result<(usize, UnitFrame), String> {
    let (pixel_count, unit_frame) = validate_options(options)?;
    validate_mesh_and_occluder(mesh, occluder)?;
    validate_keyframes(keyframes, pixel_count)?;
    Ok((pixel_count, unit_frame))
}

#[derive(Clone, Copy)]
struct TexelSample {
    pos: DVec3,
    normal: DVec3,
    geom_normal: DVec3,
    bias: f64,
}

struct TriAttrs {
    pos: [DVec3; 3],
    nrm: [DVec3; 3],
    geom_n: DVec3,
    bias: [f64; 3],
}

fn triangle_attrs(
    mesh: &SdfMesh<'_>,
    corners: [u32; 3],
    verts: [u32; 3],
    fallback_vn: Option<&[[f32; 3]]>,
) -> TriAttrs {
    let [c0, c1, c2] = corners;
    let [v0, v1, v2] = verts;
    let p0 = DVec3::from(mesh.positions[v0 as usize].map(f64::from));
    let p1 = DVec3::from(mesh.positions[v1 as usize].map(f64::from));
    let p2 = DVec3::from(mesh.positions[v2 as usize].map(f64::from));
    let geom_n = (p1 - p0).cross(p2 - p0).try_normalize().unwrap_or(DVec3::Z);

    let nrm = if mesh.use_geometric_normals {
        [geom_n, geom_n, geom_n]
    } else if let Some(cn) = mesh.corner_normals {
        [
            DVec3::from(cn[c0 as usize].map(f64::from)),
            DVec3::from(cn[c1 as usize].map(f64::from)),
            DVec3::from(cn[c2 as usize].map(f64::from)),
        ]
    } else {
        let vn = fallback_vn.expect("fallback normals");
        [
            DVec3::from(vn[v0 as usize].map(f64::from)),
            DVec3::from(vn[v1 as usize].map(f64::from)),
            DVec3::from(vn[v2 as usize].map(f64::from)),
        ]
    };

    let bias = mesh.corner_bias.map_or([0.0; 3], |cb| {
        [
            f64::from(cb[c0 as usize]),
            f64::from(cb[c1 as usize]),
            f64::from(cb[c2 as usize]),
        ]
    });

    TriAttrs {
        pos: [p0, p1, p2],
        nrm,
        geom_n,
        bias,
    }
}

fn rasterize_texels(
    mesh: &SdfMesh<'_>,
    width: usize,
    height: usize,
) -> (Vec<Option<TexelSample>>, Vec<u8>, Vec<[u32; 3]>) {
    let point_tris: Vec<[u32; 3]> = mesh
        .corner_triangles
        .iter()
        .map(|&[c0, c1, c2]| {
            [
                mesh.corner_points[c0 as usize],
                mesh.corner_points[c1 as usize],
                mesh.corner_points[c2 as usize],
            ]
        })
        .collect();

    let fallback_vert_normals = if mesh.use_geometric_normals || mesh.corner_normals.is_some() {
        None
    } else {
        Some(vertex_normals(mesh.positions, &point_tris))
    };

    let wf = usize_to_f64(width);
    let hf = usize_to_f64(height);
    let pixel_count = width * height;
    let mut samples = vec![None; pixel_count];
    let mut mask = vec![0_u8; pixel_count];

    for (tri_idx, &corners) in mesh.corner_triangles.iter().enumerate() {
        let [c0, c1, c2] = corners;
        let (uv0, uv1, uv2) = (
            mesh.corner_uvs[c0 as usize],
            mesh.corner_uvs[c1 as usize],
            mesh.corner_uvs[c2 as usize],
        );
        // Restrict rasterization to the primary [0, 1]^2 tile so +1.0 U shifted stacked islands
        // never overwrite the primary chart.
        let uc = (f64::from(uv0[0]) + f64::from(uv1[0]) + f64::from(uv2[0])) / 3.0;
        let vc = (f64::from(uv0[1]) + f64::from(uv1[1]) + f64::from(uv2[1])) / 3.0;
        if !(0.0..=1.0).contains(&uc) || !(0.0..=1.0).contains(&vc) {
            continue;
        }

        let (ax, ay) = (f64::from(uv0[0]) * wf, f64::from(uv0[1]) * hf);
        let (mut bx, mut by) = (f64::from(uv1[0]) * wf, f64::from(uv1[1]) * hf);
        let (mut cx, mut cy) = (f64::from(uv2[0]) * wf, f64::from(uv2[1]) * hf);
        let mut area = edge_fn(ax, ay, bx, by, cx, cy);
        if area.abs() <= 1e-12 {
            continue;
        }
        let flipped = area < 0.0;
        if flipped {
            std::mem::swap(&mut bx, &mut cx);
            std::mem::swap(&mut by, &mut cy);
            area = -area;
        }
        let min_x = clamp_pixel_bound(ax.min(bx).min(cx).floor(), width);
        let max_x = clamp_pixel_bound(ax.max(bx).max(cx).ceil(), width);
        let min_y = clamp_pixel_bound(ay.min(by).min(cy).floor(), height);
        let max_y = clamp_pixel_bound(ay.max(by).max(cy).ceil(), height);
        if min_x >= max_x || min_y >= max_y {
            continue;
        }

        let attrs = triangle_attrs(mesh, corners, point_tris[tri_idx], fallback_vert_normals.as_deref());
        let tol = -1e-9 * area;
        for row in min_y..max_y {
            let py = usize_to_f64(row) + 0.5;
            let row_offset = row * width;
            for col in min_x..max_x {
                let idx = row_offset + col;
                if samples[idx].is_some() {
                    continue;
                }
                let px = usize_to_f64(col) + 0.5;
                let w2 = edge_fn(ax, ay, bx, by, px, py);
                let w0 = edge_fn(bx, by, cx, cy, px, py);
                let w1 = edge_fn(cx, cy, ax, ay, px, py);
                if w0 >= tol && w1 >= tol && w2 >= tol {
                    let s0 = w0.max(0.0);
                    let (s1, s2) = if flipped {
                        (w2.max(0.0), w1.max(0.0))
                    } else {
                        (w1.max(0.0), w2.max(0.0))
                    };
                    let sum = s0 + s1 + s2;
                    let (f0, f1, f2) = if sum > 0.0 {
                        (s0 / sum, s1 / sum, s2 / sum)
                    } else {
                        (1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0)
                    };
                    let pos = attrs.pos[0] * f0 + attrs.pos[1] * f1 + attrs.pos[2] * f2;
                    let normal = (attrs.nrm[0] * f0 + attrs.nrm[1] * f1 + attrs.nrm[2] * f2)
                        .try_normalize()
                        .unwrap_or(attrs.geom_n);
                    let bias = f2.mul_add(attrs.bias[2], f1.mul_add(attrs.bias[1], f0 * attrs.bias[0]));
                    samples[idx] = Some(TexelSample {
                        pos,
                        normal,
                        geom_normal: attrs.geom_n,
                        bias,
                    });
                    mask[idx] = 255;
                }
            }
        }
    }

    (samples, mask, point_tris)
}

fn light_direction(frame: UnitFrame, angle_deg: f64, elevation_deg: f64, side_sign: f64) -> DVec3 {
    let (sin_y, cos_y) = if angle_deg == 0.0 {
        (0.0, 1.0)
    } else if (angle_deg - 90.0).abs() <= 1e-12 {
        (1.0, 0.0)
    } else if (angle_deg - 180.0).abs() <= 1e-12 {
        (0.0, -1.0)
    } else {
        angle_deg.to_radians().sin_cos()
    };
    let (sin_e, cos_e) = if elevation_deg == 0.0 {
        (0.0, 1.0)
    } else {
        elevation_deg.to_radians().sin_cos()
    };
    let dir = frame.forward * (cos_e * cos_y) + frame.right * (side_sign * cos_e * sin_y) + frame.up * sin_e;
    dir.normalize()
}

struct MergedAngles<'a> {
    angles_deg: Vec<f64>,
    keyframes: Vec<Option<&'a [u8]>>,
}

fn merge_angles<'a>(sweep_angles: &[f64], keyframes: &[KeyframeMask<'a>]) -> MergedAngles<'a> {
    let mut entries: Vec<(f64, Option<&'a [u8]>)> = sweep_angles.iter().map(|&a| (a, None)).collect();
    for kf in keyframes {
        if let Some(slot) = entries
            .iter_mut()
            .find(|(a, _)| (*a - kf.angle_deg).abs() <= ANGLE_MATCH_EPS)
        {
            slot.1 = Some(kf.mask);
        } else {
            entries.push((kf.angle_deg, Some(kf.mask)));
        }
    }
    entries.sort_by(|a, b| a.0.total_cmp(&b.0));
    let angles_deg = entries.iter().map(|(a, _)| *a).collect();
    let kf_slots = entries.into_iter().map(|(_, m)| m).collect();
    MergedAngles {
        angles_deg,
        keyframes: kf_slots,
    }
}

fn mirror_mask_u(mask: &[u8], width: usize, height: usize) -> Vec<u8> {
    let mut out = vec![0_u8; width * height];
    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            out[row + x] = mask[row + (width - 1 - x)];
        }
    }
    out
}

fn gaussian_kernel_1d(sigma: f64) -> Vec<f64> {
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let radius = (3.0 * sigma).ceil().max(1.0) as usize;
    let inv_two_sigma_sq = 0.5 / (sigma * sigma);
    let mut weights = Vec::with_capacity(radius + 1);
    for d in 0..=radius {
        let df = usize_to_f64(d);
        weights.push((-df * df * inv_two_sigma_sq).exp());
    }
    weights
}

/// Separable normalized Gaussian smoothing on a scalar 2D field restricted to `uv_mask != 0`.
fn smooth_field_masked(values: &[f64], mask: &[u8], width: usize, height: usize, sigma: f64) -> Vec<f64> {
    if sigma <= 0.0 {
        return values.to_vec();
    }
    let kernel = gaussian_kernel_1d(sigma);
    let radius = kernel.len() - 1;
    let pixel_count = width * height;

    // Horizontal pass.
    let mut horiz = vec![0.0_f64; pixel_count];
    horiz.par_chunks_exact_mut(width).enumerate().for_each(|(y, dst_row)| {
        let base = y * width;
        for x in 0..width {
            if mask[base + x] == 0 {
                continue;
            }
            let mut sum = kernel[0] * values[base + x];
            let mut wsum = kernel[0];
            for (d, &w) in kernel.iter().enumerate().skip(1) {
                if x >= d {
                    let idx = base + x - d;
                    if mask[idx] != 0 {
                        sum = w.mul_add(values[idx], sum);
                        wsum += w;
                    }
                }
                if x + d < width {
                    let idx = base + x + d;
                    if mask[idx] != 0 {
                        sum = w.mul_add(values[idx], sum);
                        wsum += w;
                    }
                }
            }
            dst_row[x] = if wsum > 0.0 { sum / wsum } else { values[base + x] };
        }
    });

    // Vertical pass.
    let mut out = vec![0.0_f64; pixel_count];
    out.par_chunks_exact_mut(width).enumerate().for_each(|(y, dst_row)| {
        let base = y * width;
        let y_lo = y.saturating_sub(radius);
        let y_hi = (y + radius).min(height - 1);
        for x in 0..width {
            if mask[base + x] == 0 {
                continue;
            }
            let mut sum = 0.0_f64;
            let mut wsum = 0.0_f64;
            for ny in y_lo..=y_hi {
                let idx = ny * width + x;
                if mask[idx] != 0 {
                    let w = kernel[y.abs_diff(ny)];
                    sum = w.mul_add(horiz[idx], sum);
                    wsum += w;
                }
            }
            dst_row[x] = if wsum > 0.0 { sum / wsum } else { horiz[base + x] };
        }
    });
    out
}

fn smooth_frame_distance(fd: FrameDistance, mask: &[u8], width: usize, height: usize, sigma: f64) -> FrameDistance {
    if sigma <= 0.0 {
        return fd;
    }
    match fd {
        FrameDistance::AllLit => FrameDistance::AllLit,
        FrameDistance::AllShadowed => FrameDistance::AllShadowed,
        FrameDistance::Signed { values, .. } => {
            let smoothed = smooth_field_masked(&values, mask, width, height, sigma);
            let mut max_lit = 0.0_f64;
            let mut max_shadow = 0.0_f64;
            let mut any_lit = false;
            let mut any_shadow = false;
            for (i, &v) in smoothed.iter().enumerate() {
                if mask[i] == 0 {
                    continue;
                }
                if v >= 0.0 {
                    any_lit = true;
                    max_lit = max_lit.max(v);
                } else {
                    any_shadow = true;
                    max_shadow = max_shadow.max(-v);
                }
            }
            if !any_lit {
                FrameDistance::AllShadowed
            } else if !any_shadow {
                FrameDistance::AllLit
            } else {
                FrameDistance::Signed {
                    values: smoothed,
                    max_lit,
                    max_shadow,
                }
            }
        }
    }
}

fn blend_binary_with_keyframe(
    mask_3d: &[u8],
    mask_kf: &[u8],
    uv_mask: &[u8],
    width: usize,
    height: usize,
    blend: f64,
) -> Vec<u8> {
    if blend <= 0.0 {
        return mask_3d.to_vec();
    }
    if blend >= 1.0 {
        return mask_kf
            .iter()
            .zip(uv_mask)
            .map(|(&k, &u)| u8::from(u != 0 && k != 0) * 255)
            .collect();
    }
    let sdf_3d = signed_distance_edt(mask_3d, width, height, Some(uv_mask));
    let sdf_kf = signed_distance_edt(mask_kf, width, height, Some(uv_mask));
    let fallback_dist = (usize_to_f64(width).hypot(usize_to_f64(height))).max(1.0);
    let sample = |fd: &FrameDistance, idx: usize| -> f64 {
        match fd {
            FrameDistance::AllLit => fallback_dist,
            FrameDistance::AllShadowed => -fallback_dist,
            FrameDistance::Signed { values, .. } => values[idx],
        }
    };
    let w_3d = 1.0 - blend;
    let mut out = vec![0_u8; width * height];
    for (i, slot) in out.iter_mut().enumerate() {
        if uv_mask[i] == 0 {
            continue;
        }
        let d = blend.mul_add(sample(&sdf_kf, i), w_3d * sample(&sdf_3d, i));
        *slot = if d >= 0.0 { 255 } else { 0 };
    }
    out
}

struct SweepResult {
    thresholds: Vec<f32>,
    non_monotonic_mask: Vec<u8>,
    occluded_count: usize,
    ray_eval_count: usize,
}

fn evaluate_3d_mask(
    samples: &[Option<TexelSample>],
    light_dir: DVec3,
    self_bvh: Option<&Rays<'_>>,
    occ_bvh: Option<&Rays<'_>>,
    ray_bias_m: f64,
    ray_max_dist: f64,
) -> (Vec<u8>, usize, usize) {
    let results: Vec<(u8, bool, bool)> = samples
        .par_iter()
        .map(|slot| {
            let Some(s) = slot else {
                return (0_u8, false, false);
            };
            let nl = s.normal.dot(light_dir) + s.bias;
            if nl <= 0.0 {
                return (0_u8, false, false);
            }
            let geom_nl = s.geom_normal.dot(light_dir);
            let scale = s.pos.abs().max_element().max(1.0);
            let eps = ray_bias_m.max(MIN_RAY_BIAS * scale);
            let mut cast = false;
            if let Some(rays) = self_bvh
                && geom_nl > 0.0
            {
                cast = true;
                let origin = s.pos + s.geom_normal * eps + light_dir * (0.25 * eps);
                if rays.any_hit_within(origin, light_dir, 0.0, ray_max_dist) {
                    return (0_u8, true, true);
                }
            }
            if let Some(rays) = occ_bvh {
                cast = true;
                let n_off = if geom_nl >= 0.0 { s.geom_normal } else { s.normal };
                let origin = s.pos + n_off * eps + light_dir * (0.25 * eps);
                if rays.any_hit_within(origin, light_dir, 0.0, ray_max_dist) {
                    return (0_u8, true, true);
                }
            }
            (255_u8, cast, false)
        })
        .collect();

    let mut mask = Vec::with_capacity(samples.len());
    let mut ray_evals = 0_usize;
    let mut occluded = 0_usize;
    for (lit, cast, hit) in results {
        mask.push(lit);
        if cast {
            ray_evals += 1;
        }
        if hit {
            occluded += 1;
        }
    }
    (mask, occluded, ray_evals)
}

fn build_monotonic_masks(masks: &[Vec<u8>], pixel_count: usize, mode: MonotonicMode) -> Vec<Vec<u8>> {
    let n = masks.len();
    let mut out = vec![vec![0_u8; pixel_count]; n];
    match mode {
        MonotonicMode::FirstShadow => {
            for (dst, &src) in out[0].iter_mut().zip(&masks[0]) {
                *dst = u8::from(src != 0);
            }
            for k in 1..n {
                let (prev, curr) = out.split_at_mut(k);
                let prev_row = &prev[k - 1];
                let curr_row = &mut curr[0];
                let src_row = &masks[k];
                for i in 0..pixel_count {
                    curr_row[i] = u8::from(prev_row[i] != 0 && src_row[i] != 0);
                }
            }
        }
        MonotonicMode::LastLit => {
            for (dst, &src) in out[n - 1].iter_mut().zip(&masks[n - 1]) {
                *dst = u8::from(src != 0);
            }
            for k in (0..n - 1).rev() {
                let (prefix, suffix) = out.split_at_mut(k + 1);
                let curr_row = &mut prefix[k];
                let next_row = &suffix[0];
                let src_row = &masks[k];
                for i in 0..pixel_count {
                    curr_row[i] = u8::from(next_row[i] != 0 || src_row[i] != 0);
                }
            }
        }
    }
    out
}

fn non_monotonic_mask(masks: &[Vec<u8>], uv_mask: &[u8]) -> Vec<u8> {
    let mut flags = vec![0_u8; uv_mask.len()];
    for (i, &cov) in uv_mask.iter().enumerate() {
        if cov == 0 {
            continue;
        }
        let mut prev = masks[0][i] != 0;
        for frame in &masks[1..] {
            let cur = frame[i] != 0;
            if cur && !prev {
                flags[i] = 1;
                break;
            }
            prev = cur;
        }
    }
    flags
}

fn interval_alpha(a: &FrameDistance, b: &FrameDistance, pixel: usize) -> f64 {
    match (a, b) {
        (FrameDistance::Signed { values: a_vals, .. }, FrameDistance::Signed { values: b_vals, .. }) => {
            let da = a_vals[pixel].max(0.0);
            let db = (-b_vals[pixel]).max(0.0);
            if da + db > 0.0 { da / (da + db) } else { 0.5 }
        }
        (
            FrameDistance::AllLit,
            FrameDistance::Signed {
                values: b_vals,
                max_shadow,
                ..
            },
        ) => {
            let db = (-b_vals[pixel]).max(0.0);
            1.0 - db / (max_shadow + 0.5)
        }
        (
            FrameDistance::Signed {
                values: a_vals,
                max_lit,
                ..
            },
            FrameDistance::AllShadowed,
        ) => {
            let da = a_vals[pixel].max(0.0);
            da / (max_lit + 0.5)
        }
        _ => 0.5,
    }
}

fn enforce_monotonic_sdfs(sdfs: &mut [FrameDistance], uv_mask: &[u8], mode: MonotonicMode) {
    let n = sdfs.len();
    let pixel_count = uv_mask.len();
    // Only adjust adjacent Signed pairs so smoothed zero-crossings stay strictly monotonic in angle.
    match mode {
        MonotonicMode::FirstShadow => {
            for k in 1..n {
                let (left, right) = sdfs.split_at_mut(k);
                if let (
                    FrameDistance::Signed { values: prev, .. },
                    FrameDistance::Signed {
                        values: curr,
                        max_lit,
                        max_shadow,
                    },
                ) = (&left[k - 1], &mut right[0])
                {
                    let mut ml = 0.0_f64;
                    let mut ms = 0.0_f64;
                    for i in 0..pixel_count {
                        if uv_mask[i] == 0 {
                            continue;
                        }
                        if curr[i] > prev[i] {
                            curr[i] = prev[i];
                        }
                        if curr[i] >= 0.0 {
                            ml = ml.max(curr[i]);
                        } else {
                            ms = ms.max(-curr[i]);
                        }
                    }
                    *max_lit = ml;
                    *max_shadow = ms;
                }
            }
        }
        MonotonicMode::LastLit => {
            for k in (0..n - 1).rev() {
                let (left, right) = sdfs.split_at_mut(k + 1);
                if let (
                    FrameDistance::Signed {
                        values: curr,
                        max_lit,
                        max_shadow,
                    },
                    FrameDistance::Signed { values: next, .. },
                ) = (&mut left[k], &right[0])
                {
                    let mut ml = 0.0_f64;
                    let mut ms = 0.0_f64;
                    for i in 0..pixel_count {
                        if uv_mask[i] == 0 {
                            continue;
                        }
                        if curr[i] < next[i] {
                            curr[i] = next[i];
                        }
                        if curr[i] >= 0.0 {
                            ml = ml.max(curr[i]);
                        } else {
                            ms = ms.max(-curr[i]);
                        }
                    }
                    *max_lit = ml;
                    *max_shadow = ms;
                }
            }
        }
    }
}

fn sdf_is_lit(fd: &FrameDistance, pixel: usize) -> bool {
    match fd {
        FrameDistance::AllLit => true,
        FrameDistance::AllShadowed => false,
        FrameDistance::Signed { values, .. } => values[pixel] >= 0.0,
    }
}

#[allow(clippy::too_many_arguments)]
fn evaluate_sweep_frame(
    samples: &[Option<TexelSample>],
    uv_mask: &[u8],
    width: usize,
    height: usize,
    angle_deg: f64,
    kf_opt: Option<&[u8]>,
    unit_frame: UnitFrame,
    side_sign: f64,
    self_bvh: Option<&Rays<'_>>,
    occ_bvh: Option<&Rays<'_>>,
    ray_max_dist: f64,
    options: &ShadowSdfOptions,
) -> (Vec<u8>, usize, usize) {
    let kf_oriented: Option<Vec<u8>> = kf_opt.map(|m| {
        if side_sign < 0.0 {
            mirror_mask_u(m, width, height)
        } else {
            m.to_vec()
        }
    });
    if let Some(ref kf) = kf_oriented
        && (options.keyframe_mode == KeyframeMode::Replace || options.keyframe_blend >= 1.0)
    {
        let masked = kf
            .iter()
            .zip(uv_mask)
            .map(|(&k, &u)| u8::from(u != 0 && k != 0) * 255)
            .collect();
        return (masked, 0, 0);
    }

    let dir = light_direction(unit_frame, angle_deg, options.elevation_deg, side_sign);
    let (m3d, occ, evals) = evaluate_3d_mask(samples, dir, self_bvh, occ_bvh, options.shadow_bias_m, ray_max_dist);
    match kf_oriented {
        Some(kf) if options.keyframe_blend > 0.0 => (
            blend_binary_with_keyframe(&m3d, &kf, uv_mask, width, height, options.keyframe_blend),
            occ,
            evals,
        ),
        _ => (m3d, occ, evals),
    }
}

#[allow(clippy::too_many_arguments)]
fn run_directional_sweep(
    samples: &[Option<TexelSample>],
    uv_mask: &[u8],
    width: usize,
    height: usize,
    merged: &MergedAngles<'_>,
    unit_frame: UnitFrame,
    side_sign: f64,
    self_bvh: Option<&Rays<'_>>,
    occ_bvh: Option<&Rays<'_>>,
    ray_max_dist: f64,
    options: &ShadowSdfOptions,
) -> SweepResult {
    let pixel_count = width * height;
    let frame_count = merged.angles_deg.len();
    let thresholds_axis: Vec<f64> = merged.angles_deg.iter().map(|a| a / 180.0).collect();

    let mut raw_masks = Vec::with_capacity(frame_count);
    let mut total_occluded = 0_usize;
    let mut total_ray_evals = 0_usize;

    for (idx, &angle_deg) in merged.angles_deg.iter().enumerate() {
        let (mask, occ, evals) = evaluate_sweep_frame(
            samples,
            uv_mask,
            width,
            height,
            angle_deg,
            merged.keyframes[idx],
            unit_frame,
            side_sign,
            self_bvh,
            occ_bvh,
            ray_max_dist,
            options,
        );
        total_occluded += occ;
        total_ray_evals += evals;
        raw_masks.push(mask);
    }

    let non_monotonic_mask = non_monotonic_mask(&raw_masks, uv_mask);
    let mono_masks = build_monotonic_masks(&raw_masks, pixel_count, options.monotonic);

    let mut sdfs: Vec<FrameDistance> = mono_masks
        .par_iter()
        .map(|m| {
            let raw_sdf = signed_distance_edt(m, width, height, Some(uv_mask));
            smooth_frame_distance(raw_sdf, uv_mask, width, height, options.smooth_sigma_px)
        })
        .collect();

    if options.smooth_sigma_px > 0.0 {
        enforce_monotonic_sdfs(&mut sdfs, uv_mask, options.monotonic);
    }

    let mut out = vec![0.0_f32; pixel_count];
    for (i, slot) in out.iter_mut().enumerate() {
        if uv_mask[i] == 0 {
            *slot = 0.0;
            continue;
        }
        let lit_last = if options.smooth_sigma_px > 0.0 {
            sdf_is_lit(&sdfs[frame_count - 1], i)
        } else {
            mono_masks[frame_count - 1][i] != 0
        };
        if lit_last {
            *slot = 1.0;
            continue;
        }
        let lit_first = if options.smooth_sigma_px > 0.0 {
            sdf_is_lit(&sdfs[0], i)
        } else {
            mono_masks[0][i] != 0
        };
        if !lit_first {
            *slot = 0.0;
            continue;
        }
        let mut k = 0_usize;
        while k + 1 < frame_count {
            let next_lit = if options.smooth_sigma_px > 0.0 {
                sdf_is_lit(&sdfs[k + 1], i)
            } else {
                mono_masks[k + 1][i] != 0
            };
            if !next_lit {
                break;
            }
            k += 1;
        }
        let alpha = interval_alpha(&sdfs[k], &sdfs[k + 1], i).clamp(0.0, 1.0);
        let t = alpha.mul_add(thresholds_axis[k + 1] - thresholds_axis[k], thresholds_axis[k]);
        #[allow(clippy::cast_possible_truncation)]
        {
            *slot = t.clamp(0.0, 1.0) as f32;
        }
    }

    SweepResult {
        thresholds: out,
        non_monotonic_mask,
        occluded_count: total_occluded,
        ray_eval_count: total_ray_evals,
    }
}

fn scene_diagonal(mesh: &SdfMesh<'_>, occluder: Option<&SdfOccluder<'_>>) -> f64 {
    let mut mins = DVec3::splat(f64::INFINITY);
    let mut maxs = DVec3::splat(f64::NEG_INFINITY);
    for p in mesh.positions {
        let v = DVec3::from(p.map(f64::from));
        mins = mins.min(v);
        maxs = maxs.max(v);
    }
    if let Some(occ) = occluder {
        for p in occ.positions {
            let v = DVec3::from(p.map(f64::from));
            mins = mins.min(v);
            maxs = maxs.max(v);
        }
    }
    if mins.is_finite() && maxs.is_finite() {
        (maxs - mins).length().max(1.0)
    } else {
        1.0
    }
}

fn fuse_bilateral_mirror(
    pos_thresholds: &[f32],
    neg_thresholds: &[f32],
    uv_mask: &[u8],
    width: usize,
    height: usize,
) -> (Vec<f32>, Vec<u8>, Option<f64>, Option<f64>) {
    let pixel_count = width * height;
    let mut raw_max_err = 0.0_f64;
    let mut paired_count = 0_usize;
    let mut sym_pos = vec![0.0_f32; pixel_count];
    let mut sym_mask = vec![0_u8; pixel_count];

    for y in 0..height {
        let row = y * width;
        for x in 0..width {
            let idx = row + x;
            let mirror_idx = row + (width - 1 - x);
            match (uv_mask[idx] != 0, uv_mask[mirror_idx] != 0) {
                (true, true) => {
                    paired_count += 1;
                    let a = f64::from(pos_thresholds[idx]);
                    let b = f64::from(neg_thresholds[mirror_idx]);
                    raw_max_err = raw_max_err.max((a - b).abs());
                    #[allow(clippy::cast_possible_truncation)]
                    let avg = f64::midpoint(a, b) as f32;
                    sym_pos[idx] = avg;
                    sym_mask[idx] = 255;
                }
                (true, false) => {
                    sym_pos[idx] = pos_thresholds[idx];
                    sym_mask[idx] = 255;
                }
                (false, true) => {
                    sym_pos[idx] = neg_thresholds[mirror_idx];
                    sym_mask[idx] = 255;
                }
                (false, false) => {}
            }
        }
    }
    let raw_err = (paired_count > 0).then_some(raw_max_err);
    let post_err = (paired_count > 0).then_some(0.0);
    (sym_pos, sym_mask, raw_err, post_err)
}

fn summarize_thresholds(thresholds: &[f32], uv_mask: &[u8]) -> (usize, f64, f64, f64) {
    let mut baked_texels = 0_usize;
    let mut min_t = f64::INFINITY;
    let mut max_t = f64::NEG_INFINITY;
    let mut sum_t = 0.0_f64;
    for (i, &cov) in uv_mask.iter().enumerate() {
        if cov != 0 {
            let v = f64::from(thresholds[i]);
            baked_texels += 1;
            min_t = min_t.min(v);
            max_t = max_t.max(v);
            sum_t += v;
        }
    }
    if baked_texels > 0 {
        (baked_texels, min_t, max_t, sum_t / usize_to_f64(baked_texels))
    } else {
        (0, 0.0, 0.0, 0.0)
    }
}

struct CombinedSweep {
    thresholds: Vec<f32>,
    bleed_mask: Vec<u8>,
    raw_symmetry_max_error: Option<f64>,
    symmetry_max_error: Option<f64>,
    non_monotonic_pixels: usize,
    total_occluded: usize,
    total_ray_evals: usize,
}

fn combine_sweeps(
    pos_sweep: SweepResult,
    neg_sweep: Option<SweepResult>,
    uv_mask: &[u8],
    width: usize,
    height: usize,
) -> CombinedSweep {
    if let Some(neg) = neg_sweep {
        let (sym_pos, sym_mask, raw_err, post_err) =
            fuse_bilateral_mirror(&pos_sweep.thresholds, &neg.thresholds, uv_mask, width, height);
        let non_mono = pos_sweep
            .non_monotonic_mask
            .iter()
            .zip(&neg.non_monotonic_mask)
            .filter(|&(&a, &b)| a != 0 || b != 0)
            .count();
        CombinedSweep {
            thresholds: sym_pos,
            bleed_mask: sym_mask,
            raw_symmetry_max_error: raw_err,
            symmetry_max_error: post_err,
            non_monotonic_pixels: non_mono,
            total_occluded: pos_sweep.occluded_count + neg.occluded_count,
            total_ray_evals: pos_sweep.ray_eval_count + neg.ray_eval_count,
        }
    } else {
        let non_mono = pos_sweep.non_monotonic_mask.iter().filter(|&&a| a != 0).count();
        CombinedSweep {
            thresholds: pos_sweep.thresholds,
            bleed_mask: uv_mask.to_vec(),
            raw_symmetry_max_error: None,
            symmetry_max_error: None,
            non_monotonic_pixels: non_mono,
            total_occluded: pos_sweep.occluded_count,
            total_ray_evals: pos_sweep.ray_eval_count,
        }
    }
}

/// Bake a linear `[0, 1]` directional shadow threshold SDF map onto a mesh's primary `[0, 1]^2` UV tile.
pub fn bake_shadow_sdf(
    mesh: &SdfMesh<'_>,
    occluder: Option<&SdfOccluder<'_>>,
    keyframes: &[KeyframeMask<'_>],
    options: &ShadowSdfOptions,
) -> Result<ShadowSdfOutput, String> {
    let (pixel_count, unit_frame) = validate_inputs(mesh, occluder, keyframes, options)?;
    let width = options.width as usize;
    let height = options.height as usize;

    let (samples, uv_mask, point_tris) = rasterize_texels(mesh, width, height);
    let merged = merge_angles(&options.angles_deg, keyframes);
    let self_bvh = if options.self_shadow && !point_tris.is_empty() {
        Some(Rays::from_triangles(mesh.positions, point_tris, None)?)
    } else {
        None
    };
    let occ_bvh = if let Some(occ) = occluder
        && !occ.triangles.is_empty()
    {
        Some(Rays::from_triangles(occ.positions, occ.triangles.to_vec(), None)?)
    } else {
        None
    };
    let ray_max_dist = 10.0 * scene_diagonal(mesh, occluder);

    let pos_sweep = run_directional_sweep(
        &samples,
        &uv_mask,
        width,
        height,
        &merged,
        unit_frame,
        1.0,
        self_bvh.as_ref(),
        occ_bvh.as_ref(),
        ray_max_dist,
        options,
    );
    let neg_sweep = options.mirror_u.then(|| {
        run_directional_sweep(
            &samples,
            &uv_mask,
            width,
            height,
            &merged,
            unit_frame,
            -1.0,
            self_bvh.as_ref(),
            occ_bvh.as_ref(),
            ray_max_dist,
            options,
        )
    });
    let mut combined = combine_sweeps(pos_sweep, neg_sweep, &uv_mask, width, height);

    let (baked_texels, min_threshold, max_threshold, mean_threshold) =
        summarize_thresholds(&combined.thresholds, &uv_mask);
    if options.bleed_px > 0 && baked_texels > 0 {
        combined.thresholds = uv_raster::uv_bleed(
            &combined.thresholds,
            1,
            &combined.bleed_mask,
            options.width,
            options.height,
            options.bleed_px,
        );
    }

    let coverage_ratio = if pixel_count > 0 {
        usize_to_f64(baked_texels) / usize_to_f64(pixel_count)
    } else {
        0.0
    };
    let occluded_fraction = if combined.total_ray_evals > 0 {
        usize_to_f64(combined.total_occluded) / usize_to_f64(combined.total_ray_evals)
    } else {
        0.0
    };
    let mut keyframe_angles_deg: Vec<f64> = keyframes.iter().map(|k| k.angle_deg).collect();
    keyframe_angles_deg.sort_by(f64::total_cmp);

    let report = ShadowSdfReport {
        width: options.width,
        height: options.height,
        total_texels: pixel_count,
        baked_texels,
        coverage_ratio,
        angle_steps: merged.angles_deg.len(),
        angles_deg: merged.angles_deg,
        min_threshold,
        max_threshold,
        mean_threshold,
        non_monotonic_pixels: combined.non_monotonic_pixels,
        occluded_fraction,
        mirror_u: options.mirror_u,
        raw_symmetry_max_error: combined.raw_symmetry_max_error,
        symmetry_max_error: combined.symmetry_max_error,
        keyframe_angles_deg,
    };

    Ok(ShadowSdfOutput {
        thresholds: combined.thresholds,
        mask: combined.bleed_mask,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct OwnedMesh {
        positions: Vec<[f32; 3]>,
        corner_points: Vec<u32>,
        corner_uvs: Vec<[f32; 2]>,
        corner_triangles: Vec<[u32; 3]>,
        corner_normals: Vec<[f32; 3]>,
    }

    impl OwnedMesh {
        fn as_sdf_mesh<'a>(&'a self, corner_bias: Option<&'a [f32]>) -> SdfMesh<'a> {
            SdfMesh {
                positions: &self.positions,
                corner_points: &self.corner_points,
                corner_uvs: &self.corner_uvs,
                corner_triangles: &self.corner_triangles,
                corner_normals: Some(&self.corner_normals),
                use_geometric_normals: false,
                corner_bias,
            }
        }
    }

    #[allow(clippy::cast_possible_truncation, clippy::cast_precision_loss)]
    fn front_hemisphere(nu: usize, nv: usize) -> OwnedMesh {
        let mut positions = Vec::with_capacity((nu + 1) * (nv + 1));
        let mut corner_uvs = Vec::with_capacity((nu + 1) * (nv + 1));
        let mut corner_normals = Vec::with_capacity((nu + 1) * (nv + 1));
        for j in 0..=nv {
            let v_coord = (j as f64) / (nv as f64);
            let lat = (0.5 - v_coord) * std::f64::consts::PI * 0.8;
            for i in 0..=nu {
                let u_coord = (i as f64) / (nu as f64);
                let lon = (u_coord - 0.5) * std::f64::consts::PI;
                let px = lat.cos() * lon.sin();
                let py = lat.sin();
                let pz = lat.cos() * lon.cos();
                positions.push([px as f32, py as f32, pz as f32]);
                corner_uvs.push([u_coord as f32, v_coord as f32]);
                corner_normals.push([px as f32, py as f32, pz as f32]);
            }
        }
        let corner_points: Vec<u32> = (0..positions.len()).map(|i| u32::try_from(i).expect("u32")).collect();
        let mut corner_triangles = Vec::with_capacity(nu * nv * 2);
        let stride = nu + 1;
        for j in 0..nv {
            for i in 0..nu {
                let a = u32::try_from(j * stride + i).expect("u32");
                let b = u32::try_from(j * stride + i + 1).expect("u32");
                let c = u32::try_from((j + 1) * stride + i + 1).expect("u32");
                let d = u32::try_from((j + 1) * stride + i).expect("u32");
                corner_triangles.push([a, d, c]);
                corner_triangles.push([a, c, b]);
            }
        }
        OwnedMesh {
            positions,
            corner_points,
            corner_uvs,
            corner_triangles,
            corner_normals,
        }
    }

    fn flat_quad(uv_offset_u: f32) -> OwnedMesh {
        OwnedMesh {
            positions: vec![[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
            corner_points: vec![0, 1, 2, 3],
            corner_uvs: vec![
                [uv_offset_u, 1.0],
                [uv_offset_u + 1.0, 1.0],
                [uv_offset_u + 1.0, 0.0],
                [uv_offset_u, 0.0],
            ],
            corner_triangles: vec![[0, 1, 2], [0, 2, 3]],
            corner_normals: vec![[0.0, 0.0, 1.0]; 4],
        }
    }

    #[test]
    fn analytic_hemisphere_matches_longitude_threshold_and_is_deterministic() {
        let hemi = front_hemisphere(64, 32);
        let opts = ShadowSdfOptions {
            width: 64,
            height: 32,
            angles_deg: vec![0.0, 45.0, 90.0, 135.0, 180.0],
            elevation_deg: 0.0,
            frame: ReferenceFrame::default(),
            self_shadow: false,
            shadow_bias_m: 1e-3,
            keyframe_mode: KeyframeMode::Replace,
            keyframe_blend: 1.0,
            smooth_sigma_px: 1.0,
            monotonic: MonotonicMode::FirstShadow,
            mirror_u: true,
            bleed_px: 0,
        };
        let out_a = bake_shadow_sdf(&hemi.as_sdf_mesh(None), None, &[], &opts).expect("bake a");
        let out_b = bake_shadow_sdf(&hemi.as_sdf_mesh(None), None, &[], &opts).expect("bake b");

        assert_eq!(out_a.thresholds, out_b.thresholds);
        assert_eq!(out_a.report, out_b.report);
        assert_eq!(out_a.report.baked_texels, 64 * 32);
        assert_eq!(out_a.report.non_monotonic_pixels, 0);
        assert_eq!(out_a.report.symmetry_max_error, Some(0.0));

        // Mid-row threshold at u in [0.15, 0.85] must match exact analytic T(u) = u.
        let y = 16_usize;
        for x in 10..54_usize {
            let u = (usize_to_f64(x) + 0.5) / 64.0;
            let got = f64::from(out_a.thresholds[y * 64 + x]);
            assert!(
                (got - u).abs() < 0.02,
                "x={x} (u={u:.4}): got {got:.4}, expected {u:.4}"
            );
        }
    }

    #[test]
    fn occluder_and_corner_bias_shift_shadow_thresholds_cleanly() {
        let quad = flat_quad(0.0);
        // Vertical blocker wall at x = 0.0, z in [0.0, 0.5], y in [-1, 1] casts shadow onto x < 0 when light comes from +X.
        let wall_pos = vec![[0.0, -1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 1.0, 0.5], [0.0, -1.0, 0.5]];
        let wall_tris = vec![[0, 1, 2], [0, 2, 3]];
        let occ = SdfOccluder {
            positions: &wall_pos,
            triangles: &wall_tris,
        };
        let angles: Vec<f64> = (0..=18).map(|k| f64::from(k) * 10.0).collect();
        let opts = ShadowSdfOptions {
            width: 32,
            height: 16,
            angles_deg: angles,
            elevation_deg: 0.0,
            frame: ReferenceFrame::default(),
            self_shadow: false,
            shadow_bias_m: 1e-3,
            keyframe_mode: KeyframeMode::Replace,
            keyframe_blend: 1.0,
            smooth_sigma_px: 0.0,
            monotonic: MonotonicMode::FirstShadow,
            mirror_u: false,
            bleed_px: 0,
        };
        let out = bake_shadow_sdf(&quad.as_sdf_mesh(None), Some(&occ), &[], &opts).expect("occluded bake");
        assert!(out.report.occluded_fraction > 0.0);
        // Leeward side (x < 0, col 12) enters shadow much earlier than windward side (x > 0, col 24).
        let leeward = out.thresholds[8 * 32 + 12];
        let windward = out.thresholds[8 * 32 + 24];
        assert!(
            leeward + 0.15 < windward,
            "expected leeward ({leeward}) < windward ({windward})"
        );

        // Positive bias raises threshold; negative bias lowers threshold.
        let pos_bias = [0.3_f32; 4];
        let neg_bias = [-0.3_f32; 4];
        let out_pos = bake_shadow_sdf(&quad.as_sdf_mesh(Some(&pos_bias)), None, &[], &opts).expect("pos bias");
        let out_neg = bake_shadow_sdf(&quad.as_sdf_mesh(Some(&neg_bias)), None, &[], &opts).expect("neg bias");
        assert!(out_pos.report.mean_threshold > out_neg.report.mean_threshold + 0.15);
    }

    #[test]
    fn mirror_u_enforces_exact_zero_symmetry_error_and_invariance() {
        let mut hemi = front_hemisphere(32, 16);
        // Perturb one side asymmetrically so raw symmetry error is strictly nonzero.
        for (pos, nrm) in hemi.positions.iter_mut().zip(hemi.corner_normals.iter_mut()) {
            if pos[0] > 0.1 {
                nrm[0] += 0.25;
                let len = nrm[0].hypot(nrm[1]).hypot(nrm[2]);
                nrm[0] /= len;
                nrm[1] /= len;
                nrm[2] /= len;
            }
        }
        let mut reflected = OwnedMesh {
            positions: hemi.positions.iter().map(|&[x, y, z]| [-x, y, z]).collect(),
            corner_points: hemi.corner_points.clone(),
            corner_uvs: hemi.corner_uvs.iter().map(|&[u, v]| [1.0 - u, v]).collect(),
            corner_triangles: hemi.corner_triangles.iter().map(|&[a, b, c]| [a, c, b]).collect(),
            corner_normals: hemi.corner_normals.iter().map(|&[x, y, z]| [-x, y, z]).collect(),
        };
        // Keep corner order consistent while reflecting across X=0 and u=0.5.
        let _ = &mut reflected;

        let opts = ShadowSdfOptions {
            width: 32,
            height: 16,
            angles_deg: vec![0.0, 30.0, 60.0, 90.0, 120.0, 150.0, 180.0],
            elevation_deg: 0.0,
            frame: ReferenceFrame::default(),
            self_shadow: false,
            shadow_bias_m: 1e-3,
            keyframe_mode: KeyframeMode::Replace,
            keyframe_blend: 1.0,
            smooth_sigma_px: 1.0,
            monotonic: MonotonicMode::FirstShadow,
            mirror_u: true,
            bleed_px: 0,
        };
        let out_a = bake_shadow_sdf(&hemi.as_sdf_mesh(None), None, &[], &opts).expect("orig");
        let out_b = bake_shadow_sdf(&reflected.as_sdf_mesh(None), None, &[], &opts).expect("reflected");

        assert!(out_a.report.raw_symmetry_max_error.expect("raw err") > 0.02);
        assert_eq!(out_a.report.symmetry_max_error, Some(0.0));
        // Reflecting mesh across X=0 and U across u=0.5 produces nearly identical symmetrized thresholds.
        for (a, b) in out_a.thresholds.iter().zip(&out_b.thresholds) {
            assert!((a - b).abs() < 1e-5, "symmetrized mismatch: {a} vs {b}");
        }
    }

    #[test]
    fn keyframe_masks_and_stacked_u_isolation_and_error_checks() {
        // Primary quad + stacked +1.0 U quad with inverted normal (-Z) that must NOT corrupt [0, 1]^2.
        let mut mesh = flat_quad(0.0);
        let stacked = flat_quad(1.0);
        let base_v = u32::try_from(mesh.positions.len()).expect("u32");
        let base_c = u32::try_from(mesh.corner_uvs.len()).expect("u32");
        mesh.positions.extend_from_slice(&stacked.positions);
        mesh.corner_points
            .extend(stacked.corner_points.iter().map(|&p| p + base_v));
        mesh.corner_uvs.extend_from_slice(&stacked.corner_uvs);
        mesh.corner_triangles.extend(
            stacked
                .corner_triangles
                .iter()
                .map(|&[a, b, c]| [a + base_c, b + base_c, c + base_c]),
        );
        mesh.corner_normals.extend(std::iter::repeat_n([0.0, 0.0, -1.0], 4));

        // Authored 90-degree keyframe splitting vertically at col 12 of 16 (u = 0.75).
        let (w, h) = (16_u32, 8_u32);
        let mut kf90 = vec![0_u8; (w * h) as usize];
        for y in 0..h as usize {
            for x in 12..w as usize {
                kf90[y * w as usize + x] = 255;
            }
        }
        let opts = ShadowSdfOptions {
            width: w,
            height: h,
            angles_deg: vec![0.0, 90.0, 180.0],
            elevation_deg: 0.0,
            frame: ReferenceFrame::default(),
            self_shadow: false,
            shadow_bias_m: 1e-3,
            keyframe_mode: KeyframeMode::Replace,
            keyframe_blend: 1.0,
            smooth_sigma_px: 0.0,
            monotonic: MonotonicMode::FirstShadow,
            mirror_u: false,
            bleed_px: 0,
        };
        let kf = [KeyframeMask {
            angle_deg: 90.0,
            mask: &kf90,
        }];
        let out = bake_shadow_sdf(&mesh.as_sdf_mesh(None), None, &kf, &opts).expect("kf bake");
        assert_eq!(out.report.keyframe_angles_deg, vec![90.0]);
        assert!(out.thresholds[4 * 16 + 14] > 0.5);
        assert!(out.thresholds[4 * 16 + 4] < 0.5);

        // Degenerate or left-handed reference frame must return Err cleanly.
        let mut bad_opts = opts.clone();
        bad_opts.frame = ReferenceFrame {
            right: [1.0, 0.0, 0.0],
            up: [1.0, 0.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };
        assert!(bake_shadow_sdf(&mesh.as_sdf_mesh(None), None, &[], &bad_opts).is_err());

        let mut lh_opts = opts;
        lh_opts.frame = ReferenceFrame {
            right: [-1.0, 0.0, 0.0],
            up: [0.0, 1.0, 0.0],
            forward: [0.0, 0.0, 1.0],
        };
        assert!(bake_shadow_sdf(&mesh.as_sdf_mesh(None), None, &[], &lh_opts).is_err());
    }

    #[test]
    fn convex_self_shadow_has_zero_backface_acne_and_honest_asymmetric_mirror_metrics() {
        let angles: Vec<f64> = (0..=18).map(|k| f64::from(k) * 10.0).collect();

        // 1. Fine convex hemisphere with positive bias (+0.35): self_shadow=true matches self_shadow=false.
        let fine = front_hemisphere(32, 24);
        let pos_bias = vec![0.35_f32; fine.corner_uvs.len()];
        let base_opts = ShadowSdfOptions {
            width: 32,
            height: 24,
            angles_deg: angles,
            elevation_deg: 0.0,
            frame: ReferenceFrame::default(),
            self_shadow: false,
            shadow_bias_m: 1e-3,
            keyframe_mode: KeyframeMode::Replace,
            keyframe_blend: 1.0,
            smooth_sigma_px: 0.0,
            monotonic: MonotonicMode::FirstShadow,
            mirror_u: false,
            bleed_px: 0,
        };
        let ss_opts = ShadowSdfOptions {
            self_shadow: true,
            ..base_opts.clone()
        };
        let out_no_ss = bake_shadow_sdf(&fine.as_sdf_mesh(Some(&pos_bias)), None, &[], &base_opts).expect("no ss");
        let out_ss = bake_shadow_sdf(&fine.as_sdf_mesh(Some(&pos_bias)), None, &[], &ss_opts).expect("ss");
        assert_eq!(out_ss.report.occluded_fraction, 0.0);
        assert_eq!(out_ss.thresholds, out_no_ss.thresholds);

        // 2. Coarse 10x6 smooth-normal convex hemisphere at bias=0.0: zero terminator acne.
        let coarse = front_hemisphere(10, 6);
        let out_c_no = bake_shadow_sdf(&coarse.as_sdf_mesh(None), None, &[], &base_opts).expect("coarse no ss");
        let out_c_ss = bake_shadow_sdf(&coarse.as_sdf_mesh(None), None, &[], &ss_opts).expect("coarse ss");
        assert_eq!(out_c_ss.report.occluded_fraction, 0.0);
        assert_eq!(out_c_ss.thresholds, out_c_no.thresholds);

        // 3. Single-sided UV island in u in [0.1, 0.4] on 64x32: mirror_u=true reports primary coverage (640) and None symmetry error.
        let mut single = flat_quad(0.0);
        single.corner_uvs = vec![[0.1, 1.0], [0.4, 1.0], [0.4, 0.0], [0.1, 0.0]];
        let m_false = ShadowSdfOptions {
            width: 64,
            height: 32,
            angles_deg: vec![0.0, 90.0, 180.0],
            mirror_u: false,
            ..base_opts
        };
        let m_true = ShadowSdfOptions {
            mirror_u: true,
            ..m_false.clone()
        };
        let r_false = bake_shadow_sdf(&single.as_sdf_mesh(None), None, &[], &m_false).expect("m false");
        let r_true = bake_shadow_sdf(&single.as_sdf_mesh(None), None, &[], &m_true).expect("m true");
        assert_eq!(r_false.report.baked_texels, 640);
        assert_eq!(r_true.report.baked_texels, 640);
        assert_eq!(r_true.report.coverage_ratio, r_false.report.coverage_ratio);
        assert_eq!(r_true.report.raw_symmetry_max_error, None);
    }
}
