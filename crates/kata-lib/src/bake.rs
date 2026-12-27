//! Texel-space high-to-low and geometric texture baker.
//!
//! Bakes `MikkTSpace` tangent-space normal, hemisphere ambient occlusion, inverted-hemisphere
//! thickness, dihedral mean curvature, bent normal, and signed height maps with optional
//! supersampling and Voronoi gutter dilation.

use std::collections::HashMap;

use glam::DVec3;
use parry3d::bounding_volume::Aabb;
use parry3d::math::Vector;
use parry3d::partitioning::{Bvh, BvhBuildStrategy, BvhNode};
use rayon::prelude::*;
use robust::Coord3D;
use serde::Serialize;

use crate::intersect::{Sides, sides};
use crate::mesh::{position_remap, vertex_normals};
use crate::rays::Rays;
use crate::uv_raster;

const GOLDEN_CONJ: f64 = 0.618_033_988_749_894_9;
const CURVATURE_SCALE_RATIO: f64 = 0.25;
const ZERO_BIAS_T_MIN: f64 = 1e-7;

/// Bakeable texel-space map channels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BakeMapKind {
    Normal,
    Ao,
    Thickness,
    Curvature,
    BentNormal,
    Height,
}

impl BakeMapKind {
    pub fn parse(name: &str) -> Result<Self, String> {
        match name {
            "normal" => Ok(Self::Normal),
            "ao" => Ok(Self::Ao),
            "thickness" => Ok(Self::Thickness),
            "curvature" => Ok(Self::Curvature),
            "bent_normal" => Ok(Self::BentNormal),
            "height" => Ok(Self::Height),
            _ => Err(format!(
                "unknown bake map {name:?}; expected one of 'normal', 'ao', 'thickness', 'curvature', 'bent_normal', 'height'"
            )),
        }
    }

    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal => "normal",
            Self::Ao => "ao",
            Self::Thickness => "thickness",
            Self::Curvature => "curvature",
            Self::BentNormal => "bent_normal",
            Self::Height => "height",
        }
    }

    #[must_use]
    pub const fn channels(self) -> usize {
        match self {
            Self::Normal | Self::BentNormal => 3,
            Self::Ao | Self::Thickness | Self::Curvature | Self::Height => 1,
        }
    }

    #[must_use]
    pub const fn neutral(self) -> &'static [f32] {
        match self {
            Self::Normal | Self::BentNormal => &[0.5, 0.5, 1.0],
            Self::Ao | Self::Thickness => &[1.0],
            Self::Curvature | Self::Height => &[0.5],
        }
    }
}

/// Low-poly target mesh receiving baked texel-space maps.
pub struct LowMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub corner_points: &'a [u32],
    pub corner_uvs: &'a [[f32; 2]],
    pub corner_triangles: &'a [[u32; 3]],
    pub corner_normals: Option<&'a [[f32; 3]]>,
    pub corner_tangents: Option<&'a [[f32; 4]]>,
}

/// Optional high-poly source mesh for high-to-low projection and detail baking.
pub struct HighMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
    pub corner_normals: Option<&'a [[f32; 3]]>,
}

/// Optional extra occluder mesh for hemisphere AO and bent-normal raycasting.
pub struct OccluderMesh<'a> {
    pub positions: &'a [[f32; 3]],
    pub triangles: &'a [[u32; 3]],
}

/// Configuration for `bake_maps`.
#[derive(Clone, Debug)]
pub struct BakeOptions {
    pub width: u32,
    pub height: u32,
    pub maps: Vec<BakeMapKind>,
    pub samples: usize,
    pub max_distance_m: f64,
    pub ray_distance_m: f64,
    pub cage_distance_m: Option<f64>,
    pub bias_m: Option<f64>,
    pub supersample: u32,
    pub bleed_px: u32,
    pub seed: u64,
}

/// Pure diagnostic measurements returned alongside baked maps.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct BakeReport {
    pub width: u32,
    pub height: u32,
    pub supersample: u32,
    pub samples: usize,
    pub total_texels: usize,
    pub baked_texels: usize,
    pub coverage_ratio: f64,
    pub high_ray_count: usize,
    pub hit_count: usize,
    pub miss_count: usize,
    pub hit_rate: f64,
}

/// Baked float32 map buffers, coverage mask, and diagnostic measurements.
pub struct BakeOutput {
    pub maps: Vec<(BakeMapKind, Vec<f32>)>,
    pub mask: Vec<u8>,
    pub report: BakeReport,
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

const fn splitmix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[allow(clippy::cast_precision_loss)]
fn unit_f64(bits: u64) -> f64 {
    ((bits >> 11) as f64) * (1.0 / ((1_u64 << 53) as f64))
}

/// Duff et al. (2017) branchless orthonormal basis for a unit normal `n`.
fn orthonormal_basis(n: DVec3) -> (DVec3, DVec3) {
    let sign = 1.0_f64.copysign(n.z);
    let a = -1.0 / (sign + n.z);
    let b = n.x * n.y * a;
    let t = DVec3::new((sign * n.x * n.x).mul_add(a, 1.0), sign * b, -sign * n.x);
    let bi = DVec3::new(b, (n.y * n.y).mul_add(a, sign), -n.y);
    (t, bi)
}

fn edge_fn(ax: f64, ay: f64, bx: f64, by: f64, px: f64, py: f64) -> f64 {
    (bx - ax).mul_add(py - ay, -(by - ay) * (px - ax))
}

const fn coord(p: DVec3) -> Coord3D<f64> {
    Coord3D { x: p.x, y: p.y, z: p.z }
}

fn meets_box_segment(node: &BvhNode, origin: DVec3, step: DVec3, t_min: f64, t_max: f64) -> bool {
    let (mins, maxs) = (node.mins(), node.maxs());
    let (mins, maxs) = (
        DVec3::new(mins.x.into(), mins.y.into(), mins.z.into()),
        DVec3::new(maxs.x.into(), maxs.y.into(), maxs.z.into()),
    );
    let pad = 1e-9 * (1.0 + mins.abs().max(maxs.abs()).max_element());
    let (mins, maxs) = (mins - pad, maxs + pad);
    let (mut near, mut far) = (t_min.max(0.0), t_max);
    for axis in 0..3 {
        let (o, s) = (origin[axis], step[axis]);
        if s == 0.0 {
            if o < mins[axis] || o > maxs[axis] {
                return false;
            }
            continue;
        }
        let (u, v) = ((mins[axis] - o) / s, (maxs[axis] - o) / s);
        near = near.max(u.min(v));
        far = far.min(u.max(v));
    }
    near <= far
}

#[derive(Clone, Copy)]
struct RayHit {
    tri: usize,
    bary: [f64; 3],
    point: DVec3,
    distance: f64,
    geom_normal: DVec3,
}

struct MeshBvh<'a> {
    positions: &'a [[f32; 3]],
    triangles: &'a [[u32; 3]],
    bvh: Bvh,
}

impl<'a> MeshBvh<'a> {
    fn new(positions: &'a [[f32; 3]], triangles: &'a [[u32; 3]]) -> Self {
        let bounds = triangles.iter().map(|tri| {
            let [a, b, c] = tri.map(|i| Vector::from(positions[i as usize]));
            Aabb::new(a.min(b).min(c), a.max(b).max(c))
        });
        let bvh = Bvh::from_iter(BvhBuildStrategy::default(), bounds.enumerate());
        Self {
            positions,
            triangles,
            bvh,
        }
    }

    fn intersect_tri(&self, tri_idx: usize, origin: DVec3, target: DVec3, t_min: f64, t_max: f64) -> Option<RayHit> {
        let corners = self.triangles[tri_idx].map(|i| self.positions[i as usize]);
        let [a, b, c] = corners.map(|p| Coord3D {
            x: f64::from(p[0]),
            y: f64::from(p[1]),
            z: f64::from(p[2]),
        });
        let Sides {
            edges: weights,
            ends: [start, end],
        } = sides(coord(origin), coord(target), [a, b, c]);
        let inside = weights.iter().all(|&w| w >= 0.0) || weights.iter().all(|&w| w <= 0.0);
        let sum: f64 = weights.iter().sum();
        if !inside || sum == 0.0 {
            return None;
        }
        let along = if start == 0.0 { 0.0 } else { start / (start - end) };
        if !along.is_finite() || along < t_min || along > t_max {
            return None;
        }
        let bary = weights.map(|w| w / sum);
        let [pa, pb, pc] = corners.map(|p| DVec3::from(p.map(f64::from)));
        let point = pa * bary[0] + pb * bary[1] + pc * bary[2];
        let geom_normal = (pb - pa).cross(pc - pa).try_normalize().unwrap_or(DVec3::Z);
        Some(RayHit {
            tri: tri_idx,
            bary,
            point,
            distance: along,
            geom_normal,
        })
    }

    fn closest_hit_within(&self, origin: DVec3, unit_dir: DVec3, t_min: f64, t_max: f64) -> Option<RayHit> {
        if self.triangles.is_empty() || !t_max.is_finite() || t_max < t_min {
            return None;
        }
        let target = origin + unit_dir;
        let mut best: Option<RayHit> = None;
        let mut best_t = t_max;
        for order in self
            .bvh
            .leaves(|node| meets_box_segment(node, origin, unit_dir, t_min, t_max))
        {
            if let Some(hit) = self.intersect_tri(order as usize, origin, target, t_min, best_t)
                && (best.is_none() || hit.distance < best_t)
            {
                best_t = hit.distance;
                best = Some(hit);
            }
        }
        best
    }

    fn all_hits_within(&self, origin: DVec3, unit_dir: DVec3, t_min: f64, t_max: f64, out: &mut Vec<RayHit>) {
        if self.triangles.is_empty() || !t_max.is_finite() || t_max < t_min {
            return;
        }
        let target = origin + unit_dir;
        for order in self
            .bvh
            .leaves(|node| meets_box_segment(node, origin, unit_dir, t_min, t_max))
        {
            if let Some(hit) = self.intersect_tri(order as usize, origin, target, t_min, t_max) {
                out.push(hit);
            }
        }
    }
}

#[derive(Clone, Copy)]
struct SubTexel {
    tri: u32,
    b0: f32,
    b1: f32,
}

#[derive(Clone, Copy)]
struct TriBasis {
    geom_n: DVec3,
    t_raw: DVec3,
    b_raw: DVec3,
}

fn compute_tri_bases(low: &LowMesh<'_>) -> Vec<TriBasis> {
    low.corner_triangles
        .iter()
        .map(|&[c0, c1, c2]| {
            let p0 = DVec3::from(low.positions[low.corner_points[c0 as usize] as usize].map(f64::from));
            let p1 = DVec3::from(low.positions[low.corner_points[c1 as usize] as usize].map(f64::from));
            let p2 = DVec3::from(low.positions[low.corner_points[c2 as usize] as usize].map(f64::from));
            let dp1 = p1 - p0;
            let dp2 = p2 - p0;
            let geom_n = dp1.cross(dp2).try_normalize().unwrap_or(DVec3::Z);
            let uv0 = low.corner_uvs[c0 as usize];
            let uv1 = low.corner_uvs[c1 as usize];
            let uv2 = low.corner_uvs[c2 as usize];
            let du1 = f64::from(uv1[0]) - f64::from(uv0[0]);
            let dv1 = f64::from(uv1[1]) - f64::from(uv0[1]);
            let du2 = f64::from(uv2[0]) - f64::from(uv0[0]);
            let dv2 = f64::from(uv2[1]) - f64::from(uv0[1]);
            let det = du1.mul_add(dv2, -(du2 * dv1));
            if det.abs() > 1e-12 && det.is_finite() {
                let inv_det = 1.0 / det;
                // OpenGL/glTF top-left UV convention matching hybrid.wgsl: T = +dP/du, B = -dP/dv.
                let t_raw = (dp1 * dv2 - dp2 * dv1) * inv_det;
                let b_raw = (dp1 * du2 - dp2 * du1) * inv_det;
                TriBasis { geom_n, t_raw, b_raw }
            } else {
                let (t_fb, b_fb) = orthonormal_basis(geom_n);
                TriBasis {
                    geom_n,
                    t_raw: t_fb,
                    b_raw: b_fb,
                }
            }
        })
        .collect()
}

/// Steiner / Cohen-Steiner-Morvan dihedral-angle discrete mean curvature per vertex.
///
/// Positive on convex ridges, negative in concave valleys, and exact zero on flat planes
/// and mesh boundaries. Welds coincident positions so UV seam splits keep smooth curvature.
fn compute_vertex_curvature(positions: &[[f32; 3]], triangles: &[[u32; 3]]) -> (Vec<f64>, f64) {
    if positions.is_empty() || triangles.is_empty() {
        return (vec![0.0; positions.len()], 1.0);
    }
    let remap = position_remap(positions);
    let mut vert_area = vec![0.0_f64; positions.len()];
    let mut vert_h = vec![0.0_f64; positions.len()];
    let mut edges: HashMap<(u32, u32), Vec<(DVec3, bool)>> = HashMap::with_capacity(triangles.len() * 2);

    let mut min_p = DVec3::splat(f64::INFINITY);
    let mut max_p = DVec3::splat(f64::NEG_INFINITY);
    for p in positions {
        let v = DVec3::from(p.map(f64::from));
        min_p = min_p.min(v);
        max_p = max_p.max(v);
    }
    let bbox_diag = (max_p - min_p).length().max(1e-6);

    for &[i0, i1, i2] in triangles {
        let w0 = remap[i0 as usize];
        let w1 = remap[i1 as usize];
        let w2 = remap[i2 as usize];
        if w0 == w1 || w1 == w2 || w2 == w0 {
            continue;
        }
        let p0 = DVec3::from(positions[w0 as usize].map(f64::from));
        let p1 = DVec3::from(positions[w1 as usize].map(f64::from));
        let p2 = DVec3::from(positions[w2 as usize].map(f64::from));
        let cross = (p1 - p0).cross(p2 - p0);
        let area2 = cross.length();
        if area2 <= 1e-18 || !area2.is_finite() {
            continue;
        }
        let nf = cross / area2;
        let area_third = area2 / 6.0;
        vert_area[w0 as usize] += area_third;
        vert_area[w1 as usize] += area_third;
        vert_area[w2 as usize] += area_third;
        for (a, b) in [(w0, w1), (w1, w2), (w2, w0)] {
            let key = if a < b { (a, b) } else { (b, a) };
            edges.entry(key).or_default().push((nf, a < b));
        }
    }

    for ((lo, hi), faces) in edges {
        if faces.len() != 2 {
            continue;
        }
        let (n1, fwd1) = faces[0];
        let (n2, fwd2) = faces[1];
        if fwd1 == fwd2 {
            continue;
        }
        let (nf_a, nf_b) = if fwd1 { (n1, n2) } else { (n2, n1) };
        let e = DVec3::from(positions[hi as usize].map(f64::from)) - DVec3::from(positions[lo as usize].map(f64::from));
        let len = e.length();
        if len <= 1e-12 {
            continue;
        }
        let e_unit = e / len;
        let sin_signed = nf_a.cross(nf_b).dot(e_unit);
        let cos_val = nf_a.dot(nf_b).clamp(-1.0, 1.0);
        let signed_angle = sin_signed.atan2(cos_val);
        let contrib = 0.25 * len * signed_angle;
        vert_h[lo as usize] += contrib;
        vert_h[hi as usize] += contrib;
    }

    let curv: Vec<f64> = (0..positions.len())
        .map(|i| {
            let w = remap[i] as usize;
            if vert_area[w] > 1e-18 {
                vert_h[w] / vert_area[w]
            } else {
                0.0
            }
        })
        .collect();
    (curv, bbox_diag * CURVATURE_SCALE_RATIO)
}

#[allow(clippy::cast_possible_truncation)]
fn rasterize_subtexels(low: &LowMesh<'_>, sub_w: usize, sub_h: usize) -> Vec<Option<SubTexel>> {
    let wf = usize_to_f64(sub_w);
    let hf = usize_to_f64(sub_h);
    let mut grid = vec![None; sub_w * sub_h];

    for (tri_idx, &[c0, c1, c2]) in low.corner_triangles.iter().enumerate() {
        let p0 = low.corner_uvs[c0 as usize];
        let p1 = low.corner_uvs[c1 as usize];
        let p2 = low.corner_uvs[c2 as usize];
        let vals = [
            f64::from(p0[0]),
            f64::from(p0[1]),
            f64::from(p1[0]),
            f64::from(p1[1]),
            f64::from(p2[0]),
            f64::from(p2[1]),
        ];
        if !vals.into_iter().all(f64::is_finite) {
            continue;
        }
        // Restrict rasterization to the primary [0, 1]^2 tile so +1.0 U shifted stacked islands
        // never overwrite the primary tile.
        let uc = (vals[0] + vals[2] + vals[4]) / 3.0;
        let vc = (vals[1] + vals[3] + vals[5]) / 3.0;
        if !(0.0..=1.0).contains(&uc) || !(0.0..=1.0).contains(&vc) {
            continue;
        }

        let (ax, ay) = (vals[0] * wf, vals[1] * hf);
        let (mut bx, mut by) = (vals[2] * wf, vals[3] * hf);
        let (mut cx, mut cy) = (vals[4] * wf, vals[5] * hf);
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
        let min_x = clamp_pixel_bound(ax.min(bx).min(cx).floor(), sub_w);
        let max_x = clamp_pixel_bound(ax.max(bx).max(cx).ceil(), sub_w);
        let min_y = clamp_pixel_bound(ay.min(by).min(cy).floor(), sub_h);
        let max_y = clamp_pixel_bound(ay.max(by).max(cy).ceil(), sub_h);
        if min_x >= max_x || min_y >= max_y {
            continue;
        }
        let tol = -1e-9 * area;
        let tri_u32 = u32::try_from(tri_idx).unwrap_or(u32::MAX);
        for row in min_y..max_y {
            let py = usize_to_f64(row) + 0.5;
            let row_offset = row * sub_w;
            for col in min_x..max_x {
                let idx = row_offset + col;
                if grid[idx].is_some() {
                    continue;
                }
                let px = usize_to_f64(col) + 0.5;
                let w2 = edge_fn(ax, ay, bx, by, px, py);
                let w0 = edge_fn(bx, by, cx, cy, px, py);
                let w1 = edge_fn(cx, cy, ax, ay, px, py);
                if w0 >= tol && w1 >= tol && w2 >= tol {
                    let b0 = w0.max(0.0);
                    let (b1, b2) = if flipped {
                        (w2.max(0.0), w1.max(0.0))
                    } else {
                        (w1.max(0.0), w2.max(0.0))
                    };
                    let sum = b0 + b1 + b2;
                    let (f0, f1) = if sum > 0.0 {
                        (b0 / sum, b1 / sum)
                    } else {
                        (1.0 / 3.0, 1.0 / 3.0)
                    };
                    grid[idx] = Some(SubTexel {
                        tri: tri_u32,
                        b0: f0 as f32,
                        b1: f1 as f32,
                    });
                }
            }
        }
    }
    grid
}

fn validate_options(options: &BakeOptions) -> Result<(), String> {
    if options.width == 0 || options.height == 0 {
        return Err("width and height must be positive".to_owned());
    }
    if options.maps.is_empty() {
        return Err("maps must contain at least one map kind".to_owned());
    }
    if !matches!(options.supersample, 1 | 2 | 4) {
        return Err(format!("supersample must be 1, 2, or 4; got {}", options.supersample));
    }
    if options.samples == 0 {
        return Err("samples must be >= 1".to_owned());
    }
    if !options.max_distance_m.is_finite() || options.max_distance_m <= 0.0 {
        return Err(format!(
            "max_distance_m must be finite and > 0; got {}",
            options.max_distance_m
        ));
    }
    if !options.ray_distance_m.is_finite() || options.ray_distance_m <= 0.0 {
        return Err(format!(
            "ray_distance_m must be finite and > 0; got {}",
            options.ray_distance_m
        ));
    }
    if let Some(cage) = options.cage_distance_m
        && (!cage.is_finite() || cage <= 0.0)
    {
        return Err(format!("cage_distance_m must be finite and > 0; got {cage}"));
    }
    if let Some(bias) = options.bias_m
        && (!bias.is_finite() || bias < 0.0)
    {
        return Err(format!("bias_m must be finite and >= 0; got {bias}"));
    }
    Ok(())
}

fn validate_low_mesh(low: &LowMesh<'_>) -> Result<(), String> {
    if low.corner_points.len() != low.corner_uvs.len() {
        return Err(format!(
            "corner_points length ({}) does not match corner_uvs length ({})",
            low.corner_points.len(),
            low.corner_uvs.len()
        ));
    }
    if let Some(normals) = low.corner_normals
        && normals.len() != low.corner_uvs.len()
    {
        return Err(format!(
            "low corner_normals length ({}) does not match corner_uvs length ({})",
            normals.len(),
            low.corner_uvs.len()
        ));
    }
    if let Some(tangents) = low.corner_tangents
        && tangents.len() != low.corner_uvs.len()
    {
        return Err(format!(
            "low corner_tangents length ({}) does not match corner_uvs length ({})",
            tangents.len(),
            low.corner_uvs.len()
        ));
    }
    if low.positions.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
        return Err("low positions must contain only finite values".to_owned());
    }
    if low.corner_uvs.iter().any(|uv| !uv.iter().all(|v| v.is_finite())) {
        return Err("low corner_uvs must contain only finite values".to_owned());
    }
    if let Some(&bad) = low.corner_points.iter().find(|&&p| p as usize >= low.positions.len()) {
        return Err(format!(
            "low corner_points reference vertex {bad}; valid vertices are 0..{}",
            low.positions.len()
        ));
    }
    if let Some(&bad) = low
        .corner_triangles
        .as_flattened()
        .iter()
        .find(|&&c| c as usize >= low.corner_uvs.len())
    {
        return Err(format!(
            "low corner_triangles reference corner {bad}; valid corners are 0..{}",
            low.corner_uvs.len()
        ));
    }
    Ok(())
}

fn validate_aux_meshes(high: Option<&HighMesh<'_>>, occluders: Option<&OccluderMesh<'_>>) -> Result<(), String> {
    if let Some(h) = high {
        if h.positions.iter().any(|p| !p.iter().all(|v| v.is_finite())) {
            return Err("high positions must contain only finite values".to_owned());
        }
        if let Some(&bad) = h
            .triangles
            .as_flattened()
            .iter()
            .find(|&&v| v as usize >= h.positions.len())
        {
            return Err(format!(
                "high triangles reference vertex {bad}; valid vertices are 0..{}",
                h.positions.len()
            ));
        }
        if let Some(cn) = h.corner_normals
            && cn.len() != h.triangles.len().saturating_mul(3)
        {
            return Err(format!(
                "high corner_normals length ({}) must equal 3 * triangle count ({})",
                cn.len(),
                h.triangles.len().saturating_mul(3)
            ));
        }
    }
    if let Some(occ) = occluders {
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

#[derive(Clone, Copy)]
struct BakeFlags(u8);

impl BakeFlags {
    const NORMAL: u8 = 1 << 0;
    const AO: u8 = 1 << 1;
    const THICKNESS: u8 = 1 << 2;
    const CURVATURE: u8 = 1 << 3;
    const BENT_NORMAL: u8 = 1 << 4;
    const HEIGHT: u8 = 1 << 5;

    fn from_maps(maps: &[BakeMapKind]) -> Self {
        let mut bits = 0_u8;
        for &kind in maps {
            bits |= match kind {
                BakeMapKind::Normal => Self::NORMAL,
                BakeMapKind::Ao => Self::AO,
                BakeMapKind::Thickness => Self::THICKNESS,
                BakeMapKind::Curvature => Self::CURVATURE,
                BakeMapKind::BentNormal => Self::BENT_NORMAL,
                BakeMapKind::Height => Self::HEIGHT,
            };
        }
        Self(bits)
    }

    const fn has(self, bit: u8) -> bool {
        (self.0 & bit) != 0
    }
}

struct HighData<'a> {
    mesh: &'a HighMesh<'a>,
    bvh: MeshBvh<'a>,
    vertex_normals: Vec<[f32; 3]>,
}

impl HighData<'_> {
    fn interpolated_normal(&self, hit: &RayHit) -> DVec3 {
        let [b0, b1, b2] = hit.bary;
        let (n0, n1, n2) = self.mesh.corner_normals.map_or_else(
            || {
                let [v0, v1, v2] = self.mesh.triangles[hit.tri];
                (
                    self.vertex_normals[v0 as usize],
                    self.vertex_normals[v1 as usize],
                    self.vertex_normals[v2 as usize],
                )
            },
            |cn| {
                let base = hit.tri * 3;
                (cn[base], cn[base + 1], cn[base + 2])
            },
        );
        let interp = DVec3::from(n0.map(f64::from)) * b0
            + DVec3::from(n1.map(f64::from)) * b1
            + DVec3::from(n2.map(f64::from)) * b2;
        interp.try_normalize().unwrap_or(hit.geom_normal)
    }

    fn match_bidirectional(
        &self,
        p_low: DVec3,
        n_low: DVec3,
        max_out: f64,
        max_in: f64,
        scratch: &mut Vec<RayHit>,
    ) -> Option<(RayHit, DVec3, f64)> {
        scratch.clear();
        self.bvh.all_hits_within(p_low, n_low, 0.0, max_out, scratch);
        let out_count = scratch.len();
        self.bvh.all_hits_within(p_low, -n_low, 0.0, max_in, scratch);

        let mut best_front: Option<(RayHit, DVec3, f64)> = None;
        for (idx, &hit) in scratch.iter().enumerate() {
            let signed_dist = if idx < out_count { hit.distance } else { -hit.distance };
            let high_n = self.interpolated_normal(&hit);
            if high_n.dot(n_low) > 0.0 && best_front.is_none_or(|(_, _, prev)| signed_dist.abs() < prev.abs()) {
                best_front = Some((hit, high_n, signed_dist));
            }
        }
        best_front
    }
}

struct BakeContext<'a> {
    low: &'a LowMesh<'a>,
    low_corner_normals: Vec<[f32; 3]>,
    tri_bases: Vec<TriBasis>,
    high: Option<HighData<'a>>,
    occ_rays: Option<Rays<'a>>,
    thick_low_bvh: Option<MeshBvh<'a>>,
    curvature_verts: Vec<f64>,
    curvature_scale: f64,
    flags: BakeFlags,
    options: &'a BakeOptions,
}

#[derive(Default)]
struct PixelAccum {
    norm: DVec3,
    bent: DVec3,
    ao: f64,
    thickness: f64,
    curvature: f64,
    height: f64,
    count: usize,
    high_rays: usize,
    high_hits: usize,
    high_misses: usize,
}

struct PixelResult {
    pixel_idx: usize,
    normal: [f32; 3],
    ao: f32,
    thickness: f32,
    curvature: f32,
    bent_normal: [f32; 3],
    height: f32,
    high_rays: usize,
    high_hits: usize,
    high_misses: usize,
}

impl BakeContext<'_> {
    fn sample_low(&self, sub: SubTexel) -> (DVec3, DVec3, DVec3, DVec3) {
        let tri_idx = sub.tri as usize;
        let [c0, c1, c2] = self.low.corner_triangles[tri_idx];
        let b0 = f64::from(sub.b0);
        let b1 = f64::from(sub.b1);
        let b2 = (1.0 - b0 - b1).max(0.0);

        let p0 = DVec3::from(self.low.positions[self.low.corner_points[c0 as usize] as usize].map(f64::from));
        let p1 = DVec3::from(self.low.positions[self.low.corner_points[c1 as usize] as usize].map(f64::from));
        let p2 = DVec3::from(self.low.positions[self.low.corner_points[c2 as usize] as usize].map(f64::from));
        let pos = p0 * b0 + p1 * b1 + p2 * b2;

        let basis = self.tri_bases[tri_idx];
        let n0 = DVec3::from(self.low_corner_normals[c0 as usize].map(f64::from));
        let n1 = DVec3::from(self.low_corner_normals[c1 as usize].map(f64::from));
        let n2 = DVec3::from(self.low_corner_normals[c2 as usize].map(f64::from));
        let normal = (n0 * b0 + n1 * b1 + n2 * b2).try_normalize().unwrap_or(basis.geom_n);

        if let Some(tangents) = self.low.corner_tangents {
            let t0 = tangents[c0 as usize];
            let t1 = tangents[c1 as usize];
            let t2 = tangents[c2 as usize];
            let t_xyz = DVec3::new(f64::from(t0[0]), f64::from(t0[1]), f64::from(t0[2])) * b0
                + DVec3::new(f64::from(t1[0]), f64::from(t1[1]), f64::from(t1[2])) * b1
                + DVec3::new(f64::from(t2[0]), f64::from(t2[1]), f64::from(t2[2])) * b2;
            let w = b2.mul_add(f64::from(t2[3]), b0.mul_add(f64::from(t0[3]), b1 * f64::from(t1[3])));
            let proj = t_xyz - normal * t_xyz.dot(normal);
            if proj.length() >= 1e-4 {
                let t = proj.normalize();
                let handedness = if w.abs() >= 1e-4 { w.signum() } else { 1.0 };
                let b = normal.cross(t) * handedness;
                return (pos, normal, t, b);
            }
        }

        let t_proj = basis.t_raw - normal * basis.t_raw.dot(normal);
        let (t, b) = t_proj.try_normalize().map_or_else(
            || orthonormal_basis(normal),
            |t| {
                let handedness = if normal.cross(t).dot(basis.b_raw) < 0.0 {
                    -1.0
                } else {
                    1.0
                };
                (t, normal.cross(t) * handedness)
            },
        );
        (pos, normal, t, b)
    }

    fn effective_bias(&self, p: DVec3) -> (f64, f64) {
        self.options.bias_m.map_or_else(
            || {
                let auto = (1e-5 * p.abs().max_element().max(1.0)).min(self.options.max_distance_m * 1e-3);
                (auto, 0.0)
            },
            |b| (b, if b == 0.0 { ZERO_BIAS_T_MIN } else { 0.0 }),
        )
    }

    fn eval_hemisphere_ao_and_bent(
        &self,
        p_src: DVec3,
        n_src: DVec3,
        t_low: DVec3,
        b_low: DVec3,
        n_low: DVec3,
        sub_idx: usize,
    ) -> (f64, DVec3) {
        let Some(occ) = self.occ_rays.as_ref() else {
            return (1.0, DVec3::Z);
        };
        let (bias, t_min) = self.effective_bias(p_src);
        let origin = p_src + n_src * bias;
        let (ht, hb) = orthonormal_basis(n_src);
        let h1 = splitmix64(self.options.seed ^ (sub_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        let h2 = splitmix64(h1);
        let jitter_u = unit_f64(h1);
        let jitter_phi = unit_f64(h2);
        let inv_samples = 1.0 / usize_to_f64(self.options.samples);
        let max_d = self.options.max_distance_m;

        let mut unoccluded = 0_usize;
        let mut bent_world = DVec3::ZERO;
        let want_bent = self.flags.has(BakeFlags::BENT_NORMAL);
        for r in 0..self.options.samples {
            let rf = usize_to_f64(r);
            let u1 = ((rf + jitter_u) * inv_samples).clamp(0.0, 1.0 - 1e-12);
            let u2 = rf.mul_add(GOLDEN_CONJ, jitter_phi).fract();
            let sin_theta = u1.sqrt();
            let cos_theta = (1.0 - u1).sqrt();
            let phi = std::f64::consts::TAU * u2;
            let dir = ht * (sin_theta * phi.cos()) + hb * (sin_theta * phi.sin()) + n_src * cos_theta;
            if !occ.any_hit_within(origin, dir, t_min, max_d) {
                unoccluded += 1;
                if want_bent {
                    bent_world += dir;
                }
            }
        }
        let ao = (usize_to_f64(unoccluded) * inv_samples).clamp(0.0, 1.0);
        let bent_ts = if want_bent {
            let avg = bent_world.try_normalize().unwrap_or(n_src);
            DVec3::new(avg.dot(t_low), avg.dot(b_low), avg.dot(n_low))
                .try_normalize()
                .unwrap_or(DVec3::Z)
        } else {
            DVec3::Z
        };
        (ao, bent_ts)
    }

    fn eval_thickness(&self, p_src: DVec3, n_src: DVec3, sub_idx: usize) -> f64 {
        let bvh = match (&self.high, &self.thick_low_bvh) {
            (Some(h), _) => &h.bvh,
            (None, Some(b)) => b,
            (None, None) => return 1.0,
        };
        let (bias, t_min) = self.effective_bias(p_src);
        let inv_n = -n_src;
        let origin = p_src + inv_n * bias;
        let (it, ib) = orthonormal_basis(inv_n);
        let h1 = splitmix64(
            self.options.seed ^ 0x517C_C1B7_2722_0A95 ^ (sub_idx as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15),
        );
        let h2 = splitmix64(h1);
        let jitter_u = unit_f64(h1);
        let jitter_phi = unit_f64(h2);
        let inv_samples = 1.0 / usize_to_f64(self.options.samples);
        let max_d = self.options.max_distance_m;

        let mut dist_sum = 0.0_f64;
        for r in 0..self.options.samples {
            let rf = usize_to_f64(r);
            let u1 = ((rf + jitter_u) * inv_samples).clamp(0.0, 1.0 - 1e-12);
            let u2 = rf.mul_add(GOLDEN_CONJ, jitter_phi).fract();
            let sin_theta = u1.sqrt();
            let cos_theta = (1.0 - u1).sqrt();
            let phi = std::f64::consts::TAU * u2;
            let dir = it * (sin_theta * phi.cos()) + ib * (sin_theta * phi.sin()) + inv_n * cos_theta;
            let d = bvh
                .closest_hit_within(origin, dir, t_min, max_d)
                .map_or(max_d, |hit| hit.distance);
            dist_sum += (d / max_d).clamp(0.0, 1.0);
        }
        (dist_sum * inv_samples).clamp(0.0, 1.0)
    }

    fn encode_curvature(&self, h_val: f64) -> f64 {
        0.5_f64
            .mul_add((h_val * self.curvature_scale).tanh(), 0.5)
            .clamp(0.0, 1.0)
    }

    fn sample_low_curvature(&self, sub: SubTexel) -> f64 {
        if !self.flags.has(BakeFlags::CURVATURE) {
            return 0.5;
        }
        let [c0, c1, c2] = self.low.corner_triangles[sub.tri as usize];
        let v0 = self.low.corner_points[c0 as usize] as usize;
        let v1 = self.low.corner_points[c1 as usize] as usize;
        let v2 = self.low.corner_points[c2 as usize] as usize;
        let b0 = f64::from(sub.b0);
        let b1 = f64::from(sub.b1);
        let b2 = (1.0 - b0 - b1).max(0.0);
        let h_interp = b2.mul_add(
            self.curvature_verts[v2],
            b0.mul_add(self.curvature_verts[v0], b1 * self.curvature_verts[v1]),
        );
        self.encode_curvature(h_interp)
    }

    fn accumulate_subtexel(&self, sub: SubTexel, sub_idx: usize, scratch: &mut Vec<RayHit>, acc: &mut PixelAccum) {
        acc.count += 1;
        let (p_low, n_low, t_low, b_low) = self.sample_low(sub);
        let max_out = self.options.cage_distance_m.unwrap_or(self.options.ray_distance_m);
        let max_in = self.options.ray_distance_m;

        let (p_src, n_src, sample_normal_ts, sample_height, sample_curv) = self.high.as_ref().map_or_else(
            || (p_low, n_low, DVec3::Z, 0.5, self.sample_low_curvature(sub)),
            |high| {
                acc.high_rays += 1;
                high.match_bidirectional(p_low, n_low, max_out, max_in, scratch)
                    .map_or_else(
                        || {
                            acc.high_misses += 1;
                            (p_low, n_low, DVec3::Z, 0.5, 0.5)
                        },
                        |(hit, high_n, signed_dist)| {
                            acc.high_hits += 1;
                            let n_ts = if self.flags.has(BakeFlags::NORMAL) {
                                DVec3::new(high_n.dot(t_low), high_n.dot(b_low), high_n.dot(n_low))
                                    .try_normalize()
                                    .unwrap_or(DVec3::Z)
                            } else {
                                DVec3::Z
                            };
                            let h_enc = 0.5_f64
                                .mul_add(signed_dist / self.options.ray_distance_m, 0.5)
                                .clamp(0.0, 1.0);
                            let c_enc = if self.flags.has(BakeFlags::CURVATURE) {
                                let [v0, v1, v2] = high.mesh.triangles[hit.tri];
                                let h_interp = hit.bary[2].mul_add(
                                    self.curvature_verts[v2 as usize],
                                    hit.bary[0].mul_add(
                                        self.curvature_verts[v0 as usize],
                                        hit.bary[1] * self.curvature_verts[v1 as usize],
                                    ),
                                );
                                self.encode_curvature(h_interp)
                            } else {
                                0.5
                            };
                            (hit.point, high_n, n_ts, h_enc, c_enc)
                        },
                    )
            },
        );

        if self.flags.has(BakeFlags::NORMAL) {
            acc.norm += sample_normal_ts;
        }
        if self.flags.has(BakeFlags::HEIGHT) {
            acc.height += sample_height;
        }
        if self.flags.has(BakeFlags::CURVATURE) {
            acc.curvature += sample_curv;
        }
        if self.flags.has(BakeFlags::AO) || self.flags.has(BakeFlags::BENT_NORMAL) {
            let (ao, bent_ts) = self.eval_hemisphere_ao_and_bent(p_src, n_src, t_low, b_low, n_low, sub_idx);
            acc.ao += ao;
            acc.bent += bent_ts;
        }
        if self.flags.has(BakeFlags::THICKNESS) {
            acc.thickness += self.eval_thickness(p_src, n_src, sub_idx);
        }
    }

    #[allow(clippy::cast_possible_truncation)]
    fn bake_pixel(&self, row: usize, col: usize, ss: usize, sub_w: usize, grid: &[Option<SubTexel>]) -> PixelResult {
        let mut acc = PixelAccum::default();
        let mut scratch = Vec::with_capacity(8);
        for sy in 0..ss {
            let sub_row_off = (row * ss + sy) * sub_w;
            for sx in 0..ss {
                let sub_idx = sub_row_off + col * ss + sx;
                if let Some(sub) = grid[sub_idx] {
                    self.accumulate_subtexel(sub, sub_idx, &mut scratch, &mut acc);
                }
            }
        }

        let inv_count = 1.0 / usize_to_f64(acc.count.max(1));
        let encode_vec = |v: DVec3| -> [f32; 3] {
            let unit = v.try_normalize().unwrap_or(DVec3::Z);
            [
                0.5_f64.mul_add(unit.x, 0.5).clamp(0.0, 1.0) as f32,
                0.5_f64.mul_add(unit.y, 0.5).clamp(0.0, 1.0) as f32,
                0.5_f64.mul_add(unit.z, 0.5).clamp(0.0, 1.0) as f32,
            ]
        };

        PixelResult {
            pixel_idx: row * (self.options.width as usize) + col,
            normal: if self.flags.has(BakeFlags::NORMAL) {
                encode_vec(acc.norm)
            } else {
                [0.5, 0.5, 1.0]
            },
            ao: if self.flags.has(BakeFlags::AO) {
                (acc.ao * inv_count).clamp(0.0, 1.0) as f32
            } else {
                1.0
            },
            thickness: if self.flags.has(BakeFlags::THICKNESS) {
                (acc.thickness * inv_count).clamp(0.0, 1.0) as f32
            } else {
                1.0
            },
            curvature: if self.flags.has(BakeFlags::CURVATURE) {
                (acc.curvature * inv_count).clamp(0.0, 1.0) as f32
            } else {
                0.5
            },
            bent_normal: if self.flags.has(BakeFlags::BENT_NORMAL) {
                encode_vec(acc.bent)
            } else {
                [0.5, 0.5, 1.0]
            },
            height: if self.flags.has(BakeFlags::HEIGHT) {
                (acc.height * inv_count).clamp(0.0, 1.0) as f32
            } else {
                0.5
            },
            high_rays: acc.high_rays,
            high_hits: acc.high_hits,
            high_misses: acc.high_misses,
        }
    }
}

fn collect_coverage(
    grid: &[Option<SubTexel>],
    width: usize,
    height: usize,
    ss: usize,
    sub_w: usize,
) -> (Vec<u8>, Vec<(usize, usize)>) {
    let mut mask = vec![0_u8; width * height];
    let mut covered = Vec::new();
    for row in 0..height {
        for col in 0..width {
            let mut has_sample = false;
            'sub: for sy in 0..ss {
                let off = (row * ss + sy) * sub_w + col * ss;
                for sx in 0..ss {
                    if grid[off + sx].is_some() {
                        has_sample = true;
                        break 'sub;
                    }
                }
            }
            if has_sample {
                mask[row * width + col] = 255;
                covered.push((row, col));
            }
        }
    }
    (mask, covered)
}

fn assemble_buffers(
    results: &[PixelResult],
    mask: &[u8],
    options: &BakeOptions,
    total_texels: usize,
) -> (Vec<(BakeMapKind, Vec<f32>)>, usize, usize, usize) {
    let mut high_ray_count = 0_usize;
    let mut hit_count = 0_usize;
    let mut miss_count = 0_usize;
    let mut buffers: Vec<(BakeMapKind, Vec<f32>)> = options
        .maps
        .iter()
        .map(|&kind| {
            let neutral = kind.neutral();
            let mut buf = Vec::with_capacity(total_texels * kind.channels());
            for _ in 0..total_texels {
                buf.extend_from_slice(neutral);
            }
            (kind, buf)
        })
        .collect();

    for res in results {
        high_ray_count += res.high_rays;
        hit_count += res.high_hits;
        miss_count += res.high_misses;
        for (kind, buf) in &mut buffers {
            let dst = res.pixel_idx * kind.channels();
            match kind {
                BakeMapKind::Normal => buf[dst..dst + 3].copy_from_slice(&res.normal),
                BakeMapKind::Ao => buf[dst] = res.ao,
                BakeMapKind::Thickness => buf[dst] = res.thickness,
                BakeMapKind::Curvature => buf[dst] = res.curvature,
                BakeMapKind::BentNormal => buf[dst..dst + 3].copy_from_slice(&res.bent_normal),
                BakeMapKind::Height => buf[dst] = res.height,
            }
        }
    }

    if options.bleed_px > 0 {
        for (kind, buf) in &mut buffers {
            *buf = uv_raster::uv_bleed(
                buf,
                kind.channels(),
                mask,
                options.width,
                options.height,
                options.bleed_px,
            );
        }
    }
    (buffers, high_ray_count, hit_count, miss_count)
}

struct OwnedTriMesh {
    positions: Vec<[f32; 3]>,
    triangles: Vec<[u32; 3]>,
}

struct GridDims {
    width: usize,
    height: usize,
    total_texels: usize,
    ss: usize,
    sub_w: usize,
    sub_h: usize,
}

impl GridDims {
    fn from_options(options: &BakeOptions) -> Result<Self, String> {
        let width = options.width as usize;
        let height = options.height as usize;
        let total_texels = width
            .checked_mul(height)
            .ok_or_else(|| "image dimensions overflow".to_owned())?;
        let ss = options.supersample as usize;
        let sub_w = width
            .checked_mul(ss)
            .ok_or_else(|| "supersampled width overflow".to_owned())?;
        let sub_h = height
            .checked_mul(ss)
            .ok_or_else(|| "supersampled height overflow".to_owned())?;
        let _ = sub_w
            .checked_mul(sub_h)
            .ok_or_else(|| "supersampled dimensions overflow".to_owned())?;
        Ok(Self {
            width,
            height,
            total_texels,
            ss,
            sub_w,
            sub_h,
        })
    }
}

fn build_occluder_geometry(
    low: &LowMesh<'_>,
    low_vert_tris: &[[u32; 3]],
    high: Option<&HighMesh<'_>>,
    occluders: Option<&OccluderMesh<'_>>,
) -> Result<OwnedTriMesh, String> {
    let (base_pos, base_tris) = high.map_or((low.positions, low_vert_tris), |h| (h.positions, h.triangles));
    let mut positions = Vec::with_capacity(base_pos.len() + occluders.map_or(0, |o| o.positions.len()));
    let mut triangles = Vec::with_capacity(base_tris.len() + occluders.map_or(0, |o| o.triangles.len()));
    positions.extend_from_slice(base_pos);
    triangles.extend_from_slice(base_tris);
    if let Some(occ) = occluders {
        let offset = u32::try_from(positions.len()).map_err(|_| "too many occluder vertices".to_owned())?;
        positions.extend_from_slice(occ.positions);
        for &[a, b, c] in occ.triangles {
            triangles.push([a + offset, b + offset, c + offset]);
        }
    }
    Ok(OwnedTriMesh { positions, triangles })
}

/// Bake requested texel-space maps onto `low`'s primary `[0, 1]^2` UV tile.
pub fn bake_maps(
    low: &LowMesh<'_>,
    high: Option<&HighMesh<'_>>,
    occluders: Option<&OccluderMesh<'_>>,
    options: &BakeOptions,
) -> Result<BakeOutput, String> {
    validate_options(options)?;
    validate_low_mesh(low)?;
    validate_aux_meshes(high, occluders)?;
    let dims = GridDims::from_options(options)?;

    let low_vert_tris: Vec<[u32; 3]> = low
        .corner_triangles
        .iter()
        .map(|&[c0, c1, c2]| {
            [
                low.corner_points[c0 as usize],
                low.corner_points[c1 as usize],
                low.corner_points[c2 as usize],
            ]
        })
        .collect();
    let low_corner_normals: Vec<[f32; 3]> = low.corner_normals.map_or_else(
        || {
            let vn = vertex_normals(low.positions, &low_vert_tris);
            low.corner_points.iter().map(|&p| vn[p as usize]).collect()
        },
        <[[f32; 3]]>::to_vec,
    );

    let flags = BakeFlags::from_maps(&options.maps);
    let grid = rasterize_subtexels(low, dims.sub_w, dims.sub_h);
    let (mask, covered_pixels) = collect_coverage(&grid, dims.width, dims.height, dims.ss, dims.sub_w);
    let high_data = high.map(|h| HighData {
        mesh: h,
        bvh: MeshBvh::new(h.positions, h.triangles),
        vertex_normals: if h.corner_normals.is_some() {
            Vec::new()
        } else {
            vertex_normals(h.positions, h.triangles).to_vec()
        },
    });

    let need_occ = flags.has(BakeFlags::AO) || flags.has(BakeFlags::BENT_NORMAL);
    let occ_mesh = if need_occ {
        Some(build_occluder_geometry(low, &low_vert_tris, high, occluders)?)
    } else {
        None
    };
    let occ_rays = occ_mesh
        .as_ref()
        .map(|m| Rays::from_triangles(&m.positions, m.triangles.clone(), None))
        .transpose()?;
    let thick_low_bvh =
        (flags.has(BakeFlags::THICKNESS) && high.is_none()).then(|| MeshBvh::new(low.positions, &low_vert_tris));
    let (curvature_verts, curvature_scale) = if flags.has(BakeFlags::CURVATURE) {
        high.map_or_else(
            || compute_vertex_curvature(low.positions, &low_vert_tris),
            |h| compute_vertex_curvature(h.positions, h.triangles),
        )
    } else {
        (Vec::new(), 1.0)
    };

    let ctx = BakeContext {
        low,
        low_corner_normals,
        tri_bases: compute_tri_bases(low),
        high: high_data,
        occ_rays,
        thick_low_bvh,
        curvature_verts,
        curvature_scale,
        flags,
        options,
    };
    let results: Vec<PixelResult> = covered_pixels
        .par_iter()
        .map(|&(row, col)| ctx.bake_pixel(row, col, dims.ss, dims.sub_w, &grid))
        .collect();

    let (buffers, high_ray_count, hit_count, miss_count) =
        assemble_buffers(&results, &mask, options, dims.total_texels);
    let baked_texels = covered_pixels.len();
    let hit_rate = if high_ray_count > 0 {
        usize_to_f64(hit_count) / usize_to_f64(high_ray_count)
    } else {
        0.0
    };
    Ok(BakeOutput {
        maps: buffers,
        mask,
        report: BakeReport {
            width: options.width,
            height: options.height,
            supersample: options.supersample,
            samples: options.samples,
            total_texels: dims.total_texels,
            baked_texels,
            coverage_ratio: usize_to_f64(baked_texels) / usize_to_f64(dims.total_texels),
            high_ray_count,
            hit_count,
            miss_count,
            hit_rate,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    struct QuadLow {
        positions: Vec<[f32; 3]>,
        corner_points: Vec<u32>,
        corner_uvs: Vec<[f32; 2]>,
        corner_triangles: Vec<[u32; 3]>,
    }

    fn unit_quad_low() -> QuadLow {
        // XY plane facing +Z with top-left glTF UVs: (0,0,0)->(0,1), (1,0,0)->(1,1), (1,1,0)->(1,0), (0,1,0)->(0,0).
        QuadLow {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]],
            corner_points: vec![0, 1, 2, 3],
            corner_uvs: vec![[0.0, 1.0], [1.0, 1.0], [1.0, 0.0], [0.0, 0.0]],
            corner_triangles: vec![[0, 1, 2], [0, 2, 3]],
        }
    }

    fn closed_box(x0: f32, x1: f32, y0: f32, y1: f32, z0: f32, z1: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let pts = vec![
            [x0, y0, z0],
            [x1, y0, z0],
            [x1, y1, z0],
            [x0, y1, z0],
            [x0, y0, z1],
            [x1, y0, z1],
            [x1, y1, z1],
            [x0, y1, z1],
        ];
        // Outward-facing CCW triangles.
        let tris = vec![
            [4, 5, 6],
            [4, 6, 7], // +Z top
            [0, 2, 1],
            [0, 3, 2], // -Z bottom
            [0, 1, 5],
            [0, 5, 4], // -Y front
            [3, 7, 6],
            [3, 6, 2], // +Y back
            [0, 4, 7],
            [0, 7, 3], // -X left
            [1, 2, 6],
            [1, 6, 5], // +X right
        ];
        (pts, tris)
    }

    #[test]
    #[allow(clippy::cast_possible_truncation)]
    fn bake_normal_and_height_match_analytic_tilted_high_plane() {
        let quad = unit_quad_low();
        let low = LowMesh {
            positions: &quad.positions,
            corner_points: &quad.corner_points,
            corner_uvs: &quad.corner_uvs,
            corner_triangles: &quad.corner_triangles,
            corner_normals: None,
            corner_tangents: None,
        };
        // Plane z = 0.02 + 0.25 * (y - 0.5): normal points toward (0, -0.25, 1) normalized!
        // Under OpenGL/glTF T=+X, B=+Y, N=+Z: n_ts = (0, -0.25, 1) / sqrt(1.0625).
        let high_pos = vec![
            [-0.5, -0.5, 0.02 - 0.25],
            [1.5, -0.5, 0.02 - 0.25],
            [1.5, 1.5, 0.02 + 0.25],
            [-0.5, 1.5, 0.02 + 0.25],
        ];
        let high_tris = vec![[0, 1, 2], [0, 2, 3]];
        let high = HighMesh {
            positions: &high_pos,
            triangles: &high_tris,
            corner_normals: None,
        };
        let opts = BakeOptions {
            width: 8,
            height: 8,
            maps: vec![BakeMapKind::Normal, BakeMapKind::Height],
            samples: 8,
            max_distance_m: 0.25,
            ray_distance_m: 0.2,
            cage_distance_m: None,
            bias_m: None,
            supersample: 1,
            bleed_px: 0,
            seed: 0,
        };
        let out = bake_maps(&low, Some(&high), None, &opts).expect("bake normal+height");
        assert_eq!(out.report.baked_texels, 64);
        assert_eq!(out.report.miss_count, 0);
        assert!((out.report.hit_rate - 1.0).abs() < 1e-12);

        let expected_n = DVec3::new(0.0, -0.25, 1.0).normalize();
        let expected_rgb = [
            0.5_f64.mul_add(expected_n.x, 0.5) as f32,
            0.5_f64.mul_add(expected_n.y, 0.5) as f32,
            0.5_f64.mul_add(expected_n.z, 0.5) as f32,
        ];
        let nrm = &out.maps[0].1;
        for px in nrm.as_chunks::<3>().0 {
            for ch in 0..3 {
                assert!(
                    (px[ch] - expected_rgb[ch]).abs() < 1e-4,
                    "normal mismatch ch={ch}: got {}, expected {}",
                    px[ch],
                    expected_rgb[ch]
                );
            }
        }
        // Center row height: at y=0.5, z=0.02 -> 0.5 + 0.5 * (0.02 / 0.2) = 0.55.
        let h_map = &out.maps[1].1;
        let mean_h = h_map.iter().copied().sum::<f32>() / 64.0;
        assert!((mean_h - 0.55).abs() < 1e-4, "expected mean height 0.55, got {mean_h}");
    }

    #[test]
    fn bake_ao_and_bent_normal_distinguish_occluded_geometry() {
        let quad = unit_quad_low();
        let low = LowMesh {
            positions: &quad.positions,
            corner_points: &quad.corner_points,
            corner_uvs: &quad.corner_uvs,
            corner_triangles: &quad.corner_triangles,
            corner_normals: None,
            corner_tangents: None,
        };
        // Occluder wall on +X side (x = 0.6, z in [0, 0.5]) blocks +X hemisphere -> bent normal shifts to -X (R < 0.5).
        let occ_pos = vec![[0.6, -1.0, 0.0], [0.6, 2.0, 0.0], [0.6, 2.0, 0.5], [0.6, -1.0, 0.5]];
        let occ_tris = vec![[0, 1, 2], [0, 2, 3]];
        let occ = OccluderMesh {
            positions: &occ_pos,
            triangles: &occ_tris,
        };
        let opts = BakeOptions {
            width: 8,
            height: 8,
            maps: vec![BakeMapKind::Ao, BakeMapKind::BentNormal],
            samples: 64,
            max_distance_m: 0.5,
            ray_distance_m: 0.1,
            cage_distance_m: None,
            bias_m: None,
            supersample: 1,
            bleed_px: 0,
            seed: 42,
        };
        let open = bake_maps(&low, None, None, &opts).expect("open bake");
        assert!(open.maps[0].1.iter().all(|&v| (v - 1.0).abs() < 1e-6));

        let walled = bake_maps(&low, None, Some(&occ), &opts).expect("walled bake");
        // Col 4 is x = 0.5625 (just left of wall at x = 0.6): occluded and bent toward -X (R < 0.45).
        let idx = 4 * 8 + 4;
        assert!(
            walled.maps[0].1[idx] < 0.7,
            "expected occluded AO, got {}",
            walled.maps[0].1[idx]
        );
        assert!(
            walled.maps[1].1[idx * 3] < 0.42,
            "expected bent normal shifted toward -X (R < 0.42), got {}",
            walled.maps[1].1[idx * 3]
        );
    }

    #[test]
    fn bake_thickness_distinguishes_thin_slab_from_thick_cube() {
        let quad = unit_quad_low();
        let (thin_pos, thin_tris) = closed_box(0.0, 1.0, 0.0, 1.0, 0.0, 0.02);
        let (thick_pos, thick_tris) = closed_box(0.0, 1.0, 0.0, 1.0, -0.6, 0.0);
        let top_low_thin = LowMesh {
            positions: &thin_pos,
            corner_points: &[4, 5, 6, 7],
            corner_uvs: &quad.corner_uvs,
            corner_triangles: &quad.corner_triangles,
            corner_normals: Some(&[[0.0, 0.0, 1.0]; 4]),
            corner_tangents: None,
        };
        let top_low_thick = LowMesh {
            positions: &thick_pos,
            corner_points: &[4, 5, 6, 7],
            corner_uvs: &quad.corner_uvs,
            corner_triangles: &quad.corner_triangles,
            corner_normals: Some(&[[0.0, 0.0, 1.0]; 4]),
            corner_tangents: None,
        };
        let thick_opts = BakeOptions {
            width: 4,
            height: 4,
            maps: vec![BakeMapKind::Thickness],
            samples: 32,
            max_distance_m: 0.25,
            ray_distance_m: 0.05,
            cage_distance_m: None,
            bias_m: None,
            supersample: 1,
            bleed_px: 0,
            seed: 7,
        };
        let thin_out = bake_maps(
            &top_low_thin,
            Some(&HighMesh {
                positions: &thin_pos,
                triangles: &thin_tris,
                corner_normals: None,
            }),
            None,
            &thick_opts,
        )
        .expect("thin thickness");
        let thick_out = bake_maps(
            &top_low_thick,
            Some(&HighMesh {
                positions: &thick_pos,
                triangles: &thick_tris,
                corner_normals: None,
            }),
            None,
            &thick_opts,
        )
        .expect("thick thickness");
        let thin_mean = thin_out.maps[0].1.iter().copied().sum::<f32>() / 16.0;
        let thick_mean = thick_out.maps[0].1.iter().copied().sum::<f32>() / 16.0;
        assert!(
            thin_mean < 0.3 && thick_mean > 0.85,
            "thin ({thin_mean}) must be much smaller than thick ({thick_mean})"
        );
    }

    #[test]
    fn bake_curvature_distinguishes_concave_flat_and_convex() {
        let mk = |side_z: f32| -> f32 {
            // Two quads meeting along x = 0: side_z > 0 is concave valley, 0 is flat, < 0 is convex ridge.
            let pos = vec![
                [-1.0, 0.0, side_z],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, side_z],
                [-1.0, 1.0, side_z],
                [0.0, 1.0, 0.0],
                [1.0, 1.0, side_z],
            ];
            let cp = vec![0, 1, 4, 3, 1, 2, 5, 4];
            let uvs = vec![
                [0.0, 1.0],
                [0.5, 1.0],
                [0.5, 0.0],
                [0.0, 0.0],
                [0.5, 1.0],
                [1.0, 1.0],
                [1.0, 0.0],
                [0.5, 0.0],
            ];
            let tris = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
            let low = LowMesh {
                positions: &pos,
                corner_points: &cp,
                corner_uvs: &uvs,
                corner_triangles: &tris,
                corner_normals: None,
                corner_tangents: None,
            };
            let opts = BakeOptions {
                width: 8,
                height: 8,
                maps: vec![BakeMapKind::Curvature],
                samples: 4,
                max_distance_m: 0.25,
                ray_distance_m: 0.05,
                cage_distance_m: None,
                bias_m: None,
                supersample: 1,
                bleed_px: 0,
                seed: 0,
            };
            let out = bake_maps(&low, None, None, &opts).expect("curvature");
            // Sample near the crease (col 3 and col 4 at row 4).
            f32::midpoint(out.maps[0].1[4 * 8 + 3], out.maps[0].1[4 * 8 + 4])
        };

        let concave = mk(0.8);
        let flat = mk(0.0);
        let convex = mk(-0.8);
        assert!(concave < 0.45, "concave valley must be < 0.45, got {concave}");
        assert!((flat - 0.5).abs() < 1e-6, "flat plane must be 0.5, got {flat}");
        assert!(convex > 0.55, "convex ridge must be > 0.55, got {convex}");
    }

    #[test]
    fn stacked_shifted_u_island_does_not_overwrite_primary_tile() {
        // Primary quad in [0, 1]^2 at z = 0; mirrored/stacked copy shifted to u in [1, 2] at z = 0.05
        // with inverted normal -Z. Baking against high at z = 0 must keep primary tile clean.
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 0.05],
            [1.0, 0.0, 0.05],
            [1.0, 1.0, 0.05],
            [0.0, 1.0, 0.05],
        ];
        let corner_points = vec![0, 1, 2, 3, 4, 5, 6, 7];
        let corner_uvs = vec![
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [1.0, 1.0],
            [2.0, 1.0],
            [2.0, 0.0],
            [1.0, 0.0],
        ];
        let corner_triangles = vec![[0, 1, 2], [0, 2, 3], [4, 5, 6], [4, 6, 7]];
        let low = LowMesh {
            positions: &positions,
            corner_points: &corner_points,
            corner_uvs: &corner_uvs,
            corner_triangles: &corner_triangles,
            corner_normals: None,
            corner_tangents: None,
        };
        let high_pos = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0], [0.0, 1.0, 0.0]];
        let high_tris = vec![[0, 1, 2], [0, 2, 3]];
        let opts = BakeOptions {
            width: 8,
            height: 8,
            maps: vec![BakeMapKind::Height],
            samples: 4,
            max_distance_m: 0.25,
            ray_distance_m: 0.1,
            cage_distance_m: None,
            bias_m: None,
            supersample: 2,
            bleed_px: 0,
            seed: 0,
        };
        let out = bake_maps(
            &low,
            Some(&HighMesh {
                positions: &high_pos,
                triangles: &high_tris,
                corner_normals: None,
            }),
            None,
            &opts,
        )
        .expect("stacked bake");
        assert!(
            out.maps[0].1.iter().all(|&v| (v - 0.5).abs() < 1e-5),
            "shifted +1.0 U island must not corrupt primary tile height"
        );
    }

    #[test]
    fn thin_double_sided_rejects_back_facing_hit_when_front_misses() {
        let quad = unit_quad_low();
        let low = LowMesh {
            positions: &quad.positions,
            corner_points: &quad.corner_points,
            corner_uvs: &quad.corner_uvs,
            corner_triangles: &quad.corner_triangles,
            corner_normals: None,
            corner_tangents: None,
        };
        // Front face (+Z normal) at z = +0.05; back face (-Z normal) at z = -0.0025.
        let high_pos = vec![
            [-0.5, -0.5, 0.05],
            [1.5, -0.5, 0.05],
            [1.5, 1.5, 0.05],
            [-0.5, 1.5, 0.05],
            [-0.5, -0.5, -0.0025],
            [1.5, -0.5, -0.0025],
            [1.5, 1.5, -0.0025],
            [-0.5, 1.5, -0.0025],
        ];
        let high_tris = vec![[0, 1, 2], [0, 2, 3], [4, 6, 5], [4, 7, 6]];
        let high = HighMesh {
            positions: &high_pos,
            triangles: &high_tris,
            corner_normals: None,
        };
        let opts = BakeOptions {
            width: 4,
            height: 4,
            maps: vec![BakeMapKind::Normal, BakeMapKind::Height],
            samples: 4,
            max_distance_m: 0.25,
            ray_distance_m: 0.01,
            cage_distance_m: None,
            bias_m: None,
            supersample: 1,
            bleed_px: 0,
            seed: 0,
        };
        let out = bake_maps(&low, Some(&high), None, &opts).expect("double-sided miss");
        assert_eq!(out.report.hit_count, 0);
        assert_eq!(out.report.miss_count, 16);
        assert!((out.report.hit_rate - 0.0).abs() < 1e-12);
        for px in out.maps[0].1.as_chunks::<3>().0 {
            assert!((px[0] - 0.5).abs() < 1e-6 && (px[1] - 0.5).abs() < 1e-6 && (px[2] - 1.0).abs() < 1e-6);
        }
        assert!(out.maps[1].1.iter().all(|&v| (v - 0.5).abs() < 1e-6));
    }
}
