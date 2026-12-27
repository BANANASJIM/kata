//! Polygon-preserving UV unwrapping, concave atlas packing, quad-strip rectification, and UV inspection.
//!
//! Cuts seams (including interior dart slits), parameterizes each disk island via `kata-geodesic`,
//! equalizes texel density, and packs exact concave footprints using a 64-bit `BitImage` grid.

mod inspect;
mod pack;
mod rectify;

pub use inspect::{UvInspectReport, uv_inspect};
pub use kata_geodesic::UnwrapMethod;
pub use pack::{
    DEFAULT_PACK_GRID, MAX_PACK_GRID, MIN_PACK_GRID, PackAlign, PackBoxItemSpec, PackRotation, PinIslandSpec,
    UvPackBoxesOptions, UvPackOptions, UvPackOutput, UvPackReport, uv_pack, uv_pack_boxes,
};
pub use rectify::{RectifyAxis, RectifySpacing, UvRectifyOptions, UvRectifyOutput, UvRectifyReport, uv_rectify};

use glam::DVec3;
use kata_geodesic::unwrap_island;
use pack::{apply_alignment, pack_islands, validate_grid_size};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet, VecDeque};

const AREA_EPS: f64 = 1e-18;
pub(super) const FLIP_AREA_EPS: f64 = 1e-12;
const MAX_MARGIN: f32 = 0.25;
const UV_WELD_EPS: f64 = 1e-5;
const UDIM_MAX_COLUMNS: f64 = 10.0;
const TILE_UPPER_EPS: f64 = 1e-9;

pub(super) fn is_flipped_area(area_2d: f64) -> bool {
    !area_2d.is_finite() || area_2d < -FLIP_AREA_EPS
}

/// Configuration for [`uv_unwrap`].
#[derive(Clone, Copy, Debug)]
pub struct UvUnwrapOptions {
    pub method: UnwrapMethod,
    pub margin: f32,
    pub rotation: PackRotation,
    pub align: PackAlign,
    pub equalize_scale: bool,
    pub iterations: usize,
    pub grid_size: usize,
    pub pack: bool,
}

impl Default for UvUnwrapOptions {
    fn default() -> Self {
        Self {
            method: UnwrapMethod::Slim,
            margin: 0.004,
            rotation: PackRotation::Cardinal,
            align: PackAlign::MinBbox,
            equalize_scale: true,
            iterations: 20,
            grid_size: DEFAULT_PACK_GRID,
            pack: true,
        }
    }
}

/// Quality metrics and diagnostics returned by [`uv_unwrap`].
#[derive(Clone, Debug, Serialize)]
pub struct UvUnwrapReport {
    pub islands: usize,
    pub flipped_triangles: usize,
    pub utilization: f64,
    pub stretch_l2: f64,
    pub stretch_linf: f64,
    pub texel_density_cv: f64,
    pub tutte_fallbacks: usize,
    pub method: String,
    pub warnings: Vec<String>,
}

/// Per-corner UV coordinates and quality report produced by [`uv_unwrap`].
#[derive(Clone, Debug)]
pub struct UvUnwrapOutput {
    pub corner_uvs: Vec<[f32; 2]>,
    pub report: UvUnwrapReport,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra != rb {
            if ra < rb {
                self.parent[rb] = ra;
            } else {
                self.parent[ra] = rb;
            }
        }
    }
}

pub(super) struct IslandMesh {
    pub(super) positions: Vec<[f64; 3]>,
    pub(super) triangles: Vec<[u32; 3]>,
    pub(super) tri_faces: Vec<usize>,
    pub(super) uvs: Vec<[f64; 2]>,
    pub(super) area_3d: f64,
    pub(super) area_2d: f64,
    pub(super) faces: Vec<usize>,
}

pub(super) fn tri_area_3d(positions: &[[f64; 3]], tri: [u32; 3]) -> f64 {
    let p0 = DVec3::from_array(positions[tri[0] as usize]);
    let p1 = DVec3::from_array(positions[tri[1] as usize]);
    let p2 = DVec3::from_array(positions[tri[2] as usize]);
    0.5 * (p1 - p0).cross(p2 - p0).length()
}

/// Returns the signed 2D triangle area under Kata's canonical top-left V-down UV convention
/// (`+U` right, `+V` down; unflipped image-space CCW has Cartesian `det(u, v) < 0` -> positive area).
pub(super) fn tri_signed_area_2d(uvs: &[[f64; 2]], tri: [u32; 3]) -> f64 {
    let a = uvs[tri[0] as usize];
    let b = uvs[tri[1] as usize];
    let c = uvs[tri[2] as usize];
    0.5 * (b[1] - a[1]).mul_add(c[0] - a[0], -(b[0] - a[0]) * (c[1] - a[1]))
}

pub(super) fn validate_poly_mesh(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
) -> Result<Vec<usize>, String> {
    if face_sizes.is_empty() {
        return Err("mesh has no faces".into());
    }
    for (idx, p) in positions.iter().enumerate() {
        if !p[0].is_finite() || !p[1].is_finite() || !p[2].is_finite() {
            return Err(format!("vertex {idx} has non-finite position"));
        }
    }
    let mut face_starts = Vec::with_capacity(face_sizes.len());
    let mut total_corners = 0_usize;
    for (f, &sz) in face_sizes.iter().enumerate() {
        if sz < 3 {
            return Err(format!("face {f} has invalid polygon size {sz} (expected >= 3)"));
        }
        face_starts.push(total_corners);
        total_corners += sz as usize;
    }
    if total_corners != corners.len() {
        return Err(format!(
            "sum of face_sizes ({total_corners}) does not match corner count ({})",
            corners.len()
        ));
    }
    for (c, &pt) in corners.iter().enumerate() {
        if (pt as usize) >= positions.len() {
            return Err(format!(
                "corner {c} references point {pt}; valid points are 0..{}",
                positions.len()
            ));
        }
    }
    Ok(face_starts)
}

fn validate_inputs(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    seam_edges: &[[u32; 2]],
    options: UvUnwrapOptions,
) -> Result<Vec<usize>, String> {
    if !options.margin.is_finite() || !(0.0..MAX_MARGIN).contains(&options.margin) {
        return Err(format!(
            "margin must be finite and in [0.0, {MAX_MARGIN}), got {}",
            options.margin
        ));
    }
    validate_grid_size(options.grid_size)?;
    let face_starts = validate_poly_mesh(positions, face_sizes, corners)?;
    for (s, &[u, v]) in seam_edges.iter().enumerate() {
        if (u as usize) >= positions.len() || (v as usize) >= positions.len() {
            return Err(format!(
                "seam edge {s} ({u}, {v}) references out-of-range point; valid points are 0..{}",
                positions.len()
            ));
        }
    }
    Ok(face_starts)
}

struct CutEdgeLink {
    face_a: usize,
    edge_a: usize,
    face_b: usize,
    edge_b: usize,
}

type EdgeIncidence = (usize, usize, bool);

pub(super) struct PolyMesh<'a> {
    pub(super) positions: &'a [[f32; 3]],
    pub(super) face_sizes: &'a [u32],
    pub(super) face_starts: &'a [usize],
    pub(super) corners: &'a [u32],
}

fn build_single_island(
    isl_id: usize,
    faces: &[usize],
    links: &[&CutEdgeLink],
    poly: &PolyMesh<'_>,
    initial_uvs: Option<&[[f32; 2]]>,
    corner_map: &mut [Option<(usize, usize)>],
) -> IslandMesh {
    let mut local_face_offset: HashMap<usize, usize> = HashMap::with_capacity(faces.len());
    let mut n_local_corners = 0_usize;
    for &f in faces {
        local_face_offset.insert(f, n_local_corners);
        n_local_corners += poly.face_sizes[f] as usize;
    }

    let mut uf = UnionFind::new(n_local_corners);
    for link in links {
        let off_a = local_face_offset[&link.face_a];
        let sz_a = poly.face_sizes[link.face_a] as usize;
        let off_b = local_face_offset[&link.face_b];
        let sz_b = poly.face_sizes[link.face_b] as usize;
        uf.union(off_a + link.edge_a, off_b + (link.edge_b + 1) % sz_b);
        uf.union(off_a + (link.edge_a + 1) % sz_a, off_b + link.edge_b);
    }

    let mut root_to_vert: HashMap<usize, usize> = HashMap::new();
    let mut isl_positions: Vec<[f64; 3]> = Vec::new();
    let mut isl_uvs: Vec<[f64; 2]> = Vec::new();
    let mut isl_triangles: Vec<[u32; 3]> = Vec::new();
    let mut isl_tri_faces: Vec<usize> = Vec::new();

    for &f in faces {
        let sz = poly.face_sizes[f] as usize;
        let orig_start = poly.face_starts[f];
        let local_start = local_face_offset[&f];
        let mut poly_verts = Vec::with_capacity(sz);
        for k in 0..sz {
            let root = uf.find(local_start + k);
            let orig_pt = poly.corners[orig_start + k] as usize;
            let v_idx = *root_to_vert.entry(root).or_insert_with(|| {
                let next = isl_positions.len();
                let p = poly.positions[orig_pt];
                isl_positions.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
                if let Some(uvs) = initial_uvs {
                    let uv = uvs[orig_start + k];
                    isl_uvs.push([f64::from(uv[0]), f64::from(uv[1])]);
                }
                next
            });
            corner_map[orig_start + k] = Some((isl_id, v_idx));
            #[allow(clippy::cast_possible_truncation)]
            poly_verts.push(v_idx as u32);
        }
        for k in 1..(sz - 1) {
            isl_triangles.push([poly_verts[0], poly_verts[k], poly_verts[k + 1]]);
            isl_tri_faces.push(f);
        }
    }

    let area_3d = isl_triangles.iter().map(|&t| tri_area_3d(&isl_positions, t)).sum();
    let area_2d = if initial_uvs.is_some() {
        isl_triangles
            .iter()
            .map(|&t| tri_signed_area_2d(&isl_uvs, t).abs())
            .sum()
    } else {
        0.0
    };
    IslandMesh {
        positions: isl_positions,
        triangles: isl_triangles,
        tri_faces: isl_tri_faces,
        uvs: isl_uvs,
        area_3d,
        area_2d,
        faces: faces.to_vec(),
    }
}

fn build_islands_from_links(
    poly: &PolyMesh<'_>,
    crossable: &[CutEdgeLink],
    face_mask: Option<&[bool]>,
    initial_uvs: Option<&[[f32; 2]]>,
) -> (Vec<IslandMesh>, Vec<Option<(usize, usize)>>) {
    let n_faces = poly.face_sizes.len();
    let mut face_adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
    for link in crossable {
        face_adj[link.face_a].push(link.face_b);
        face_adj[link.face_b].push(link.face_a);
    }

    let mut face_island = vec![usize::MAX; n_faces];
    let mut island_faces: Vec<Vec<usize>> = Vec::new();
    let mut queue = VecDeque::new();
    for seed in 0..n_faces {
        if face_island[seed] != usize::MAX || face_mask.is_some_and(|m| !m[seed]) {
            continue;
        }
        let isl_id = island_faces.len();
        face_island[seed] = isl_id;
        queue.push_back(seed);
        let mut members = Vec::new();
        while let Some(f) = queue.pop_front() {
            members.push(f);
            for &nb in &face_adj[f] {
                if face_island[nb] == usize::MAX && face_mask.is_none_or(|m| m[nb]) {
                    face_island[nb] = isl_id;
                    queue.push_back(nb);
                }
            }
        }
        members.sort_unstable();
        island_faces.push(members);
    }

    let mut links_by_island: Vec<Vec<&CutEdgeLink>> = vec![Vec::new(); island_faces.len()];
    for link in crossable {
        let isl = face_island[link.face_a];
        if isl != usize::MAX && isl == face_island[link.face_b] {
            links_by_island[isl].push(link);
        }
    }

    let mut corner_map = vec![None; poly.corners.len()];
    let islands = island_faces
        .iter()
        .enumerate()
        .map(|(isl_id, faces)| {
            build_single_island(
                isl_id,
                faces,
                &links_by_island[isl_id],
                poly,
                initial_uvs,
                &mut corner_map,
            )
        })
        .collect();

    (islands, corner_map)
}

fn extract_islands(poly: &PolyMesh<'_>, seam_edges: &[[u32; 2]]) -> (Vec<IslandMesh>, Vec<Option<(usize, usize)>>) {
    let seam_set: HashSet<(u32, u32)> = seam_edges
        .iter()
        .filter(|&&[u, v]| u != v)
        .map(|&[u, v]| (u.min(v), u.max(v)))
        .collect();

    let mut incidences: HashMap<(u32, u32), Vec<EdgeIncidence>> = HashMap::new();
    for (f, &sz_u32) in poly.face_sizes.iter().enumerate() {
        let sz = sz_u32 as usize;
        let start = poly.face_starts[f];
        for e in 0..sz {
            let u = poly.corners[start + e];
            let v = poly.corners[start + (e + 1) % sz];
            let key = (u.min(v), u.max(v));
            incidences.entry(key).or_default().push((f, e, u < v));
        }
    }

    let mut crossable: Vec<CutEdgeLink> = Vec::new();
    for (key, list) in &incidences {
        if seam_set.contains(key) || list.len() != 2 {
            continue;
        }
        let (f0, e0, d0) = list[0];
        let (f1, e1, d1) = list[1];
        if f0 != f1 && d0 != d1 {
            crossable.push(CutEdgeLink {
                face_a: f0,
                edge_a: e0,
                face_b: f1,
                edge_b: e1,
            });
        }
    }
    build_islands_from_links(poly, &crossable, None, None)
}

fn uvs_close(a: [f32; 2], b: [f32; 2]) -> bool {
    (f64::from(a[0]) - f64::from(b[0])).abs() <= UV_WELD_EPS && (f64::from(a[1]) - f64::from(b[1])).abs() <= UV_WELD_EPS
}

pub(super) fn extract_uv_islands(
    poly: &PolyMesh<'_>,
    corner_uvs: &[[f32; 2]],
    face_mask: Option<&[bool]>,
) -> (Vec<IslandMesh>, Vec<Option<(usize, usize)>>) {
    let mut incidences: HashMap<(u32, u32), Vec<EdgeIncidence>> = HashMap::new();
    for (f, &sz_u32) in poly.face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let sz = sz_u32 as usize;
        let start = poly.face_starts[f];
        for e in 0..sz {
            let u = poly.corners[start + e];
            let v = poly.corners[start + (e + 1) % sz];
            let key = (u.min(v), u.max(v));
            incidences.entry(key).or_default().push((f, e, u < v));
        }
    }

    let mut crossable: Vec<CutEdgeLink> = Vec::new();
    for list in incidences.values() {
        if list.len() != 2 {
            continue;
        }
        let (f0, e0, d0) = list[0];
        let (f1, e1, d1) = list[1];
        if f0 == f1 || d0 == d1 {
            continue;
        }
        let s0 = poly.face_starts[f0];
        let sz0 = poly.face_sizes[f0] as usize;
        let s1 = poly.face_starts[f1];
        let sz1 = poly.face_sizes[f1] as usize;
        let left_u0 = corner_uvs[s0 + e0];
        let left_u1 = corner_uvs[s0 + (e0 + 1) % sz0];
        let right_u0 = corner_uvs[s1 + e1];
        let right_u1 = corner_uvs[s1 + (e1 + 1) % sz1];
        if uvs_close(left_u0, right_u1) && uvs_close(left_u1, right_u0) {
            crossable.push(CutEdgeLink {
                face_a: f0,
                edge_a: e0,
                face_b: f1,
                edge_b: e1,
            });
        }
    }
    build_islands_from_links(poly, &crossable, face_mask, Some(corner_uvs))
}

/// Returns `(area_3d, sigma_1, sigma_2)` of the 3D-to-UV Jacobian on `tri` divided by `scale`.
pub(super) fn triangle_jacobian_sv(isl: &IslandMesh, tri: [u32; 3], scale: f64) -> Option<(f64, f64, f64)> {
    let p0 = DVec3::from_array(isl.positions[tri[0] as usize]);
    let p1 = DVec3::from_array(isl.positions[tri[1] as usize]);
    let p2 = DVec3::from_array(isl.positions[tri[2] as usize]);
    let e1 = p1 - p0;
    let e2 = p2 - p0;
    let x1 = e1.length();
    let two_area = e1.cross(e2).length();
    if x1 <= 1e-15 || two_area <= AREA_EPS {
        return None;
    }
    let proj = e1.dot(e2) / x1;
    let a1 = 1.0 / x1;
    let b1 = -proj / two_area;
    let b2 = x1 / two_area;
    let gx = [-a1, a1, 0.0];
    let gy = [-(b1 + b2), b1, b2];

    let mut jac = [[0.0_f64; 2]; 2];
    for k in 0..3 {
        let u = isl.uvs[tri[k] as usize][0] / scale;
        let v = isl.uvs[tri[k] as usize][1] / scale;
        jac[0][0] = gx[k].mul_add(u, jac[0][0]);
        jac[0][1] = gy[k].mul_add(u, jac[0][1]);
        jac[1][0] = gx[k].mul_add(v, jac[1][0]);
        jac[1][1] = gy[k].mul_add(v, jac[1][1]);
    }
    let diag_sum = f64::midpoint(jac[0][0], jac[1][1]);
    let diag_diff = 0.5 * (jac[0][0] - jac[1][1]);
    let off_sum = f64::midpoint(jac[1][0], jac[0][1]);
    let off_diff = 0.5 * (jac[1][0] - jac[0][1]);
    let sv_q = diag_sum.hypot(off_diff);
    let sv_r = diag_diff.hypot(off_sum);
    let s1 = (sv_q + sv_r).max(1e-12);
    let det = jac[0][0].mul_add(jac[1][1], -jac[0][1] * jac[1][0]).abs();
    let s2 = (det / s1).max(1e-12);
    Some((0.5 * two_area, s1, s2))
}

pub(super) fn triangle_stretch(isl: &IslandMesh, tri: [u32; 3], global_scale: f64) -> Option<(f64, f64, f64)> {
    let (area3d, s1, s2) = triangle_jacobian_sv(isl, tri, global_scale)?;
    let gamma_max = 1.0 / s2;
    let gamma_min = 1.0 / s1;
    let l2_sq_term = 0.5 * gamma_max.mul_add(gamma_max, gamma_min * gamma_min);
    Some((area3d, l2_sq_term, gamma_max))
}

pub(super) fn compute_region_texel_density(
    poly: &PolyMesh<'_>,
    corner_uvs: &[[f32; 2]],
    regions: &BTreeMap<String, Vec<bool>>,
    face_mask: Option<&[bool]>,
) -> BTreeMap<String, f64> {
    if regions.is_empty() {
        return BTreeMap::new();
    }
    let n_faces = poly.face_sizes.len();
    let mut face_a3 = vec![0.0_f64; n_faces];
    let mut face_a2 = vec![0.0_f64; n_faces];
    for f in 0..n_faces {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let sz = poly.face_sizes[f] as usize;
        let start = poly.face_starts[f];
        let p0 = poly.positions[poly.corners[start] as usize];
        let a = DVec3::new(f64::from(p0[0]), f64::from(p0[1]), f64::from(p0[2]));
        let uv0 = [f64::from(corner_uvs[start][0]), f64::from(corner_uvs[start][1])];
        for k in 1..(sz - 1) {
            let p1 = poly.positions[poly.corners[start + k] as usize];
            let p2 = poly.positions[poly.corners[start + k + 1] as usize];
            let b = DVec3::new(f64::from(p1[0]), f64::from(p1[1]), f64::from(p1[2]));
            let c = DVec3::new(f64::from(p2[0]), f64::from(p2[1]), f64::from(p2[2]));
            face_a3[f] = 0.5_f64.mul_add((b - a).cross(c - a).length(), face_a3[f]);
            let uv1 = [f64::from(corner_uvs[start + k][0]), f64::from(corner_uvs[start + k][1])];
            let uv2 = [
                f64::from(corner_uvs[start + k + 1][0]),
                f64::from(corner_uvs[start + k + 1][1]),
            ];
            let a2 = 0.5 * (uv1[0] - uv0[0]).mul_add(uv2[1] - uv0[1], -(uv1[1] - uv0[1]) * (uv2[0] - uv0[0]));
            if a2.is_finite() {
                face_a2[f] += a2.abs();
            }
        }
    }

    let mut out = BTreeMap::new();
    for (name, mask) in regions {
        let mut sum_a3 = 0.0_f64;
        let mut sum_a2 = 0.0_f64;
        for (f, &in_reg) in mask.iter().enumerate() {
            if in_reg && face_mask.is_none_or(|m| m[f]) {
                sum_a3 += face_a3[f];
                sum_a2 += face_a2[f];
            }
        }
        if sum_a3 > AREA_EPS {
            out.insert(name.clone(), (sum_a2 / sum_a3).sqrt());
        }
    }
    out
}

pub(super) fn compute_min_border_px(
    corner_uvs: &[[f32; 2]],
    face_starts: &[usize],
    face_sizes: &[u32],
    face_mask: Option<&[bool]>,
    resolution: u32,
    allow_udim: bool,
) -> f64 {
    let mut min_dist = f64::INFINITY;
    for (f, &sz_u32) in face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let start = face_starts[f];
        let sz = sz_u32 as usize;
        let (mut min_u, mut max_u) = (f64::INFINITY, f64::NEG_INFINITY);
        let (mut min_v, mut max_v) = (f64::INFINITY, f64::NEG_INFINITY);
        let mut has_finite = false;
        for k in 0..sz {
            let [u, v] = corner_uvs[start + k];
            let uf = f64::from(u);
            let vf = f64::from(v);
            if !uf.is_finite() || !vf.is_finite() {
                continue;
            }
            has_finite = true;
            min_u = min_u.min(uf);
            max_u = max_u.max(uf);
            min_v = min_v.min(vf);
            max_v = max_v.max(vf);
        }
        if !has_finite {
            continue;
        }
        if min_u < 0.0 || min_v < 0.0 {
            return 0.0;
        }
        if !allow_udim && (max_u > 1.0 || max_v > 1.0) {
            return 0.0;
        }
        if allow_udim && max_u > UDIM_MAX_COLUMNS {
            return 0.0;
        }
        let col_lo = min_u.floor();
        let row_lo = min_v.floor();
        let col_hi = (max_u - TILE_UPPER_EPS).floor().max(col_lo);
        let row_hi = (max_v - TILE_UPPER_EPS).floor().max(row_lo);
        if (col_hi - col_lo).abs() > 0.5 || (row_hi - row_lo).abs() > 0.5 {
            return 0.0;
        }
        let du = (min_u - col_lo).min((col_lo + 1.0) - max_u).max(0.0);
        let dv = (min_v - row_lo).min((row_lo + 1.0) - max_v).max(0.0);
        min_dist = min_dist.min(du).min(dv);
    }
    if min_dist.is_finite() {
        min_dist * f64::from(resolution)
    } else {
        0.0
    }
}

pub(super) fn compute_hv_aligned_fraction(
    corner_uvs: &[[f32; 2]],
    face_starts: &[usize],
    face_sizes: &[u32],
    face_mask: Option<&[bool]>,
    max_angle_deg: f64,
) -> f64 {
    let max_rad = max_angle_deg.to_radians();
    let mut total_edges = 0_usize;
    let mut aligned_edges = 0_usize;
    for (f, &sz_u32) in face_sizes.iter().enumerate() {
        if face_mask.is_some_and(|m| !m[f]) {
            continue;
        }
        let start = face_starts[f];
        let sz = sz_u32 as usize;
        for e in 0..sz {
            let a = corner_uvs[start + e];
            let b = corner_uvs[start + (e + 1) % sz];
            let du = (f64::from(b[0]) - f64::from(a[0])).abs();
            let dv = (f64::from(b[1]) - f64::from(a[1])).abs();
            if du.hypot(dv) <= 1e-12 {
                continue;
            }
            total_edges += 1;
            if du.min(dv).atan2(du.max(dv)) <= max_rad {
                aligned_edges += 1;
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    if total_edges > 0 {
        (aligned_edges as f64) / (total_edges as f64)
    } else {
        0.0
    }
}

fn compute_metrics(islands: &[IslandMesh]) -> (usize, f64, f64, f64, f64) {
    let mut flipped = 0_usize;
    let mut total_3d = 0.0_f64;
    let mut total_2d = 0.0_f64;
    for isl in islands {
        total_3d += isl.area_3d;
        for &tri in &isl.triangles {
            let a2 = tri_signed_area_2d(&isl.uvs, tri);
            if is_flipped_area(a2) {
                flipped += 1;
            } else if a2 > 0.0 {
                total_2d += a2;
            }
        }
    }

    let utilization = total_2d;
    let global_scale = if total_3d > AREA_EPS && total_2d > AREA_EPS {
        (total_2d / total_3d).sqrt()
    } else {
        1.0
    };

    let mut weighted_l2_sq = 0.0_f64;
    let mut stretch_linf = 1.0_f64;
    for isl in islands {
        for &tri in &isl.triangles {
            if let Some((area3d, l2_sq_term, gamma_max)) = triangle_stretch(isl, tri, global_scale) {
                weighted_l2_sq = area3d.mul_add(l2_sq_term, weighted_l2_sq);
                stretch_linf = stretch_linf.max(gamma_max);
            }
        }
    }
    let stretch_l2 = if total_3d > AREA_EPS {
        (weighted_l2_sq / total_3d).sqrt()
    } else {
        1.0
    };

    let texel_density_cv = if islands.len() <= 1 {
        0.0
    } else {
        let densities: Vec<f64> = islands
            .iter()
            .filter(|i| i.area_3d > AREA_EPS)
            .map(|i| (i.area_2d.max(0.0) / i.area_3d).sqrt())
            .collect();
        if densities.len() <= 1 {
            0.0
        } else {
            #[allow(clippy::cast_precision_loss)]
            let n = densities.len() as f64;
            let mean = densities.iter().sum::<f64>() / n;
            if mean <= AREA_EPS {
                0.0
            } else {
                let var = densities.iter().map(|&d| (d - mean) * (d - mean)).sum::<f64>() / n;
                var.sqrt() / mean
            }
        }
    };

    (flipped, utilization, stretch_l2, stretch_linf, texel_density_cv)
}

/// Unwraps a polygon mesh along `seam_edges` into non-overlapping `[0, 1]^2` corner UVs.
///
/// Preserves exact input polygon topology (quads and ngons stay untouched); only corner UV
/// coordinates are computed.
pub fn uv_unwrap(
    positions: &[[f32; 3]],
    face_sizes: &[u32],
    corners: &[u32],
    seam_edges: &[[u32; 2]],
    options: UvUnwrapOptions,
) -> Result<UvUnwrapOutput, String> {
    let face_starts = validate_inputs(positions, face_sizes, corners, seam_edges, options)?;
    let poly = PolyMesh {
        positions,
        face_sizes,
        face_starts: &face_starts,
        corners,
    };
    let (mut islands, corner_map) = extract_islands(&poly, seam_edges);

    // When rotation is locked (`None`) with default `MinBbox`, orient upright along 3D `+Y -> -V`
    // (top-left V-down) instead of forcing horizontal minimum-area bounding-box rotation.
    let effective_align = match (options.rotation, options.align) {
        (PackRotation::None, PackAlign::MinBbox) => PackAlign::UprightY,
        (_, align) => align,
    };

    let mut tutte_fallbacks = 0_usize;
    let mut warnings = Vec::new();
    for (idx, isl) in islands.iter_mut().enumerate() {
        let unwrapped = unwrap_island(&isl.positions, &isl.triangles, options.method, options.iterations)
            .map_err(|err| format!("island {idx} ({} triangles): {err}", isl.triangles.len()))?;
        if unwrapped.used_tutte_fallback {
            tutte_fallbacks += 1;
        }
        // Convert V-up parameterization from `kata-geodesic` to canonical top-left V-down (`det(u, v) < 0`).
        isl.uvs = unwrapped.uvs.into_iter().map(|[u, v]| [u, -v]).collect();
        apply_alignment(isl, effective_align);
        let area_2d: f64 = isl.triangles.iter().map(|&t| tri_signed_area_2d(&isl.uvs, t)).sum();
        if area_2d <= AREA_EPS {
            return Err(format!("island {idx} collapsed to zero UV area"));
        }
        if options.equalize_scale && isl.area_3d > AREA_EPS {
            let scale = (isl.area_3d / area_2d).sqrt();
            for p in &mut isl.uvs {
                p[0] *= scale;
                p[1] *= scale;
            }
            isl.area_2d = isl.area_3d;
        } else {
            isl.area_2d = area_2d;
        }
    }

    if tutte_fallbacks > 0 {
        warnings.push(format!(
            "{tutte_fallbacks} island(s) required Tutte convex-disk fallback to guarantee zero flips"
        ));
    }

    if options.pack {
        pack_islands(&mut islands, options.margin, options.rotation, options.grid_size)?;
    }

    for isl in &mut islands {
        for uv in &mut isl.uvs {
            #[allow(clippy::cast_possible_truncation)]
            let u = uv[0] as f32;
            #[allow(clippy::cast_possible_truncation)]
            let v = uv[1] as f32;
            *uv = [f64::from(u), f64::from(v)];
        }
        isl.area_2d = isl
            .triangles
            .iter()
            .map(|&t| tri_signed_area_2d(&isl.uvs, t).max(0.0))
            .sum();
    }

    let (flipped_triangles, utilization, stretch_l2, stretch_linf, texel_density_cv) = compute_metrics(&islands);
    let mut corner_uvs = Vec::with_capacity(corners.len());
    for entry in &corner_map {
        let (isl_idx, vert_idx) = entry.expect("every unwrap corner belongs to an island");
        let [u, v] = islands[isl_idx].uvs[vert_idx];
        #[allow(clippy::cast_possible_truncation)]
        corner_uvs.push([u as f32, v as f32]);
    }

    Ok(UvUnwrapOutput {
        corner_uvs,
        report: UvUnwrapReport {
            islands: islands.len(),
            flipped_triangles,
            utilization,
            stretch_l2,
            stretch_linf,
            texel_density_cv,
            tutte_fallbacks,
            method: options.method.as_str().to_owned(),
            warnings,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::{
        PackAlign, PackRotation, UnwrapMethod, UvPackOptions, UvUnwrapOptions, uv_inspect, uv_pack, uv_unwrap,
    };
    use std::collections::BTreeMap;
    use std::f32::consts::TAU;

    fn orient2d(a: [f32; 2], b: [f32; 2], c: [f32; 2]) -> f32 {
        (b[0] - a[0]).mul_add(c[1] - a[1], -(b[1] - a[1]) * (c[0] - a[0]))
    }

    fn tris_strictly_overlap_2d(tri_a: [[f32; 2]; 3], tri_b: [[f32; 2]; 3]) -> bool {
        let eps = 1e-5_f32;
        for poly in [&tri_a, &tri_b] {
            for k in 0..3 {
                let edge_p = poly[k];
                let edge_q = poly[(k + 1) % 3];
                let normal = [-(edge_q[1] - edge_p[1]), edge_q[0] - edge_p[0]];
                let a_min = tri_a
                    .iter()
                    .map(|v| normal[0].mul_add(v[0], normal[1] * v[1]))
                    .fold(f32::INFINITY, f32::min);
                let a_max = tri_a
                    .iter()
                    .map(|v| normal[0].mul_add(v[0], normal[1] * v[1]))
                    .fold(f32::NEG_INFINITY, f32::max);
                let b_min = tri_b
                    .iter()
                    .map(|v| normal[0].mul_add(v[0], normal[1] * v[1]))
                    .fold(f32::INFINITY, f32::min);
                let b_max = tri_b
                    .iter()
                    .map(|v| normal[0].mul_add(v[0], normal[1] * v[1]))
                    .fold(f32::NEG_INFINITY, f32::max);
                if a_max <= b_min + eps || b_max <= a_min + eps {
                    return false;
                }
            }
        }
        true
    }

    #[test]
    fn upright_panel_stays_vertical_when_rotation_none() {
        // Tall vertical quad (width 0.3, height 1.5 along +Y): min_bbox would rotate it sideways,
        // whereas rotation=None must keep 3D +Y aligned with UV -V (top-left V-down)!
        let pts = [[0.0, 0.0, 0.0], [0.3, 0.0, 0.0], [0.3, 1.5, 0.0], [0.0, 1.5, 0.0]];
        let sizes = [4_u32];
        let corners = [0, 1, 2, 3];
        let out = uv_unwrap(
            &pts,
            &sizes,
            &corners,
            &[],
            UvUnwrapOptions {
                rotation: PackRotation::None,
                ..UvUnwrapOptions::default()
            },
        )
        .expect("upright unwrap");
        let uv0 = out.corner_uvs[0];
        let uv1 = out.corner_uvs[1];
        let uv2 = out.corner_uvs[2];
        let uv3 = out.corner_uvs[3];
        let span_u = (uv1[0] - uv0[0]).abs();
        let span_v = (uv3[1] - uv0[1]).abs();
        assert!(
            span_v > span_u * 3.0,
            "expected vertical island, got span_u={span_u}, span_v={span_v}"
        );
        assert!(uv3[1] < uv0[1] && uv2[1] < uv1[1], "expected +Y along -V");

        let insp = uv_inspect(&pts, &sizes, &corners, &out.corner_uvs, &BTreeMap::new(), None, 2048).expect("inspect");
        assert!(insp.upright_fraction > 0.99);
        assert_eq!(insp.flipped_triangles, 0);
    }

    #[test]
    fn uv_pack_region_weights_and_udim() {
        // Three identical 1x1 unit quads on z = 0, 1, 2 with region weights 1.8, 1.4, 1.0.
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
            [0.0, 0.0, 2.0],
            [1.0, 0.0, 2.0],
            [1.0, 1.0, 2.0],
            [0.0, 1.0, 2.0],
        ];
        let sizes = [4_u32; 3];
        let corners = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11];
        let uvs = [
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
            [0.0, 1.0],
            [1.0, 1.0],
            [1.0, 0.0],
            [0.0, 0.0],
        ];
        let regions = BTreeMap::from([
            ("a".to_owned(), vec![true, false, false]),
            ("b".to_owned(), vec![false, true, false]),
            ("c".to_owned(), vec![false, false, true]),
        ]);
        let opts = UvPackOptions {
            margin: 0.004,
            rotation: PackRotation::None,
            align: PackAlign::UprightY,
            target_texel_density: None,
            grid_size: 512,
            udim: false,
            region_weights: BTreeMap::from([("a".to_owned(), 1.8), ("b".to_owned(), 1.4), ("c".to_owned(), 1.0)]),
            ..UvPackOptions::default()
        };
        let packed = uv_pack(&pts, &sizes, &corners, &uvs, &regions, &opts).expect("weighted pack");
        assert_eq!(packed.report.islands, 3);
        assert_eq!(packed.report.flipped_triangles, 0);
        assert_eq!(packed.report.udim_tiles, 1);
        let td_a = packed.report.texel_density_by_region["a"];
        let td_b = packed.report.texel_density_by_region["b"];
        let td_c = packed.report.texel_density_by_region["c"];
        assert!(((td_a / td_c) - 1.8).abs() / 1.8 < 0.02);
        assert!(((td_b / td_c) - 1.4).abs() / 1.4 < 0.02);

        // With high target_texel_density + udim=true, spill onto multiple UDIM tiles.
        let udim_opts = UvPackOptions {
            target_texel_density: Some(0.8),
            udim: true,
            ..UvPackOptions::default()
        };
        let udim_out = uv_pack(&pts, &sizes, &corners, &uvs, &regions, &udim_opts).expect("udim pack");
        assert_eq!(udim_out.report.udim_tiles, 3);
        assert_eq!(udim_out.report.flipped_triangles, 0);
        let max_u = udim_out.corner_uvs.iter().map(|uv| uv[0]).fold(0.0_f32, f32::max);
        assert!(max_u > 2.0 && max_u <= 3.0);
    }

    #[test]
    fn concave_l_shapes_nest_better_than_aabb_with_zero_overlap() {
        let mut pts = Vec::new();
        let mut sizes = Vec::new();
        let mut corners = Vec::new();

        let l_pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [2.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, 0.0],
            [2.0, 1.0, 0.0],
            [0.0, 2.0, 0.0],
            [1.0, 2.0, 0.0],
        ];
        pts.extend_from_slice(&l_pts);
        for q in [[0, 1, 4, 3], [1, 2, 5, 4], [3, 4, 7, 6]] {
            sizes.push(4);
            corners.extend_from_slice(&q);
        }

        let base = 8_u32;
        let sq_pts = [[0.0, 0.0, 1.0], [0.9, 0.0, 1.0], [0.9, 0.9, 1.0], [0.0, 0.9, 1.0]];
        pts.extend_from_slice(&sq_pts);
        sizes.push(4);
        corners.extend_from_slice(&[base, base + 1, base + 2, base + 3]);

        let out = uv_unwrap(
            &pts,
            &sizes,
            &corners,
            &[],
            UvUnwrapOptions {
                method: UnwrapMethod::Slim,
                margin: 0.004,
                rotation: PackRotation::Cardinal,
                equalize_scale: true,
                iterations: 15,
                ..UvUnwrapOptions::default()
            },
        )
        .expect("concave L + square unwrap");

        assert_eq!(out.report.islands, 2);
        assert_eq!(out.report.flipped_triangles, 0);
        assert!(
            out.report.utilization > 0.78,
            "expected concave nesting utilization > 0.78 (exceeding 0.667 AABB cap), got {:.4}",
            out.report.utilization
        );
        assert!(out.report.texel_density_cv < 0.01);

        let quad_tris = |q_idx: usize| -> [[[f32; 2]; 3]; 2] {
            let c0 = out.corner_uvs[4 * q_idx];
            let c1 = out.corner_uvs[4 * q_idx + 1];
            let c2 = out.corner_uvs[4 * q_idx + 2];
            let c3 = out.corner_uvs[4 * q_idx + 3];
            [[c0, c1, c2], [c0, c2, c3]]
        };
        let sq_tris = quad_tris(3);
        for q in 0..3 {
            for t_l in quad_tris(q) {
                assert!(orient2d(t_l[0], t_l[1], t_l[2]) < 0.0);
                for t_s in sq_tris {
                    assert!(orient2d(t_s[0], t_s[1], t_s[2]) < 0.0);
                    assert!(!tris_strictly_overlap_2d(t_l, t_s), "concave islands overlapped");
                }
            }
        }
    }

    #[test]
    fn cylinder_with_vertical_seam_splits_and_preserves_quads() {
        let segs = 12_usize;
        let rows = 4_usize;
        let mut pts = Vec::new();
        for r in 0..=rows {
            #[allow(clippy::cast_precision_loss)]
            let y = (r as f32) / (rows as f32);
            for s in 0..segs {
                #[allow(clippy::cast_precision_loss)]
                let a = TAU * (s as f32) / (segs as f32);
                pts.push([a.cos() * 0.5, y, a.sin() * 0.5]);
            }
        }
        let mut sizes = Vec::new();
        let mut corners = Vec::new();
        for r in 0..rows {
            for s in 0..segs {
                let sn = (s + 1) % segs;
                #[allow(clippy::cast_possible_truncation)]
                let quad = [
                    (r * segs + s) as u32,
                    (r * segs + sn) as u32,
                    ((r + 1) * segs + sn) as u32,
                    ((r + 1) * segs + s) as u32,
                ];
                sizes.push(4);
                corners.extend_from_slice(&quad);
            }
        }

        let err =
            uv_unwrap(&pts, &sizes, &corners, &[], UvUnwrapOptions::default()).expect_err("uncut cylinder must fail");
        assert!(err.contains("boundary loops"), "unexpected error: {err}");

        let seams: Vec<[u32; 2]> = (0..rows)
            .map(|r| {
                #[allow(clippy::cast_possible_truncation)]
                [(r * segs) as u32, ((r + 1) * segs) as u32]
            })
            .collect();
        let out = uv_unwrap(&pts, &sizes, &corners, &seams, UvUnwrapOptions::default()).expect("cut cylinder unwrap");
        assert_eq!(out.report.islands, 1);
        assert_eq!(out.report.flipped_triangles, 0);
        assert_eq!(out.corner_uvs.len(), corners.len());
        assert!(
            out.report.stretch_l2 < 1.05,
            "cylinder is developable; got {:.4}",
            out.report.stretch_l2
        );
        for &[u, v] in &out.corner_uvs {
            assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        }
    }

    #[test]
    fn dart_slit_seam_inside_single_island_splits_without_disconnecting() {
        let mut pts = Vec::new();
        for r in 0..3 {
            for c in 0..3 {
                #[allow(clippy::cast_precision_loss)]
                pts.push([c as f32, r as f32, 0.0]);
            }
        }
        let sizes = [4_u32; 4];
        let corners = [0, 1, 4, 3, 1, 2, 5, 4, 3, 4, 7, 6, 4, 5, 8, 7];
        let seams = [[1_u32, 4]];

        let out = uv_unwrap(&pts, &sizes, &corners, &seams, UvUnwrapOptions::default()).expect("dart slit unwrap");
        assert_eq!(out.report.islands, 1);
        assert_eq!(out.report.flipped_triangles, 0);
        assert_eq!(out.corner_uvs.len(), 16);
    }

    #[test]
    fn metrics_match_quantized_f32_uvs_and_zero_margin_packs_cleanly() {
        let pts = [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.5, 0.0, 1.0],
            [0.5, 0.5, 1.0],
            [0.0, 0.5, 1.0],
        ];
        let sizes = [4_u32, 4];
        let corners = [0, 1, 2, 3, 4, 5, 6, 7];
        let out = uv_unwrap(
            &pts,
            &sizes,
            &corners,
            &[],
            UvUnwrapOptions {
                method: UnwrapMethod::Slim,
                margin: 0.0,
                rotation: PackRotation::Cardinal,
                equalize_scale: true,
                iterations: 10,
                ..UvUnwrapOptions::default()
            },
        )
        .expect("zero-margin unwrap");

        assert_eq!(out.report.islands, 2);
        assert_eq!(out.report.flipped_triangles, 0);
        for &[u, v] in &out.corner_uvs {
            assert!((0.0..=1.0).contains(&u) && (0.0..=1.0).contains(&v));
        }

        let mut f32_area = 0.0_f64;
        for q in 0..2 {
            let c0 = out.corner_uvs[4 * q];
            let c1 = out.corner_uvs[4 * q + 1];
            let c2 = out.corner_uvs[4 * q + 2];
            let c3 = out.corner_uvs[4 * q + 3];
            for [a, b, c] in [[c0, c1, c2], [c0, c2, c3]] {
                let area = 0.5
                    * (f64::from(b[1]) - f64::from(a[1])).mul_add(
                        f64::from(c[0]) - f64::from(a[0]),
                        -(f64::from(b[0]) - f64::from(a[0])) * (f64::from(c[1]) - f64::from(a[1])),
                    );
                assert!(area > 0.0);
                f32_area += area;
            }
        }
        assert!((out.report.utilization - f32_area).abs() < 1e-12);
    }
}
