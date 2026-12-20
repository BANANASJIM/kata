//! Cage binding and deformation in f64: tetrahedral barycentric (with rigid polar or affine
//! exterior), closed-surface Mean Value Coordinates, and Lipman 3D Green Coordinates.
use glam::{DMat3, DQuat, DVec3};
use parry3d_f64::query::PointQueryWithLocation;
use parry3d_f64::shape::TriMesh;
use rayon::prelude::*;
use std::collections::BTreeMap;

const BARY_EPS: f64 = 1e-9;
const VERTEX_EPS: f64 = 1e-12;
const ON_FACE_EPS: f64 = 1e-10;
const DEGEN_EPS: f64 = 1e-15;
const AREA_EPS: f64 = 1e-18;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ExteriorMode {
    Rigid,
    Affine,
}

#[derive(Clone, Copy, Debug, Default)]
pub struct BindStats {
    pub inside: usize,
    pub exterior: usize,
    pub max_exterior_m: f64,
    pub max_abs_weight: f64,
}

#[derive(Clone, Debug)]
pub struct TetBinding {
    pub tet_verts: Vec<[u32; 4]>,
    pub weights: Vec<[f64; 4]>,
    pub exterior: Vec<u8>,
    pub offset: Vec<[f64; 3]>,
    pub stats: BindStats,
}

#[derive(Clone, Debug)]
pub struct MvcBinding {
    /// Row-major `(n_targets, n_cage_verts)`.
    pub weights: Vec<f32>,
    pub stats: BindStats,
}

#[derive(Clone, Debug)]
pub struct GreenBinding {
    /// Row-major `(n_targets, n_cage_verts)`.
    pub phi: Vec<f32>,
    /// Row-major `(n_targets, n_cage_tris)`.
    pub psi: Vec<f32>,
    pub exterior: Vec<u8>,
    pub ext_face: Vec<u32>,
    pub ext_bary: Vec<[f64; 3]>,
    pub ext_offset: Vec<[f64; 3]>,
    pub stats: BindStats,
}

#[derive(Clone, Copy)]
struct Aabb {
    min: DVec3,
    max: DVec3,
}

impl Aabb {
    fn from_points(points: impl IntoIterator<Item = DVec3>) -> Self {
        let mut min = DVec3::splat(f64::INFINITY);
        let mut max = DVec3::splat(f64::NEG_INFINITY);
        for p in points {
            min = min.min(p);
            max = max.max(p);
        }
        Self { min, max }
    }

    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    fn contains(&self, p: DVec3, pad: f64) -> bool {
        p.x >= self.min.x - pad
            && p.y >= self.min.y - pad
            && p.z >= self.min.z - pad
            && p.x <= self.max.x + pad
            && p.y <= self.max.y + pad
            && p.z <= self.max.z + pad
    }

    fn centroid(&self) -> DVec3 {
        (self.min + self.max) * 0.5
    }
}

enum BvhNode {
    Leaf { bounds: Aabb, start: usize, len: usize },
    Branch { bounds: Aabb, left: usize, right: usize },
}

struct TetBvh {
    nodes: Vec<BvhNode>,
    order: Vec<usize>,
}

impl TetBvh {
    const LEAF_MAX: usize = 8;

    fn build(aabbs: &[Aabb]) -> Self {
        let mut order: Vec<usize> = (0..aabbs.len()).collect();
        let mut nodes = Vec::with_capacity(aabbs.len().max(1) * 2);
        if !order.is_empty() {
            Self::build_node(aabbs, &mut order, 0, aabbs.len(), &mut nodes);
        }
        Self { nodes, order }
    }

    fn build_node(aabbs: &[Aabb], order: &mut [usize], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> usize {
        let mut bounds = aabbs[order[start]];
        for &idx in &order[start + 1..end] {
            bounds = bounds.union(aabbs[idx]);
        }
        let len = end - start;
        let my_idx = nodes.len();
        if len <= Self::LEAF_MAX {
            nodes.push(BvhNode::Leaf { bounds, start, len });
            return my_idx;
        }
        let ext = bounds.max - bounds.min;
        let axis = if ext.x >= ext.y && ext.x >= ext.z {
            0
        } else if ext.y >= ext.z {
            1
        } else {
            2
        };
        let mid = start + len / 2;
        order[start..end].select_nth_unstable_by(mid - start, |&a, &b| {
            aabbs[a].centroid()[axis].total_cmp(&aabbs[b].centroid()[axis])
        });
        nodes.push(BvhNode::Leaf { bounds, start, len: 0 });
        let left = Self::build_node(aabbs, order, start, mid, nodes);
        let right = Self::build_node(aabbs, order, mid, end, nodes);
        nodes[my_idx] = BvhNode::Branch { bounds, left, right };
        my_idx
    }

    fn query(&self, p: DVec3, pad: f64, out: &mut Vec<usize>) {
        out.clear();
        if self.nodes.is_empty() {
            return;
        }
        let mut stack = [0usize; 64];
        let mut top = 1usize;
        while top > 0 {
            top -= 1;
            match self.nodes[stack[top]] {
                BvhNode::Leaf { bounds, start, len } => {
                    if bounds.contains(p, pad) {
                        out.extend_from_slice(&self.order[start..start + len]);
                    }
                }
                BvhNode::Branch { bounds, left, right } => {
                    if bounds.contains(p, pad) {
                        stack[top] = right;
                        top += 1;
                        stack[top] = left;
                        top += 1;
                    }
                }
            }
        }
    }
}

/// Closest proper rotation in SO(3) to `deform`, via symmetric Jacobi eigendecomposition of `deform^T deform`.
#[must_use]
pub fn polar_rotation(deform: DMat3) -> DMat3 {
    let gram = deform.transpose() * deform;
    let mut mat = [
        [gram.x_axis.x, gram.y_axis.x, gram.z_axis.x],
        [gram.x_axis.y, gram.y_axis.y, gram.z_axis.y],
        [gram.x_axis.z, gram.y_axis.z, gram.z_axis.z],
    ];
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let diag_scale = mat[0][0].abs().max(mat[1][1].abs()).max(mat[2][2].abs()).max(1e-30);
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (row_p, col_q) = pairs
            .into_iter()
            .max_by(|&(i1, j1), &(i2, j2)| mat[i1][j1].abs().total_cmp(&mat[i2][j2].abs()))
            .expect("three pairs");
        let off = mat[row_p][col_q];
        if off.abs() <= 1e-15 * diag_scale {
            break;
        }
        let tau = (mat[col_q][col_q] - mat[row_p][row_p]) / (2.0 * off);
        let tan_a = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let cos_a = 1.0 / tan_a.hypot(1.0);
        let sin_a = tan_a * cos_a;
        let app = mat[row_p][row_p];
        let aqq = mat[col_q][col_q];
        mat[row_p][row_p] = tan_a.mul_add(-off, app);
        mat[col_q][col_q] = tan_a.mul_add(off, aqq);
        mat[row_p][col_q] = 0.0;
        mat[col_q][row_p] = 0.0;
        let rem = 3 - row_p - col_q;
        let arp = mat[rem][row_p];
        let arq = mat[rem][col_q];
        mat[rem][row_p] = cos_a.mul_add(arp, -sin_a * arq);
        mat[row_p][rem] = mat[rem][row_p];
        mat[rem][col_q] = sin_a.mul_add(arp, cos_a * arq);
        mat[col_q][rem] = mat[rem][col_q];
        for row in &mut vecs {
            let vp = row[row_p];
            let vq = row[col_q];
            row[row_p] = cos_a.mul_add(vp, -sin_a * vq);
            row[col_q] = sin_a.mul_add(vp, cos_a * vq);
        }
    }

    let mut cols = [
        (
            mat[0][0].max(0.0).sqrt(),
            DVec3::new(vecs[0][0], vecs[1][0], vecs[2][0]),
        ),
        (
            mat[1][1].max(0.0).sqrt(),
            DVec3::new(vecs[0][1], vecs[1][1], vecs[2][1]),
        ),
        (
            mat[2][2].max(0.0).sqrt(),
            DVec3::new(vecs[0][2], vecs[1][2], vecs[2][2]),
        ),
    ];
    cols.sort_by(|x, y| y.0.total_cmp(&x.0));
    let (s0, v0) = (cols[0].0, cols[0].1.normalize());
    let (s1, v1) = (cols[1].0, (cols[1].1 - v0 * cols[1].1.dot(v0)).normalize());
    let v2 = v0.cross(v1);
    if s0 <= DEGEN_EPS {
        return DMat3::IDENTITY;
    }
    let u0 = (deform * v0) / s0;
    if s1 <= 1e-12 * s0 {
        return DMat3::from_quat(DQuat::from_rotation_arc(v0, u0.normalize()));
    }
    let u1_raw = (deform * v1) / s1;
    let Some(u1) = (u1_raw - u0 * u1_raw.dot(u0)).try_normalize() else {
        return DMat3::from_quat(DQuat::from_rotation_arc(v0, u0.normalize()));
    };
    let u2 = u0.cross(u1);
    let u_mat = DMat3::from_cols(u0, u1, u2);
    let v_mat = DMat3::from_cols(v0, v1, v2);
    u_mat * v_mat.transpose()
}

fn as_dvecs(points: &[[f64; 3]], label: &str) -> Result<Vec<DVec3>, String> {
    let mut out = Vec::with_capacity(points.len());
    for (i, &p) in points.iter().enumerate() {
        let v = DVec3::from(p);
        if !v.is_finite() {
            return Err(format!("{label}[{i}] must be finite"));
        }
        out.push(v);
    }
    Ok(out)
}

fn tet_edges(pos: &[DVec3], tet: [u32; 4]) -> DMat3 {
    let [a, b, c, d] = tet.map(|i| pos[i as usize]);
    DMat3::from_cols(b - a, c - a, d - a)
}

fn tet_barycentric(p: DVec3, a: DVec3, inv_dm: DMat3) -> [f64; 4] {
    let uvw = inv_dm * (p - a);
    [1.0 - uvw.x - uvw.y - uvw.z, uvw.x, uvw.y, uvw.z]
}

struct BoundaryFace {
    verts: [u32; 3],
    tet: usize,
    slots: [usize; 3],
}

fn extract_tet_boundary(tets: &[[u32; 4]]) -> Vec<BoundaryFace> {
    const FACE_SLOTS: [[usize; 3]; 4] = [[0, 1, 2], [0, 1, 3], [0, 2, 3], [1, 2, 3]];
    let mut map: BTreeMap<[u32; 3], Option<BoundaryFace>> = BTreeMap::new();
    for (tet_idx, &tet) in tets.iter().enumerate() {
        for slots in FACE_SLOTS {
            let verts = slots.map(|s| tet[s]);
            let mut key = verts;
            key.sort_unstable();
            map.entry(key)
                .and_modify(|entry| *entry = None)
                .or_insert(Some(BoundaryFace {
                    verts,
                    tet: tet_idx,
                    slots,
                }));
        }
    }
    map.into_values().flatten().collect()
}

fn build_trimesh(points: &[DVec3], tris: &[[u32; 3]]) -> Result<TriMesh, String> {
    TriMesh::new(points.to_vec(), tris.to_vec()).map_err(|e| format!("invalid cage surface: {e}"))
}

const fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

/// Requires a closed, manifold, consistently outward-oriented surface with positive triangle areas.
fn validate_closed_surface(points: &[DVec3], tris: &[[u32; 3]]) -> Result<(), String> {
    if tris.is_empty() {
        return Err("surface cage requires at least one triangle".into());
    }
    let mut directed: BTreeMap<[u32; 2], usize> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        if tri.iter().any(|&v| v as usize >= points.len()) {
            return Err(format!("cage triangle {f_idx} references out-of-range vertex {tri:?}"));
        }
        let [a, b, c] = tri.map(|i| points[i as usize]);
        if (b - a).cross(c - a).length() <= AREA_EPS {
            return Err(format!("cage triangle {f_idx} is degenerate"));
        }
        for k in 0..3 {
            let edge = [tri[k], tri[(k + 1) % 3]];
            if directed.insert(edge, f_idx).is_some() {
                return Err(format!("cage surface is non-manifold along edge {edge:?}"));
            }
        }
    }
    let mut parent: Vec<usize> = (0..tris.len()).collect();
    for (&[a, b], &face) in &directed {
        let Some(&twin) = directed.get(&[b, a]) else {
            return Err(format!("cage surface is open along edge [{a}, {b}]"));
        };
        let ra = root(&mut parent, face);
        let rb = root(&mut parent, twin);
        parent[ra] = rb;
    }
    let mut centers: BTreeMap<usize, (DVec3, usize)> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        let r = root(&mut parent, f_idx);
        let sum = points[tri[0] as usize] + points[tri[1] as usize] + points[tri[2] as usize];
        let entry = centers.entry(r).or_insert((DVec3::ZERO, 0));
        entry.0 += sum;
        entry.1 += 3;
    }
    let mut volumes: BTreeMap<usize, f64> = BTreeMap::new();
    for (f_idx, &tri) in tris.iter().enumerate() {
        let r = root(&mut parent, f_idx);
        let (sum, count) = centers[&r];
        #[allow(clippy::cast_precision_loss)]
        let center = sum / (count as f64);
        let [a, b, c] = tri.map(|i| points[i as usize] - center);
        *volumes.entry(r).or_default() += a.dot(b.cross(c)) / 6.0;
    }
    if volumes.values().any(|&v| v <= 0.0) {
        return Err("cage surface must be oriented outward with positive enclosed volume".into());
    }
    Ok(())
}

struct TetPointBind {
    tet_verts: [u32; 4],
    weights: [f64; 4],
    exterior: u8,
    offset: [f64; 3],
    dist: f64,
}

struct TetCageQuery<'a> {
    cage_pts: &'a [DVec3],
    tets: &'a [[u32; 4]],
    inv_dms: &'a [DMat3],
    bvh: &'a TetBvh,
    boundary: &'a [BoundaryFace],
    boundary_mesh: &'a TriMesh,
    exterior: ExteriorMode,
}

fn bind_tet_point(query: &TetCageQuery<'_>, pt: DVec3, candidates: &mut Vec<usize>) -> TetPointBind {
    query.bvh.query(pt, BARY_EPS, candidates);
    let mut best: Option<(usize, [f64; 4], f64)> = None;
    for &t_idx in candidates.iter() {
        let tet = query.tets[t_idx];
        let bary = tet_barycentric(pt, query.cage_pts[tet[0] as usize], query.inv_dms[t_idx]);
        let min_w = bary.into_iter().fold(f64::INFINITY, f64::min);
        if min_w >= -BARY_EPS {
            let better = best.is_none_or(|(bt, _, bw)| match min_w.total_cmp(&bw) {
                std::cmp::Ordering::Greater => true,
                std::cmp::Ordering::Equal => t_idx < bt,
                std::cmp::Ordering::Less => false,
            });
            if better {
                best = Some((t_idx, bary, min_w));
            }
        }
    }
    if let Some((t_idx, raw_w, _)) = best {
        let clamped = raw_w.map(|x| x.max(0.0));
        let sum: f64 = clamped.iter().sum();
        let weights = if sum > 0.0 { clamped.map(|x| x / sum) } else { raw_w };
        return TetPointBind {
            tet_verts: query.tets[t_idx],
            weights,
            exterior: 0,
            offset: [0.0; 3],
            dist: 0.0,
        };
    }
    let (hit, (face_id, loc)) = query.boundary_mesh.project_local_point_and_get_location(pt, false);
    let bf = &query.boundary[face_id as usize];
    let tet = query.tets[bf.tet];
    let foot = hit.point;
    let dist = pt.distance(foot);
    match query.exterior {
        ExteriorMode::Rigid => {
            let bary = loc.barycentric_coordinates().expect("non-solid query");
            let mut weights = [0.0; 4];
            for k in 0..3 {
                weights[bf.slots[k]] = bary[k].max(0.0);
            }
            let sum: f64 = weights.iter().sum();
            if sum > 0.0 {
                weights = weights.map(|x| x / sum);
            }
            TetPointBind {
                tet_verts: tet,
                weights,
                exterior: 1,
                offset: (pt - foot).to_array(),
                dist,
            }
        }
        ExteriorMode::Affine => TetPointBind {
            tet_verts: tet,
            weights: tet_barycentric(pt, query.cage_pts[tet[0] as usize], query.inv_dms[bf.tet]),
            exterior: 1,
            offset: [0.0; 3],
            dist,
        },
    }
}

/// Bind `targets` to a tetrahedral cage (`cage_rest`, `tets`) with BVH lookup and exterior handling.
pub fn bind_tet(
    targets: &[[f64; 3]],
    cage_rest: &[[f64; 3]],
    tets: &[[u32; 4]],
    exterior: ExteriorMode,
) -> Result<TetBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    if tets.is_empty() {
        return Err("tet cage binding requires at least one tetrahedron".into());
    }
    let mut inv_dms = Vec::with_capacity(tets.len());
    let mut aabbs = Vec::with_capacity(tets.len());
    for (i, &tet) in tets.iter().enumerate() {
        if tet.iter().any(|&v| v as usize >= cage_pts.len()) {
            return Err(format!("tet {i} references out-of-range vertex {tet:?}"));
        }
        let dm = tet_edges(&cage_pts, tet);
        if dm.determinant().abs() <= AREA_EPS {
            return Err(format!("tet {i} is degenerate (zero volume)"));
        }
        inv_dms.push(dm.inverse());
        aabbs.push(Aabb::from_points(tet.map(|v| cage_pts[v as usize])));
    }
    let bvh = TetBvh::build(&aabbs);
    let boundary = extract_tet_boundary(tets);
    if boundary.is_empty() {
        return Err("tet cage has no boundary faces".into());
    }
    let boundary_tris: Vec<[u32; 3]> = boundary.iter().map(|bf| bf.verts).collect();
    let boundary_mesh = build_trimesh(&cage_pts, &boundary_tris)?;
    let query = TetCageQuery {
        cage_pts: &cage_pts,
        tets,
        inv_dms: &inv_dms,
        bvh: &bvh,
        boundary: &boundary,
        boundary_mesh: &boundary_mesh,
        exterior,
    };

    let per_point: Vec<TetPointBind> = target_pts
        .par_iter()
        .map_init(Vec::new, |candidates, &pt| bind_tet_point(&query, pt, candidates))
        .collect();

    let n = target_pts.len();
    let mut tet_verts = Vec::with_capacity(n);
    let mut weights = Vec::with_capacity(n);
    let mut ext_flags = Vec::with_capacity(n);
    let mut offset = Vec::with_capacity(n);
    let mut stats = BindStats::default();
    for item in per_point {
        if item.exterior == 0 {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(item.dist);
        }
        for val in item.weights {
            stats.max_abs_weight = stats.max_abs_weight.max(val.abs());
        }
        tet_verts.push(item.tet_verts);
        weights.push(item.weights);
        ext_flags.push(item.exterior);
        offset.push(item.offset);
    }
    Ok(TetBinding {
        tet_verts,
        weights,
        exterior: ext_flags,
        offset,
        stats,
    })
}

/// Evaluate deformed target positions from a tetrahedral cage binding.
pub fn eval_tet(
    cage_rest: &[[f64; 3]],
    cage_curr: &[[f64; 3]],
    tet_verts: &[[u32; 4]],
    weights: &[[f64; 4]],
    exterior: &[u8],
    offset: &[[f64; 3]],
    mode: ExteriorMode,
) -> Result<Vec<[f64; 3]>, String> {
    if cage_rest.len() != cage_curr.len() {
        return Err(format!(
            "cage node count mismatch: binding has {}, current cage has {}",
            cage_rest.len(),
            cage_curr.len()
        ));
    }
    let n = tet_verts.len();
    if weights.len() != n || exterior.len() != n || offset.len() != n {
        return Err("tet binding arrays must share the same length".into());
    }
    let rest_pts = as_dvecs(cage_rest, "cage_rest")?;
    let curr_pts = as_dvecs(cage_curr, "cage_curr")?;
    for (i, &tv) in tet_verts.iter().enumerate() {
        if tv.iter().any(|&v| v as usize >= curr_pts.len()) {
            return Err(format!("tet_verts[{i}] references out-of-range cage node {tv:?}"));
        }
    }
    Ok((0..n)
        .into_par_iter()
        .map(|i| {
            let tv = tet_verts[i];
            let w = weights[i];
            let base = curr_pts[tv[0] as usize] * w[0]
                + curr_pts[tv[1] as usize] * w[1]
                + curr_pts[tv[2] as usize] * w[2]
                + curr_pts[tv[3] as usize] * w[3];
            let out = if exterior[i] != 0 && mode == ExteriorMode::Rigid {
                let dm = tet_edges(&rest_pts, tv);
                let ds = tet_edges(&curr_pts, tv);
                let rot = if dm.determinant().abs() > AREA_EPS {
                    polar_rotation(ds * dm.inverse())
                } else {
                    DMat3::IDENTITY
                };
                base + rot * DVec3::from(offset[i])
            } else {
                base
            };
            out.to_array()
        })
        .collect())
}

fn solid_angle(v0: DVec3, v1: DVec3, v2: DVec3) -> f64 {
    let r0 = v0.length();
    let r1 = v1.length();
    let r2 = v2.length();
    let num = v0.dot(v1.cross(v2));
    let den = (r0 * r1).mul_add(r2, v0.dot(v1).mul_add(r2, v1.dot(v2).mul_add(r0, v2.dot(v0) * r1)));
    2.0 * num.atan2(den)
}

fn winding_number(p: DVec3, cage: &[DVec3], tris: &[[u32; 3]]) -> f64 {
    let total: f64 = tris
        .iter()
        .map(|&t| {
            solid_angle(
                cage[t[0] as usize] - p,
                cage[t[1] as usize] - p,
                cage[t[2] as usize] - p,
            )
        })
        .sum();
    total / (4.0 * std::f64::consts::PI)
}

fn mvc_point(point: DVec3, cage: &[DVec3], tris: &[[u32; 3]], out: &mut [f32]) {
    out.fill(0.0);
    let n_v = cage.len();
    let mut unit_dirs = Vec::with_capacity(n_v);
    let mut dists = Vec::with_capacity(n_v);
    for (i, &vert) in cage.iter().enumerate() {
        let diff = vert - point;
        let dist = diff.length();
        if dist < VERTEX_EPS {
            out[i] = 1.0;
            return;
        }
        dists.push(dist);
        unit_dirs.push(diff / dist);
    }

    let mut weights = vec![0.0_f64; n_v];
    for &tri in tris {
        let idx = tri.map(|i| i as usize);
        let [u0, u1, u2] = idx.map(|i| unit_dirs[i]);
        let [d0, d1, d2] = idx.map(|i| dists[i]);
        let chord = [(u1 - u2).length(), (u2 - u0).length(), (u0 - u1).length()];
        let theta = chord.map(|len| 2.0 * (0.5 * len).clamp(0.0, 1.0).asin());
        let half = 0.5 * (theta[0] + theta[1] + theta[2]);
        if (std::f64::consts::PI - half).abs() < VERTEX_EPS {
            let b0 = theta[0].sin() * d1 * d2;
            let b1 = theta[1].sin() * d2 * d0;
            let b2 = theta[2].sin() * d0 * d1;
            let sum = b0 + b1 + b2;
            if sum > DEGEN_EPS {
                #[allow(clippy::cast_possible_truncation)]
                {
                    out[idx[0]] = (b0 / sum) as f32;
                    out[idx[1]] = (b1 / sum) as f32;
                    out[idx[2]] = (b2 / sum) as f32;
                }
                return;
            }
            continue;
        }
        let sin_t = theta.map(f64::sin);
        if sin_t.iter().any(|&val| val.abs() < VERTEX_EPS) {
            continue;
        }
        let sin_h = half.sin();
        let cos_d = [
            (2.0 * sin_h * (half - theta[0]).sin() / (sin_t[1] * sin_t[2]) - 1.0).clamp(-1.0, 1.0),
            (2.0 * sin_h * (half - theta[1]).sin() / (sin_t[2] * sin_t[0]) - 1.0).clamp(-1.0, 1.0),
            (2.0 * sin_h * (half - theta[2]).sin() / (sin_t[0] * sin_t[1]) - 1.0).clamp(-1.0, 1.0),
        ];
        let det = u0.dot(u1.cross(u2));
        let sign = if det >= 0.0 { 1.0 } else { -1.0 };
        let sin_d = cos_d.map(|ci| sign * ci.mul_add(-ci, 1.0).max(0.0).sqrt());
        if sin_d.iter().any(|&si| si.abs() < VERTEX_EPS) {
            continue;
        }
        weights[idx[0]] +=
            cos_d[1].mul_add(-theta[2], cos_d[2].mul_add(-theta[1], theta[0])) / (2.0 * d0 * sin_t[1] * sin_d[2]);
        weights[idx[1]] +=
            cos_d[2].mul_add(-theta[0], cos_d[0].mul_add(-theta[2], theta[1])) / (2.0 * d1 * sin_t[2] * sin_d[0]);
        weights[idx[2]] +=
            cos_d[0].mul_add(-theta[1], cos_d[1].mul_add(-theta[0], theta[2])) / (2.0 * d2 * sin_t[0] * sin_d[1]);
    }
    let total: f64 = weights.iter().sum();
    if total.abs() > DEGEN_EPS {
        let inv = 1.0 / total;
        #[allow(clippy::cast_possible_truncation)]
        for (dst, val) in out.iter_mut().zip(weights) {
            *dst = (val * inv) as f32;
        }
    }
}

/// Bind `targets` to a closed outward-oriented surface cage using Ju-Schaefer-Warren 3D MVC.
pub fn bind_mvc(targets: &[[f64; 3]], cage_rest: &[[f64; 3]], cage_tris: &[[u32; 3]]) -> Result<MvcBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    validate_closed_surface(&cage_pts, cage_tris)?;
    let mesh = build_trimesh(&cage_pts, cage_tris)?;
    let n_t = target_pts.len();
    let n_v = cage_pts.len();

    let rows: Vec<(Vec<f32>, bool, f64)> = target_pts
        .par_iter()
        .map(|&p| {
            let mut row = vec![0.0_f32; n_v];
            mvc_point(p, &cage_pts, cage_tris, &mut row);
            let (hit, _) = mesh.project_local_point_and_get_location(p, false);
            let dist = p.distance(hit.point);
            let is_inside = dist <= ON_FACE_EPS || winding_number(p, &cage_pts, cage_tris) >= 0.5;
            (row, is_inside, if is_inside { 0.0 } else { dist })
        })
        .collect();

    let mut weights = Vec::with_capacity(n_t * n_v);
    let mut stats = BindStats::default();
    for (row, is_inside, dist) in rows {
        if is_inside {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(dist);
        }
        for &val in &row {
            stats.max_abs_weight = stats.max_abs_weight.max(f64::from(val.abs()));
        }
        weights.extend_from_slice(&row);
    }
    Ok(MvcBinding { weights, stats })
}

/// Evaluate deformed target positions from an MVC weight matrix.
pub fn eval_mvc(cage_curr: &[[f64; 3]], weights: &[f32], n_targets: usize) -> Result<Vec<[f64; 3]>, String> {
    let cage_pts = as_dvecs(cage_curr, "cage_curr")?;
    let n_v = cage_pts.len();
    if weights.len() != n_targets * n_v {
        return Err(format!(
            "MVC weights length {} does not match {} targets x {} cage vertices",
            weights.len(),
            n_targets,
            n_v
        ));
    }
    Ok((0..n_targets)
        .into_par_iter()
        .map(|i| {
            let row = &weights[i * n_v..(i + 1) * n_v];
            let mut acc = DVec3::ZERO;
            for (&w, &v) in row.iter().zip(&cage_pts) {
                if w != 0.0 {
                    acc += v * f64::from(w);
                }
            }
            acc.to_array()
        })
        .collect())
}

fn green_point_interior(point: DVec3, cage: &[DVec3], tris: &[[u32; 3]]) -> (Vec<f64>, Vec<f64>, f64) {
    let n_v = cage.len();
    let n_f = tris.len();
    let mut vert_w = vec![0.0_f64; n_v];
    let mut face_w = vec![0.0_f64; n_f];
    let inv_4pi = 1.0 / (4.0 * std::f64::consts::PI);

    for (f_idx, &tri) in tris.iter().enumerate() {
        let idx = tri.map(|i| i as usize);
        let rel = idx.map(|i| cage[i] - point);
        let cross = (rel[1] - rel[0]).cross(rel[2] - rel[0]);
        let two_area = cross.length();
        if two_area <= AREA_EPS {
            continue;
        }
        let normal = cross / two_area;
        let height = rel[0].dot(normal);
        let omega = solid_angle(rel[0], rel[1], rel[2]);

        let mut w_vec = normal * omega;
        let mut single_layer = -height * omega;
        for edge_idx in 0..3 {
            let va = rel[edge_idx];
            let vb = rel[(edge_idx + 1) % 3];
            let edge = vb - va;
            let e_len = edge.length();
            if e_len <= DEGEN_EPS {
                continue;
            }
            let edge_normal = edge.cross(normal) / e_len;
            let ra = va.length();
            let rb = vb.length();
            let den = ra + rb - e_len;
            if den <= 1e-14 * e_len {
                continue;
            }
            let log_term = ((ra + rb + e_len) / den).ln();
            w_vec -= edge_normal * log_term;
            single_layer = (va.dot(edge_normal)).mul_add(log_term, single_layer);
        }

        face_w[f_idx] = single_layer * inv_4pi;
        let scale = inv_4pi / two_area;
        vert_w[idx[0]] = rel[1].cross(rel[2]).dot(w_vec).mul_add(scale, vert_w[idx[0]]);
        vert_w[idx[1]] = rel[2].cross(rel[0]).dot(w_vec).mul_add(scale, vert_w[idx[1]]);
        vert_w[idx[2]] = rel[0].cross(rel[1]).dot(w_vec).mul_add(scale, vert_w[idx[2]]);
    }
    let phi_sum: f64 = vert_w.iter().sum();
    (vert_w, face_w, phi_sum)
}

fn triangle_frame(a: DVec3, b: DVec3, c: DVec3) -> Option<DMat3> {
    let e1 = (b - a).try_normalize()?;
    let n = (b - a).cross(c - a).try_normalize()?;
    let e2 = n.cross(e1);
    Some(DMat3::from_cols(e1, e2, n))
}

struct GreenPointBind {
    vert_weights: Vec<f32>,
    face_weights: Vec<f32>,
    exterior: u8,
    ext_face: u32,
    ext_bary: [f64; 3],
    ext_offset: [f64; 3],
    dist: f64,
}

fn bind_green_point(mesh: &TriMesh, cage_pts: &[DVec3], cage_tris: &[[u32; 3]], pt: DVec3) -> GreenPointBind {
    let n_v = cage_pts.len();
    let n_f = cage_tris.len();
    let (hit, (face_id, loc)) = mesh.project_local_point_and_get_location(pt, false);
    let foot = hit.point;
    let dist = pt.distance(foot);
    let bary = loc.barycentric_coordinates().expect("non-solid query");

    if dist <= ON_FACE_EPS {
        let mut vert_weights = vec![0.0_f32; n_v];
        let tri = cage_tris[face_id as usize];
        #[allow(clippy::cast_possible_truncation)]
        for k in 0..3 {
            vert_weights[tri[k] as usize] = bary[k] as f32;
        }
        return GreenPointBind {
            vert_weights,
            face_weights: vec![0.0_f32; n_f],
            exterior: 0,
            ext_face: face_id,
            ext_bary: bary,
            ext_offset: [0.0; 3],
            dist: 0.0,
        };
    }

    let (vert_w, face_w, phi_sum) = green_point_interior(pt, cage_pts, cage_tris);
    if phi_sum >= 0.5 {
        #[allow(clippy::cast_possible_truncation)]
        let vert_weights: Vec<f32> = vert_w.into_iter().map(|v| v as f32).collect();
        #[allow(clippy::cast_possible_truncation)]
        let face_weights: Vec<f32> = face_w.into_iter().map(|v| v as f32).collect();
        return GreenPointBind {
            vert_weights,
            face_weights,
            exterior: 0,
            ext_face: 0,
            ext_bary: [0.0; 3],
            ext_offset: [0.0; 3],
            dist: 0.0,
        };
    }

    GreenPointBind {
        vert_weights: vec![0.0_f32; n_v],
        face_weights: vec![0.0_f32; n_f],
        exterior: 1,
        ext_face: face_id,
        ext_bary: bary,
        ext_offset: (pt - foot).to_array(),
        dist,
    }
}

/// Bind `targets` to a closed outward-oriented surface cage using Lipman 3D Green Coordinates,
/// falling back to nearest-triangle orthonormal frame transport for exterior points.
pub fn bind_green(
    targets: &[[f64; 3]],
    cage_rest: &[[f64; 3]],
    cage_tris: &[[u32; 3]],
) -> Result<GreenBinding, String> {
    let target_pts = as_dvecs(targets, "targets")?;
    let cage_pts = as_dvecs(cage_rest, "cage_rest")?;
    validate_closed_surface(&cage_pts, cage_tris)?;
    let mesh = build_trimesh(&cage_pts, cage_tris)?;
    let n_t = target_pts.len();
    let n_v = cage_pts.len();
    let n_f = cage_tris.len();

    let rows: Vec<GreenPointBind> = target_pts
        .par_iter()
        .map(|&pt| bind_green_point(&mesh, &cage_pts, cage_tris, pt))
        .collect();

    let mut phi = Vec::with_capacity(n_t * n_v);
    let mut psi = Vec::with_capacity(n_t * n_f);
    let mut exterior = Vec::with_capacity(n_t);
    let mut ext_face = Vec::with_capacity(n_t);
    let mut ext_bary = Vec::with_capacity(n_t);
    let mut ext_offset = Vec::with_capacity(n_t);
    let mut stats = BindStats::default();
    for item in rows {
        if item.exterior == 0 {
            stats.inside += 1;
        } else {
            stats.exterior += 1;
            stats.max_exterior_m = stats.max_exterior_m.max(item.dist);
        }
        for &val in &item.vert_weights {
            stats.max_abs_weight = stats.max_abs_weight.max(f64::from(val.abs()));
        }
        phi.extend_from_slice(&item.vert_weights);
        psi.extend_from_slice(&item.face_weights);
        exterior.push(item.exterior);
        ext_face.push(item.ext_face);
        ext_bary.push(item.ext_bary);
        ext_offset.push(item.ext_offset);
    }
    Ok(GreenBinding {
        phi,
        psi,
        exterior,
        ext_face,
        ext_bary,
        ext_offset,
        stats,
    })
}

/// Evaluate deformed target positions from a Lipman 3D Green Coordinates binding.
#[allow(clippy::too_many_arguments)]
pub fn eval_green(
    cage_rest: &[[f64; 3]],
    cage_curr: &[[f64; 3]],
    cage_tris: &[[u32; 3]],
    phi: &[f32],
    psi: &[f32],
    exterior: &[u8],
    ext_face: &[u32],
    ext_bary: &[[f64; 3]],
    ext_offset: &[[f64; 3]],
) -> Result<Vec<[f64; 3]>, String> {
    if cage_rest.len() != cage_curr.len() {
        return Err(format!(
            "cage vertex count mismatch: binding has {}, current cage has {}",
            cage_rest.len(),
            cage_curr.len()
        ));
    }
    let rest_pts = as_dvecs(cage_rest, "cage_rest")?;
    let curr_pts = as_dvecs(cage_curr, "cage_curr")?;
    let n_v = rest_pts.len();
    let n_f = cage_tris.len();
    let n_t = exterior.len();
    if phi.len() != n_t * n_v
        || psi.len() != n_t * n_f
        || ext_face.len() != n_t
        || ext_bary.len() != n_t
        || ext_offset.len() != n_t
    {
        return Err("green binding array dimensions do not match".into());
    }
    for (f_idx, &tri) in cage_tris.iter().enumerate() {
        if tri.iter().any(|&v| v as usize >= n_v) {
            return Err(format!("cage_tris[{f_idx}] references out-of-range vertex {tri:?}"));
        }
    }
    for (i, &f) in ext_face.iter().enumerate() {
        if exterior[i] != 0 && f as usize >= n_f {
            return Err(format!("ext_face[{i}] = {f} is out of range for {n_f} cage triangles"));
        }
    }

    let scaled_normals: Vec<DVec3> = cage_tris
        .iter()
        .map(|&tri| {
            let [r0, r1, r2] = tri.map(|i| rest_pts[i as usize]);
            let [c0, c1, c2] = tri.map(|i| curr_pts[i as usize]);
            let (u, v) = (r1 - r0, r2 - r0);
            let (up, vp) = (c1 - c0, c2 - c0);
            let two_area_rest = u.cross(v).length();
            let cross_curr = up.cross(vp);
            let two_area_curr = cross_curr.length();
            if two_area_rest <= AREA_EPS || 0.5 * two_area_curr <= DEGEN_EPS {
                return DVec3::ZERO;
            }
            let n_curr = cross_curr / two_area_curr;
            let num = up
                .length_squared()
                .mul_add(
                    v.length_squared(),
                    (-2.0 * up.dot(vp)).mul_add(u.dot(v), vp.length_squared() * u.length_squared()),
                )
                .max(0.0)
                .sqrt();
            let s = num / (std::f64::consts::SQRT_2 * two_area_rest);
            n_curr * s
        })
        .collect();

    Ok((0..n_t)
        .into_par_iter()
        .map(|i| {
            if exterior[i] != 0 {
                let tri = cage_tris[ext_face[i] as usize];
                let b = ext_bary[i];
                let [r0, r1, r2] = tri.map(|v| rest_pts[v as usize]);
                let [c0, c1, c2] = tri.map(|v| curr_pts[v as usize]);
                let foot = c0 * b[0] + c1 * b[1] + c2 * b[2];
                let rot = match (triangle_frame(r0, r1, r2), triangle_frame(c0, c1, c2)) {
                    (Some(b0), Some(b1)) => b1 * b0.transpose(),
                    _ => DMat3::IDENTITY,
                };
                return (foot + rot * DVec3::from(ext_offset[i])).to_array();
            }
            let vert_row = &phi[i * n_v..(i + 1) * n_v];
            let face_row = &psi[i * n_f..(i + 1) * n_f];
            let mut acc = DVec3::ZERO;
            for (&w, &v) in vert_row.iter().zip(&curr_pts) {
                if w != 0.0 {
                    acc += v * f64::from(w);
                }
            }
            for (&w, &sn) in face_row.iter().zip(&scaled_normals) {
                if w != 0.0 {
                    acc += sn * f64::from(w);
                }
            }
            acc.to_array()
        })
        .collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn unit_cube_surface() -> (Vec<[f64; 3]>, Vec<[u32; 3]>) {
        let verts = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [0.0, 0.0, 1.0],
            [1.0, 0.0, 1.0],
            [1.0, 1.0, 1.0],
            [0.0, 1.0, 1.0],
        ];
        let tris = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        (verts, tris)
    }

    fn unit_cube_tets() -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
        let (verts, _) = unit_cube_surface();
        let tets = vec![[0, 1, 3, 4], [1, 2, 3, 6], [1, 4, 5, 6], [3, 4, 6, 7], [1, 3, 4, 6]];
        (verts, tets)
    }

    fn rigid_transform(points: &[[f64; 3]], rot: DMat3, shift: DVec3) -> Vec<[f64; 3]> {
        points
            .iter()
            .map(|&p| (rot * DVec3::from(p) + shift).to_array())
            .collect()
    }

    #[test]
    fn polar_rotation_recovers_rotations_and_handles_inversion() {
        let rot = DMat3::from_quat(DQuat::from_euler(glam::EulerRot::XYZ, 0.7, -0.4, 1.1));
        let stretched = rot * DMat3::from_diagonal(DVec3::new(2.5, 0.8, 1.3));
        let recovered = polar_rotation(stretched);
        assert!((recovered.determinant() - 1.0).abs() < 1e-12);
        for k in 0..3 {
            assert!(recovered.col(k).abs_diff_eq(rot.col(k), 1e-12));
        }

        let inverted = rot * DMat3::from_diagonal(DVec3::new(2.0, 1.5, -0.5));
        let inv_rot = polar_rotation(inverted);
        assert!((inv_rot.determinant() - 1.0).abs() < 1e-12);
        assert!((inv_rot.transpose() * inv_rot - DMat3::IDENTITY).abs_diff_eq(DMat3::ZERO, 1e-12));
    }

    #[test]
    fn tet_bind_linear_reproduction_and_rigid_exterior_invariance() {
        let (cage, tets) = unit_cube_tets();
        let targets = vec![[0.25, 0.35, 0.45], [0.5, 0.5, 0.5], [1.3, 0.5, 0.5], [-0.2, 0.8, 1.2]];
        let binding = bind_tet(&targets, &cage, &tets, ExteriorMode::Rigid).expect("tet bind");
        assert_eq!(binding.stats.inside, 2);
        assert_eq!(binding.stats.exterior, 2);
        assert!((binding.stats.max_exterior_m - 0.3).abs() < 1e-6);

        let rest_eval = eval_tet(
            &cage,
            &cage,
            &binding.tet_verts,
            &binding.weights,
            &binding.exterior,
            &binding.offset,
            ExteriorMode::Rigid,
        )
        .expect("rest eval");
        for (a, b) in rest_eval.iter().zip(&targets) {
            assert!(DVec3::from(*a).abs_diff_eq(DVec3::from(*b), 1e-12));
        }

        let rot = DMat3::from_quat(DQuat::from_rotation_y(0.9));
        let shift = DVec3::new(0.4, -0.2, 1.1);
        let moved_cage = rigid_transform(&cage, rot, shift);
        let moved = eval_tet(
            &cage,
            &moved_cage,
            &binding.tet_verts,
            &binding.weights,
            &binding.exterior,
            &binding.offset,
            ExteriorMode::Rigid,
        )
        .expect("rigid eval");
        let expected = rigid_transform(&targets, rot, shift);
        for (a, b) in moved.iter().zip(&expected) {
            assert!(DVec3::from(*a).abs_diff_eq(DVec3::from(*b), 1e-12));
        }

        // Affine linear transform is exact for interior points.
        let linear = DMat3::from_cols(
            DVec3::new(1.3, 0.2, 0.0),
            DVec3::new(0.1, 0.9, -0.1),
            DVec3::new(0.0, 0.15, 1.2),
        );
        let sheared_cage: Vec<[f64; 3]> = cage.iter().map(|&p| (linear * DVec3::from(p)).to_array()).collect();
        let sheared = eval_tet(
            &cage,
            &sheared_cage,
            &binding.tet_verts,
            &binding.weights,
            &binding.exterior,
            &binding.offset,
            ExteriorMode::Rigid,
        )
        .expect("linear eval");
        for i in 0..2 {
            let want = linear * DVec3::from(targets[i]);
            assert!(DVec3::from(sheared[i]).abs_diff_eq(want, 1e-12));
        }
    }

    #[test]
    fn tet_sliver_exterior_rigid_stays_bounded_while_affine_grows() {
        let cage = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.1, 0.1, 0.001]];
        let tets = vec![[0, 1, 2, 3]];
        let target = vec![[0.2, 0.2, 0.1]];
        let rigid = bind_tet(&target, &cage, &tets, ExteriorMode::Rigid).expect("rigid");
        let affine = bind_tet(&target, &cage, &tets, ExteriorMode::Affine).expect("affine");
        assert!(rigid.stats.max_abs_weight <= 1.0 + 1e-9);
        assert!(affine.stats.max_abs_weight > 50.0);
    }

    #[test]
    fn mvc_reproduces_linear_handles_singularities_and_rejects_open_or_inward() {
        let (cage, tris) = unit_cube_surface();
        let targets = vec![
            [0.3, 0.4, 0.6], // interior
            [0.0, 0.0, 0.0], // on vertex
            [0.5, 0.0, 0.0], // on edge
            [0.4, 0.5, 0.0], // on face
            [1.5, 0.5, 0.5], // exterior
        ];
        let binding = bind_mvc(&targets, &cage, &tris).expect("mvc bind");
        assert_eq!(binding.stats.inside, 4);
        assert_eq!(binding.stats.exterior, 1);

        let linear = DMat3::from_cols(
            DVec3::new(1.2, 0.1, -0.05),
            DVec3::new(0.05, 0.85, 0.1),
            DVec3::new(-0.1, 0.05, 1.15),
        );
        let shift = DVec3::new(0.2, -0.3, 0.5);
        let moved_cage: Vec<[f64; 3]> = cage
            .iter()
            .map(|&p| (linear * DVec3::from(p) + shift).to_array())
            .collect();
        let moved = eval_mvc(&moved_cage, &binding.weights, targets.len()).expect("mvc eval");
        for (got, &orig) in moved.iter().zip(&targets) {
            let want = linear * DVec3::from(orig) + shift;
            assert!(DVec3::from(*got).abs_diff_eq(want, 1e-5), "got {got:?} vs {want:?}");
        }

        // Open cage rejected.
        assert!(bind_mvc(&targets, &cage, &tris[..tris.len() - 1]).is_err());
        // Inward-oriented cage rejected.
        let flipped: Vec<[u32; 3]> = tris.iter().map(|&[a, b, c]| [a, c, b]).collect();
        assert!(bind_mvc(&targets, &cage, &flipped).is_err());
    }

    #[test]
    fn green_interior_exact_exterior_fallback_and_collapsed_face_safe() {
        let (cage, tris) = unit_cube_surface();
        let targets = vec![
            [0.25, 0.55, 0.7], // interior
            [0.5, 0.5, 0.0],   // on boundary
            [1.25, 0.5, 0.5],  // exterior
        ];
        let binding = bind_green(&targets, &cage, &tris).expect("green bind");
        assert_eq!(binding.stats.inside, 2);
        assert_eq!(binding.stats.exterior, 1);
        assert_eq!(binding.exterior, vec![0, 0, 1]);

        // Rest reproduction + rigid motion invariance (including exterior).
        let rot = DMat3::from_quat(DQuat::from_rotation_x(0.8));
        let shift = DVec3::new(-0.3, 0.6, 0.2);
        let moved_cage = rigid_transform(&cage, rot, shift);
        let moved = eval_green(
            &cage,
            &moved_cage,
            &tris,
            &binding.phi,
            &binding.psi,
            &binding.exterior,
            &binding.ext_face,
            &binding.ext_bary,
            &binding.ext_offset,
        )
        .expect("green eval");
        let expected = rigid_transform(&targets, rot, shift);
        for (got, want) in moved.iter().zip(&expected) {
            assert!(
                DVec3::from(*got).abs_diff_eq(DVec3::from(*want), 1e-5),
                "got {got:?} vs {want:?}"
            );
        }

        // Uniform scaling is exact for interior points under Green coordinates.
        let scaled_cage: Vec<[f64; 3]> = cage.iter().map(|p| p.map(|c| c * 2.0)).collect();
        let scaled = eval_green(
            &cage,
            &scaled_cage,
            &tris,
            &binding.phi,
            &binding.psi,
            &binding.exterior,
            &binding.ext_face,
            &binding.ext_bary,
            &binding.ext_offset,
        )
        .expect("green scaled");
        assert!(DVec3::from(scaled[0]).abs_diff_eq(DVec3::from(targets[0]) * 2.0, 1e-5));

        // Collapsing a cage face stays finite (zero NaN).
        let mut collapsed = cage.clone();
        collapsed[1] = collapsed[0];
        collapsed[2] = collapsed[0];
        let safe = eval_green(
            &cage,
            &collapsed,
            &tris,
            &binding.phi,
            &binding.psi,
            &binding.exterior,
            &binding.ext_face,
            &binding.ext_bary,
            &binding.ext_offset,
        )
        .expect("collapsed eval");
        assert!(safe.iter().flatten().all(|v| v.is_finite()));
    }
}
