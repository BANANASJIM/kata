//! Multi-obstacle `Parry3D` BVH clearance queries with smooth obstacle normals and non-double-pushing envelopes.

use crate::mesh::{position_remap, vertex_normals};
use crate::project::{Projection, Projector};
use glam::{DVec3, Vec3};
use kata_model::Mesh;
use rayon::prelude::*;
use std::collections::{BTreeMap, BTreeSet};

const OPEN_RIM_TANGENT_TOL: f64 = 1e-4;
const BARY_EDGE_EPS: f32 = 1e-5;
const AABB_PAD: f64 = 1e-4;
const CLEARANCE_EPS: f64 = 1e-6;
const CLEARANCE_MARGIN: f64 = 1e-6;
const PENETRATION_EPS: f64 = 1e-5;
const MAX_RESOLVE_ITERS: usize = 6;
const PUSH_LEN_EPS: f64 = 1e-12;
const STEP_SQ_EPS: f64 = 1e-24;
const BVH_LEAF_MAX: usize = 8;

#[derive(Clone, Copy)]
struct Aabb {
    min: DVec3,
    max: DVec3,
}

impl Aabb {
    fn union(self, other: Self) -> Self {
        Self {
            min: self.min.min(other.min),
            max: self.max.max(other.max),
        }
    }

    const fn contains(&self, p: DVec3, pad: f64) -> bool {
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

struct ObstacleBvh {
    nodes: Vec<BvhNode>,
    order: Vec<usize>,
}

impl ObstacleBvh {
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
        if len <= BVH_LEAF_MAX {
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

fn closed_signed_volume(positions: &[[f32; 3]], indices: &[[u32; 3]], origin: DVec3) -> f64 {
    indices.iter().fold(0.0_f64, |acc, &[a, b, c]| {
        let pa = Vec3::from(positions[a as usize]).as_dvec3() - origin;
        let pb = Vec3::from(positions[b as usize]).as_dvec3() - origin;
        let pc = Vec3::from(positions[c as usize]).as_dvec3() - origin;
        acc + pa.dot(pb.cross(pc)) / 6.0
    })
}

struct ObstacleSurface {
    projector: Projector,
    indices: Vec<[u32; 3]>,
    remap: Vec<u32>,
    smooth_normals: Vec<DVec3>,
    boundary_edges: BTreeSet<[u32; 2]>,
    boundary_verts: BTreeSet<u32>,
    open_region: bool,
    query_aabb: Aabb,
}

impl ObstacleSurface {
    fn build(mesh: &Mesh) -> Result<Option<Self>, String> {
        if mesh.positions.is_empty() || mesh.indices.is_empty() {
            return Ok(None);
        }
        if mesh.positions.iter().flatten().any(|coord| !coord.is_finite()) {
            return Err("obstacle positions must be finite".into());
        }
        let mut indices = mesh.indices.to_vec();
        if let Some(&bad) = indices.iter().flatten().find(|&&v| v as usize >= mesh.positions.len()) {
            return Err(format!(
                "obstacle triangle references out-of-range vertex {bad} (vertex count {})",
                mesh.positions.len()
            ));
        }

        let mut aabb_min = DVec3::splat(f64::INFINITY);
        let mut aabb_max = DVec3::splat(f64::NEG_INFINITY);
        for tri in &indices {
            for &idx in tri {
                let pt = Vec3::from(mesh.positions[idx as usize]).as_dvec3();
                aabb_min = aabb_min.min(pt);
                aabb_max = aabb_max.max(pt);
            }
        }

        let center = (aabb_min + aabb_max) * 0.5;
        let mut projector = Projector::from_triangles(&mesh.positions, indices.clone(), None)?;
        if projector.is_closed() && closed_signed_volume(&mesh.positions, &indices, center) < 0.0 {
            for tri in &mut indices {
                tri.swap(1, 2);
            }
            projector = Projector::from_triangles(&mesh.positions, indices.clone(), None)?;
        }

        let raw_normals = vertex_normals(&mesh.positions, &indices);
        let remap = position_remap(&mesh.positions);
        let mut accum = vec![DVec3::ZERO; mesh.positions.len()];
        for (i, &n) in raw_normals.iter().enumerate() {
            accum[remap[i] as usize] += Vec3::from(n).as_dvec3();
        }
        let smooth_normals = remap
            .iter()
            .map(|&r| accum[r as usize].try_normalize().unwrap_or(DVec3::ZERO))
            .collect();

        let open_region = !projector.is_closed();
        let (boundary_edges, boundary_verts) = if open_region {
            let mut edge_counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
            for face in &indices {
                let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
                for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
                    if e0 != e1 {
                        *edge_counts.entry([e0.min(e1), e0.max(e1)]).or_insert(0) += 1;
                    }
                }
            }
            let edges: BTreeSet<[u32; 2]> = edge_counts
                .into_iter()
                .filter_map(|(key, count)| (count == 1).then_some(key))
                .collect();
            let verts: BTreeSet<u32> = edges.iter().flat_map(|&[e0, e1]| [e0, e1]).collect();
            (edges, verts)
        } else {
            (BTreeSet::new(), BTreeSet::new())
        };

        let extra_pad = if open_region {
            aabb_min.distance(aabb_max) + AABB_PAD
        } else {
            AABB_PAD
        };
        let query_aabb = Aabb {
            min: aabb_min - DVec3::splat(extra_pad),
            max: aabb_max + DVec3::splat(extra_pad),
        };

        Ok(Some(Self {
            projector,
            indices,
            remap,
            smooth_normals,
            boundary_edges,
            boundary_verts,
            open_region,
            query_aabb,
        }))
    }

    fn hit_on_open_rim(&self, hit: &Projection) -> bool {
        let tri = self.indices[hit.anchor.face as usize];
        let canon = tri.map(|idx| self.remap[idx as usize]);
        let active: [bool; 3] = hit.anchor.barycentric.map(|w| w > BARY_EDGE_EPS);
        match active {
            [true, true, true] => false,
            [true, true, false] => self
                .boundary_edges
                .contains(&[canon[0].min(canon[1]), canon[0].max(canon[1])]),
            [false, true, true] => self
                .boundary_edges
                .contains(&[canon[1].min(canon[2]), canon[1].max(canon[2])]),
            [true, false, true] => self
                .boundary_edges
                .contains(&[canon[2].min(canon[0]), canon[2].max(canon[0])]),
            [true, false, false] => self.boundary_verts.contains(&canon[0]),
            [false, true, false] => self.boundary_verts.contains(&canon[1]),
            [false, false, true] => self.boundary_verts.contains(&canon[2]),
            [false, false, false] => canon.iter().any(|v| self.boundary_verts.contains(v)),
        }
    }

    fn smooth_normal_at(&self, hit: &Projection, face_normal: Option<Vec3>) -> DVec3 {
        let tri = self.indices[hit.anchor.face as usize];
        let bary = hit.anchor.barycentric;
        let interp = self.smooth_normals[tri[0] as usize] * f64::from(bary[0])
            + self.smooth_normals[tri[1] as usize] * f64::from(bary[1])
            + self.smooth_normals[tri[2] as usize] * f64::from(bary[2]);
        let geo = face_normal.map(Vec3::as_dvec3);
        match (interp.try_normalize(), geo) {
            (Some(n), Some(g)) if n.dot(g) > 0.0 => n,
            (_, Some(g)) => g,
            (Some(n), None) => n,
            (None, None) => DVec3::Y,
        }
    }

    fn signed_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3)> {
        let (hit, face_n) = self.projector.oriented(point.as_vec3().to_array());
        let foot = Vec3::from(hit.point).as_dvec3();
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        if let Some(sd) = hit.signed_distance {
            return Some((f64::from(sd), foot, n_smooth));
        }
        let diff = point - foot;
        let normal_comp = diff.dot(n_smooth);
        if self.open_region && self.hit_on_open_rim(&hit) {
            let tang_smooth = (diff - n_smooth * normal_comp).length();
            let tang_geo = face_n.map_or(tang_smooth, |gn| {
                let g = gn.as_dvec3();
                (diff - g * diff.dot(g)).length()
            });
            if tang_smooth.min(tang_geo) > OPEN_RIM_TANGENT_TOL {
                return None;
            }
        }
        Some((normal_comp, foot, n_smooth))
    }
}

/// BVH-accelerated collection of closed or open obstacle surfaces for fast multi-obstacle clearance queries.
pub struct ObstacleSet {
    obstacles: Vec<ObstacleSurface>,
    bvh: ObstacleBvh,
}

impl ObstacleSet {
    /// Builds per-obstacle `Parry3D` BVHs in parallel and indexes them in an obstacle-level AABB BVH.
    pub fn new(meshes: &[&Mesh]) -> Result<Self, String> {
        let built: Vec<Option<ObstacleSurface>> = meshes
            .par_iter()
            .map(|mesh| ObstacleSurface::build(mesh))
            .collect::<Result<Vec<_>, _>>()?;
        let obstacles: Vec<ObstacleSurface> = built.into_iter().flatten().collect();
        let aabbs: Vec<Aabb> = obstacles.iter().map(|obs| obs.query_aabb).collect();
        let bvh = ObstacleBvh::build(&aabbs);
        Ok(Self { obstacles, bvh })
    }

    /// Number of non-empty obstacle surfaces indexed.
    #[must_use]
    pub const fn len(&self) -> usize {
        self.obstacles.len()
    }

    /// Returns `true` when no non-empty obstacle surfaces were indexed.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.obstacles.is_empty()
    }

    /// Counts `(penetrating, below_clearance)` across active points in parallel.
    #[must_use]
    pub fn audit_points(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> (usize, usize) {
        if self.is_empty() {
            return (0, 0);
        }
        let query_pad = clearance_m + AABB_PAD;
        let flags: Vec<(bool, bool)> = points
            .par_iter()
            .zip(active.par_iter())
            .map_init(Vec::new, |candidates, (&pt, &is_active)| {
                if !is_active {
                    return (false, false);
                }
                self.bvh.query(pt, query_pad, candidates);
                let mut pen = false;
                let mut below = false;
                for &obs_idx in candidates.iter() {
                    if let Some((signed, _, _)) = self.obstacles[obs_idx].signed_clearance(pt) {
                        if signed < -PENETRATION_EPS {
                            pen = true;
                            below = true;
                            break;
                        }
                        if signed < clearance_m - CLEARANCE_EPS {
                            below = true;
                        }
                    }
                }
                (pen, below)
            })
            .collect();
        let mut penetrating = 0_usize;
        let mut below_clearance = 0_usize;
        for (pen, below) in flags {
            penetrating += usize::from(pen);
            below_clearance += usize::from(below);
        }
        (penetrating, below_clearance)
    }

    /// Computes the minimum outward push vector needed for `start` to clear all obstacles by `clearance_m`.
    fn resolve_single(&self, start: DVec3, clearance_m: f64, candidates: &mut Vec<usize>) -> DVec3 {
        let target_clearance = clearance_m + CLEARANCE_MARGIN;
        let query_pad = target_clearance + AABB_PAD;
        let mut cur = start;
        let mut pushes: Vec<(DVec3, f64)> = Vec::new();
        for _ in 0..MAX_RESOLVE_ITERS {
            self.bvh.query(cur, query_pad, candidates);
            pushes.clear();
            for &obs_idx in candidates.iter() {
                let Some((signed, foot, n_smooth)) = self.obstacles[obs_idx].signed_clearance(cur) else {
                    continue;
                };
                if signed >= clearance_m - CLEARANCE_EPS {
                    continue;
                }
                if signed < 0.0 {
                    let full_push = (foot - cur) + n_smooth * target_clearance;
                    let len = full_push.length();
                    if len > PUSH_LEN_EPS {
                        pushes.push((full_push / len, len));
                    }
                } else {
                    let dir = if signed > 0.0 {
                        (cur - foot).try_normalize().unwrap_or(n_smooth)
                    } else {
                        n_smooth
                    };
                    let amount = (target_clearance - signed).max(0.0);
                    if amount > PUSH_LEN_EPS {
                        pushes.push((dir, amount));
                    }
                }
            }
            if pushes.is_empty() {
                break;
            }
            pushes.sort_by(|a, b| b.1.total_cmp(&a.1));
            let mut step = DVec3::ZERO;
            for &(unit_dir, amount) in &pushes {
                let rem = amount - step.dot(unit_dir).max(0.0);
                if rem > 0.0 {
                    step += unit_dir * rem;
                }
            }
            if step.length_squared() <= STEP_SQ_EPS {
                break;
            }
            cur += step;
        }
        cur - start
    }

    /// Computes per-point outward clearance push vectors in parallel for all active points.
    #[must_use]
    pub fn resolve_points(&self, points: &[DVec3], active: &[bool], clearance_m: f64) -> Vec<DVec3> {
        if self.is_empty() {
            return vec![DVec3::ZERO; points.len()];
        }
        points
            .par_iter()
            .zip(active.par_iter())
            .map_init(Vec::new, |candidates, (&pt, &is_active)| {
                if is_active {
                    self.resolve_single(pt, clearance_m, candidates)
                } else {
                    DVec3::ZERO
                }
            })
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn box_mesh(min: DVec3, max: DVec3) -> Mesh {
        let corners = [
            DVec3::new(min.x, min.y, min.z),
            DVec3::new(max.x, min.y, min.z),
            DVec3::new(max.x, max.y, min.z),
            DVec3::new(min.x, max.y, min.z),
            DVec3::new(min.x, min.y, max.z),
            DVec3::new(max.x, min.y, max.z),
            DVec3::new(max.x, max.y, max.z),
            DVec3::new(min.x, max.y, max.z),
        ];
        let positions: Vec<[f32; 3]> = corners.iter().map(|p| p.as_vec3().to_array()).collect();
        let indices: Vec<[u32; 3]> = vec![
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
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn resolves_overlapping_boxes_without_double_push() {
        let box_a = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let box_b = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let set = ObstacleSet::new(&[&box_a, &box_b]).expect("obstacle set");
        assert_eq!(set.len(), 2);

        let pts = [
            DVec3::new(0.08, 0.0, 0.0),
            DVec3::new(0.1005, 0.0, 0.0),
            DVec3::new(0.5, 0.0, 0.0),
        ];
        let active = [true, true, true];
        let (pen, below) = set.audit_points(&pts, &active, 0.005);
        assert_eq!(pen, 1);
        assert_eq!(below, 2);

        let pushes = set.resolve_points(&pts, &active, 0.005);
        let moved: Vec<DVec3> = pts.iter().zip(&pushes).map(|(&p, &d)| p + d).collect();
        assert!((moved[0].x - 0.105).abs() < 1e-4, "got {:?}", moved[0]);
        assert!((moved[1].x - 0.105).abs() < 1e-4, "got {:?}", moved[1]);
        assert_eq!(pushes[2], DVec3::ZERO);

        let (pen_after, below_after) = set.audit_points(&moved, &active, 0.005);
        assert_eq!(pen_after, 0);
        assert_eq!(below_after, 0);
    }

    #[test]
    fn inward_wound_closed_obstacle_pushes_outward() {
        let mut inward = box_mesh(DVec3::new(-0.1, -0.1, -0.1), DVec3::new(0.1, 0.1, 0.1));
        let flipped: Vec<[u32; 3]> = inward.indices.iter().map(|&[a, b, c]| [a, c, b]).collect();
        inward.indices = flipped.into();

        let set = ObstacleSet::new(&[&inward]).expect("obstacle set");
        let pts = [DVec3::new(0.08, 0.0, 0.0), DVec3::new(0.5, 0.0, 0.0)];
        let active = [true, true];
        let (pen, _) = set.audit_points(&pts, &active, 0.005);
        assert_eq!(pen, 1);

        let pushes = set.resolve_points(&pts, &active, 0.005);
        assert!((pts[0].x + pushes[0].x - 0.105).abs() < 1e-4);
        assert_eq!(pushes[1], DVec3::ZERO);
    }
}
