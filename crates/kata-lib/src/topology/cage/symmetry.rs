use glam::DVec3;
use kata_model::Polygon;
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Edge, Key, Plan};
use crate::bvh::Aabb;

pub(super) const MAX_MIRROR_GAP_M: f64 = 1e-4;
pub(super) const RELATIVE_MIRROR_GAP: f64 = 1e-5;

pub(super) struct SymmetryMap {
    pub(super) mirror_vert: Vec<u32>,
    pub(super) mirror_face: Vec<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum MirrorRelation {
    SelfSymmetric,
    Disjoint,
    PartialOverlap,
}

impl SymmetryMap {
    pub(super) fn mirror_edge(&self, [a, b]: Edge) -> Edge {
        [self.mirror_vert[a as usize], self.mirror_vert[b as usize]]
    }

    pub(super) fn mirror_vertices(&self, vertices: &[u32]) -> Vec<u32> {
        vertices.iter().map(|&v| self.mirror_vert[v as usize]).collect()
    }

    pub(super) fn mirror_faces(&self, faces: &[usize]) -> Vec<usize> {
        faces.iter().map(|&f| self.mirror_face[f]).collect()
    }

    pub(super) fn is_midline_vertex(&self, v: u32) -> bool {
        self.mirror_vert[v as usize] == v
    }

    pub(super) fn mirror_key_with(&self, ids: &[u64], [a, b]: Edge) -> Key {
        let mut k = [
            ids[self.mirror_vert[a as usize] as usize],
            ids[self.mirror_vert[b as usize] as usize],
        ];
        k.sort_unstable();
        k
    }

    pub(super) fn classify_edges(&self, plan: &Plan<'_>, edges: &[Edge]) -> MirrorRelation {
        let orig: BTreeSet<Key> = edges.iter().map(|&e| plan.key(e)).collect();
        let mir: BTreeSet<Key> = edges.iter().map(|&e| plan.key(self.mirror_edge(e))).collect();
        if orig == mir {
            MirrorRelation::SelfSymmetric
        } else if orig.is_disjoint(&mir) {
            MirrorRelation::Disjoint
        } else {
            MirrorRelation::PartialOverlap
        }
    }

    pub(super) fn classify_faces(&self, faces: &[usize]) -> MirrorRelation {
        let orig: BTreeSet<usize> = faces.iter().copied().collect();
        let mir: BTreeSet<usize> = faces.iter().map(|&f| self.mirror_face[f]).collect();
        if orig == mir {
            MirrorRelation::SelfSymmetric
        } else if orig.is_disjoint(&mir) {
            MirrorRelation::Disjoint
        } else {
            MirrorRelation::PartialOverlap
        }
    }
}

/// Bit-exact symmetric floating-point sum: negating all values negates the result identically,
/// and opposite pairs cancel to exact 0.0.
pub(super) fn sym_sum(values: &[f64]) -> f64 {
    let mut pos: Vec<f64> = Vec::new();
    let mut neg: Vec<f64> = Vec::new();
    for &v in values {
        if v > 0.0 {
            pos.push(v);
        } else if v < 0.0 {
            neg.push(-v);
        }
    }
    pos.sort_by(f64::total_cmp);
    neg.sort_by(f64::total_cmp);
    let p_sum: f64 = pos.into_iter().sum();
    let n_sum: f64 = neg.into_iter().sum();
    p_sum - n_sum
}

pub(super) fn sym_weighted_vec3(terms: &[(DVec3, f64)]) -> DVec3 {
    let xs: Vec<f64> = terms.iter().map(|&(p, w)| p.x * w).collect();
    let ys: Vec<f64> = terms.iter().map(|&(p, w)| p.y * w).collect();
    let zs: Vec<f64> = terms.iter().map(|&(p, w)| p.z * w).collect();
    DVec3::new(sym_sum(&xs), sym_sum(&ys), sym_sum(&zs))
}

fn pair_vertices_x(positions: &[DVec3]) -> Result<Vec<u32>, usize> {
    let n_pts = positions.len();
    if n_pts == 0 {
        return Ok(Vec::new());
    }
    let bounds = Aabb::from_points(positions.iter().copied());
    let span = (bounds.max - bounds.min).max_element();
    let tolerance = MAX_MIRROR_GAP_M.min(span * RELATIVE_MIRROR_GAP);
    let scale = 1.0 / MAX_MIRROR_GAP_M;
    let mut buckets: BTreeMap<(i64, i64, i64), Vec<u32>> = BTreeMap::new();
    for (i, p) in positions.iter().enumerate() {
        let b = (
            (p.x * scale).round() as i64,
            (p.y * scale).round() as i64,
            (p.z * scale).round() as i64,
        );
        buckets.entry(b).or_default().push(i as u32);
    }

    let mut mirror_vert = vec![u32::MAX; n_pts];
    for (i, p) in positions.iter().enumerate() {
        let target = DVec3::new(-p.x, p.y, p.z);
        let bx = (target.x * scale).round() as i64;
        let by = (target.y * scale).round() as i64;
        let bz = (target.z * scale).round() as i64;
        let mut best: Option<(u32, f64)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(cands) = buckets.get(&(bx + dx, by + dy, bz + dz)) {
                        for &c in cands {
                            let d = (positions[c as usize] - target).abs().max_element();
                            if d <= tolerance && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((c, d));
                            }
                        }
                    }
                }
            }
        }
        mirror_vert[i] = best.ok_or(i)?.0;
    }
    for (i, &m) in mirror_vert.iter().enumerate() {
        if mirror_vert[m as usize] != i as u32 {
            return Err(i);
        }
    }
    Ok(mirror_vert)
}

fn pair_faces_x<F: AsRef<[u32]>>(faces: &[F], mirror_vert: &[u32]) -> Result<Vec<usize>, usize> {
    let mut face_by_verts: BTreeMap<Vec<u32>, usize> = BTreeMap::new();
    for (fi, face) in faces.iter().enumerate() {
        let mut sorted = face.as_ref().to_vec();
        sorted.sort_unstable();
        if face_by_verts.insert(sorted, fi).is_some() {
            return Err(fi);
        }
    }
    let mut mirror_face = vec![usize::MAX; faces.len()];
    for (fi, face) in faces.iter().enumerate() {
        let mut mf_verts: Vec<u32> = face.as_ref().iter().map(|&v| mirror_vert[v as usize]).collect();
        mf_verts.sort_unstable();
        let &mf = face_by_verts.get(&mf_verts).ok_or(fi)?;
        mirror_face[fi] = mf;
    }
    Ok(mirror_face)
}

pub(super) fn detect_x_symmetry_dvec3<F: AsRef<[u32]>>(positions: &[DVec3], faces: &[F]) -> Option<SymmetryMap> {
    let mirror_vert = pair_vertices_x(positions).ok()?;
    let mirror_face = pair_faces_x(faces, &mirror_vert).ok()?;
    Some(SymmetryMap {
        mirror_vert,
        mirror_face,
    })
}

pub(super) fn detect_x_symmetry_f32(positions: &[[f32; 3]], faces: &[Polygon]) -> Option<SymmetryMap> {
    let pts: Vec<DVec3> = positions
        .iter()
        .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
        .collect();
    let corners: Vec<&[u32]> = faces.iter().map(|p| p.corners.as_slice()).collect();
    detect_x_symmetry_dvec3(&pts, &corners)
}

pub(super) fn require_x_symmetry(plan: &Plan<'_>) -> Result<SymmetryMap, String> {
    let pts: Vec<DVec3> = plan
        .old
        .positions
        .iter()
        .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
        .collect();
    let mirror_vert = pair_vertices_x(&pts).map_err(|bad_v| {
        format!(
            "mirror=true requires an X=0 symmetric cage; point {} at {:?} has no symmetric counterpart",
            plan.old.point_ids[bad_v], plan.old.positions[bad_v]
        )
    })?;
    let corners: Vec<&[u32]> = plan.faces.iter().map(|p| p.corners.as_slice()).collect();
    let mirror_face = pair_faces_x(&corners, &mirror_vert).map_err(|bad_f| {
        format!(
            "mirror=true requires an X=0 symmetric cage; face {} has no symmetric counterpart",
            plan.old.face_ids[bad_f]
        )
    })?;
    Ok(SymmetryMap {
        mirror_vert,
        mirror_face,
    })
}

pub(super) fn snap_x_symmetry_dvec3(
    positions: &mut [DVec3],
    sym: &SymmetryMap,
    orig_len: usize,
    snap_existing_within_ulp: bool,
    snap_all_existing: bool,
) {
    for i in 0..positions.len() {
        let m = sym.mirror_vert[i] as usize;
        if m == i {
            positions[i].x = 0.0;
        } else if i < m {
            let a = positions[i];
            let b = positions[m].with_x(-positions[m].x);
            if !snap_all_existing && m < orig_len {
                let rounding = a.abs().max(b.abs()) * f64::from(f32::EPSILON);
                if !snap_existing_within_ulp || (a - b).abs().cmpgt(rounding).any() {
                    continue;
                }
            }
            let p = (a + b) * 0.5;
            positions[i] = p;
            positions[m] = p.with_x(-p.x);
        }
    }
}

/// Verify X=0 symmetry, snap midline points to bit-exact `x = 0.0`, and average mirrored pairs across `X = 0`.
pub(super) fn snap_x_symmetry_f32(positions: &mut [[f32; 3]], faces: &[Polygon]) -> Result<(), String> {
    let sym = detect_x_symmetry_f32(positions, faces)
        .ok_or_else(|| "mirror=true: resulting cage violates X=0 bilateral symmetry".to_string())?;
    for i in 0..positions.len() {
        let m = sym.mirror_vert[i] as usize;
        if m == i {
            positions[i][0] = 0.0;
        } else if i < m {
            let a = positions[i];
            let b = [-positions[m][0], positions[m][1], positions[m][2]];
            let p = [
                f64::midpoint(f64::from(a[0]), f64::from(b[0])) as f32,
                f64::midpoint(f64::from(a[1]), f64::from(b[1])) as f32,
                f64::midpoint(f64::from(a[2]), f64::from(b[2])) as f32,
            ];
            positions[i] = p;
            positions[m] = [if p[0] == 0.0 { 0.0 } else { -p[0] }, p[1], p[2]];
        }
    }
    Ok(())
}
