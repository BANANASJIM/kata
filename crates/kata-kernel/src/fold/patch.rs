//! Separate sheets only at newly folded edges. A dihedral change by itself is a bend.
use super::{Policy, area, triangle};
use glam::{DMat3, DVec3, Vec3};
use kata_model::Mesh;
use std::collections::{HashMap, HashSet};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Winding {
    Forward,
    Reversed,
    Ambiguous,
}

struct Face {
    before: DVec3,
    after: DVec3,
    before_err: f64,
    after_err: f64,
    neighbours: [Option<usize>; 3],
    same_side: [Option<usize>; 3],
    isolated: bool,
    active: bool,
}

// A half turn has to be indistinguishable from coplanarity at the precision of the mesh.
// The midpoint between 1 and the preceding f32 lies a quarter epsilon below 1.
const PARALLEL: f64 = 1. - f32::EPSILON as f64 / 4.;
// Keep quantization fallback restricted to nearly coplanar faces so genuine bends stay separate.
const COPLANAR_GUARD: f64 = 0.99;
// Restrict local witness propagation to faces lying on the same smooth sheet (~25.8 deg).
const SMOOTH_SHEET: f64 = 0.9;

fn area_error([a, b, c]: [glam::Vec3; 3]) -> f64 {
    let coord = f64::from(a.abs().max(b.abs()).max(c.abs()).max_element());
    let (a, b, c) = (a.as_dvec3(), b.as_dvec3(), c.as_dvec3());
    let perimeter = (b - a).length() + (c - b).length() + (a - c).length();
    coord * f64::from(f32::EPSILON) * perimeter
}

fn cross_error(len_a: f64, err_a: f64, len_b: f64, err_b: f64) -> f64 {
    len_b.mul_add(err_a, len_a * err_b)
}

fn alignment(a: DVec3, a_err: f64, b: DVec3, b_err: f64) -> Option<bool> {
    let len_a = a.length();
    let len_b = b.length();
    let product = len_a * len_b;
    if product == 0. {
        return None;
    }
    let dot = a.dot(b);
    let quant = dot.abs() >= COPLANAR_GUARD * product && a.cross(b).length() <= cross_error(len_a, a_err, len_b, b_err);
    (dot.abs() >= PARALLEL * product || quant).then_some(dot < 0.)
}

fn adjacency(old: &Mesh, new: &Mesh, keys: &[u64], policy: Policy) -> (Vec<Face>, Vec<usize>) {
    let mut edges = HashMap::new();
    let mut faces = Vec::<Face>::with_capacity(old.indices.len());
    let mut seeds = Vec::new();
    for (i, &tri) in old.indices.iter().enumerate() {
        let before_pts = triangle(old, tri, None);
        let after_pts = triangle(new, tri, None);
        let before = area(before_pts);
        let after = area(after_pts);
        let before_err = area_error(before_pts);
        let after_err = area_error(after_pts);
        let active =
            before.length_squared() > 0. && after.length() > before.length() * f64::from(policy.min_area_ratio);
        let mut face = Face {
            before,
            after,
            before_err,
            after_err,
            neighbours: [None; 3],
            same_side: [None; 3],
            isolated: true,
            active,
        };
        for k in 0..3 {
            let a = keys[tri[k] as usize];
            let b = keys[tri[(k + 1) % 3] as usize];
            let Some((j, slot)) = edges.remove(&(b, a)) else {
                edges.insert((a, b), (i, k));
                continue;
            };
            let other: &mut Face = &mut faces[j];
            face.isolated = false;
            other.isolated = false;
            if !face.active || !other.active {
                continue;
            }
            if before.dot(other.before) > 0. && after.dot(other.after) > 0. {
                face.same_side[k] = Some(j);
                other.same_side[slot] = Some(i);
            }
            let Some(reversed) = alignment(after, after_err, other.after, other.after_err) else {
                continue;
            };
            if alignment(before, before_err, other.before, other.before_err) == Some(true)
                && before.cross(other.before).length()
                    <= (f64::from(policy.min_area_ratio) * before.length() * other.before.length()).max(cross_error(
                        before.length(),
                        before_err,
                        other.before.length(),
                        other.before_err,
                    ))
            {
                continue;
            }
            face.neighbours[k] = Some(j);
            other.neighbours[slot] = Some(i);
            if reversed {
                seeds.push(i);
            }
        }
        faces.push(face);
    }
    (faces, seeds)
}

fn frame_signs(tri: [u32; 3], face: &Face, frames: &[DMat3]) -> (bool, bool) {
    let mut all_pos = true;
    let mut all_neg = true;
    for v in tri {
        let dot = (frames[v as usize] * face.before).dot(face.after);
        all_pos &= dot > 0.;
        all_neg &= dot < 0.;
    }
    (all_pos, all_neg)
}

struct Side {
    before: f64,
    after: DVec3,
    err: f64,
    all_frame_pos: bool,
    all_frame_neg: bool,
}

impl Default for Side {
    fn default() -> Self {
        Self {
            before: 0.,
            after: DVec3::ZERO,
            err: 0.,
            all_frame_pos: true,
            all_frame_neg: true,
        }
    }
}

impl Side {
    fn compressed_relative_to(&self, other: &Self) -> bool {
        // Keep round-off in stored vertices (including translated float32 coordinates) from
        // breaking ties between isometric sheets, while still identifying a side that shrunk
        // more than a slightly compressed intact neighbor.
        let margin = f64::from(f32::EPSILON).sqrt();
        let self_floor = (self.before * margin).max(self.err);
        let other_floor = (other.before * margin).max(other.err);
        let self_after = self.after.length();
        let other_after = other.after.length();
        self_after < self.before - self_floor
            && (self_after + self_floor) * other.before < (other_after - other_floor) * self.before
    }
}

fn classify_sides([a, b]: [Side; 2], policy: Policy, straight_crease: bool) -> [Winding; 2] {
    use Winding::{Ambiguous, Forward, Reversed};
    // A cosine can round to one while the hinge is still open. Compare the area of each
    // sheet projected edge-on to the other against both the collapse floor and float32
    // coordinate quantization along each side's boundary perimeter.
    let projected = a.after.cross(b.after).length();
    let area_tol = f64::from(policy.min_area_ratio) * (a.before * b.after.length()).max(b.before * a.after.length());
    let quant_tol = cross_error(a.after.length(), a.err, b.after.length(), b.err);
    if projected > area_tol.max(quant_tol) {
        return [Forward, Forward];
    }
    // An unbroken material frame across both sides (e.g. weighted shear or translation)
    // identifies the reversed side directly.
    if a.all_frame_pos && b.all_frame_neg {
        return [Forward, Reversed];
    }
    if b.all_frame_pos && a.all_frame_neg {
        return [Reversed, Forward];
    }
    // Resolve a compressed flap independently of tessellation density and footprint size.
    if a.compressed_relative_to(&b) {
        return [Reversed, Forward];
    }
    if b.compressed_relative_to(&a) {
        return [Forward, Reversed];
    }
    // A non-straight crease cannot be a rigid 180-degree hinge fold; when neither side
    // compressed and neither side has unbroken agreeing frames across the corner (as on a
    // small grid edit), a 2:1 area supermajority in both rest and deformed states identifies
    // the main sheet independently of rigid pose and without blaming a frozen support.
    if !straight_crease && !a.all_frame_pos && !b.all_frame_pos {
        if a.before >= 2. * b.before && a.after.length() >= 2. * b.after.length() {
            return [Forward, Reversed];
        }
        if b.before >= 2. * a.before && b.after.length() >= 2. * a.after.length() {
            return [Reversed, Forward];
        }
    }
    [Ambiguous, Ambiguous]
}

fn is_collinear(points: &[DVec3]) -> bool {
    let Some(&first) = points.first() else {
        return true;
    };
    let farthest = |from: DVec3| {
        points
            .iter()
            .copied()
            .max_by(|a, b| (*a - from).length_squared().total_cmp(&(*b - from).length_squared()))
            .unwrap_or(from)
    };
    let a = farthest(first);
    let b = farthest(a);
    let axis = b - a;
    let axis_len = axis.length();
    if axis_len == 0. {
        return true;
    }
    let tol = 1e-2 * axis_len * axis_len;
    points.iter().all(|&p| (p - a).cross(axis).length() <= tol)
}

fn aligned_normals(a: DVec3, b: DVec3) -> bool {
    a.dot(b) > SMOOTH_SHEET * a.length() * b.length()
}

fn agrees_with_edges(old: &Mesh, new: &Mesh, tri: [u32; 3], frame: DMat3) -> bool {
    let before = triangle(old, tri, None);
    let after = triangle(new, tri, None);
    (0..3).all(|k| {
        let eb = before[(k + 1) % 3].as_dvec3() - before[k].as_dvec3();
        let ea = after[(k + 1) % 3].as_dvec3() - after[k].as_dvec3();
        (frame * eb).dot(ea) > 0.
    })
}

fn is_local_witness(
    old: &Mesh,
    new: &Mesh,
    face_f: &Face,
    tri_f: [u32; 3],
    face_g: &Face,
    tri_g: [u32; 3],
    frames: &[DMat3],
) -> bool {
    if !aligned_normals(face_f.before, face_g.before) || !aligned_normals(face_f.after, face_g.after) {
        return false;
    }
    tri_g.into_iter().any(|v| {
        let w = frames[v as usize];
        aligned_normals(w * face_g.before, face_g.after)
            && aligned_normals(w * face_f.before, face_f.after)
            && agrees_with_edges(old, new, tri_g, w)
            && agrees_with_edges(old, new, tri_f, w)
    })
}

fn has_local_witness(old: &Mesh, new: &Mesh, faces: &[Face], frames: &[DMat3], seeded: &[bool], seed: usize) -> bool {
    let face_f = &faces[seed];
    let tri_f = old.indices[seed];
    let mut visited = HashSet::from([seed]);
    let mut queue = vec![seed];
    let mut cursor = 0;
    while cursor < queue.len() {
        let g = queue[cursor];
        let face_g = &faces[g];
        if g != seed && is_local_witness(old, new, face_f, tri_f, face_g, old.indices[g], frames) {
            return true;
        }
        for &j in face_g.same_side.iter().flatten() {
            let face_j = &faces[j];
            if !seeded[j]
                && face_j.active
                && !visited.contains(&j)
                && aligned_normals(face_g.before, face_j.before)
                && aligned_normals(face_g.after, face_j.after)
                && aligned_normals(face_f.before, face_j.before)
                && aligned_normals(face_f.after, face_j.after)
            {
                visited.insert(j);
                queue.push(j);
            }
        }
        cursor += 1;
    }
    false
}

fn classify_unseeded(
    old: &Mesh,
    new: &Mesh,
    faces: &[Face],
    frames: &[DMat3],
    seeded: &[bool],
    verdict: &mut [Winding],
) {
    // Check unseeded faces against their supplied material frames. Isolated triangles use
    // their vertex-averaged frame; connected faces whose vertex frames all oppose their
    // deformed normal reverse unless a face on the same local smooth sheet carries a witness
    // frame that agrees with both its normal and its deformed edges (as on refined children
    // next to an open rigid hinge).
    let mut visited = seeded.to_vec();
    for i in 0..faces.len() {
        if visited[i] || !faces[i].active {
            continue;
        }
        visited[i] = true;
        if faces[i].isolated {
            let normal = old.indices[i]
                .into_iter()
                .map(|v| frames[v as usize] * faces[i].before)
                .sum::<DVec3>();
            if normal.dot(faces[i].after) < 0. {
                verdict[i] = Winding::Reversed;
            }
            continue;
        }
        let mut component = vec![i];
        let mut neg_faces = Vec::new();
        let mut cursor = 0;
        while cursor < component.len() {
            let f = component[cursor];
            let (_, all_neg) = frame_signs(old.indices[f], &faces[f], frames);
            if all_neg {
                neg_faces.push(f);
            }
            for &j in faces[f].same_side.iter().flatten() {
                if !visited[j] && faces[j].active {
                    visited[j] = true;
                    component.push(j);
                }
            }
            cursor += 1;
        }
        if neg_faces.is_empty() {
            continue;
        }
        if neg_faces.len() == component.len() {
            for f in neg_faces {
                verdict[f] = Winding::Reversed;
            }
            continue;
        }
        let candidates: Vec<usize> = component
            .iter()
            .copied()
            .filter(|&g| {
                let face_g = &faces[g];
                old.indices[g]
                    .into_iter()
                    .any(|v| aligned_normals(frames[v as usize] * face_g.before, face_g.after))
            })
            .collect();
        for f in neg_faces {
            let face_f = &faces[f];
            let tri_f = old.indices[f];
            let possible = candidates
                .iter()
                .any(|&g| is_local_witness(old, new, face_f, tri_f, &faces[g], old.indices[g], frames));
            if !possible || !has_local_witness(old, new, faces, frames, seeded, f) {
                verdict[f] = Winding::Reversed;
            }
        }
    }
}

pub(super) fn winding(old: &Mesh, new: &Mesh, frames: &[DMat3], policy: Policy) -> Vec<Winding> {
    let keys = old.point_keys();
    let (faces, seeds) = adjacency(old, new, &keys, policy);
    let mut verdict = vec![Winding::Forward; faces.len()];
    let mut visited = vec![false; faces.len()];
    for seed in seeds {
        if visited[seed] {
            continue;
        }
        let mut patch = vec![(seed, 0)];
        visited[seed] = true;
        let mut sides = [Side::default(), Side::default()];
        let mut boundary = [HashMap::<(u64, u64), f64>::new(), HashMap::<(u64, u64), f64>::new()];
        let mut max_coord = [0.0_f64; 2];
        let mut crease_old = Vec::new();
        let mut crease_new = Vec::new();
        let mut cursor = 0;
        while cursor < patch.len() {
            let (i, side) = patch[cursor];
            let face = &faces[i];
            let tri = old.indices[i];
            let (all_pos, all_neg) = frame_signs(tri, face, frames);
            sides[side].before += face.before.length();
            sides[side].after += face.after;
            sides[side].all_frame_pos &= all_pos;
            sides[side].all_frame_neg &= all_neg;
            let pts = triangle(new, tri, None);
            for p in pts {
                max_coord[side] = max_coord[side].max(f64::from(p.abs().max_element()));
            }
            for k in 0..3 {
                let u = keys[tri[k] as usize];
                let v = keys[tri[(k + 1) % 3] as usize];
                if boundary[side].remove(&(v, u)).is_none() {
                    boundary[side].insert((u, v), (pts[(k + 1) % 3].as_dvec3() - pts[k].as_dvec3()).length());
                }
            }
            for (k, maybe_j) in face.neighbours.into_iter().enumerate() {
                let Some(j) = maybe_j else {
                    continue;
                };
                let opposite = face.after.dot(faces[j].after) < 0.;
                if opposite {
                    for v in [tri[k], tri[(k + 1) % 3]] {
                        crease_old.push(Vec3::from(old.positions[v as usize]).as_dvec3());
                        crease_new.push(Vec3::from(new.positions[v as usize]).as_dvec3());
                    }
                }
                if !visited[j] {
                    visited[j] = true;
                    patch.push((j, side ^ usize::from(opposite)));
                }
            }
            cursor += 1;
        }
        for s in 0..2 {
            let perimeter: f64 = boundary[s].values().sum();
            sides[s].err = max_coord[s] * f64::from(f32::EPSILON) * perimeter;
        }
        let straight_crease = is_collinear(&crease_old) && is_collinear(&crease_new);
        let labels = classify_sides(sides, policy, straight_crease);
        for (i, side) in patch {
            verdict[i] = labels[side];
        }
    }
    classify_unseeded(old, new, &faces, frames, &visited, &mut verdict);
    verdict
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn folded_neighbours_share_one_reference_across_a_seam() {
        let old = Mesh {
            positions: [
                [-1., 0., 0.],
                [1., 0., 0.],
                [0., 1., 0.],
                [1., 0., 0.],
                [-1., 0., 0.],
                [0., -2., 0.],
            ]
            .into(),
            point_ids: Some([0, 1, 2, 1, 0, 3].into()),
            indices: [[0, 1, 2], [3, 4, 5]].into(),
            ..Mesh::default()
        };
        let mut moved = old.clone();
        let mut points = old.positions.to_vec();
        for p in &mut points {
            p[1] = -p[1];
        }
        moved.positions = points.clone().into();
        // Pure reflection against identity frames reverses the entire connected patch.
        assert_eq!(
            winding(&old, &moved, &[DMat3::IDENTITY; 6], Policy::default()),
            [Winding::Reversed, Winding::Reversed]
        );
        // Proper 180-degree rotation around X carries the material frame with the mesh.
        let turn = DMat3::from_rotation_x(std::f64::consts::PI);
        let classify = |new: &Mesh| winding(&old, new, &[turn; 6], Policy::default());
        assert_eq!(classify(&moved), [Winding::Forward, Winding::Forward]);
        points[5] = [0., -0.5, 0.];
        moved.positions = points.into();
        assert_eq!(classify(&moved), [Winding::Forward, Winding::Reversed]);
    }
}
