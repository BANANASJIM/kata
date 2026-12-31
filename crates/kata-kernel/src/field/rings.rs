//! How the faces around each point turned, which every direction stored there follows.
use std::collections::HashMap;

use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_lib::linalg::polar_rotation;
use rayon::prelude::*;

/// Least determinant of a linear map that can be inverted, for a map near unit size.
pub(super) const INVERTIBLE: f64 = 1e-12;
/// Square of the least difference between two unit directions of 32-bit floats.
const SAME_DIRECTION: f64 = 1e-12;

/// The edges and the face normals around a vertex, before and after a move. The normals count by face: those of two
/// sheets back to back would cancel out in a sum.
#[derive(Clone, Copy, Debug)]
pub(super) struct Ring {
    own: DMat3,
    pairs: DMat3,
    /// Sums of the area normals before and after, and of their lengths before.
    normals: [DVec3; 2],
    area: f64,
}

impl Ring {
    const EMPTY: Self = Self {
        own: DMat3::ZERO,
        pairs: DMat3::ZERO,
        normals: [DVec3::ZERO; 2],
        area: 0.0,
    };

    fn add(&mut self, other: &Self, weight: f64) {
        self.own += other.own * weight;
        self.pairs += other.pairs * weight;
        for (own, other) in self.normals.iter_mut().zip(other.normals) {
            *own += other * weight;
        }
        self.area = other.area.mul_add(weight, self.area);
    }

    /// The rotation nearest to how the ring turned, then on to where the area normal went. That second turn counts as far
    /// as the faces look one way: on a thin sheet with two sides the area normal says nothing.
    fn rotation(&self) -> DMat3 {
        let turn = polar_rotation(self.pairs);
        let [old, new] = self.normals;
        match (old.try_normalize(), new.try_normalize()) {
            (Some(from), Some(to)) => {
                let rest = DQuat::from_rotation_arc(turn * from, to);
                DMat3::from_quat(DQuat::IDENTITY.slerp(rest, old.length() / self.area)) * turn
            }
            _ => turn,
        }
    }

    /// The linear map nearest to how the ring turned and stretched.
    pub(super) fn map(&self) -> DMat3 {
        let size = self.own.x_axis.x + self.own.y_axis.y + self.own.z_axis.z;
        let own = self.own / size;
        if own.determinant() > INVERTIBLE {
            self.pairs / size * own.inverse()
        } else {
            self.rotation()
        }
    }
}

/// One side of a point: its first vertex, its stored direction, and the area normal and the ring of its faces.
struct Side {
    vertex: usize,
    direction: DVec3,
    normal: DVec3,
    own: Ring,
}

/// How much one side of an edge turns with the other: not at all where the stored directions differ as the faces do,
/// which is a hard edge, and fully where they are the same or the faces are parallel.
fn shared(a: &Side, b: &Side) -> f64 {
    let (stored, faces) = (a.direction - b.direction, a.normal - b.normal);
    let apart = (stored - faces).length_squared() + SAME_DIRECTION;
    (apart / (stored.length_squared() + faces.length_squared() + SAME_DIRECTION)).min(1.0)
}

fn outer(new: DVec3, old: DVec3) -> DMat3 {
    DMat3::from_cols(new * old.x, new * old.y, new * old.z)
}

/// For each row the first row with the same key.
pub(super) fn first_rows<K: Eq + std::hash::Hash>(keys: impl Iterator<Item = K>) -> Vec<usize> {
    let mut first = HashMap::new();
    keys.enumerate()
        .map(|(row, key)| *first.entry(key).or_insert(row))
        .collect()
}

/// The ring of each vertex, for those of points with an edge that changed.
///
/// `points` says which vertices are copies of one point, as at a UV seam or a hard edge. `directions` are what is
/// stored on the vertices, where that has sides.
pub(super) fn rings(
    faces: &[[u32; 3]],
    points: &[u64],
    directions: Option<&[[f32; 3]]>,
    before: &[[f32; 3]],
    after: &[[f32; 3]],
) -> Vec<Option<Ring>> {
    let direction = |v: usize| directions.map_or([0.0; 3], |rows| rows[v]);
    let firsts = first_rows(points.iter().copied());
    // Adding zero gives both signs of zero the same bits.
    let twins = first_rows((0..points.len()).map(|v| (points[v], direction(v).map(|c| (c + 0.0).to_bits()))));

    let place = |at: &[[f32; 3]], v: u32| Vec3::from(at[v as usize]).as_dvec3();
    let mut changed = vec![false; points.len()];
    for &[a, b, c] in faces {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            if place(before, v) - place(before, u) != place(after, v) - place(after, u) {
                changed[firsts[u as usize]] = true;
                changed[firsts[v as usize]] = true;
            }
        }
    }
    let mut rings = vec![Ring::EMPTY; points.len()];
    for face in faces {
        let vertices = face.map(|v| v as usize);
        if !vertices.iter().any(|&v| changed[firsts[v]]) {
            continue;
        }
        let [old, new] = [before, after].map(|at| face.map(|v| place(at, v)));
        let area = |p: [DVec3; 3]| (p[1] - p[0]).cross(p[2] - p[0]);
        let areas = [area(old), area(new)];
        let facing = areas[0].try_normalize().zip(areas[1].try_normalize());
        for corner in 0..3 {
            let ring = &mut rings[twins[vertices[corner]]];
            let mut size = 0.0;
            for next in [(corner + 1) % 3, (corner + 2) % 3] {
                let (was, now) = (old[next] - old[corner], new[next] - new[corner]);
                ring.own += outer(was, was);
                ring.pairs += outer(now, was);
                size += was.length_squared();
            }
            if let Some((was, now)) = facing {
                // Away from the face, space grows as the face does.
                let growth = (areas[1].length() / areas[0].length()).sqrt();
                ring.own += outer(was, was) * size;
                ring.pairs += outer(now, was) * size * growth;
            }
            ring.normals[0] += areas[0];
            ring.normals[1] += areas[1];
            ring.area += areas[0].length();
        }
    }

    let mut split: HashMap<usize, Vec<usize>> = HashMap::new();
    for (v, _) in twins.iter().enumerate().filter(|&(v, &twin)| v == twin) {
        let first = firsts[v];
        if first != v && changed[first] {
            split.entry(first).or_insert_with(|| vec![first]).push(v);
        }
    }
    for sides in split.into_values() {
        let sides: Vec<_> = sides
            .into_iter()
            .map(|vertex| Side {
                vertex,
                direction: Vec3::from(direction(vertex)).as_dvec3(),
                normal: rings[vertex].normals[0].normalize_or_zero(),
                own: rings[vertex],
            })
            .collect();
        for side in &sides {
            for other in sides.iter().filter(|other| other.vertex != side.vertex) {
                rings[side.vertex].add(&other.own, shared(side, other));
            }
        }
    }
    twins
        .iter()
        .enumerate()
        .map(|(v, &twin)| changed[firsts[v]].then_some(rings[twin]))
        .collect()
}

pub(super) fn rotations(rings: &[Option<Ring>]) -> Vec<Option<DMat3>> {
    rings.par_iter().map(|ring| ring.as_ref().map(Ring::rotation)).collect()
}

/// The rotation nearest to how the triangles around each point turned, for those of which one did.
#[must_use]
pub fn ring_rotations(
    faces: &[[u32; 3]],
    points: &[u64],
    before: &[[f32; 3]],
    after: &[[f32; 3]],
) -> Vec<Option<DMat3>> {
    rotations(&rings(faces, points, None, before, after))
}
