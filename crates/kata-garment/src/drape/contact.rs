//! Offset contact with a divide-and-truncate bound. Rebuild proximity at
//! each implicit step. The cap applies to total displacement since that
//! snapshot, including every Gauss-Seidel sweep.
use super::{Assembly, Cloth, Collider, Vec3};
use kata_lib::{
    intersect::{Surface, surface},
    project::triangle_weights,
};

type Triangle = [Vec3; 3];

#[derive(Clone, Copy)]
struct Closest {
    gap: Vec3,
    weights: [[f32; 3]; 2],
}

const fn basis(i: usize) -> [f32; 3] {
    let mut e = [0.; 3];
    e[i] = 1.;
    e
}

// For disjoint faces the minimum is a vertex/triangle or an interior
// edge/edge pair. Parallel edges are covered by the vertex queries.
fn closest(a: Triangle, b: Triangle) -> Closest {
    let mut best = Closest {
        gap: a[0] - b[0],
        weights: [basis(0); 2],
    };
    let mut test = |gap: Vec3, weights| {
        if gap.length_squared() < best.gap.length_squared() {
            best = Closest { gap, weights };
        }
    };
    for (side, (p, q)) in [(a, b), (b, a)].into_iter().enumerate() {
        for (i, x) in p.into_iter().enumerate() {
            let w = triangle_weights(q, x);
            let foot = q[0] * w[0] + q[1] * w[1] + q[2] * w[2];
            if side == 0 {
                test(x - foot, [basis(i), w]);
            } else {
                test(foot - x, [w, basis(i)]);
            }
        }
    }
    for i in 0..3 {
        let u = a[(i + 1) % 3] - a[i];
        for j in 0..3 {
            let v = b[(j + 1) % 3] - b[j];
            let cross = u.cross(v);
            let det = cross.length_squared();
            if det == 0.0 {
                continue;
            }
            let delta = b[j] - a[i];
            let along = delta.cross(v).dot(cross) / det;
            let other = delta.cross(u).dot(cross) / det;
            if (0.0..=1.).contains(&along) && (0.0..=1.).contains(&other) {
                let edge = |k: usize, r: f32| {
                    let mut bary = basis(k);
                    bary[k] = 1. - r;
                    bary[(k + 1) % 3] = r;
                    bary
                };
                test(along * u - other * v - delta, [edge(i, along), edge(j, other)]);
            }
        }
    }
    best
}

pub(super) struct Plane {
    pub normal: Vec3,
    pub offset: f32,
}

pub(super) struct Limit {
    pub radius: f32,
    pub planes: Vec<Plane>,
}

impl Limit {
    fn contact(&mut self, normal: Vec3, gap: f32, w: f32) {
        if w > 0. && gap > 0. {
            self.planes.push(Plane {
                normal: normal * w,
                offset: gap,
            });
        }
    }
}

pub(super) struct Obstacle {
    faces: kata_model::Column<[u32; 3]>,
    bvh: Surface,
}

impl Obstacle {
    pub fn new(c: &Collider) -> Self {
        let faces = c.faces();
        let bvh = surface(&c.mesh.positions, &faces).expect("validated collider");
        Self { faces, bvh }
    }
}

pub(super) fn limits(
    a: &Assembly,
    x: &[Vec3],
    cloth: &Cloth,
    colliders: &[Collider],
    fixed: &[Obstacle],
    free: &[bool],
) -> Vec<Limit> {
    const SHARE: f32 = 0.45; // Two moving features must consume strictly less than the gap.
    let enabled = cloth.self_gap.is_some() || !fixed.is_empty();
    let radius = if enabled { SHARE * cloth.search } else { f32::INFINITY };
    let mut limits: Vec<_> = (0..x.len()).map(|_| Limit { radius, planes: vec![] }).collect();
    if !enabled {
        return limits;
    }
    let points: Vec<_> = a.leader.iter().map(|&i| x[i].to_array()).collect();
    let Some(bvh) = surface(&points, &a.strip.indices) else {
        return limits;
    };
    let face = |i: u32| a.strip.indices[i as usize].map(|v| a.leader[v as usize]);
    let mut pair = |ids: [usize; 3], other: Option<[usize; 3]>, q: Triangle, gap: f32| {
        if !ids.iter().any(|&i| free[i]) && !other.is_some_and(|tri| tri.iter().any(|&i| free[i])) {
            return;
        }
        let near = closest(ids.map(|i| x[i]), q);
        let dist = near.gap.length();
        if dist == 0.0 || dist >= cloth.search {
            return;
        }
        let normal = near.gap / dist;
        for (side, vertices) in [Some(ids), other].into_iter().enumerate() {
            if let Some(vertices) = vertices {
                for (i, w) in vertices.into_iter().zip(near.weights[side]) {
                    limits[i].radius = limits[i].radius.min(SHARE * dist);
                    limits[i].contact(if side == 0 { normal } else { -normal }, gap - dist, w);
                }
            }
        }
    };
    if let Some(gap) = cloth.self_gap {
        for (i, j) in bvh.nearby(None, cloth.search) {
            let (p, q) = (face(i), face(j));
            if !p.iter().any(|v| q.contains(v)) {
                pair(p, Some(q), q.map(|v| x[v]), gap);
            }
        }
    }
    for (c, o) in colliders.iter().zip(fixed) {
        for (i, j) in bvh.nearby(Some(&o.bvh), cloth.search) {
            pair(
                face(i),
                None,
                o.faces[j as usize].map(|v| c.mesh.positions[v as usize].into()),
                c.rule.clearance,
            );
        }
    }
    limits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn crossing_edges_can_be_closer_than_any_vertex() {
        let across = [Vec3::NEG_X, Vec3::X, Vec3::NEG_Z];
        let gap = 0.001;
        let above = [Vec3::NEG_Y, Vec3::Y, Vec3::Z].map(|p| p + gap * Vec3::Z);
        let pair = closest(across, above);
        assert!((pair.gap.length() - gap).abs() < f32::EPSILON);
        for weights in pair.weights {
            assert!((Vec3::from(weights) - Vec3::new(0.5, 0.5, 0.)).length() < f32::EPSILON);
        }
    }
}
