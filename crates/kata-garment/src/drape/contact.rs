//! Offset contact with a divide-and-truncate bound. Rebuild proximity at
//! each implicit step. The cap applies to total displacement since that
//! snapshot, including every Gauss-Seidel sweep.
use super::solve::shared::CONTACT_SHARE;
use super::{Cloth, Collider, Vec3};
use kata_lib::{
    intersect::{Surface, surface},
    project::triangle_weights,
};

type Triangle = [Vec3; 3];

#[derive(Clone, Copy)]
pub(super) struct Closest {
    pub distance: f32,
    pub margin: f32,
    pub gap: Vec3,
    pub weights: [[f32; 3]; 2],
}

const fn basis(i: usize) -> [f32; 3] {
    let mut e = [0.; 3];
    e[i] = 1.;
    e
}

// For disjoint faces the minimum is a vertex/triangle or an interior
// edge/edge pair. Parallel edges are covered by the vertex queries.
pub(super) fn closest(a: Triangle, b: Triangle, shared: Option<[[usize; 3]; 2]>) -> Closest {
    let tolerance = a.into_iter().chain(b).map(|p| p.abs().max_element()).fold(0., f32::max) * f32::EPSILON;
    let mut best = Closest {
        margin: tolerance,
        distance: if shared.is_some() {
            f32::INFINITY
        } else {
            a[0].distance(b[0])
        },
        gap: a[0] - b[0],
        weights: [basis(0); 2],
    };
    // Parallel overlapping faces can have many equally close witnesses.
    // Keep the first feature when their separation differs by roundoff.
    let mut witness = best.distance;
    let mut test = |gap: Vec3, weights| {
        let d = gap.length();
        // The displacement cap must always use the true minimum.
        best.distance = best.distance.min(d);
        if d + tolerance < witness || d == 0. {
            witness = d;
            best.gap = gap;
            best.weights = weights;
        }
    };
    for (side, (p, q)) in [(a, b), (b, a)].into_iter().enumerate() {
        for (i, x) in p.into_iter().enumerate() {
            if shared.is_some_and(|ids| ids[1 - side].contains(&ids[side][i])) {
                continue;
            }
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
            if let Some([p, q]) = shared {
                let other = [q[j], q[(j + 1) % 3]];
                if other.contains(&p[i]) || other.contains(&p[(i + 1) % 3]) {
                    continue;
                }
            }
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

#[derive(Default, Clone, Copy)]
pub(super) struct SurfaceProps {
    pub radius: f32,
    pub friction: f32,
}

pub(super) struct Plane {
    order: [u32; 2],
    pub normal: Vec3,
    pub offset: f32,
    friction: f32,
    other: Option<([usize; 3], [f32; 3])>,
}

pub(super) struct Limit {
    pub radius: f32,
    pub planes: Vec<Plane>,
    pub presses: Vec<(Vec3, f32)>,
}

impl Limit {
    // Lagged Coulomb projection. Only damp motion relative to the other
    // sheet. A rigid translation of both sheets must remain frictionless.
    pub fn project(&self, step: Vec3, velocity: &[Vec3]) -> Vec3 {
        let mut result = step;
        for plane in &self.planes {
            let compression = plane.offset - plane.normal.dot(result);
            if compression > 0. && plane.friction > 0. {
                let other = plane.other.map_or(Vec3::ZERO, |(ids, w)| {
                    ids.into_iter().zip(w).map(|(i, a)| velocity[i] * a).sum()
                });
                let tangent = (result - other).reject_from_normalized(plane.normal.normalize());
                result -= tangent.clamp_length_max(plane.friction * compression * plane.normal.length());
            }
        }
        result.clamp_length_max(self.radius)
    }
}

pub(super) struct Obstacle<'a> {
    collider: &'a Collider<'a>,
    faces: kata_model::Column<[u32; 3]>,
    bvh: Surface,
}

impl<'a> Obstacle<'a> {
    pub fn new(c: &'a Collider<'a>) -> Self {
        let faces = c.faces();
        let bvh = surface(&c.mesh.positions, &faces).expect("validated collider");
        Self {
            collider: c,
            faces,
            bvh,
        }
    }
}

fn interpolate(props: &[SurfaceProps], tri: [usize; 3], weights: [f32; 3]) -> SurfaceProps {
    let mut p = SurfaceProps::default();
    for (i, w) in tri.into_iter().zip(weights) {
        p.radius = props[i].radius.mul_add(w, p.radius);
        p.friction = props[i].friction.mul_add(w, p.friction);
    }
    p
}

pub(super) fn limits(
    faces: &[[u32; 3]],
    x: &[Vec3],
    cloth: &Cloth,
    fixed: &[Obstacle],
    free: &[bool],
    props: &[SurfaceProps],
) -> Vec<Limit> {
    let enabled = cloth.self_gap.is_some() || !fixed.is_empty();
    let search = props.iter().map(|p| 2. * p.radius).fold(0., f32::max) + cloth.search;
    let radius = if enabled { CONTACT_SHARE * search } else { f32::INFINITY };
    let mut limits: Vec<_> = (0..x.len())
        .map(|_| Limit {
            radius,
            planes: vec![],
            presses: vec![],
        })
        .collect();
    if !enabled {
        return limits;
    }
    let points: Vec<_> = x.iter().map(Vec3::to_array).collect();
    let Some(bvh) = surface(&points, faces) else {
        return limits;
    };
    let face = |i: u32| faces[i as usize].map(|v| v as usize);
    let mut pair = |order: [u32; 2], ids: [usize; 3], other: Option<[usize; 3]>, q: Triangle, gap: f32| {
        if !ids.iter().any(|&i| free[i]) && !other.is_some_and(|tri| tri.iter().any(|&i| free[i])) {
            return;
        }
        // Faces incident to one crease vertex can still pass through
        // each other. Exclude incident features only. Bound the motion
        // without applying thickness forces within a vertex fan.
        let shared = other
            .filter(|tri| ids.iter().any(|v| tri.contains(v)))
            .map(|tri| [ids, tri]);
        let near = closest(ids.map(|i| x[i]), q, shared);
        // Reserve one ulp for adding the displacement in world space.
        // A zero gap cannot safely release either feature to move again.
        let bound = CONTACT_SHARE.mul_add(near.distance, -near.margin).max(0.);
        if let Some(tris) = shared {
            for i in tris.into_iter().flatten() {
                limits[i].radius = limits[i].radius.min(bound);
            }
            return;
        }
        let dist = near.distance;
        if dist >= search {
            return;
        }
        let normal = near.gap.normalize_or_zero();
        let first = interpolate(props, ids, near.weights[0]);
        let second = other.map_or_else(SurfaceProps::default, |tri| interpolate(props, tri, near.weights[1]));
        let gap = gap + first.radius + second.radius;
        let friction = if other.is_some() {
            first.friction.midpoint(second.friction)
        } else {
            first.friction
        };

        for (side, vertices) in [Some(ids), other].into_iter().enumerate() {
            if let Some(vertices) = vertices {
                for (i, w) in vertices.into_iter().zip(near.weights[side]) {
                    limits[i].radius = limits[i].radius.min(bound);
                    if bound > 0. && w > 0. && gap > dist {
                        let peer = if side == 0 { other } else { Some(ids) };
                        limits[i].planes.push(Plane {
                            order,
                            normal: if side == 0 { normal * w } else { -normal * w },
                            offset: gap - dist,
                            friction,
                            other: peer.map(|tri| (tri, near.weights[1 - side])),
                        });
                    }
                }
            }
        }
    };
    if let Some(gap) = cloth.self_gap {
        for (i, j) in bvh.nearby(None, search) {
            let (p, q) = (face(i), face(j));
            pair([i, j], p, Some(q), q.map(|v| x[v]), gap);
        }
    }
    for o in fixed {
        let c = o.collider;
        for (i, j) in bvh.nearby(Some(&o.bvh), search) {
            pair(
                [u32::MAX, 0],
                face(i),
                None,
                o.faces[j as usize].map(|v| c.mesh.positions[v as usize].into()),
                c.rule.clearance,
            );
        }
    }
    // Match device scatter order. Sort just the active planes per vertex,
    // keeping directed contacts in their original order after self contacts.
    if cloth.self_gap.is_some() {
        for limit in &mut limits {
            limit.planes.sort_by_key(|p| p.order);
        }
    }
    limits
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roundoff_keeps_the_witness_but_never_increases_the_step_bound() {
        let flat = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let mut near = flat.map(|v| v + 0.001 * Vec3::Z);
        near[1].z = f32::EPSILON.mul_add(-0.25, near[1].z);
        let hit = closest(flat, near, None);
        assert_eq!(hit.weights, [basis(0); 2]);
        assert!(hit.distance <= near[1].z);
    }

    #[test]
    fn a_common_corner_does_not_mask_the_opposite_edge() {
        let fan = [Vec3::ZERO, Vec3::X, Vec3::Y];
        let offset = 0.001;
        let lift = Vec3::Z * offset;
        let other = [Vec3::ZERO, Vec3::X + Vec3::Y + lift, Vec3::Y - Vec3::X + lift];
        let pair = closest(fan, other, Some([[0, 1, 2], [0, 3, 4]]));
        assert!(offset.mul_add(-0.5, pair.distance).abs() < f32::EPSILON);
    }

    #[test]
    fn crossing_edges_can_be_closer_than_any_vertex() {
        let across = [Vec3::NEG_X, Vec3::X, Vec3::NEG_Z];
        let gap = 0.001;
        let above = [Vec3::NEG_Y, Vec3::Y, Vec3::Z].map(|p| p + gap * Vec3::Z);
        let pair = closest(across, above, None);
        assert!((pair.gap.length() - gap).abs() < f32::EPSILON);
        for weights in pair.weights {
            assert!((Vec3::from(weights) - Vec3::new(0.5, 0.5, 0.)).length() < f32::EPSILON);
        }
    }
}
