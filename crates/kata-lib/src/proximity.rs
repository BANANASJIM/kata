//! BVH-accelerated self-proximity and cross-part proximity distances with topological hop exclusion.

use std::collections::{HashSet, VecDeque};

use glam::{DVec3, Vec2, Vec3};
use kata_model::{Mesh, smooth_vertex_normals};
use parry3d_f64::partitioning::{Bvh, BvhBuildStrategy};
use parry3d_f64::query::PointQuery;
use parry3d_f64::shape::Triangle;
use rayon::prelude::*;

use crate::curve::smoothstep;
use crate::mesh::position_remap;
use crate::outline::clockwise_faces;

const MIN_FACING_DOT: f64 = 0.25;

/// Surface normal orientation filter for proximity queries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Facing {
    Any,
    Opposing,
    Same,
}

impl Facing {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "any" => Ok(Self::Any),
            "opposing" => Ok(Self::Opposing),
            "same" => Ok(Self::Same),
            other => Err(format!(
                "unknown facing mode {other:?}; expected 'opposing', 'any', or 'same'"
            )),
        }
    }
}

/// Falloff curve mapping `[near_m, far_m]` distances to `[1, 0]` proximity weights.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Falloff {
    Smoothstep,
    Cosine,
    Linear,
}

impl Falloff {
    pub fn parse(value: &str) -> Result<Self, String> {
        match value {
            "smoothstep" => Ok(Self::Smoothstep),
            "cosine" => Ok(Self::Cosine),
            "linear" => Ok(Self::Linear),
            other => Err(format!(
                "unknown falloff {other:?}; expected 'smoothstep', 'cosine', or 'linear'"
            )),
        }
    }
}

/// Configuration for [`proximity_weights`].
#[derive(Clone, Copy, Debug)]
pub struct ProximityWeightSpec {
    pub near_m: f64,
    pub far_m: f64,
    pub exclude_hops: usize,
    pub facing: Facing,
    pub falloff: Falloff,
    pub invert: bool,
}

struct Target {
    triangle: Triangle,
    normal: DVec3,
    vertices: [u32; 3],
}

fn add_triangles(mesh: &Mesh, faces: &mut Vec<Target>) -> Result<(), String> {
    let target = |vertices: [u32; 3]| {
        let [a, b, c] = vertices.map(|i| Vec3::from(mesh.positions[i as usize]).as_dvec3());
        let triangle = Triangle::new(a, b, c);
        Some(Target {
            triangle,
            normal: triangle.normal()?,
            vertices,
        })
    };
    if mesh.polygon_sizes.is_none() {
        faces.extend(mesh.indices.iter().copied().filter_map(target));
        return Ok(());
    }
    for polygon in mesh.polygons() {
        let start = faces.len();
        faces.extend(mesh.indices[polygon.triangles].iter().copied().filter_map(target));
        let fan = &faces[start..];
        if fan.len() < 2 {
            continue;
        }
        // A reversed fan triangle covers exterior space. Retriangulate only the search surface,
        // preserving the authored outline for hop exclusion.
        let area: DVec3 = fan.iter().map(|t| t.triangle.scaled_normal()).sum();
        if area == DVec3::ZERO {
            return Err("cannot triangulate proximity wall with cancelling face areas, split the polygon first".into());
        }
        let axis = area.abs().max_position();
        if fan.iter().all(|t| t.normal[axis] * area[axis] >= 0.) {
            continue;
        }
        let outline: Vec<_> = polygon
            .corners
            .iter()
            .map(|&i| {
                let p = mesh.positions[i as usize];
                Vec2::new(p[(axis + 1) % 3], p[(axis + 2) % 3])
            })
            .collect();
        let indices = clockwise_faces(&outline, outline.len())
            .map_err(|err| format!("cannot triangulate proximity wall: {err}"))?;
        faces.truncate(start);
        for mut face in indices {
            if area[axis] > 0. {
                face.swap(1, 2);
            }
            faces.extend(target(face.map(|i| polygon.corners[i as usize])));
        }
    }
    Ok(())
}

fn polygon_adjacency(mesh: &Mesh, weld: &[u32]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); weld.len()];
    for poly in mesh.polygons() {
        let corners = &poly.corners;
        let mut prev = weld[corners[corners.len() - 1] as usize] as usize;
        for &i in corners {
            let v = weld[i as usize] as usize;
            adj[prev].push(v);
            adj[v].push(prev);
            prev = v;
        }
    }
    adj
}

#[derive(Default)]
struct Neighborhood {
    queue: VecDeque<(usize, usize)>,
    seen: HashSet<usize>,
}

impl Neighborhood {
    fn mark(&mut self, start: usize, hops: usize, adj: &[Vec<usize>]) {
        self.seen.clear();
        self.seen.insert(start);
        self.queue.push_back((start, 0));
        while let Some((u, depth)) = self.queue.pop_front() {
            if depth < hops {
                for &v in &adj[u] {
                    if self.seen.insert(v) {
                        self.queue.push_back((v, depth + 1));
                    }
                }
            }
        }
    }
}

impl ProximityWeightSpec {
    fn distance(&self, point: DVec3, normal: DVec3, target: &Target) -> Option<f64> {
        let dot = normal.dot(target.normal);
        match self.facing {
            Facing::Opposing if dot > -MIN_FACING_DOT => return None,
            Facing::Same if dot < MIN_FACING_DOT => return None,
            _ => {}
        }
        let tri = &target.triangle;
        let delta = tri.project_local_point(point, false).point - point;
        let gap_sq = delta.length_squared();
        if gap_sq == 0. {
            return Some(0.);
        }
        // A barycentric foot can round off an exact contact. Only the predicate on the original
        // mesh coordinates can distinguish that case from a very thin gap.
        if gap_sq <= f64::EPSILON * (tri.b - tri.a).length_squared().max((tri.c - tri.a).length_squared()) {
            let face = parry3d::shape::Triangle::from(tri.vertices().map(DVec3::as_vec3));
            if crate::project::on_triangle(&face, point.as_vec3()) {
                return Some(0.);
            }
        }
        // At an edge or vertex the gap need not follow either normal. Each side must face it.
        if self.facing == Facing::Opposing && (delta.dot(normal) <= 0. || delta.dot(target.normal) >= 0.) {
            return None;
        }
        Some(gap_sq.sqrt())
    }

    #[allow(clippy::cast_possible_truncation)]
    fn weight(&self, distance: f32) -> f32 {
        let raw = if !distance.is_finite() {
            0.
        } else if distance <= self.near_m as f32 {
            1.
        } else if distance >= self.far_m as f32 {
            0.
        } else {
            let t = (f64::from(distance) - self.near_m) / (self.far_m - self.near_m);
            match self.falloff {
                Falloff::Smoothstep => 1. - smoothstep(0., 1., t),
                Falloff::Cosine => f64::midpoint(1., (std::f64::consts::PI * t).cos()),
                Falloff::Linear => 1. - t,
            }
        };
        if self.invert { (1. - raw) as f32 } else { raw as f32 }
    }
}

/// Nearest qualifying wall in metres (infinity for a miss), with the corresponding proximity weight.
#[allow(clippy::cast_possible_truncation)]
pub fn proximity_weights(
    source: &Mesh,
    targets: Option<&[&Mesh]>,
    spec: &ProximityWeightSpec,
) -> Result<(Vec<f32>, Vec<f32>), String> {
    if !spec.far_m.is_finite() || spec.far_m <= 0. || !(0.0..=spec.far_m).contains(&spec.near_m) {
        return Err(format!(
            "require 0 <= near_m <= far_m and far_m > 0, got near_m={}, far_m={}",
            spec.near_m, spec.far_m
        ));
    }
    if source.positions.is_empty() {
        return Ok((vec![], vec![]));
    }
    if spec.facing != Facing::Any && source.indices.is_empty() {
        return Err("facing filter requires a geometry with faces to define vertex normals".into());
    }
    let topology = targets.is_none().then(|| {
        let weld = position_remap(&source.positions);
        let adj = polygon_adjacency(source, &weld);
        (weld, adj)
    });
    let mut faces = Vec::new();
    for mesh in targets.unwrap_or(&[source]) {
        add_triangles(mesh, &mut faces)?;
    }
    let bounds = faces.iter().map(|t| t.triangle.local_aabb());
    let bvh = Bvh::from_iter(BvhBuildStrategy::default(), bounds.enumerate());
    let normals = (spec.facing != Facing::Any).then(|| smooth_vertex_normals(source));
    // BVH comparisons are strict. Include the endpoint at the same precision as the mesh and returned distances.
    let far = spec.far_m as f32;
    let search = f64::from(far.next_up());
    Ok(source
        .positions
        .par_iter()
        .enumerate()
        .map_init(Neighborhood::default, |near, (row, &pos)| {
            let point = Vec3::from(pos).as_dvec3();
            let normal = normals
                .as_ref()
                .map_or(DVec3::ZERO, |ns| Vec3::from(ns[row]).as_dvec3());
            if let Some((weld, adj)) = &topology {
                near.mark(weld[row] as usize, spec.exclude_hops, adj);
            }
            let hit = bvh.find_best(
                search,
                |node, _| point.clamp(node.mins(), node.maxs()).distance(point),
                |id, _| {
                    let target = &faces[id as usize];
                    if let Some((weld, _)) = &topology
                        && target
                            .vertices
                            .iter()
                            .any(|&i| near.seen.contains(&(weld[i as usize] as usize)))
                    {
                        return None;
                    }
                    spec.distance(point, normal, target)
                },
            );
            let distance = hit
                .map(|(_, d)| d as f32)
                .filter(|&d| d <= far)
                .unwrap_or(f32::INFINITY);
            (spec.weight(distance), distance)
        })
        .unzip())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sheet_at_x(x: f32, flip_normal: bool) -> Mesh {
        let pts = vec![[x, 0.0, 0.0], [x, 0.01, 0.0], [x, 0.01, 0.01], [x, 0.0, 0.01]];
        let tris = if flip_normal {
            vec![[0, 2, 1], [0, 3, 2]]
        } else {
            vec![[0, 1, 2], [0, 2, 3]]
        };
        Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn opposing_front_to_front_walls_detect_gap_while_back_to_back_shell_does_not() {
        // Front-to-front: left wall at x=0 facing +X, right wall at x=0.002 facing -X.
        let left = sheet_at_x(0.0, false); // normal +X
        let right = sheet_at_x(0.002, true); // normal -X
        let mut combined_pos = left.positions.to_vec();
        combined_pos.extend_from_slice(&right.positions);
        let mut combined_idx = left.indices.to_vec();
        combined_idx.extend(right.indices.iter().map(|&[a, b, c]| [a + 4, b + 4, c + 4]));
        let front_to_front = Mesh {
            positions: combined_pos.into(),
            indices: combined_idx.into(),
            ..Mesh::default()
        };
        let spec = ProximityWeightSpec {
            near_m: 0.,
            falloff: Falloff::Linear,
            invert: false,
            far_m: 0.005,
            exclude_hops: 2,
            facing: Facing::Opposing,
        };
        let (_, dists) = proximity_weights(&front_to_front, None, &spec).expect("front_to_front");
        for d in &dists {
            assert!((d - 0.002).abs() < 1e-5, "expected 0.002m gap, got {d}");
        }

        // Back-to-back thin shell: left wall at x=0 facing -X, right wall at x=0.002 facing +X.
        let back_left = sheet_at_x(0.0, true); // normal -X
        let back_right = sheet_at_x(0.002, false); // normal +X
        let mut bpos = back_left.positions.to_vec();
        bpos.extend_from_slice(&back_right.positions);
        let mut bidx = back_left.indices.to_vec();
        bidx.extend(back_right.indices.iter().map(|&[a, b, c]| [a + 4, b + 4, c + 4]));
        let back_to_back = Mesh {
            positions: bpos.into(),
            indices: bidx.into(),
            ..Mesh::default()
        };
        let (_, b_dists) = proximity_weights(&back_to_back, None, &spec).expect("back_to_back");
        assert!(
            b_dists.iter().all(|d| d.is_infinite()),
            "thin back-to-back shell should not trigger opposing self-proximity: {b_dists:?}"
        );

        // With Facing::Any, back-to-back shell distance is measured directly.
        let any_spec = ProximityWeightSpec {
            facing: Facing::Any,
            ..spec
        };
        let (_, any_dists) = proximity_weights(&back_to_back, None, &any_spec).expect("any");
        for d in &any_dists {
            assert!((d - 0.002).abs() < 1e-5, "expected 0.002m with Facing::Any, got {d}");
        }
    }

    #[test]
    fn dense_flat_grid_has_no_false_opposing_self_proximity() {
        let side = 10_u16;
        let pts: Vec<[f32; 3]> = (0..side)
            .flat_map(|y| (0..side).map(move |x| [f32::from(x) * 0.0005, f32::from(y) * 0.0005, 0.0]))
            .collect();
        let grid = crate::subd::cage(&pts, usize::from(side), false).expect("grid");
        let spec = ProximityWeightSpec {
            near_m: 0.,
            falloff: Falloff::Linear,
            invert: false,
            far_m: 0.01,
            exclude_hops: 2,
            facing: Facing::Opposing,
        };
        let (_, dists) = proximity_weights(&grid, None, &spec).expect("flat grid");
        assert!(dists.iter().all(|d| d.is_infinite()));
    }

    #[test]
    fn proximity_weights_applies_falloffs_invert_and_exact_far_cutoff() {
        let a = sheet_at_x(0.0, false);
        let b = sheet_at_x(0.002, true);
        let c = sheet_at_x(0.005, true);
        let base = ProximityWeightSpec {
            near_m: 0.001,
            far_m: 0.005,
            exclude_hops: 0,
            facing: Facing::Any,
            falloff: Falloff::Linear,
            invert: false,
        };
        let (w_lin, d_lin) = proximity_weights(&a, Some(&[&b]), &base).expect("linear");
        assert!((d_lin[0] - 0.002).abs() < 1e-5);
        assert!((w_lin[0] - 0.75).abs() < 1e-5);

        let (w_smooth, _) = proximity_weights(
            &a,
            Some(&[&b]),
            &ProximityWeightSpec {
                falloff: Falloff::Smoothstep,
                ..base
            },
        )
        .expect("smoothstep");
        assert!((w_smooth[0] - 0.84375).abs() < 1e-5);

        let (w_cos, _) = proximity_weights(
            &a,
            Some(&[&b]),
            &ProximityWeightSpec {
                falloff: Falloff::Cosine,
                ..base
            },
        )
        .expect("cosine");
        let expected_cos = f64::midpoint(1.0, (std::f64::consts::FRAC_PI_4).cos());
        assert!((f64::from(w_cos[0]) - expected_cos).abs() < 1e-5);

        let (w_inv, _) =
            proximity_weights(&a, Some(&[&b]), &ProximityWeightSpec { invert: true, ..base }).expect("inv");
        assert!((w_inv[0] - 0.25).abs() < 1e-5);

        // Exact f32 distance 0.005m at far_m=0.005m must clamp cleanly to 0.0 without f32 ULP dust.
        let (w_far, _) = proximity_weights(&a, Some(&[&c]), &base).expect("far cutoff");
        assert!(w_far.iter().all(|&w| w == 0.0));
    }

    #[test]
    fn concave_notch_stays_empty_under_cyclic_rotation_and_winding_reversal() {
        let probe = Mesh {
            positions: vec![[0.45, 0.35, 0.01]].into(),
            ..Mesh::default()
        };
        let spec = ProximityWeightSpec {
            near_m: 0.02,
            far_m: 0.3,
            exclude_hops: 0,
            facing: Facing::Any,
            falloff: Falloff::Linear,
            invert: false,
        };
        let mut corners = [0, 1, 2, 3, 4, 5];
        for _ in 0..2 {
            for _ in 0..6 {
                let wall = Mesh {
                    positions: vec![
                        [0., 0., 0.],
                        [0.8, 0., 0.],
                        [0.8, 0.2, 0.],
                        [0.2, 0.2, 0.],
                        [0.2, 0.8, 0.],
                        [0., 0.8, 0.],
                    ]
                    .into(),
                    indices: corners[1..]
                        .windows(2)
                        .map(|pair| [corners[0], pair[0], pair[1]])
                        .collect(),
                    polygon_sizes: Some(vec![6].into()),
                    ..Mesh::default()
                };
                let (_, dist) = proximity_weights(&probe, Some(&[&wall]), &spec).expect("simple polygon");
                assert!((dist[0] - 0.15_f32.hypot(0.01)).abs() < 1e-6, "{corners:?} {dist:?}");
                corners.rotate_left(1);
            }
            corners.reverse();
        }
    }

    #[test]
    fn opposing_requires_both_walls_to_face_the_gap_and_accepts_contact() {
        let source = sheet_at_x(0., false);
        let front = sheet_at_x(0.055, true);
        let contact = sheet_at_x(0., true);
        let spec = ProximityWeightSpec {
            near_m: 0.,
            far_m: 0.1,
            exclude_hops: 0,
            facing: Facing::Opposing,
            falloff: Falloff::Linear,
            invert: false,
        };
        let (weights, dist) = proximity_weights(&source, Some(&[&contact]), &spec).expect("contact");
        assert_eq!(dist, vec![0.; 4]);
        assert_eq!(weights, vec![1.; 4]);
        for (x, slope) in [(0.02, 1.), (-0.005, -1.)] {
            let p = Vec3::new(x, 0.025, 0.);
            let back = Mesh {
                positions: vec![
                    p.to_array(),
                    (p + Vec3::new(slope * 0.05 * 3_f32.sqrt(), 0.05, 0.)).to_array(),
                    (p - Vec3::Z * 0.1).to_array(),
                ]
                .into(),
                indices: vec![[0, 1, 2]].into(),
                ..Mesh::default()
            };
            let (_, dist) = proximity_weights(&source, Some(&[&back, &front]), &spec).expect("opposing");
            assert!((dist[0] - 0.055).abs() < 1e-6, "{dist:?}");
        }
    }
}
