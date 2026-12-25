//! The smooth shape a low-poly surface stands for.
//!
//! Point-normal triangles (Vlachos et al., "Curved PN Triangles", 2001) put the points in place, but their patches
//! meet at angles that show as ripples. The directions therefore come from the interpolated corner normals: every small
//! face is turned to its normal and a screened Poisson solve stitches them back, which keeps the slow part of the
//! positions and the fast part of the normals (Nehab et al., "Efficiently Combining Positions and Normals for Precise
//! 3D Geometry", 2005; Yu et al., "Mesh Editing with Poisson-Based Gradient Field Manipulation", 2004).
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::many_single_char_names
)]
use std::collections::HashMap;

use glam::{DQuat, DVec3};

use crate::mesh::position_remap;

/// Parts each edge is split into.
pub const SPLITS: usize = 4;
/// Area, in faces of the input, beyond which the positions outweigh the normals. Larger ones round more and move
/// corners further.
const HOLD: f64 = 0.25;
const ITERATIONS: usize = 1000;
/// Square of the residual at which the solve stops, relative to its start.
const SOLVED: f64 = 1e-12;
/// Keeps the weight of an obtuse corner positive.
const LEAST_COTANGENT: f64 = 1e-3;

/// `SPLITS * SPLITS` triangles for each input triangle, in its order and winding.
pub struct Rounded {
    pub positions: Vec<[f32; 3]>,
    pub triangles: Vec<[u32; 3]>,
}

/// Place of a small point in its triangle, counted in parts of an edge from each corner. They sum to `SPLITS`.
type Place = [usize; 3];

fn places() -> Vec<Place> {
    (0..=SPLITS)
        .flat_map(|i| (0..=SPLITS - i).map(move |j| [i, j, SPLITS - i - j]))
        .collect()
}

fn small_triangles(places: &[Place]) -> Vec<[usize; 3]> {
    let at = |i, j| {
        places
            .iter()
            .position(|&p| p == [i, j, SPLITS - i - j])
            .expect("a place of the grid")
    };
    let mut triangles = Vec::new();
    for i in 0..SPLITS {
        for j in 0..SPLITS - i {
            triangles.push([at(i, j), at(i + 1, j), at(i, j + 1)]);
            if i + j + 1 < SPLITS {
                triangles.push([at(i + 1, j), at(i + 1, j + 1), at(i, j + 1)]);
            }
        }
    }
    triangles
}

/// The cubic patch over one triangle.
fn patch(p: [DVec3; 3], n: [DVec3; 3], w: [f64; 3]) -> DVec3 {
    let edge = |i: usize, j: usize| (p[i] * 2. + p[j] - n[i] * (p[j] - p[i]).dot(n[i])) / 3.;
    let mut point = DVec3::ZERO;
    let mut rim = DVec3::ZERO;
    for i in 0..3 {
        point += p[i] * w[i].powi(3);
        for j in [(i + 1) % 3, (i + 2) % 3] {
            let control = edge(i, j);
            rim += control / 6.;
            point += control * (3. * w[i] * w[i] * w[j]);
        }
    }
    let middle = rim + (rim - (p[0] + p[1] + p[2]) / 3.) / 2.;
    point + middle * (6. * w[0] * w[1] * w[2])
}

struct Stitch {
    diagonal: Vec<f64>,
    edges: Vec<(usize, usize, f64)>,
    goal: Vec<DVec3>,
}

impl Stitch {
    fn new(points: &[DVec3], faces: &[([usize; 3], DVec3, f64)]) -> Self {
        let mut stitch = Self {
            diagonal: vec![0.; points.len()],
            edges: Vec::new(),
            goal: vec![DVec3::ZERO; points.len()],
        };
        for &(t, normal, hold) in faces {
            let p = t.map(|i| points[i]);
            let across = (p[1] - p[0]).cross(p[2] - p[0]);
            let double_area = across.length();
            let Some(flat) = across.try_normalize() else { continue };
            let turn = DQuat::from_rotation_arc(flat, normal);
            for k in 0..3 {
                let (i, j, o) = (t[k], t[(k + 1) % 3], p[(k + 2) % 3]);
                let cotangent = (points[i] - o).dot(points[j] - o) / double_area;
                let weight = cotangent.max(LEAST_COTANGENT) / 2.;
                let edge = turn * (points[i] - points[j]) * weight;
                stitch.goal[i] += edge;
                stitch.goal[j] -= edge;
                stitch.diagonal[i] += weight;
                stitch.diagonal[j] += weight;
                stitch.edges.push((i, j, weight));
                let mass = double_area / 6. / hold;
                stitch.diagonal[i] += mass;
                stitch.goal[i] += points[i] * mass;
            }
        }
        // A point of faces without area alone keeps its place.
        for ((d, goal), &p) in stitch.diagonal.iter_mut().zip(&mut stitch.goal).zip(points) {
            if *d == 0. {
                (*d, *goal) = (1., p);
            }
        }
        stitch
    }

    fn apply(&self, x: &[DVec3]) -> Vec<DVec3> {
        let mut y: Vec<_> = x.iter().zip(&self.diagonal).map(|(&v, &d)| v * d).collect();
        for &(i, j, w) in &self.edges {
            y[i] -= x[j] * w;
            y[j] -= x[i] * w;
        }
        y
    }

    /// Conjugate gradients, each axis on its own.
    fn solve(&self, mut x: Vec<DVec3>) -> Vec<DVec3> {
        let dot = |a: &[DVec3], b: &[DVec3]| a.iter().zip(b).map(|(&p, &q)| p * q).sum::<DVec3>();
        let ratio =
            |a: DVec3, b: DVec3| DVec3::from_array(std::array::from_fn(|k| if b[k] > 0. { a[k] / b[k] } else { 0. }));
        let scaled = |r: &[DVec3]| -> Vec<DVec3> { r.iter().zip(&self.diagonal).map(|(&v, &d)| v / d).collect() };
        let mut r: Vec<_> = self.goal.iter().zip(self.apply(&x)).map(|(&b, y)| b - y).collect();
        let mut z = scaled(&r);
        let mut way = z.clone();
        let mut size = dot(&r, &z);
        let start = dot(&r, &r).element_sum();
        for _ in 0..ITERATIONS {
            if dot(&r, &r).element_sum() <= SOLVED * start {
                break;
            }
            let y = self.apply(&way);
            let length = ratio(size, dot(&way, &y));
            for i in 0..x.len() {
                x[i] += way[i] * length;
                r[i] -= y[i] * length;
            }
            z = scaled(&r);
            let next = dot(&r, &z);
            let keep = ratio(next, size);
            for (w, &v) in way.iter_mut().zip(&z) {
                *w = v + *w * keep;
            }
            size = next;
        }
        x
    }
}

/// Round `triangles` to their corner `normals`, one for each corner of each triangle. Points in one place are one point;
/// corners there with different normals make a sharp edge.
#[must_use]
pub fn round(positions: &[[f32; 3]], triangles: &[[u32; 3]], normals: &[[[f32; 3]; 3]]) -> Rounded {
    let first = position_remap(positions);
    let places = places();
    let small = small_triangles(&places);
    let mut points: Vec<(DVec3, f64)> = Vec::new();
    let mut shared: HashMap<(u32, u32, usize), usize> = HashMap::new();
    let mut faces = Vec::with_capacity(triangles.len() * small.len());
    let mut areas = vec![(0., 0.); positions.len()];
    let corners = |t: &[u32; 3]| t.map(|i| glam::Vec3::from(positions[i as usize]).as_dvec3());
    let area = |p: [DVec3; 3]| (p[1] - p[0]).cross(p[2] - p[0]).length() / 2.;
    for t in triangles {
        for &i in t {
            let (sum, count) = &mut areas[first[i as usize] as usize];
            *sum += area(corners(t));
            *count += 1.;
        }
    }
    for (t, n) in triangles.iter().zip(normals) {
        let ids = t.map(|i| first[i as usize]);
        let (p, n) = (
            corners(t),
            n.map(|v| glam::Vec3::from(v).as_dvec3().normalize_or_zero()),
        );
        let hold = ids
            .iter()
            .map(|&i| areas[i as usize])
            .map(|(s, c)| s / c / 3.)
            .sum::<f64>()
            * HOLD;
        let rows: Vec<_> = places
            .iter()
            .map(|place| {
                let w = place.map(|k| k as f64 / SPLITS as f64);
                // A point on an edge or corner is shared with the faces around it.
                let on: Vec<_> = (0..3).filter(|&k| place[k] > 0).collect();
                let row = if on.len() == 3 {
                    points.len()
                } else {
                    let lo = *on.iter().min_by_key(|&&k| ids[k]).expect("a corner");
                    let hi = *on.iter().max_by_key(|&&k| ids[k]).expect("a corner");
                    *shared.entry((ids[lo], ids[hi], place[lo])).or_insert(points.len())
                };
                if row == points.len() {
                    points.push((DVec3::ZERO, 0.));
                }
                points[row].0 += patch(p, n, w);
                points[row].1 += 1.;
                (row, n[0] * w[0] + n[1] * w[1] + n[2] * w[2])
            })
            .collect();
        let flat = (p[1] - p[0]).cross(p[2] - p[0]).normalize_or_zero();
        for s in &small {
            let normal = s
                .iter()
                .map(|&k| rows[k].1)
                .sum::<DVec3>()
                .try_normalize()
                .unwrap_or(flat);
            faces.push((s.map(|k| rows[k].0), normal, hold.max(f64::MIN_POSITIVE)));
        }
    }
    let points: Vec<_> = points.into_iter().map(|(sum, count)| sum / count).collect();
    let solved = Stitch::new(&points, &faces).solve(points);
    Rounded {
        positions: solved.iter().map(|p| p.as_vec3().to_array()).collect(),
        triangles: faces.iter().map(|(t, ..)| t.map(|i| i as u32)).collect(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    type Shaded = (Vec<[f32; 3]>, Vec<[u32; 3]>, Vec<[[f32; 3]; 3]>);

    /// A tube of `sides` flat faces around z, with the normals of the round one.
    fn tube(sides: usize, radius: f32) -> Shaded {
        let turn = |i: usize| (i as f32 / sides as f32 * std::f32::consts::TAU).sin_cos();
        let positions: Vec<_> = (0..3 * sides)
            .map(|i| {
                let (s, c) = turn(i % sides);
                [c * radius, s * radius, (i / sides) as f32 * radius]
            })
            .collect();
        let id = |ring: usize, i: usize| (ring * sides + i % sides) as u32;
        let triangles: Vec<_> = (0..2)
            .flat_map(|ring| (0..sides).map(move |i| (ring, i)))
            .flat_map(|(r, i)| {
                [
                    [id(r, i), id(r, i + 1), id(r + 1, i + 1)],
                    [id(r, i), id(r + 1, i + 1), id(r + 1, i)],
                ]
            })
            .collect();
        let normal = |i: u32| {
            let (s, c) = turn(i as usize % sides);
            [c, s, 0.]
        };
        let normals = triangles.iter().map(|t| t.map(normal)).collect();
        (positions, triangles, normals)
    }

    #[test]
    fn a_coarse_tube_becomes_round() {
        let (positions, triangles, normals) = tube(12, 0.03);
        let rounded = round(&positions, &triangles, &normals);
        assert_eq!(rounded.triangles.len(), triangles.len() * SPLITS * SPLITS);
        let sagitta = 0.03 * (1. - (std::f32::consts::PI / 12.).cos());
        for p in rounded.positions {
            assert!((p[0].hypot(p[1]) - 0.03).abs() < 0.1 * sagitta, "{p:?}");
        }
    }

    #[test]
    fn a_flat_sheet_and_a_marked_edge_stay_as_they_are() {
        // Two faces at a right angle, each with its own normals.
        let positions = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]];
        let triangles = [[0, 1, 2], [0, 3, 1]];
        let normals = [[[0., 0., 1.]; 3], [[0., 1., 0.]; 3]];
        let rounded = round(&positions, &triangles, &normals);
        for p in &rounded.positions {
            assert!(p[1].abs() < 1e-5 || p[2].abs() < 1e-5, "{p:?}");
        }
        for corner in positions {
            let near = |p: &[f32; 3]| glam::Vec3::from(*p).distance(corner.into()) < 1e-5;
            assert!(rounded.positions.iter().any(near), "{corner:?}");
        }
    }
}
