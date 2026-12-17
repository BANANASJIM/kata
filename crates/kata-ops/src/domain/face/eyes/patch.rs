use std::f64::consts::TAU;

use glam::{DVec2, DVec3};

/// How a patch's vertices follow the face.
pub(super) enum Follow {
    /// Per vertex, the face vertex it takes its skin and morph deltas from; `None` is a fixed point.
    Vertex(Vec<Option<usize>>),
    /// The face vertices `ids` and, per patch vertex, linear weights over them.
    Curve { ids: Vec<usize>, weights: Vec<Vec<f64>> },
}

pub(super) struct Patch {
    pub xyz: Vec<DVec3>,
    pub triangles: Vec<[u32; 3]>,
    pub uv: Vec<DVec2>,
    pub follow: Follow,
}

impl Patch {
    pub fn thicken(&mut self, depth: f64) {
        let front: Vec<_> = self.xyz.iter().map(|p| p.as_vec3().to_array()).collect();
        let loops = kata_lib::mesh::boundary_loops(&front, &self.triangles);
        let n = index(front.len());
        let back: Vec<_> = self.xyz.iter().map(|p| *p - DVec3::Z * depth).collect();
        self.xyz.extend(back);
        self.uv.extend_from_within(..);
        let Follow::Curve { weights, .. } = &mut self.follow else {
            unreachable!("a lash follows the lid")
        };
        weights.extend_from_within(..);
        let triangles: Vec<_> = self.triangles.iter().map(|&[a, b, c]| [c + n, b + n, a + n]).collect();
        self.triangles.extend(triangles);
        for ring in loops {
            for (&a, &b) in ring.iter().zip(ring.iter().cycle().skip(1)) {
                self.triangles.extend([[b, a, a + n], [b, a + n, b + n]]);
            }
        }
    }

    pub fn flip(&mut self) {
        for triangle in &mut self.triangles {
            triangle.reverse();
        }
    }
}

fn index(i: usize) -> u32 {
    u32::try_from(i).expect("patch fits u32 indices")
}

/// Triangles between `rows` rows of `cols` points, wrapping the columns when closed.
pub(super) fn strip(rows: usize, cols: usize, closed: bool) -> Vec<[u32; 3]> {
    let width = if closed { cols } else { cols - 1 };
    let cells: Vec<(usize, usize)> = (0..rows - 1)
        .flat_map(|r| (0..width).map(move |c| (r * cols + c, r * cols + (c + 1) % cols)))
        .collect();
    let first = cells.iter().map(|&(a, b)| [index(a), index(b), index(b + cols)]);
    let second = cells.iter().map(|&(a, b)| [index(a), index(b + cols), index(a + cols)]);
    first.chain(second).collect()
}

pub(super) fn disk_points(steps: usize, rings: usize) -> impl Iterator<Item = DVec2> {
    let rim = move |i: usize| DVec2::from_angle(i as f64 * (TAU / steps as f64));
    std::iter::once(DVec2::ZERO)
        .chain((1..=rings).flat_map(move |k| (0..steps).map(move |i| rim(i) * (k as f64 / rings as f64))))
}

/// A unit disk: its center, then `rings` rings of `steps` points, with a fan and a ring strip.
pub(super) fn disk(steps: usize, rings: usize) -> (Vec<DVec2>, Vec<[u32; 3]>) {
    let points = disk_points(steps, rings).collect();
    let fan = (0..steps).map(|i| [0, index(i + 1), index((i + 1) % steps + 1)]);
    let outer = strip(rings, steps, true)
        .into_iter()
        .map(|[a, b, c]| [c + 1, b + 1, a + 1]);
    (points, fan.chain(outer).collect())
}
