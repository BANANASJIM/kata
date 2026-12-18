use parry3d::math::Vector;
use parry3d::partitioning::BvhNode;
use parry3d::shape::TriMesh;
use robust::{Coord3D, orient3d};
use serde::Serialize;

pub struct Surface(TriMesh);

type Point = Coord3D<f32>;

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Hits {
    pub crossing: Vec<[u32; 2]>,
    pub touching: Vec<[u32; 2]>,
}

#[must_use]
pub fn surface(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Option<Surface> {
    triangles(positions, faces.to_vec()).ok().map(Surface)
}

pub(crate) fn triangles(positions: &[[f32; 3]], faces: Vec<[u32; 3]>) -> Result<TriMesh, String> {
    TriMesh::new(positions.iter().copied().map(Vector::from).collect(), faces)
        .map_err(|e| format!("need a surface with triangles: {e}"))
}

#[must_use]
pub fn intersecting_faces(a: &Surface, b: &Surface, touch: f32) -> Hits {
    classify(a, b, a.0.bvh().leaf_pairs(b.0.bvh(), BvhNode::intersects), touch)
}

#[must_use]
pub fn self_intersecting_faces(a: &Surface, touch: f32) -> Hits {
    let pairs =
        a.0.bvh()
            .leaf_pairs(a.0.bvh(), BvhNode::intersects)
            .filter(|&(i, j)| i < j);
    classify(a, a, pairs, touch)
}

fn classify(a: &Surface, b: &Surface, pairs: impl Iterator<Item = (u32, u32)>, touch: f32) -> Hits {
    let mut hits = Hits::default();
    for (i, j) in pairs {
        let (s, t) = (corners(&a.0, i), corners(&b.0, j));
        if !(edges(s).any(|edge| crosses(edge, t)) || edges(t).any(|edge| crosses(edge, s))) {
            continue;
        }
        let shallow = depth(s, t).min(depth(t, s)) <= f64::from(touch);
        if shallow {
            &mut hits.touching
        } else {
            &mut hits.crossing
        }
        .push([i, j]);
    }
    hits
}

fn depth(probe: [Point; 3], [a, b, c]: [Point; 3]) -> f64 {
    let along = |from: Point, to: Point| [to.x - from.x, to.y - from.y, to.z - from.z].map(f64::from);
    let (side, other) = (along(a, b), along(a, c));
    let area = [
        side[1].mul_add(other[2], -side[2] * other[1]),
        side[2].mul_add(other[0], -side[0] * other[2]),
        side[0].mul_add(other[1], -side[1] * other[0]),
    ]
    .iter()
    .map(|x| x * x)
    .sum::<f64>()
    .sqrt();
    if area <= f64::MIN_POSITIVE {
        return f64::INFINITY;
    }
    let heights = probe.map(|point| orient3d(a, b, c, point) / area);
    let above = heights.iter().copied().fold(0.0, f64::max);
    let below = heights.iter().copied().fold(0.0, f64::min);
    above.min(-below)
}

fn corners(mesh: &TriMesh, face: u32) -> [Point; 3] {
    let triangle = mesh.triangle(face);
    [triangle.a, triangle.b, triangle.c].map(|p| Coord3D { x: p.x, y: p.y, z: p.z })
}

fn edges([a, b, c]: [Point; 3]) -> impl Iterator<Item = [Point; 2]> {
    [[a, b], [b, c], [c, a]].into_iter()
}

fn crosses([from, to]: [Point; 2], triangle: [Point; 3]) -> bool {
    let Sides { edges, ends } = sides(from, to, triangle);
    ends[0] * ends[1] < 0.0 && (edges.iter().all(|&side| side > 0.0) || edges.iter().all(|&side| side < 0.0))
}

/// Exact orientations of the line through `from` and `to` against a triangle.
pub(crate) struct Sides {
    /// Signed volumes against the edges opposite each corner: all of one sign when the line passes inside the
    /// triangle, and in proportion to the corners' barycentric weights.
    pub edges: [f64; 3],
    /// Signed volumes of `from` and `to` against the triangle's plane.
    pub ends: [f64; 2],
}

pub(crate) fn sides<T: Into<f64> + Copy>(from: Coord3D<T>, to: Coord3D<T>, [a, b, c]: [Coord3D<T>; 3]) -> Sides {
    Sides {
        edges: [
            orient3d(from, to, b, c),
            orient3d(from, to, c, a),
            orient3d(from, to, a, b),
        ],
        ends: [orient3d(a, b, c, from), orient3d(a, b, c, to)],
    }
}

impl Surface {
    /// Candidate face pairs within a common motion envelope. Omit the other
    /// surface for self-contact (return each unordered pair just once).
    pub fn nearby<'a>(&'a self, other: Option<&'a Self>, radius: f32) -> impl Iterator<Item = (u32, u32)> + 'a {
        let bvh = self.0.bvh();
        bvh.leaf_pairs(other.map_or(bvh, |s| s.0.bvh()), move |a, b| {
            let (a, b) = (a.aabb(), b.aabb());
            (a.mins - b.maxs).max(b.mins - a.maxs).max_element() <= radius
        })
        .filter(move |&(i, j)| other.is_some() || i < j)
    }
}
