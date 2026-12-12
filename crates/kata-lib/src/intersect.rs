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
    let faces = a.0.indices();
    let disjoint = |i: u32, j: u32| {
        let other = faces[j as usize];
        i < j && faces[i as usize].iter().all(|vertex| !other.contains(vertex))
    };
    let pairs =
        a.0.bvh()
            .leaf_pairs(a.0.bvh(), BvhNode::intersects)
            .filter(|&(i, j)| disjoint(i, j));
    classify(a, a, pairs, touch)
}

fn classify(a: &Surface, b: &Surface, pairs: impl Iterator<Item = (u32, u32)>, touch: f32) -> Hits {
    let mut hits = Hits::default();
    for (i, j) in pairs {
        let (s, t) = (corners(&a.0, i), corners(&b.0, j));
        if !(edges(s).any(|edge| crosses(edge, t)) || edges(t).any(|edge| crosses(edge, s))) {
            continue;
        }
        let meet = s.iter().any(|p| t.iter().any(|q| apart_by(p, q) <= touch));
        if meet { &mut hits.touching } else { &mut hits.crossing }.push([i, j]);
    }
    hits
}

fn apart_by(p: &Point, q: &Point) -> f32 {
    (p.x - q.x).hypot(p.y - q.y).hypot(p.z - q.z)
}

fn corners(mesh: &TriMesh, face: u32) -> [Point; 3] {
    let triangle = mesh.triangle(face);
    [triangle.a, triangle.b, triangle.c].map(|p| Coord3D { x: p.x, y: p.y, z: p.z })
}

fn edges([a, b, c]: [Point; 3]) -> impl Iterator<Item = [Point; 2]> {
    [[a, b], [b, c], [c, a]].into_iter()
}

fn crosses([from, to]: [Point; 2], [a, b, c]: [Point; 3]) -> bool {
    if orient3d(a, b, c, from) * orient3d(a, b, c, to) >= 0.0 {
        return false;
    }
    let sides = [
        orient3d(from, to, a, b),
        orient3d(from, to, b, c),
        orient3d(from, to, c, a),
    ];
    sides.iter().all(|&side| side > 0.0) || sides.iter().all(|&side| side < 0.0)
}
