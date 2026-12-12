use parry3d::math::Vector;
use parry3d::partitioning::BvhNode;
use parry3d::shape::TriMesh;
use robust::{Coord3D, orient3d};

pub struct Surface(TriMesh);

type Point = Coord3D<f32>;

#[must_use]
pub fn surface(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Option<Surface> {
    triangles(positions, faces.to_vec()).ok().map(Surface)
}

pub(crate) fn triangles(positions: &[[f32; 3]], faces: Vec<[u32; 3]>) -> Result<TriMesh, String> {
    TriMesh::new(positions.iter().copied().map(Vector::from).collect(), faces)
        .map_err(|e| format!("need a surface with triangles: {e}"))
}

#[must_use]
pub fn intersecting_faces(a: &Surface, b: &Surface) -> Vec<[u32; 2]> {
    a.0.bvh()
        .leaf_pairs(b.0.bvh(), BvhNode::intersects)
        .filter(|&(i, j)| {
            let (s, t) = (corners(&a.0, i), corners(&b.0, j));
            edges(s).any(|edge| crosses(edge, t)) || edges(t).any(|edge| crosses(edge, s))
        })
        .map(Into::into)
        .collect()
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
