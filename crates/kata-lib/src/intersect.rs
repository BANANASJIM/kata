use parry3d::bounding_volume::BoundingVolume;
use parry3d::math::Vector;
use parry3d::partitioning::BvhNode;
use parry3d::shape::TriMesh;
use rayon::prelude::*;
use robust::{Coord3D, orient3d};
use serde::Serialize;

pub struct Surface(TriMesh);

type Point = Coord3D<f32>;

#[derive(Debug, Default, PartialEq, Eq, Serialize)]
pub struct Hits {
    pub crossing: Vec<[u32; 2]>,
    pub touching: Vec<[u32; 2]>,
}

#[derive(Debug, Default, PartialEq, Serialize)]
pub struct DetailedHits {
    pub crossing: Vec<[u32; 2]>,
    pub touching: Vec<[u32; 2]>,
    pub crossing_depths_m: Vec<f64>,
    pub touching_depths_m: Vec<f64>,
    pub max_penetration_m: f64,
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

#[must_use]
pub fn intersecting_faces_detailed(a: &Surface, b: &Surface, touch: f32) -> DetailedHits {
    classify_detailed(a, b, a.0.bvh().leaf_pairs(b.0.bvh(), BvhNode::intersects), touch)
}

#[must_use]
pub fn self_intersecting_faces_detailed(a: &Surface, touch: f32) -> DetailedHits {
    let pairs =
        a.0.bvh()
            .leaf_pairs(a.0.bvh(), BvhNode::intersects)
            .filter(|&(i, j)| i < j);
    classify_detailed(a, a, pairs, touch)
}

pub type MeshSlices<'a> = (&'a [[f32; 3]], &'a [[u32; 3]]);

fn build_pair_surfaces(meshes: &[MeshSlices<'_>], pairs: &[(usize, usize)]) -> Vec<Option<Surface>> {
    let mut needed = vec![false; meshes.len()];
    for &(i, j) in pairs {
        if i < meshes.len() {
            needed[i] = true;
        }
        if j < meshes.len() {
            needed[j] = true;
        }
    }
    meshes
        .par_iter()
        .enumerate()
        .map(|(idx, &(positions, faces))| needed[idx].then(|| surface(positions, faces)).flatten())
        .collect()
}

/// Evaluate intersecting triangle pairs across a batch of meshes.
///
/// Builds each referenced `Parry3D` BVH once, pre-culls disjoint pairs by AABB, and evaluates overlapping
/// pairs in parallel. Returns `(i, j, hits)` in the order of `pairs`, omitting pairs with no hits.
#[must_use]
pub fn intersecting_pairs(
    meshes: &[MeshSlices<'_>],
    pairs: &[(usize, usize)],
    touch: f32,
) -> Vec<(usize, usize, Hits)> {
    let surfaces = build_pair_surfaces(meshes, pairs);
    pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let a = surfaces.get(i)?.as_ref()?;
            let hits = if i == j {
                self_intersecting_faces(a, touch)
            } else {
                let b = surfaces.get(j)?.as_ref()?;
                if !a.0.local_aabb().intersects(&b.0.local_aabb()) {
                    return None;
                }
                intersecting_faces(a, b, touch)
            };
            if hits.crossing.is_empty() && hits.touching.is_empty() {
                None
            } else {
                Some((i, j, hits))
            }
        })
        .collect()
}

/// Evaluate intersecting triangle pairs with per-hit penetration depths across a batch of meshes.
#[must_use]
pub fn intersecting_pairs_detailed(
    meshes: &[MeshSlices<'_>],
    pairs: &[(usize, usize)],
    touch: f32,
) -> Vec<(usize, usize, DetailedHits)> {
    let surfaces = build_pair_surfaces(meshes, pairs);
    pairs
        .par_iter()
        .filter_map(|&(i, j)| {
            let a = surfaces.get(i)?.as_ref()?;
            let hits = if i == j {
                self_intersecting_faces_detailed(a, touch)
            } else {
                let b = surfaces.get(j)?.as_ref()?;
                if !a.0.local_aabb().intersects(&b.0.local_aabb()) {
                    return None;
                }
                intersecting_faces_detailed(a, b, touch)
            };
            if hits.crossing.is_empty() && hits.touching.is_empty() {
                None
            } else {
                Some((i, j, hits))
            }
        })
        .collect()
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

fn classify_detailed(a: &Surface, b: &Surface, pairs: impl Iterator<Item = (u32, u32)>, touch: f32) -> DetailedHits {
    let mut hits = DetailedHits::default();
    let touch_f64 = f64::from(touch);
    for (i, j) in pairs {
        let (s, t) = (corners(&a.0, i), corners(&b.0, j));
        if !(edges(s).any(|edge| crosses(edge, t)) || edges(t).any(|edge| crosses(edge, s))) {
            continue;
        }
        let penetration = depth(s, t).min(depth(t, s));
        let finite_depth = if penetration.is_finite() { penetration } else { 0.0 };
        hits.max_penetration_m = hits.max_penetration_m.max(finite_depth);
        if penetration <= touch_f64 {
            hits.touching.push([i, j]);
            hits.touching_depths_m.push(finite_depth);
        } else {
            hits.crossing.push([i, j]);
            hits.crossing_depths_m.push(finite_depth);
        }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn intersecting_pairs_matches_single_pair_queries() {
        let a_pos = [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0]];
        let a_tri = [[0, 1, 2]];
        let b_pos = [[0.0, 0.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]];
        let b_tri = [[0, 1, 2]];
        let far_pos = [[10.0, 10.0, 10.0], [11.0, 10.0, 10.0], [10.0, 11.0, 10.0]];
        let far_tri = [[0, 1, 2]];
        let self_pos = [
            [-1.0, 0.0, -1.0],
            [1.0, 0.0, -1.0],
            [0.0, 0.0, 1.0],
            [-0.5, -0.001, -0.2],
            [0.5, 0.001, -0.2],
            [0.0, 0.001, 0.3],
        ];
        let self_tri = [[0, 1, 2], [3, 4, 5]];
        let empty_pos: [[f32; 3]; 0] = [];
        let empty_tri: [[u32; 3]; 0] = [];

        let meshes: Vec<MeshSlices<'_>> = vec![
            (&a_pos, &a_tri),
            (&b_pos, &b_tri),
            (&far_pos, &far_tri),
            (&self_pos, &self_tri),
            (&empty_pos, &empty_tri),
        ];
        let pairs = [(0, 1), (0, 2), (1, 2), (3, 3), (0, 4), (4, 4)];
        let touch = 0.002;
        let batch = intersecting_pairs(&meshes, &pairs, touch);

        let sa = surface(&a_pos, &a_tri).expect("a");
        let sb = surface(&b_pos, &b_tri).expect("b");
        let ss = surface(&self_pos, &self_tri).expect("self");

        assert_eq!(
            batch,
            vec![
                (0, 1, intersecting_faces(&sa, &sb, touch)),
                (3, 3, self_intersecting_faces(&ss, touch)),
            ]
        );
        assert_eq!(batch[0].2.crossing, vec![[0, 0]]);
        assert_eq!(batch[0].2.touching, Vec::<[u32; 2]>::new());
        assert_eq!(batch[1].2.crossing, Vec::<[u32; 2]>::new());
        assert_eq!(batch[1].2.touching, vec![[0, 1]]);

        let detailed = intersecting_pairs_detailed(&meshes, &pairs, touch);
        assert_eq!(detailed.len(), 2);
        assert_eq!(detailed[0].0, 0);
        assert_eq!(detailed[0].1, 1);
        assert_eq!(detailed[0].2.crossing, vec![[0, 0]]);
        assert_eq!(detailed[0].2.crossing_depths_m.len(), 1);
        assert!(detailed[0].2.crossing_depths_m[0] > f64::from(touch));
        assert!((detailed[0].2.max_penetration_m - detailed[0].2.crossing_depths_m[0]).abs() < 1e-12);
        assert_eq!(detailed[1].0, 3);
        assert_eq!(detailed[1].1, 3);
        assert_eq!(detailed[1].2.touching, vec![[0, 1]]);
        assert_eq!(detailed[1].2.touching_depths_m.len(), 1);
        assert!(detailed[1].2.touching_depths_m[0] > 0.0);
        assert!(detailed[1].2.touching_depths_m[0] <= f64::from(touch));
        assert!((detailed[1].2.max_penetration_m - detailed[1].2.touching_depths_m[0]).abs() < 1e-12);
    }
}
