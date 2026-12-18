//! Near and coincident points. Stark's contact octree fails on points almost on top of each other, so movable
//! soft parts with such points are refused by name, and fixed parts have their seam copies merged.
use glam::DVec3;
use rstar::{RTree, primitives::GeomWithData};
use std::collections::HashMap;

/// Each pair of distinct points within `tolerance` of each other, lower index first.
pub(super) fn close_pairs(points: &[DVec3], tolerance: f64) -> Vec<[usize; 2]> {
    let tree = RTree::bulk_load(
        points
            .iter()
            .enumerate()
            .map(|(i, p)| GeomWithData::new(p.to_array(), i))
            .collect(),
    );
    let mut pairs: Vec<[usize; 2]> = points
        .iter()
        .enumerate()
        .flat_map(|(a, p)| {
            tree.locate_within_distance(p.to_array(), tolerance * tolerance)
                .filter(move |q| q.data > a)
                .map(move |q| [a, q.data])
        })
        .collect();
    pairs.sort_unstable();
    pairs
}

pub(super) struct Welded {
    pub points: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    /// For each original point, its point in `points`.
    pub renumber: Vec<u32>,
}

/// Merges only points at exactly the same position (seam copies), so no surface moves; triangles left with a
/// repeated corner are dropped.
pub(super) fn seams(points: &[DVec3], triangles: &[[u32; 3]]) -> Welded {
    let mut first = HashMap::new();
    let mut kept = vec![];
    let renumber: Vec<u32> = points
        .iter()
        .map(|p| {
            *first.entry(p.to_array().map(f64::to_bits)).or_insert_with(|| {
                kept.push(*p);
                u32::try_from(kept.len() - 1).expect("point counts fit in u32")
            })
        })
        .collect();
    let faces = triangles
        .iter()
        .map(|t| t.map(|i| renumber[i as usize]))
        .filter(|[a, b, c]| a != b && b != c && a != c)
        .collect();
    Welded {
        points: kept,
        faces,
        renumber,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_coincident_points_merge() {
        let p = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::ZERO, DVec3::new(8e-6, 0., 0.)];
        let welded = seams(&p, &[[0, 1, 2], [3, 1, 2], [0, 3, 1], [0, 4, 1]]);
        assert_eq!(welded.points.len(), 4);
        assert_eq!(welded.faces, vec![[0, 1, 2], [0, 1, 2], [0, 3, 1]]);
        assert_eq!(close_pairs(&p, 1e-5), vec![[0, 3], [0, 4], [3, 4]]);
    }
}
