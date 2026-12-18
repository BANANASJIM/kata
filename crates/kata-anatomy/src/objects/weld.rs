//! Points closer than a tolerance. Stark's contact octree fails on them, so pinned bodies are welded for
//! the solve and soft bodies are refused with the points named.
use glam::DVec3;
use rstar::{PointDistance, RTree, primitives::GeomWithData};

/// Each pair of points within `tolerance` of each other, lower index first.
pub(super) fn close_pairs(points: &[DVec3], tolerance: f64) -> Vec<[usize; 2]> {
    let tree = RTree::bulk_load(points.iter().map(DVec3::to_array).collect());
    let mut index = std::collections::HashMap::new();
    for (i, p) in points.iter().enumerate() {
        index
            .entry(p.to_array().map(f64::to_bits))
            .or_insert_with(Vec::new)
            .push(i);
    }
    let mut pairs = vec![];
    for (a, p) in points.iter().enumerate() {
        for q in tree.locate_within_distance(p.to_array(), tolerance * tolerance) {
            pairs.extend(index[&q.map(f64::to_bits)].iter().filter(|&&b| b > a).map(|&b| [a, b]));
        }
    }
    pairs.sort_unstable();
    pairs.dedup();
    pairs
}

pub(super) struct Welded {
    pub points: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    /// For each original point, its point in `points`.
    pub renumber: Vec<u32>,
    /// The farthest any point moved, with that point and the one it joined.
    pub moved: Option<(f64, [usize; 2])>,
}

/// Each point joins the nearest kept point within `tolerance`, so no point moves farther than that and merges do
/// not chain; triangles that lose a corner are dropped.
pub(super) fn merge(points: &[DVec3], triangles: &[[u32; 3]], tolerance: f64) -> Welded {
    let mut kept: RTree<GeomWithData<[f64; 3], u32>> = RTree::new();
    let mut origin = vec![];
    let mut moved: Option<(f64, [usize; 2])> = None;
    let mut renumber = Vec::with_capacity(points.len());
    for (i, p) in points.iter().enumerate() {
        let at = p.to_array();
        if let Some(near) = kept
            .nearest_neighbor(at)
            .filter(|n| n.distance_2(&at) <= tolerance * tolerance)
        {
            let d = near.distance_2(&at).sqrt();
            if moved.is_none_or(|(m, _)| d > m) {
                moved = Some((d, [i, origin[near.data as usize]]));
            }
            renumber.push(near.data);
            continue;
        }
        let id = u32::try_from(origin.len()).expect("point counts fit in u32");
        kept.insert(GeomWithData::new(at, id));
        origin.push(i);
        renumber.push(id);
    }
    let faces = triangles
        .iter()
        .map(|t| t.map(|i| renumber[i as usize]))
        .filter(|[a, b, c]| a != b && b != c && a != c)
        .collect();
    Welded {
        points: origin.iter().map(|&i| points[i]).collect(),
        faces,
        renumber,
        moved,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_close_points_and_drops_collapsed_triangles() {
        let p = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::new(1e-7, 0., 0.)];
        let welded = merge(&p, &[[0, 1, 2], [0, 3, 1]], 1e-6);
        assert_eq!(welded.points.len(), 3);
        assert_eq!(welded.faces, vec![[0, 1, 2]]);
        assert_eq!(welded.moved.map(|(_, pair)| pair), Some([3, 0]));
        let stack: Vec<DVec3> = (0..10).map(|k| DVec3::new(0., 0., 8e-6 * f64::from(k))).collect();
        let welded = merge(&stack, &[], 1e-5);
        assert!(welded.moved.is_some_and(|(d, _)| d <= 1e-5));
        assert_eq!(welded.points.len(), 5);
        assert_eq!(close_pairs(&p, 1e-6), vec![[0, 3]]);
    }
}
