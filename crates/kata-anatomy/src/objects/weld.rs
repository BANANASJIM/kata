//! Near and coincident points. Stark's contact octree fails on points almost on top of each other, so movable
//! soft parts with such points are refused by name, and fixed parts have their seam copies merged.
use glam::DVec3;
use kata_lib::distance;
use rstar::{RTree, primitives::GeomWithData};
use std::collections::HashMap;

/// How many pairs of distinct points lie within `tolerance` of each other, and the smallest such pair (lower
/// index first), without storing the pairs.
pub(super) fn close_pairs(points: &[DVec3], tolerance: f64) -> (usize, Option<[usize; 2]>) {
    let tree = RTree::bulk_load(
        points
            .iter()
            .enumerate()
            .map(|(i, p)| GeomWithData::new(p.to_array(), i))
            .collect(),
    );
    let mut count = 0;
    let mut first: Option<[usize; 2]> = None;
    for (a, p) in points.iter().enumerate() {
        for q in tree.locate_within_distance(p.to_array(), tolerance * tolerance) {
            if q.data > a {
                count += 1;
                let pair = [a, q.data];
                if first.is_none_or(|f| pair < f) {
                    first = Some(pair);
                }
            }
        }
    }
    (count, first)
}

pub(super) struct Welded {
    /// The points the kept faces use, seam copies merged.
    pub points: Vec<DVec3>,
    pub faces: Vec<[u32; 3]>,
    /// For each original point, its point in `points`; `None` when no kept face uses it.
    pub renumber: Vec<Option<u32>>,
    /// For each kept face, its index among the original triangles.
    pub face_ids: Vec<u32>,
}

/// Bits that compare positions exactly, except that -0.0 and +0.0 are the same coordinate.
fn exact_key(v: f64) -> u64 {
    if v == 0. { 0_f64.to_bits() } else { v.to_bits() }
}

/// Merges only points at exactly the same position (seam copies), so no surface moves. Triangles left with a
/// repeated corner or no area are dropped, and so are the points only they used.
pub(super) fn seams(points: &[DVec3], triangles: &[[u32; 3]]) -> Welded {
    let mut first = HashMap::new();
    let mut merged = vec![];
    let joined: Vec<usize> = points
        .iter()
        .map(|p| {
            *first.entry(p.to_array().map(exact_key)).or_insert_with(|| {
                merged.push(*p);
                merged.len() - 1
            })
        })
        .collect();
    let (face_ids, kept): (Vec<u32>, Vec<[usize; 3]>) = triangles
        .iter()
        .zip(0_u32..)
        .map(|(t, id)| (id, t.map(|i| joined[i as usize])))
        .filter(|&(_, [a, b, c])| distance::triangle_area(merged[a], merged[b], merged[c]) > 0.)
        .unzip();
    let mut compact = vec![None; merged.len()];
    let mut used = vec![];
    for &corner in kept.iter().flatten() {
        compact[corner].get_or_insert_with(|| {
            used.push(merged[corner]);
            u32::try_from(used.len() - 1).expect("point counts fit in u32")
        });
    }
    Welded {
        points: used,
        faces: kept
            .iter()
            .map(|t| t.map(|i| compact[i].expect("kept faces use kept points")))
            .collect(),
        renumber: joined.iter().map(|&m| compact[m]).collect(),
        face_ids,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn only_coincident_points_merge() {
        let p = [
            DVec3::ZERO,
            DVec3::X,
            DVec3::Y,
            DVec3::new(-0., 0., -0.),
            DVec3::new(8e-6, 0., 0.),
            DVec3::new(2., 0., 0.),
        ];
        let welded = seams(&p, &[[0, 1, 2], [3, 1, 2], [0, 3, 1], [0, 4, 2], [0, 1, 5]]);
        assert_eq!(welded.points.len(), 4);
        assert_eq!(welded.faces, vec![[0, 1, 2], [0, 1, 2], [0, 3, 2]]);
        assert_eq!(welded.face_ids, vec![0, 1, 3]);
        let used = [Some(0), Some(1), Some(2), Some(0), Some(3), None];
        assert_eq!(welded.renumber, used);
        assert_eq!(close_pairs(&p, 1e-5), (3, Some([0, 3])));
    }
}
