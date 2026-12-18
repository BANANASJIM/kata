//! Points closer than a tolerance. Stark's contact octree fails on them, so pinned bodies are welded for
//! the solve and soft bodies are refused with the points named.
use glam::DVec3;

pub(super) fn close_pairs(points: &[DVec3], tolerance: f64) -> Vec<[usize; 2]> {
    let mut order: Vec<usize> = (0..points.len()).collect();
    order.sort_by(|&a, &b| points[a].x.total_cmp(&points[b].x));
    let mut pairs = vec![];
    for (k, &a) in order.iter().enumerate() {
        for &b in &order[k + 1..] {
            if points[b].x - points[a].x > tolerance {
                break;
            }
            if points[a].distance(points[b]) <= tolerance {
                pairs.push([a.min(b), a.max(b)]);
            }
        }
    }
    pairs
}

/// Merged points and the triangles that keep three distinct corners, with how many points were merged.
pub(super) fn merge(points: &[DVec3], triangles: &[[u32; 3]], tolerance: f64) -> (Vec<DVec3>, Vec<[u32; 3]>, usize) {
    let mut parent: Vec<usize> = (0..points.len()).collect();
    for [a, b] in close_pairs(points, tolerance) {
        let (ra, rb) = (root(&mut parent, a), root(&mut parent, b));
        parent[ra.max(rb)] = ra.min(rb);
    }
    let mut renumber = vec![u32::MAX; points.len()];
    let mut kept = vec![];
    for i in 0..points.len() {
        let r = root(&mut parent, i);
        if renumber[r] == u32::MAX {
            renumber[r] = u32::try_from(kept.len()).expect("point counts fit in u32");
            kept.push(points[r]);
        }
        renumber[i] = renumber[r];
    }
    let faces = triangles
        .iter()
        .map(|t| t.map(|i| renumber[i as usize]))
        .filter(|[a, b, c]| a != b && b != c && a != c)
        .collect();
    let merged = points.len() - kept.len();
    (kept, faces, merged)
}

const fn root(parent: &mut [usize], mut i: usize) -> usize {
    while parent[i] != i {
        parent[i] = parent[parent[i]];
        i = parent[i];
    }
    i
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn merges_close_points_and_drops_collapsed_triangles() {
        let p = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::new(1e-7, 0., 0.)];
        let (kept, faces, merged) = merge(&p, &[[0, 1, 2], [0, 3, 1]], 1e-6);
        assert_eq!((kept.len(), merged), (3, 1));
        assert_eq!(faces, vec![[0, 1, 2]]);
    }
}
