pub mod cage;
pub mod patch;
use std::collections::{BTreeMap, BTreeSet};

use glam::{DVec3, Vec3};

const DEGENERATE_QUAD_LEN: f64 = 1e-12;

/// Return `(aspect_ratio, max_corner_skew_deg)` for a quad given its four corner points in order.
#[must_use]
pub fn quad_quality(pts: [DVec3; 4]) -> (f64, f64) {
    let lens: [f64; 4] = [0, 1, 2, 3].map(|k| (pts[(k + 1) % 4] - pts[k]).length());
    let max_len = lens.iter().copied().fold(0.0_f64, f64::max);
    let min_len = lens.iter().copied().fold(f64::INFINITY, f64::min);
    let aspect = if max_len <= DEGENERATE_QUAD_LEN {
        1.0
    } else {
        max_len / min_len.max(DEGENERATE_QUAD_LEN)
    };

    let mut max_skew = 0.0_f64;
    for k in 0..4 {
        let u = pts[(k + 1) % 4] - pts[k];
        let v = pts[(k + 3) % 4] - pts[k];
        let lu = u.length();
        let lv = v.length();
        let skew = if lu <= DEGENERATE_QUAD_LEN || lv <= DEGENERATE_QUAD_LEN {
            90.0
        } else {
            let cos_theta = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0);
            (cos_theta.acos().to_degrees() - 90.0).abs()
        };
        max_skew = max_skew.max(skew);
    }
    (aspect, max_skew)
}

/// The undirected key of the edge between two vertices.
#[must_use]
pub fn edge_key<T: Ord>(a: T, b: T) -> (T, T) {
    if a <= b { (a, b) } else { (b, a) }
}

/// Why `pair_mirror_vertices_x` could not establish a unique involutive mirror pairing across `x = 0`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum MirrorPairError {
    /// Vertex `index` has no valid symmetric counterpart across `x = 0`.
    Unmatched(usize),
    /// Vertex `index` has `candidates` coincident mirror candidates that edge connectivity cannot separate.
    Ambiguous { index: usize, candidates: usize },
}

/// Pair each vertex with its mirror across `x = 0` within `tolerance`, disambiguating coincident vertices by
/// iterative neighbor propagation over `edges`.
pub fn pair_mirror_vertices_x(
    positions: &[DVec3],
    edges: &BTreeSet<(usize, usize)>,
    tolerance: f64,
) -> Result<Vec<usize>, MirrorPairError> {
    if positions.is_empty() {
        return Ok(Vec::new());
    }
    let mut order: Vec<usize> = (0..positions.len()).collect();
    order.sort_by(|&a, &b| positions[a].y.total_cmp(&positions[b].y));
    let candidates = |p: DVec3| -> Vec<usize> {
        let from = order.partition_point(|&j| positions[j].y < p.y - tolerance);
        let row = order[from..].iter().take_while(|&&j| positions[j].y <= p.y + tolerance);
        row.copied()
            .filter(|&j| positions[j].distance(p) <= tolerance)
            .collect()
    };
    let all: Vec<Vec<usize>> = (0..positions.len())
        .map(|i| candidates(DVec3::new(-positions[i].x, positions[i].y, positions[i].z)))
        .collect();
    if let Some(i) = all.iter().position(Vec::is_empty) {
        return Err(MirrorPairError::Unmatched(i));
    }
    let mut rings = vec![Vec::new(); positions.len()];
    for &(a, b) in edges {
        rings[a].push(b);
        rings[b].push(a);
    }
    let mut twins: Vec<Option<usize>> = all.iter().map(|js| (js.len() == 1).then(|| js[0])).collect();
    loop {
        let found: Vec<(usize, usize)> = (0..positions.len())
            .filter(|&i| twins[i].is_none())
            .filter_map(|i| {
                let deg = rings[i].len();
                let known = rings[i].iter().any(|&k| twins[k].is_some());
                let deg_distinguishes = all[i].iter().any(|&j| rings[j].len() != deg);
                if !known && !deg_distinguishes {
                    return None;
                }
                let fits = |&&j: &&usize| {
                    rings[j].len() == deg && rings[i].iter().filter_map(|&k| twins[k]).all(|k| rings[j].contains(&k))
                };
                let mut fitting = all[i].iter().filter(fits);
                let j = fitting.next().filter(|_| fitting.next().is_none())?;
                Some((i, *j))
            })
            .collect();
        if found.is_empty() {
            break;
        }
        for (i, j) in found {
            twins[i] = Some(j);
        }
    }
    if let Some(index) = twins.iter().position(Option::is_none) {
        return Err(MirrorPairError::Ambiguous {
            index,
            candidates: all[index].len(),
        });
    }
    let twins: Vec<usize> = twins.into_iter().flatten().collect();
    for (i, &m) in twins.iter().enumerate() {
        if twins[m] != i {
            return Err(MirrorPairError::Unmatched(i));
        }
    }
    for &(a, b) in edges {
        if !edges.contains(&edge_key(twins[a], twins[b])) {
            return Err(MirrorPairError::Unmatched(a));
        }
    }
    Ok(twins)
}

/// Replace each point by the mean of the `counted` points sharing its leader.
pub fn average_by_leader(points: &mut [Vec3], leader: &[usize], counted: impl Fn(usize) -> bool) {
    let mut sums = vec![(Vec3::ZERO, 0.0); points.len()];
    for (i, &root) in leader.iter().enumerate() {
        if counted(i) {
            sums[root].0 += points[i];
            sums[root].1 += 1.0;
        }
    }
    for (point, &root) in points.iter_mut().zip(leader) {
        if sums[root].1 > 0.0 {
            *point = sums[root].0 / sums[root].1;
        }
    }
}

/// Remembers the vertex across each edge, to pair the triangles on either side.
#[derive(Default)]
pub struct Opposites(BTreeMap<(usize, usize), usize>);

impl Opposites {
    /// Each corner `[i, j, tip]` of `face` with the tip of the triangle that already used edge `i`-`j`.
    pub fn corners(&mut self, face: [usize; 3]) -> [([usize; 3], Option<usize>); 3] {
        let mut rotated = face;
        std::array::from_fn(|_| {
            let corner = rotated;
            rotated.rotate_left(1);
            let [i, j, tip] = corner;
            (corner, self.0.insert(edge_key(i, j), tip))
        })
    }
}

/// An edge whose ends share a point besides the far corners of its faces.
#[derive(Debug, PartialEq, Eq)]
pub struct HingeFault {
    pub edge: (u32, u32),
    /// Every point both ends share.
    pub shared: Vec<u32>,
    /// How many faces the edge has.
    pub faces: usize,
}

/// Edges whose ends share a point besides the far corners of their faces.
///
/// Discrete-shell bending (Stark) takes the shared neighbours of an edge's ends as its hinge, so each edge may share
/// only its far corners, at most two. A triangle split at a middle point (an inside point with three faces) breaks
/// this on its three outer edges; a hole of three edges breaks it on its sides.
#[must_use]
pub fn hinge_faults(triangles: &[[u32; 3]]) -> Vec<HingeFault> {
    let mut neighbours: BTreeMap<u32, BTreeSet<u32>> = BTreeMap::new();
    let mut tips: BTreeMap<(u32, u32), BTreeSet<u32>> = BTreeMap::new();
    for &[a, b, c] in triangles {
        for [i, j, k] in [[a, b, c], [b, c, a], [c, a, b]] {
            neighbours.entry(i).or_default().extend([j, k]);
            tips.entry(edge_key(i, j)).or_default().insert(k);
        }
    }
    tips.into_iter()
        .filter_map(|((i, j), tips)| {
            let shared: Vec<u32> = neighbours[&i].intersection(&neighbours[&j]).copied().collect();
            let faulty = shared.len() > tips.len() || shared.len() > 2;
            faulty.then_some(HingeFault {
                edge: (i, j),
                shared,
                faces: tips.len(),
            })
        })
        .collect()
}

/// Inside points with exactly three faces around them: a triangle split at a middle point.
#[must_use]
pub fn caps(triangles: &[[u32; 3]]) -> Vec<u32> {
    let mut faces: BTreeMap<u32, usize> = BTreeMap::new();
    let mut edges: BTreeMap<(u32, u32), usize> = BTreeMap::new();
    for &[a, b, c] in triangles {
        for [i, j] in [[a, b], [b, c], [c, a]] {
            *faces.entry(i).or_default() += 1;
            *edges.entry(edge_key(i, j)).or_default() += 1;
        }
    }
    let mut open: BTreeSet<u32> = BTreeSet::new();
    for (edge, _) in edges.into_iter().filter(|(_, n)| *n != 2) {
        open.extend(<[u32; 2]>::from(edge));
    }
    faces
        .into_iter()
        .filter(|&(i, n)| n == 3 && !open.contains(&i))
        .map(|(i, _)| i)
        .collect()
}

#[cfg(test)]
mod tests {
    use glam::Vec3;

    use super::{average_by_leader, caps, hinge_faults};

    #[test]
    fn average_by_leader_leaves_uncounted_groups_finite() {
        let mut points = [
            Vec3::new(1.0, 0.0, 0.0),
            Vec3::new(3.0, 0.0, 0.0),
            Vec3::new(5.0, 2.0, 0.0),
        ];
        let leader = [0, 0, 2];
        average_by_leader(&mut points, &leader, |i| i < 2);
        assert_eq!(points[0], Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(points[1], Vec3::new(2.0, 0.0, 0.0));
        assert_eq!(points[2], Vec3::new(5.0, 2.0, 0.0));
    }

    #[test]
    fn a_split_triangle_faults_its_outer_edges_and_a_fan_does_not() {
        // A square of two triangles has no fault; split the first at a middle point 4 and its three outer edges do.
        assert_eq!(hinge_faults(&[[0, 1, 2], [0, 2, 3]]), []);
        let split = hinge_faults(&[[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 2, 3]]);
        let edges: Vec<_> = split.iter().map(|f| f.edge).collect();
        assert_eq!(edges, [(0, 1), (0, 2), (1, 2)]);
        assert_eq!((split[1].shared.as_slice(), split[1].faces), ([1, 3, 4].as_slice(), 2));
        assert_eq!(caps(&[[0, 1, 2], [0, 2, 3]]), [] as [u32; 0]);
        let closed = [[0, 1, 4], [1, 2, 4], [2, 0, 4], [0, 2, 1]];
        assert_eq!(caps(&closed), [0, 1, 2, 4]);
    }
}
