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

/// Corners that turn back or lie flat in the plane perpendicular to the sum of the corner normals.
pub(crate) fn nonconvex_corners(p: [DVec3; 4]) -> impl Iterator<Item = usize> {
    // The cross of the diagonals is half the sum of the four corner normals.
    let normal = (p[2] - p[0]).cross(p[3] - p[1]);
    (0..4).filter(move |&i| {
        let next = p[(i + 1) % 4] - p[i];
        let prev = p[(i + 3) % 4] - p[i];
        next.cross(prev).dot(normal) <= 0.0
    })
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

fn mirror_candidates_x(positions: &[DVec3], tol: f64) -> Vec<Vec<usize>> {
    let cell = tol.max(1e-9) * (1.0 + 1e-6);
    let inv_cell = 1.0 / cell;
    let origin_y = positions.iter().map(|p| p.y).fold(f64::INFINITY, f64::min);
    let origin_z = positions.iter().map(|p| p.z).fold(f64::INFINITY, f64::min);
    #[allow(clippy::cast_possible_truncation)]
    let cell_of = |p: DVec3| -> (i64, i64, i64) {
        (
            (p.x * inv_cell).floor() as i64,
            ((p.y - origin_y) * inv_cell).floor() as i64,
            ((p.z - origin_z) * inv_cell).floor() as i64,
        )
    };
    let mut grid: BTreeMap<(i64, i64, i64), Vec<usize>> = BTreeMap::new();
    for (j, &p) in positions.iter().enumerate() {
        grid.entry(cell_of(p)).or_default().push(j);
    }
    positions
        .iter()
        .map(|&pos| {
            let p = DVec3::new(-pos.x, pos.y, pos.z);
            let (cx, cy, cz) = cell_of(p);
            let mut found = Vec::new();
            for dx in -1..=1 {
                for dy in -1..=1 {
                    for dz in -1..=1 {
                        if let Some(bucket) = grid.get(&(cx + dx, cy + dy, cz + dz)) {
                            found.extend(bucket.iter().copied().filter(|&j| positions[j].distance(p) <= tol));
                        }
                    }
                }
            }
            found.sort_unstable();
            found
        })
        .collect()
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
    let all = mirror_candidates_x(positions, tolerance.max(0.0));
    if let Some(i) = all.iter().position(Vec::is_empty) {
        return Err(MirrorPairError::Unmatched(i));
    }
    let mut canon_edges = BTreeSet::new();
    let mut rings = vec![Vec::new(); positions.len()];
    for &(a, b) in edges {
        if a == b || a >= positions.len() || b >= positions.len() {
            continue;
        }
        let key = edge_key(a, b);
        if canon_edges.insert(key) {
            rings[key.0].push(key.1);
            rings[key.1].push(key.0);
        }
    }
    let mut twins: Vec<Option<usize>> = all.iter().map(|js| (js.len() == 1).then(|| js[0])).collect();
    let mut claimed: Vec<Option<usize>> = vec![None; positions.len()];
    for (i, &t) in twins.iter().enumerate() {
        if let Some(j) = t {
            claimed[j] = Some(i);
        }
    }
    loop {
        let found: Vec<(usize, usize)> = (0..positions.len())
            .filter(|&i| twins[i].is_none())
            .filter_map(|i| {
                let deg = rings[i].len();
                let avail: Vec<usize> = all[i]
                    .iter()
                    .copied()
                    .filter(|&j| twins[j].is_none_or(|t| t == i) && claimed[j].is_none_or(|k| k == i))
                    .collect();
                let fits = |&j: &usize| {
                    rings[j].len() == deg && rings[i].iter().filter_map(|&k| twins[k]).all(|k| rings[j].contains(&k))
                };
                if avail.len() == 1 && fits(&avail[0]) {
                    return Some((i, avail[0]));
                }
                let known = rings[i].iter().any(|&k| twins[k].is_some());
                let deg_distinguishes = avail.iter().any(|&j| rings[j].len() != deg);
                if !known && !deg_distinguishes {
                    return None;
                }
                let mut fitting = avail.into_iter().filter(fits);
                let j = fitting.next().filter(|_| fitting.next().is_none())?;
                Some((i, j))
            })
            .collect();
        if found.is_empty() {
            break;
        }
        for (i, j) in found {
            twins[i] = Some(j);
            claimed[j] = Some(i);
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
    for &(a, b) in &canon_edges {
        if !canon_edges.contains(&edge_key(twins[a], twins[b])) {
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
    use std::collections::BTreeSet;

    use glam::{DVec3, Vec3};

    use super::{average_by_leader, caps, edge_key, hinge_faults, pair_mirror_vertices_x};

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

    #[test]
    fn pair_mirror_vertices_x_handles_flat_xz_claimed_exclusion_and_dirty_edges() {
        // 1. Flat XZ grid (constant y = 0.0 across all 2,601 vertices) resolves via 3D spatial grid.
        let n = 51_u32;
        let nu = n as usize;
        let mut pts = Vec::with_capacity(nu * nu);
        for z in 0..n {
            for x in 0..n {
                pts.push(DVec3::new((f64::from(x) - 25.0) * 0.01, 0.0, f64::from(z) * 0.01));
            }
        }
        let mut edges = BTreeSet::new();
        for z in 0..nu {
            for x in 0..nu {
                let i = z * nu + x;
                if x + 1 < nu {
                    edges.insert(edge_key(i, i + 1));
                }
                if z + 1 < nu {
                    edges.insert(edge_key(i, i + nu));
                }
            }
        }
        let twins = pair_mirror_vertices_x(&pts, &edges, 1e-4).expect("flat xz grid");
        for z in 0..nu {
            for x in 0..nu {
                assert_eq!(twins[z * nu + x], z * nu + (nu - 1 - x));
            }
        }

        // 2. Coincident sheets where only sheet A has an external anchor; sheet B resolves by claimed-target exclusion,
        //    and self-loops / reversed directed duplicates in edges do not inflate degrees.
        let co_pts = [
            DVec3::new(0.02, 0.01, 0.0),  // 0: anchor A_L
            DVec3::new(-0.02, 0.01, 0.0), // 1: anchor A_R
            DVec3::new(0.01, 0.0, 0.0),   // 2: sheet A_L (coincident with 4)
            DVec3::new(-0.01, 0.0, 0.0),  // 3: sheet B_R (coincident with 5, reversed order!)
            DVec3::new(0.01, 0.0, 0.0),   // 4: sheet B_L (no external anchor)
            DVec3::new(-0.01, 0.0, 0.0),  // 5: sheet A_R
            DVec3::new(0.0, 0.0, 0.0),    // 6: sheet A_mid (coincident with 7)
            DVec3::new(0.0, 0.0, 0.0),    // 7: sheet B_mid (no external anchor)
        ];
        // Include both directions (2, 0) & (0, 2) and self-loop (2, 2) to verify dedup/filtering.
        let co_edges = BTreeSet::from([(0, 2), (2, 0), (2, 2), (1, 5), (2, 6), (5, 6), (4, 7), (3, 7)]);
        let co_twins = pair_mirror_vertices_x(&co_pts, &co_edges, 1e-4).expect("claimed exclusion");
        assert_eq!(co_twins, vec![1, 0, 5, 4, 3, 2, 6, 7]);
    }
}
