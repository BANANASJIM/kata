use std::collections::BTreeMap;

use glam::Vec3;

/// The undirected key of the edge between two vertices.
#[must_use]
pub fn edge_key<T: Ord>(a: T, b: T) -> (T, T) {
    if a <= b { (a, b) } else { (b, a) }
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
        *point = sums[root].0 / sums[root].1;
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
