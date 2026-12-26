//! Interior edges of consistently wound faces and their signed opening angles.
use glam::Vec3;
use std::collections::BTreeMap;

pub struct Hinge {
    pub faces: [usize; 2],
    /// Oriented edge followed by the opposite point on each side.
    pub points: [usize; 4],
}

/// Pair exactly two opposite uses. Boundary and non-manifold edges have no unique fold.
pub fn pairs(faces: impl Iterator<Item = (usize, [usize; 3])>) -> Vec<Hinge> {
    oriented_pairs(faces).filter_map(Result::ok).collect()
}

/// As `pairs`, reporting each non-manifold or inconsistently wound edge to strict callers.
pub fn oriented_pairs(
    faces: impl Iterator<Item = (usize, [usize; 3])>,
) -> impl Iterator<Item = Result<Hinge, [usize; 2]>> {
    let mut uses = BTreeMap::new();
    for (face, mut triangle) in faces {
        for _ in 0..3 {
            let [a, b, c] = triangle;
            uses.entry((a.min(b), a.max(b)))
                .or_insert_with(Vec::new)
                .push((face, [a, b, c]));
            triangle.rotate_left(1);
        }
    }
    uses.into_iter().filter_map(|(edge, rows)| match rows.as_slice() {
        [_] => None,
        &[(first, [a, b, c]), (second, [start, end, d])] if a == end && b == start && a != b => Some(Ok(Hinge {
            faces: [first, second],
            points: [a, b, c, d],
        })),
        _ => Some(Err(edge.into())),
    })
}

/// Signed angle in radians and its four position derivatives.
#[must_use]
pub fn measure([a, b, c, d]: [Vec3; 4]) -> Option<(f32, [Vec3; 4])> {
    let edge = b - a;
    let axis = edge.try_normalize()?;
    let left = axis.cross(c - a);
    let right = (d - a).cross(axis);
    let (first, second) = (left.try_normalize()?, right.try_normalize()?);
    let angle = axis.dot(first.cross(second)).atan2(first.dot(second));
    let dc = -first / left.length();
    let dd = -second / right.length();
    let db = -(dc * edge.dot(c - a) + dd * edge.dot(d - a)) / edge.length_squared();
    Some((angle, [-db - dc - dd, db, dc, dd]))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn signed_angle_derivatives_match_a_rotated_fold() {
        let p = [Vec3::ONE, Vec3::Z, Vec3::X, Vec3::new(0.3, 1., 0.1)];
        let (_, grad) = measure(p).expect("regular fold");
        let h = 0.001;
        for i in 0..4 {
            for j in 0..3 {
                let f = |delta| {
                    let mut q = p;
                    q[i][j] += delta;
                    measure(q).expect("regular fold").0
                };
                let diff = (f(h) - f(-h)) / (2. * h);
                assert!((grad[i][j] - diff).abs() < 0.0002);
            }
        }
    }
}
