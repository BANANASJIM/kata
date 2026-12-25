//! An all-quad floor across a closed ring of points.
#![allow(clippy::cast_precision_loss)]
use glam::Vec3;

use super::super::patch;

/// How much a side that runs along a world axis counts against a radian of turn. It decides on round rings, where no
/// four points turn more than others.
const AXIS_WEIGHT: f32 = 0.1;
/// How much one more edge on two sides than on the others counts against it, so that the grid stays square.
const SKEW_WEIGHT: f32 = 0.5;
/// Part of the ring's length by which two sides may differ and still mirror each other.
const MIRROR_TOLERANCE: f32 = 1e-3;

pub struct Floor {
    /// Rows of each quad: the ring in its own order, then the inner points. Each runs along the ring in that order.
    pub quads: Vec<[usize; 4]>,
    /// The share of every ring point in each inner point.
    pub weights: Vec<Vec<f32>>,
}

/// The sums `c` for which swapping point `i` with point `c - i` mirrors the ring.
fn mirrors(ring: &[Vec3]) -> Vec<usize> {
    let n = ring.len();
    let chord = |i: usize, j: usize| ring[i % n].distance(ring[j % n]);
    let tolerance = MIRROR_TOLERANCE * (0..n).map(|i| chord(i, i + 1)).sum::<f32>();
    let alike = |c: usize| {
        let image = |i: usize| (c + n - i % n) % n;
        (0..n).all(|i| {
            [1, 2, n / 2]
                .iter()
                .all(|&far| (chord(i, i + far) - chord(image(i), image(i + far))).abs() <= tolerance)
        })
    };
    (0..n).filter(|&c| alike(c)).collect()
}

/// Four corners of a grid across the ring. They mirror each other if the ring does, and lie where it turns most.
fn corners(ring: &[Vec3]) -> [usize; 4] {
    let n = ring.len();
    let half = n / 2;
    let mirrors = mirrors(ring);
    let along = |i: usize, j: usize| (ring[j % n] - ring[i % n]).normalize_or_zero();
    let turn = |i: usize| along(i + n - 1, i).dot(along(i, i + 1)).clamp(-1., 1.).acos();
    let score = |corners: &[usize; 4], skew: usize| {
        let mirrored = |c: &&usize| corners.iter().all(|&i| corners.contains(&((*c + n - i) % n)));
        let sides = (0..4).map(|k| along(corners[k], corners[(k + 1) % 4]).abs().max_element());
        let turns: f32 = corners.iter().map(|&i| turn(i)).sum();
        (
            mirrors.iter().filter(mirrored).count(),
            SKEW_WEIGHT.mul_add(-(skew as f32), AXIS_WEIGHT.mul_add(sides.sum(), turns)),
        )
    };
    let middle = half.div_ceil(2);
    let (mut best, mut most) = ([0; 4], (0, f32::NEG_INFINITY));
    for side in [middle, middle - 1, middle + 1] {
        if side == 0 || side >= half {
            continue;
        }
        for first in 0..half {
            let four = [first, first + side, first + half, (first + half + side) % n];
            let found = score(&four, side.abs_diff(half - side));
            if found.0 > most.0 || (found.0 == most.0 && found.1 > most.1) {
                (best, most) = (four, found);
            }
        }
    }
    best
}

pub fn floor(ring: &[Vec3]) -> Result<Floor, String> {
    let n = ring.len();
    if !n.is_multiple_of(2) || n < 4 {
        return Err(format!(
            "an all-quad floor needs an even number of points, 4 or more, around the opening, not {n}; give it one \
             more with ring_insert across it, or resample it"
        ));
    }
    let [first, second, third, _] = corners(ring);
    let sides = [second - first, third - second];
    let (count, mut quads) = patch::pattern(&[sides[0], sides[1], sides[0], sides[1]])?;
    let shares = patch::harmonic_shares(count, n, &quads);
    for row in quads.iter_mut().flatten().filter(|row| **row < n) {
        *row = (*row + first) % n;
    }
    let weights = shares
        .into_iter()
        .map(|mut row| {
            row.rotate_right(first);
            row
        })
        .collect();
    Ok(Floor { quads, weights })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A box with rounded corners that is alike on both sides of x = 0, with a point on that plane.
    fn rounded_box(n: usize, first: usize) -> Vec<Vec3> {
        (0..n)
            .map(|i| {
                let turn = (((i + first) % n) as f32) * std::f32::consts::TAU / n as f32;
                let blunt = |v: f32| {
                    if v.abs() < 1e-5 {
                        0.
                    } else {
                        v.signum() * v.abs().powf(0.6)
                    }
                };
                Vec3::new(
                    1.4 * blunt(turn.sin()),
                    0.2_f32.mul_add(turn.cos(), blunt(turn.cos())),
                    0.,
                )
            })
            .collect()
    }

    #[test]
    fn a_mirrored_ring_gets_a_mirrored_floor() {
        for n in [8, 12, 14, 20, 24, 26] {
            for first in 0..n {
                let ring = rounded_box(n, first);
                let corners = corners(&ring);
                for i in corners {
                    let image = (4 * n - 2 * first - i) % n;
                    assert!(ring[image].distance(ring[i] * Vec3::new(-1., 1., 1.)) < 1e-5);
                    assert!(corners.contains(&image), "{corners:?} of {n} points from {first}");
                }
            }
        }
    }

    #[test]
    fn inner_points_are_shares_of_the_ring() {
        let Floor { quads, weights } = floor(&rounded_box(24, 5)).expect("floor");
        assert_eq!((quads.len(), weights.len()), (36, 25));
        for row in &weights {
            assert!((row.iter().sum::<f32>() - 1.).abs() < 1e-4);
            assert!(row.iter().all(|&w| w > -1e-4));
        }
        for i in 0..24 {
            let along = |quad: &[usize; 4]| (0..4).any(|k| [quad[k], quad[(k + 1) % 4]] == [i, (i + 1) % 24]);
            assert_eq!(quads.iter().filter(|quad| along(quad)).count(), 1);
        }
        assert!(floor(&rounded_box(9, 0)).is_err());
    }
}
