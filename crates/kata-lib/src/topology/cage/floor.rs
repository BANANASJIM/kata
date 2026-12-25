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

/// Part of an even share of the ring's area from which a quad counts as open and not folded over.
const OPEN_SHARE: f32 = 1e-3;
/// Area against the square of the ring's length under which it has none to lay a floor on.
const FLAT_AREA: f32 = 1e-5;
/// How many grids are tried before the least folded one is taken.
const TRIES: usize = 400;

pub struct Floor {
    /// Rows of each quad: the ring in its own order, then the inner points. Each runs along the ring in that order.
    pub quads: Vec<[usize; 4]>,
    /// The share of every ring point in each inner point.
    pub weights: Vec<Vec<f32>>,
    /// Rows of the quads that turn against the ring.
    pub folded: Vec<usize>,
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

/// Corners of the grids that could cross the ring, best first. The best is nearly square, mirrors itself if the ring
/// does, and has its corners where the ring turns most. Longer ones suit a ring that is bent like a bean.
fn grids(ring: &[Vec3]) -> Vec<[usize; 4]> {
    let n = ring.len();
    let half = n / 2;
    let mirrors = mirrors(ring);
    let along = |i: usize, j: usize| (ring[j % n] - ring[i % n]).normalize_or_zero();
    let turn = |i: usize| along(i + n - 1, i).dot(along(i, i + 1)).clamp(-1., 1.).acos();
    let score = |corners: &[usize; 4]| {
        let mirrored = |c: &&usize| corners.iter().all(|&i| corners.contains(&((*c + n - i) % n)));
        let sides = (0..4).map(|k| along(corners[k], corners[(k + 1) % 4]).abs().max_element());
        let turns: f32 = corners.iter().map(|&i| turn(i)).sum();
        let skew = (2 * (corners[1] - corners[0])).abs_diff(half);
        (
            skew <= 2 + half % 2,
            mirrors.iter().filter(mirrored).count(),
            SKEW_WEIGHT.mul_add(-(skew as f32), AXIS_WEIGHT.mul_add(sides.sum(), turns)),
        )
    };
    let corners = (1..half)
        .flat_map(|side| (0..half).map(move |first| [first, first + side, first + half, (first + half + side) % n]));
    let mut scored: Vec<_> = corners.map(|four| (score(&four), four)).collect();
    scored.sort_by(|(a, _), (b, _)| (b.0, b.1).cmp(&(a.0, a.1)).then(b.2.total_cmp(&a.2)));
    scored.into_iter().map(|(_, four)| four).collect()
}

/// The quads of a grid with these corners, and the number of points in it.
fn grid([first, second, third, _]: [usize; 4], n: usize) -> Result<(usize, Vec<[usize; 4]>), String> {
    let sides = [second - first, third - second];
    let (count, mut quads) = patch::pattern(&[sides[0], sides[1], sides[0], sides[1]])?;
    for row in quads.iter_mut().flatten().filter(|row| **row < n) {
        *row = (*row + first) % n;
    }
    Ok((count, quads))
}

fn folded(quads: &[[usize; 4]], points: &[Vec3], area: Vec3) -> Vec<usize> {
    let least = OPEN_SHARE * area.length_squared() / quads.len() as f32;
    let turned = |quad: &[usize; 4]| {
        let [a, b, c, d] = quad.map(|i| points[i]);
        ((c - a).cross(d - b) * 0.5).dot(area) <= least
    };
    (0..quads.len()).filter(|&i| turned(&quads[i])).collect()
}

pub fn floor(ring: &[Vec3]) -> Result<Floor, String> {
    let n = ring.len();
    if !n.is_multiple_of(2) || n < 4 {
        return Err(format!(
            "an all-quad floor needs an even number of points, 4 or more, around the opening, not {n}; give it one \
             more with ring_insert across it, or resample it"
        ));
    }
    let next = |i: usize| ring[(i + 1) % n];
    let area = (0..n)
        .map(|i| (ring[i] - ring[0]).cross(next(i) - ring[0]))
        .sum::<Vec3>()
        * 0.5;
    let length: f32 = (0..n).map(|i| ring[i].distance(next(i))).sum();
    let flat = area.length() <= FLAT_AREA * length * length;
    let mut best: Option<Floor> = None;
    for corners in grids(ring).into_iter().take(if flat { 1 } else { TRIES }) {
        let (count, quads) = grid(corners, n)?;
        let folded = folded(&quads, &patch::harmonic_points(count, &quads, ring), area);
        let open = folded.is_empty();
        if best.as_ref().is_none_or(|known| folded.len() < known.folded.len()) {
            best = Some(Floor {
                quads,
                weights: Vec::new(),
                folded,
            });
        }
        if open {
            break;
        }
    }
    let mut floor = best.ok_or("no grid crosses the opening")?;
    let count = floor.quads.iter().flatten().max().map_or(n, |last| (last + 1).max(n));
    floor.weights = patch::harmonic_shares(count, n, &floor.quads);
    Ok(floor)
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
                let corners = grids(&ring)[0];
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
        let Floor { quads, weights, folded } = floor(&rounded_box(24, 5)).expect("floor");
        assert_eq!(folded, Vec::<usize>::new());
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

    #[test]
    fn a_bent_ring_gets_a_grid_that_does_not_fold() {
        let bean = |n: usize| -> Vec<Vec3> {
            (0..n)
                .map(|i| {
                    let (y, x) = (i as f32 * std::f32::consts::TAU / n as f32).sin_cos();
                    Vec3::new(x, 0.12_f32.mul_add(y, 0.6 * x * x), 0.)
                })
                .collect()
        };
        for n in [12, 24, 40] {
            assert_eq!(
                floor(&bean(n)).expect("floor").folded,
                Vec::<usize>::new(),
                "{n} points"
            );
        }
        let shut: Vec<_> = bean(12).iter().map(|p| Vec3::new(p.x, 0., 0.)).collect();
        assert_eq!(floor(&shut).expect("floor").folded.len(), 9);
    }
}
