use glam::{DVec3, Vec3};

use crate::Sets;

/// How far apart rounding leaves the copies of a point across the seams of some imported models.
const SEAM_M: f64 = 1e-5;
/// A direction, no longer than one, that flat parts of a model are unlikely to lie square to.
const ALONG: DVec3 = DVec3::new(0.5377, 0.6011, 0.5912);

/// For each point the first with the same position, which is where seams put copies of a point.
///
/// Only equal positions count. The lips of a sealed mouth can lie within a micrometre of each other and are still two
/// places.
#[must_use]
pub fn position_remap(positions: &[[f32; 3]]) -> Vec<u32> {
    places(positions, 0.)
}

/// `position_remap` for skin weights, which must agree on copies that rounding moved apart or the seam tears.
#[must_use]
pub fn seam_remap(positions: &[[f32; 3]]) -> Vec<u32> {
    places(positions, SEAM_M)
}

/// The first point of each set of points joined by steps no longer than `step`.
fn places(positions: &[[f32; 3]], step: f64) -> Vec<u32> {
    let points: Vec<_> = positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let mut order: Vec<_> = points.iter().map(|p| p.dot(ALONG)).zip(0..).collect();
    order.sort_unstable_by(|a, b| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1)));
    let mut places = Sets::new(points.len());
    for (k, &(far, i)) in order.iter().enumerate() {
        for &(_, j) in order[..k].iter().rev().take_while(|(near, _)| far - near <= step) {
            let apart = points[i].distance_squared(points[j]);
            if apart <= step * step {
                places.join(i, j);
            }
            // An exact copy has already met everything near it.
            if apart == 0. {
                break;
            }
        }
    }
    places.roots()
}

#[test]
fn only_seams_join_points_that_are_nearly_equal() {
    let points = [
        [7.5e-6, 0., 0.],
        [12.5e-6, 0., 0.],
        [32.5e-6, 0., 0.],
        [0., 0., 0.],
        [0., 8.0e-6, 8.0e-6],
        [-0., 0., 0.],
    ];
    assert_eq!(position_remap(&points), [0, 1, 2, 3, 4, 3]);
    assert_eq!(seam_remap(&points), [0, 0, 2, 0, 4, 0]);
}
