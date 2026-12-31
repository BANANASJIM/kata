//! The vertices and cut edges that bound a clipped surface or curve for automatic framing.
use glam::{Vec3, Vec4};

use crate::Error;

/// Return the points on the kept side used by an element, including its intersections with the plane.
pub fn clipped_points<const N: usize>(
    points: &[[f32; 3]],
    elements: &[[u32; N]],
    plane: [f32; 4],
) -> Result<Vec<[f32; 3]>, Error> {
    let plane = Vec4::from(plane);
    // Cancellation in the plane equation depends on the terms being added, even for an exact zero.
    let distance: Vec<_> = points
        .iter()
        .map(|&p| {
            let point = Vec3::from(p).extend(1.);
            let d = plane.dot(point);
            let roundoff = f32::EPSILON * plane.abs().dot(point.abs());
            if d.abs() <= roundoff { 0. } else { d }
        })
        .collect();
    let mut used = vec![false; points.len()];
    let mut kept = Vec::new();
    for element in elements {
        for &index in element {
            *used
                .get_mut(index as usize)
                .ok_or_else(|| Error::Geometry(format!("no point at row {index}")))? = true;
        }
        let edges = element.iter().zip(element.iter().cycle().skip(1));
        for (&i, &j) in edges.take(if N == 2 { 1 } else { N }) {
            let (a, b) = (i as usize, j as usize);
            let (x, y) = (distance[a], distance[b]);
            if (x < 0. && y > 0.) || (x > 0. && y < 0.) {
                // Both orientations of a shared edge must give the same boundary point.
                let (x, y) = (f64::from(x), f64::from(y));
                let (a, b) = (Vec3::from(points[a]).as_dvec3(), Vec3::from(points[b]).as_dvec3());
                kept.push(((x * b - y * a) / (x - y)).as_vec3().to_array());
            }
        }
    }
    kept.extend(
        points
            .iter()
            .enumerate()
            .filter_map(|(i, &p)| (used[i] && distance[i] >= 0.).then_some(p)),
    );
    Ok(kept)
}
