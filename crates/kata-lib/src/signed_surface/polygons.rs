//! Turn polygon boundaries into the triangles used for surface queries.

use std::borrow::Cow;

use glam::{DVec3, Vec3, Vec3Swizzles};
use kata_model::Mesh;

use crate::outline;

/// A collinear edge rotated into f32 positions may leave a sliver. Bound the rounding error
/// of each projected double area separately, so a constant coordinate cannot hide a tiny face.
pub(super) fn has_area(positions: &[[f32; 3]], triangle: [u32; 3]) -> bool {
    let [a, b, c] = triangle.map(|i| Vec3::from(positions[i as usize]).as_dvec3());
    let low = a.min(b).min(c);
    let high = a.max(b).max(c);
    let span = high - low;
    let resolution = low.abs().max(high.abs()) * f64::from(f32::EPSILON);
    let roundoff = span.yzx() * resolution.zxy() + span.zxy() * resolution.yzx();
    (b - a).cross(c - a).abs().cmpgt(roundoff).any()
}

pub(super) fn triangulated(mesh: &Mesh) -> Result<Cow<'_, Mesh>, String> {
    if !mesh
        .polygon_sizes
        .as_ref()
        .is_some_and(|sizes| sizes.iter().any(|&size| size > 3))
    {
        return Ok(Cow::Borrowed(mesh));
    }

    mesh.validate()?;
    let mut indices = Vec::with_capacity(mesh.indices.len());
    for (face, polygon) in mesh.polygons().into_iter().enumerate() {
        if polygon.corners.len() == 3 {
            indices.push(mesh.indices[polygon.triangles.start]);
        } else {
            append_polygon(&mesh.positions, polygon.corners, &mut indices)
                .map_err(|why| format!("surface polygon {face}: {why}"))?;
        }
    }
    Ok(Cow::Owned(Mesh {
        positions: mesh.positions.clone(),
        indices: indices.into(),
        ..Mesh::default()
    }))
}

fn append_polygon(positions: &[[f32; 3]], mut corners: Vec<u32>, out: &mut Vec<[u32; 3]>) -> Result<(), String> {
    // A stable first site also resolves cocircular ties the same way for every cyclic representation.
    let first = (0..corners.len())
        .min_by(|&a, &b| {
            positions[corners[a] as usize]
                .partial_cmp(&positions[corners[b] as usize])
                .expect("finite positions")
        })
        .expect("polygon corners");
    corners.rotate_left(first);
    let point = |id: u32| Vec3::from(positions[id as usize]).as_dvec3();
    let origin = point(corners[0]);
    let mut area = DVec3::ZERO;
    let mut noncollinear = false;
    for edge in corners[1..].windows(2) {
        let cross = (point(edge[0]) - origin).cross(point(edge[1]) - origin);
        noncollinear |= cross != DVec3::ZERO;
        area += cross;
    }
    if !noncollinear {
        return Ok(());
    }
    if area == DVec3::ZERO {
        return Err("give a simple boundary without crossings or triangulate the face first".into());
    }

    // Drop the dominant normal axis so the planar boundary keeps its winding in the other two coordinates.
    let axis = area.abs().max_position();
    let projected: Vec<_> = corners
        .iter()
        .map(|&id| {
            let p = positions[id as usize];
            [p[(axis + 1) % 3], p[(axis + 2) % 3]]
        })
        .collect();
    // A 2x2 grid adds no interior sites. The outline tessellator emits clockwise triangles.
    for mut triangle in outline::triangulate(&projected, [2, 2])?.faces {
        if area[axis] > 0.0 {
            triangle.swap(1, 2);
        }
        out.push(triangle.map(|i| corners[i as usize]));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::signed_surface::SignedSurface;

    fn sheet(points: &[[f32; 3]], corners: &[u32]) -> Mesh {
        Mesh {
            positions: points.to_vec().into(),
            indices: corners[1..]
                .windows(2)
                .map(|pair| [corners[0], pair[0], pair[1]])
                .collect(),
            polygon_sizes: Some(vec![u32::try_from(corners.len()).expect("small polygon")].into()),
            ..Mesh::default()
        }
    }

    #[test]
    fn rounding_collinear_points_does_not_create_a_face_or_hide_a_small_one() {
        let line = [[0.1, 0.2, 0.], [0.2, 0.3, 0.], [0.3, 0.4, 0.]];
        let tiny = [[0., 0., 1.], [1e-8, 0., 1.], [0., 1e-8, 1.]];
        for order in [[0, 1, 2], [1, 2, 0], [2, 0, 1]] {
            assert!(!has_area(&line, order));
            assert!(has_area(&tiny, order));
        }
    }

    #[test]
    fn concave_boundaries_keep_their_notch_and_winding_for_every_start() {
        let l = [[0., 0.], [3., 0.], [3., 1.], [1., 1.], [1., 3.], [0., 3.]];
        let quad = [[0., 0.], [3., 0.], [1., 1.], [0., 3.]];
        for outline in [l.as_slice(), quad.as_slice()] {
            for axis in 0..3 {
                let position = |[x, y]: [f32; 2]| {
                    let mut p = [x, y, 0.0];
                    p.rotate_right(axis);
                    p
                };
                let points: Vec<_> = outline.iter().copied().map(position).collect();
                let normal = DVec3::AXES[(axis + 2) % 3];
                let query = |xy| Vec3::from(position(xy)).as_dvec3() + normal * 0.1;
                let mut corners: Vec<_> = (0..u32::try_from(points.len()).expect("small polygon")).collect();
                for sign in [1., -1.] {
                    let reference = sheet(&points, &corners);
                    let expected = triangulated(&reference).expect("simple polygon");
                    assert_eq!(expected.indices.len(), corners.len() - 2);
                    for _ in 0..corners.len() {
                        let mesh = sheet(&points, &corners);
                        let actual = triangulated(&mesh).expect("cyclic start");
                        assert_eq!(actual.indices, expected.indices);
                        let surface = SignedSurface::from_obstacle(&mesh).expect("sheet");
                        assert!(surface.signed_clearance(query([1.5, 1.5])).is_none());
                        let (_, _, n) = surface.signed_clearance(query([0.25, 0.25])).expect("inside");
                        assert!(sign * n.dot(normal) > 0.99);
                        corners.rotate_left(1);
                    }
                    corners.reverse();
                }
            }
        }
    }

    #[test]
    fn a_stored_fan_and_a_polygon_do_not_alias_in_the_obstacle_cache() {
        let mut mesh = sheet(&[[0., 0., 0.], [3., 0., 0.], [1., 1., 0.], [0., 3., 0.]], &[1, 2, 3, 0]);
        let outside = DVec3::new(1.25, 1.25, 0.05);
        let polygon = SignedSurface::from_obstacle(&mesh).expect("concave quad");
        assert!(polygon.signed_clearance(outside).is_none());
        mesh.polygon_sizes = None;
        let fan = SignedSurface::from_obstacle(&mesh).expect("two triangles");
        assert!(fan.signed_clearance(outside).is_some());
    }

    #[test]
    fn a_crossing_outline_is_rejected_even_when_its_signed_area_is_nonzero() {
        let mesh = sheet(&[[0., 0., 0.], [3., 2., 0.], [0., 2., 0.], [2., 0., 0.]], &[0, 1, 2, 3]);
        let error = triangulated(&mesh).expect_err("crossed quad");
        assert!(error.contains("polygon 0") && error.contains("cross"), "{error}");
    }
}
