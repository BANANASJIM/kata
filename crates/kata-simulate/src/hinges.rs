//! Explicit signed discrete-shell rest hinges in stable surface point IDs.
use super::{HingeSpec, prepare::bending_scales};
use glam::Vec3;
use kata_kernel::hinge;
use kata_model::Mesh;
use std::collections::{BTreeMap, BTreeSet};

pub fn oriented_hinges(
    mesh: &Mesh,
    bending_nm: f64,
    regions: &BTreeMap<String, f64>,
) -> Result<Vec<HingeSpec>, String> {
    if !bending_nm.is_finite() || bending_nm < 0. {
        return Err("bending_nm must be finite and nonnegative".into());
    }
    let scales = bending_scales(mesh, regions)?;
    let keys = mesh.point_keys();
    if keys.iter().collect::<BTreeSet<_>>().len() != keys.len() {
        return Err("weld seam copies to a single simulation point per point ID".into());
    }
    let triangles = mesh.indices.iter().enumerate().map(|(i, f)| (i, f.map(|v| v as usize)));
    let mut hinges = Vec::new();
    for pair in hinge::oriented_pairs(triangles) {
        let pair = pair.map_err(|[a, b]| {
            format!(
                "inconsistent winding or non-manifold edge at point IDs {} and {}",
                keys[a], keys[b]
            )
        })?;
        let [a, b, c, d] = pair.points;
        let factor = if scales.is_empty() {
            1.
        } else {
            scales[a].midpoint(scales[b])
        };
        if factor == 0. || bending_nm == 0. {
            continue;
        }
        let verts = pair.points.map(|i| keys[i]);
        let stiffness = bending_nm * factor;
        let xyz = pair.points.map(|i| Vec3::from(mesh.positions[i]));
        let invalid = || format!("degenerate or doubled-back hinge at point IDs {verts:?}");
        let (angle, _) = hinge::measure(xyz).ok_or_else(invalid)?;
        if c == d || !angle.is_finite() || angle.abs() >= std::f32::consts::PI {
            return Err(invalid());
        }
        let [start, end, left, right] = xyz.map(Vec3::as_dvec3);
        let edge = end - start;
        // The effective height is one sixth of the sum of the two triangle altitudes.
        let edge_over_height =
            6. * edge.length_squared() / (edge.cross(left - start).length() + edge.cross(right - start).length());
        let coefficient = stiffness * edge_over_height;
        if !coefficient.is_finite() || coefficient == 0. {
            return Err(format!("unrepresentable bending coefficient at point IDs {verts:?}"));
        }
        hinges.push(HingeSpec {
            verts,
            rest_angle: f64::from(angle),
            edge_over_height,
            stiffness,
        });
    }
    Ok(hinges)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reversing_winding_changes_the_fold_sign_and_keeps_the_edge_weight() {
        let mut mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., 0., 1.]].into(),
            point_ids: Some([33, 40, 51, u64::MAX].into()),
            indices: [[0, 1, 2], [1, 0, 3]].into(),
            ..Mesh::default()
        };
        let forward = oriented_hinges(&mesh, 1., &BTreeMap::new()).expect("regular fold")[0];
        mesh.indices = [[1, 0, 2], [0, 1, 3]].into();
        let reverse = oriented_hinges(&mesh, 1., &BTreeMap::new()).expect("reversed fold")[0];
        assert_eq!(forward.verts, [33, 40, 51, u64::MAX]);
        assert!((forward.rest_angle + std::f64::consts::FRAC_PI_2).abs() < 1e-6);
        assert!((forward.rest_angle + reverse.rest_angle).abs() < 1e-6);
        for hinge in [forward, reverse] {
            assert!((hinge.edge_over_height - 3.).abs() < 1e-12);
        }
        mesh.indices = [[0, 1, 2], [1, 0, 3], [0, 1, 3]].into();
        assert!(oriented_hinges(&mesh, 1., &BTreeMap::new()).is_err());
    }
}
