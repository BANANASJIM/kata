//! Fit normal clearance without constraining travel along the support surface.
use glam::{Quat, Vec3};
use kata_kernel::{joint_positions, least_squares};
use kata_lib::project::Projector;
use kata_model::{Mesh, Skeleton, driver::Glide};

pub fn apply(skeleton: &Skeleton, frames: &mut [(usize, Quat)], spec: &Glide) -> Result<(), String> {
    let [(root, first), (hinge, second), ..] = frames else {
        return Err("glide needs at least two links".into());
    };
    if spec.markers.is_empty() || spec.prior_m <= 0. || spec.iterations == 0 {
        return Err("glide needs markers, positive prior_m and iterations".into());
    }
    let surface = Projector::new(
        &Mesh {
            positions: spec.positions.clone().into(),
            indices: spec.indices.clone().into(),
            ..Mesh::default()
        },
        None,
    )?;
    let pivots = joint_positions(skeleton);
    let origin = pivots[*root];
    let arm = *first * (pivots[*hinge] - origin);
    let markers: Vec<_> = spec
        .markers
        .iter()
        .map(|&p| (*second * (Vec3::from(p) - pivots[*hinge]), surface.closest(p).distance))
        .collect();
    let mut corrections = [Quat::IDENTITY; 2];
    for _ in 0..spec.iterations {
        let a = corrections[0] * arm;
        let angles = corrections.map(Quat::to_scaled_axis);
        let mut columns: [_; 6] = std::array::from_fn(|_| Vec::with_capacity(markers.len()));
        let mut targets = Vec::with_capacity(markers.len());
        for &(offset, gap) in &markers {
            let b = corrections[1] * offset;
            let p = origin + a + b;
            let hit = surface.closest(p.to_array());
            let normal = (p - Vec3::from(hit.point))
                .try_normalize()
                .ok_or("glide marker lies on the support surface")?;
            // Both rotations act about closed pivots. Only the second rotates the distal offset.
            let jacobian = [a.cross(normal), b.cross(normal)];
            for (col, x) in columns.iter_mut().zip(jacobian.into_iter().flat_map(|v| v.to_array())) {
                col.push(f64::from(x));
            }
            let prior = jacobian[0].dot(angles[0]) + jacobian[1].dot(angles[1]);
            targets.push(f64::from(gap - hit.distance + prior));
        }
        let solution = least_squares::solve(&columns, &targets, &[f64::from(spec.prior_m); 6])?;
        for ((q, old), new) in corrections.iter_mut().zip(angles).zip(solution.as_chunks::<3>().0) {
            let update = glam::DVec3::from_slice(new).as_vec3() - old;
            *q = (Quat::from_scaled_axis(update) * *q).normalize();
        }
    }
    *first = corrections[0] * *first;
    *second = corrections[1] * *second;
    Ok(())
}
