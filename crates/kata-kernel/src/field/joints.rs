use glam::{DMat4, DQuat, DVec3, Mat4, Vec3};
use kata_model::{PartTree, Skeleton};

use super::{Field, referenced};

#[must_use]
pub fn worlds(skeleton: &Skeleton) -> Vec<DMat4> {
    fn world(j: usize, s: &Skeleton, done: &mut [Option<DMat4>]) -> DMat4 {
        if let Some(m) = done[j] {
            return m;
        }
        let local = DMat4::from_scale_rotation_translation(
            Vec3::from(s.scales[j]).as_dvec3(),
            DQuat::from_array(s.rotations[j].map(f64::from)).normalize(),
            Vec3::from(s.translations[j]).as_dvec3(),
        );
        let m = usize::try_from(s.parents[j]).map_or(local, |p| world(p, s, done) * local);
        done[j] = Some(m);
        m
    }
    let mut done = vec![None; skeleton.names.len()];
    (0..done.len()).map(|j| world(j, skeleton, &mut done)).collect()
}

#[must_use]
pub fn move_joints(skeleton: &Skeleton, shifts: &[Vec3]) -> Skeleton {
    if shifts.iter().all(|&d| d == Vec3::ZERO) {
        return skeleton.clone();
    }
    let old = worlds(skeleton);
    let mut translations = skeleton.translations.to_vec();
    for (j, &d) in shifts.iter().enumerate() {
        let parent = usize::try_from(skeleton.parents[j]).ok();
        let relative = d.as_dvec3() - parent.map_or(DVec3::ZERO, |p| shifts[p].as_dvec3());
        if relative != DVec3::ZERO {
            let local = parent.map_or(relative, |p| old[p].inverse().transform_vector3(relative));
            translations[j] = (Vec3::from(translations[j]).as_dvec3() + local).as_vec3().to_array();
        }
    }
    let moved = Skeleton {
        translations: translations.into(),
        ..skeleton.clone()
    };
    rebind(moved, &old)
}

#[must_use]
pub fn rebind(moved: Skeleton, old: &[DMat4]) -> Skeleton {
    let reference = moved.bind_reference.clone().unwrap_or_else(|| {
        old.iter()
            .zip(moved.inverse_binds.iter())
            .map(|(&world, bind)| {
                let bind = crate::matrix(bind).as_dmat4();
                (world * bind).to_cols_array_2d()
            })
            .collect()
    });
    let inverse_binds = worlds(&moved)
        .into_iter()
        .enumerate()
        .map(|(j, now)| {
            if now == old[j] {
                moved.inverse_binds[j]
            } else {
                crate::rows((now.inverse() * DMat4::from_cols_array_2d(&reference[j])).as_mat4())
            }
        })
        .collect();
    Skeleton {
        inverse_binds,
        bind_reference: Some(reference),
        ..moved
    }
}

// A bone can cover the whole limb. Estimate motion at its pivot from nearby
// skin, weighting by skin influence and distance relative to the closest row.
pub(super) fn skin(tree: &PartTree, edited: &PartTree, field: &Field, worlds: &[Mat4]) -> Vec<Vec3> {
    let mut samples = vec![Vec::new(); worlds.len()];
    for (path, mesh) in &tree.parts {
        let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
            continue;
        };
        if field
            .parts
            .as_ref()
            .is_some_and(|parts| !parts.iter().any(|prefix| path.is_within(prefix)))
        {
            continue;
        }
        let positions = &edited.parts[path].positions;
        for (v, used) in referenced(mesh).into_iter().enumerate() {
            if !used {
                continue;
            }
            let p = Vec3::from(mesh.positions[v]);
            let delta = Vec3::from(positions[v]) - p;
            for (&j, &w) in joints[v].iter().zip(&weights[v]) {
                if w > 0.0 {
                    let j = usize::from(j);
                    let r2 = p.distance_squared(worlds[j].w_axis.truncate());
                    samples[j].push((r2, w, delta));
                }
            }
        }
    }
    samples
        .iter()
        .map(|rows| {
            let nearest = rows.iter().map(|r| r.0).fold(f32::INFINITY, f32::min);
            let width = (0.25 * nearest).max(field.tolerance.powi(2)).max(f32::MIN_POSITIVE);
            let mut sum = DVec3::ZERO;
            let mut total = 0.0;
            for &(r2, w, d) in rows {
                let weight = f64::from(w * ((nearest - r2) / width).exp());
                sum += d.as_dvec3() * weight;
                total += weight;
            }
            if total == 0.0 {
                Vec3::ZERO
            } else {
                (sum / total).as_vec3()
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    #[test]
    fn alternating_edits_keep_the_reference_bind_under_a_scaled_rotated_parent() {
        let mut s = Skeleton {
            names: ["root".into(), "arm".into()].into(),
            parents: [-1, 0].into(),
            translations: [[0.1, 1., 0.], [0., 0.4, 0.]].into(),
            rotations: [
                Quat::from_rotation_z(15_f32.to_radians()).to_array(),
                Quat::IDENTITY.to_array(),
            ]
            .into(),
            scales: [[1.1, 0.9, 1.], [1.; 3]].into(),
            ..Skeleton::default()
        };
        s.inverse_binds = worlds(&s).iter().map(|w| crate::rows(w.inverse().as_mat4())).collect();
        for i in 0..200 {
            let d = if i % 2 == 0 { 0.01 } else { -0.01 };
            s = move_joints(&s, &[Vec3::Y * d, Vec3::X * d]);
            for (w, b) in worlds(&s).iter().zip(s.inverse_binds.iter()) {
                let product = *w * crate::matrix(b).as_dmat4();
                assert!(product.abs_diff_eq(DMat4::IDENTITY, 3e-7));
            }
        }
    }
}
