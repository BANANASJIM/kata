use std::collections::BTreeMap;

use glam::{DAffine3, DMat4, DQuat, DVec3, Mat4, Vec3};
use kata_model::{Mesh, Skeleton};
use serde::Serialize;

use super::{FieldError, referenced};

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
                let target = DAffine3::from_mat4(DMat4::from_cols_array_2d(&reference[j]));
                let bind = DAffine3::from_mat4(now).inverse() * target;
                crate::rows(DMat4::from(bind).as_mat4())
            }
        })
        .collect();
    Skeleton {
        inverse_binds,
        bind_reference: Some(reference),
        ..moved
    }
}

#[derive(Debug, Default, Serialize)]
pub struct SkeletonReport {
    pub moved: BTreeMap<String, [f32; 3]>,
    pub joint_skin_mismatch: BTreeMap<String, f32>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
}

struct SkinSamples {
    shifts: Vec<Vec3>,
    unskinned_pairs: usize,
    matched_samples: usize,
}

// A bone can cover the whole limb. Estimate motion at its pivot from nearby
// skin, weighting by skin influence and distance relative to the closest row.
fn skin_pairs(pairs: &[(&Mesh, &Mesh)], worlds: &[Mat4], tolerance: f32) -> Result<SkinSamples, FieldError> {
    let mut samples = vec![Vec::new(); worlds.len()];
    let mut unskinned_pairs = 0;
    let mut matched_samples = 0;
    for &(before, after) in pairs {
        let (Some(joints), Some(weights)) = (&before.joints, &before.weights) else {
            unskinned_pairs += 1;
            continue;
        };
        let same_rows = before.positions.len() == after.positions.len() && before.point_keys() == after.point_keys();
        let after_by_id: BTreeMap<u64, [f32; 3]> = if same_rows {
            BTreeMap::new()
        } else {
            after
                .point_keys()
                .iter()
                .copied()
                .zip(after.positions.iter().copied())
                .collect()
        };
        let before_ids = if same_rows { None } else { Some(before.point_keys()) };
        for (v, used) in referenced(before).into_iter().enumerate() {
            if !used {
                continue;
            }
            let p = Vec3::from(before.positions[v]);
            let next = if same_rows {
                after.positions[v]
            } else {
                let id = before_ids.as_ref().expect("before ids")[v];
                let Some(&pos) = after_by_id.get(&id) else {
                    continue;
                };
                pos
            };
            let delta = Vec3::from(next) - p;
            for (&j, &w) in joints[v].iter().zip(&weights[v]) {
                if w > 0.0 {
                    let j = usize::from(j);
                    if j >= worlds.len() {
                        return Err(FieldError(format!(
                            "skin joint index {j} is out of range for skeleton with {} joints",
                            worlds.len()
                        )));
                    }
                    let r2 = p.distance_squared(worlds[j].w_axis.truncate());
                    samples[j].push((r2, w, delta));
                    matched_samples += 1;
                }
            }
        }
    }
    let shifts = samples
        .iter()
        .map(|rows| {
            let nearest = rows.iter().map(|r| r.0).fold(f32::INFINITY, f32::min);
            let width = (0.25 * nearest).max(tolerance.powi(2)).max(f32::MIN_POSITIVE);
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
        .collect();
    Ok(SkinSamples {
        shifts,
        unskinned_pairs,
        matched_samples,
    })
}

/// Move joints to follow nearby skinned mesh edits and update inverse bind matrices.
pub fn follow_skeleton(
    skeleton: &Skeleton,
    pairs: &[(&Mesh, &Mesh)],
    allowed_joints: Option<&[String]>,
    tolerance: f32,
) -> Result<(Skeleton, SkeletonReport), FieldError> {
    if !tolerance.is_finite() || tolerance < 0.0 {
        return Err(FieldError("tolerance must be finite and non-negative".into()));
    }
    if let Some(names) = allowed_joints {
        for name in names {
            super::joint(skeleton, name)?;
        }
    }
    let before = crate::worlds(skeleton);
    let skin_samples = skin_pairs(pairs, &before, tolerance)?;
    let skin = &skin_samples.shifts;
    let mut shifts = vec![Vec3::ZERO; skin.len()];
    for (j, name) in skeleton.names.iter().enumerate() {
        let allowed = allowed_joints.is_none_or(|names| names.contains(name));
        let d = if allowed { skin[j] } else { Vec3::ZERO };
        if d.length() > tolerance {
            shifts[j] = d;
        }
    }
    let moved_rig = move_joints(skeleton, &shifts);
    let mut report = SkeletonReport::default();
    if skin_samples.unskinned_pairs > 0 {
        if skin_samples.unskinned_pairs == pairs.len() {
            report.warnings.push(
                "input geometry has no skin weights (point['skin_joint'] / point['skin_weight']), so no joints could be moved; bind the mesh with skin.bind_skin or skin.bind_rigid first".into(),
            );
        } else {
            report.warnings.push(format!(
                "{} of {} input mesh(es) had no skin weights and were skipped",
                skin_samples.unskinned_pairs,
                pairs.len()
            ));
        }
    }
    if skin_samples.unskinned_pairs < pairs.len() && skin_samples.matched_samples == 0 {
        report.warnings.push(
            "no vertices matched between before and after with positive skin weights, so no joints could be moved"
                .into(),
        );
    }
    for (j, now) in crate::worlds(&moved_rig).iter().enumerate() {
        let actual = (now.w_axis - before[j].w_axis).truncate();
        if actual.length() > tolerance {
            report.moved.insert(skeleton.names[j].clone(), actual.to_array());
        }
        let mismatch = actual.distance(skin[j]);
        if !mismatch.is_finite() {
            return Err(FieldError(format!(
                "non-finite movement at joint {}",
                skeleton.names[j]
            )));
        }
        if mismatch > tolerance {
            report.joint_skin_mismatch.insert(skeleton.names[j].clone(), mismatch);
        }
    }
    if !report.joint_skin_mismatch.is_empty() {
        let names: Vec<_> = report.joint_skin_mismatch.keys().cloned().collect();
        report.warnings.push(format!(
            "joints left their skin by more than tolerance: {}",
            names.join(", ")
        ));
    }
    Ok((moved_rig, report))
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
        s.inverse_binds = worlds(&s)
            .iter()
            .map(|&w| crate::rows(DMat4::from(DAffine3::from_mat4(w).inverse()).as_mat4()))
            .collect();
        let affine_last = [0.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
        for i in 0..200 {
            let d = if i % 2 == 0 { 0.01 } else { -0.01 };
            s = move_joints(&s, &[Vec3::Y * d, Vec3::X * d]);
            for (w, b) in worlds(&s).iter().zip(s.inverse_binds.iter()) {
                assert_eq!(b[3].map(f32::to_bits), affine_last);
                let product = *w * crate::matrix(b).as_dmat4();
                assert!(product.abs_diff_eq(DMat4::IDENTITY, 3e-7));
            }
        }
    }
}
