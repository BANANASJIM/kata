//! Skeleton edits that keep every part's skin in step, joint coupling and sliding clearance fits.
pub mod coupling;
mod glide;
pub mod posing;

use std::collections::BTreeMap;

use glam::{DMat3, DMat4, DQuat, DVec3};
use kata_kernel::weights::merged_row;
use kata_kernel::{matrix, world_matrices};
use kata_model::{Skeleton, SkinColumns, SkinRows};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

fn orthonormal_right_handed(c0: DVec3, c1: DVec3, c2: DVec3) -> DMat3 {
    let pick_ortho = |u: DVec3| {
        let seed = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        (seed - u * seed.dot(u)).normalize()
    };
    if let Some(u0) = c0.try_normalize() {
        let u1 = (c1 - u0 * c1.dot(u0))
            .try_normalize()
            .or_else(|| {
                let v = (c2 - u0 * c2.dot(u0)).try_normalize()?;
                Some(v.cross(u0).normalize())
            })
            .unwrap_or_else(|| pick_ortho(u0));
        return DMat3::from_cols(u0, u1, u0.cross(u1).normalize());
    }
    if let Some(u1) = c1.try_normalize() {
        let u2 = (c2 - u1 * c2.dot(u1)).try_normalize().unwrap_or_else(|| pick_ortho(u1));
        return DMat3::from_cols(u1.cross(u2).normalize(), u1, u2);
    }
    if let Some(u2) = c2.try_normalize() {
        let u0 = pick_ortho(u2);
        return DMat3::from_cols(u0, u2.cross(u0).normalize(), u2);
    }
    DMat3::IDENTITY
}

fn decompose_local(local: DMat4) -> ([f32; 3], [f32; 4], [f32; 3]) {
    let translation = local.w_axis.truncate().as_vec3().to_array();
    let c0 = local.x_axis.truncate();
    let c1 = local.y_axis.truncate();
    let c2 = local.z_axis.truncate();
    let det = DMat3::from_cols(c0, c1, c2).determinant();
    let basis = if det < 0.0 {
        orthonormal_right_handed(-c0, c1, c2)
    } else {
        orthonormal_right_handed(c0, c1, c2)
    };
    let rotation = DQuat::from_mat3(&basis).normalize().as_quat().to_array();
    let scale = DVec3::new(basis.x_axis.dot(c0), basis.y_axis.dot(c1), basis.z_axis.dot(c2))
        .as_vec3()
        .to_array();
    (translation, rotation, scale)
}

pub fn prune(skeleton: &Skeleton, keep: &[String]) -> Result<Skeleton, Error> {
    known(skeleton, keep.iter())?;
    let kept: Vec<usize> = (0..skeleton.names.len())
        .filter(|&joint| keep.contains(&skeleton.names[joint]))
        .collect();
    let mut slot = vec![None; skeleton.names.len()];
    for (new, &old) in kept.iter().enumerate() {
        slot[old] = Some(new);
    }
    let worlds: Vec<DMat4> = world_matrices(skeleton).iter().map(|w| matrix(w).as_dmat4()).collect();
    let mut pruned = Skeleton::default();
    let (mut parents, mut translations, mut rotations, mut scales) = (vec![], vec![], vec![], vec![]);
    for &joint in &kept {
        let above = lineage(&skeleton.parents, joint)
            .skip(1)
            .find(|&joint| slot[joint].is_some());
        parents.push(above.and_then(|joint| slot[joint]).map_or(-1, index));
        if above.map_or(-1, index) == skeleton.parents[joint] {
            translations.push(skeleton.translations[joint]);
            rotations.push(skeleton.rotations[joint]);
            scales.push(skeleton.scales[joint]);
        } else {
            let inv_parent = match above {
                None => DMat4::IDENTITY,
                Some(ancestor) => {
                    let parent = worlds[ancestor];
                    let det = DMat3::from_mat4(parent).determinant();
                    if !det.is_finite() || det.abs() <= 1e-30 {
                        return Err(Error(format!(
                            "ancestor joint {} has singular world transform",
                            skeleton.names[ancestor]
                        )));
                    }
                    let inv = parent.inverse();
                    if !inv.is_finite() {
                        return Err(Error(format!(
                            "ancestor joint {} has non-invertible world transform",
                            skeleton.names[ancestor]
                        )));
                    }
                    inv
                }
            };
            let local = inv_parent * worlds[joint];
            let (translation, rotation, scale) = decompose_local(local);
            translations.push(translation);
            rotations.push(rotation);
            scales.push(scale);
        }
    }
    pruned.names = kept.iter().map(|&joint| skeleton.names[joint].clone()).collect();
    pruned.inverse_binds = kept.iter().map(|&joint| skeleton.inverse_binds[joint]).collect();
    pruned.bind_reference = skeleton
        .bind_reference
        .as_ref()
        .map(|refs| kept.iter().map(|&joint| refs[joint]).collect());
    pruned.parents = parents.into();
    pruned.translations = translations.into();
    pruned.rotations = rotations.into();
    pruned.scales = scales.into();
    Ok(pruned)
}
fn mapping(
    skeleton: &Skeleton,
    target: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<Vec<Option<usize>>, Error> {
    let same: BTreeMap<String, String> = skeleton
        .names
        .iter()
        .filter(|name| target.names.contains(name))
        .map(|name| (name.clone(), name.clone()))
        .collect();
    let joints = joints.unwrap_or(&same);
    known(skeleton, joints.keys())?;
    if let Some(missing) = joints.values().find(|to| !target.names.contains(to)) {
        return Err(Error(format!(
            "joints maps to {missing}, which the target skeleton lacks; target joints: {}",
            target.names.join(", ")
        )));
    }
    let position = |name: &String| target.index(name);
    let into: Vec<Option<usize>> = (0..skeleton.names.len())
        .map(|joint| {
            lineage(&skeleton.parents, joint).find_map(|joint| joints.get(&skeleton.names[joint]).and_then(position))
        })
        .collect();
    Ok(into)
}
fn known<'a>(skeleton: &Skeleton, names: impl Iterator<Item = &'a String>) -> Result<(), Error> {
    let unknown: Vec<&String> = names.filter(|name| !skeleton.names.contains(name)).collect();
    if unknown.is_empty() {
        return Ok(());
    }
    Err(Error(format!(
        "no joints {unknown:?}; joints: {}",
        skeleton.names.join(", ")
    )))
}

fn lineage(parents: &[i32], joint: usize) -> impl Iterator<Item = usize> + '_ {
    std::iter::successors(Some(joint), |&joint| usize::try_from(parents[joint]).ok())
}

fn index(slot: usize) -> i32 {
    i32::try_from(slot).expect("joint counts fit u16")
}

pub fn remap(
    source: &Skeleton,
    target: &Skeleton,
    names: &[String],
    links: Option<&BTreeMap<String, String>>,
    joints: &SkinRows<u16>,
    weights: &SkinRows<f32>,
) -> Result<SkinColumns, Error> {
    let map = mapping(source, target, links)?;
    let into = names
        .iter()
        .map(|name| {
            source
                .index(name)
                .map(|i| map[i])
                .ok_or_else(|| Error(format!("unknown joint {name}")))
        })
        .collect::<Result<Vec<_>, _>>()?;

    if joints.width == 0
        || joints.width != weights.width
        || joints.values.len() != weights.values.len()
        || !joints.values.len().is_multiple_of(joints.width)
    {
        return Err(Error("invalid joint and weight rows in skin".into()));
    }
    let mut rows = Vec::with_capacity(joints.len());
    for (src, values) in joints.iter().zip(weights.iter()) {
        let mut mapped = vec![0; joints.width];
        for ((to, &joint), &weight) in mapped.iter_mut().zip(src).zip(values) {
            match into.get(usize::from(joint)) {
                Some(Some(new)) => *to = u16::try_from(*new).expect("joint counts fit u16"),
                Some(None) if weight != 0.0 => {
                    return Err(Error(format!(
                        "weighted joint {} has no mapped ancestor",
                        names[usize::from(joint)]
                    )));
                }
                Some(None) => {}
                None => return Err(Error(format!("skin refers to unknown joint index {joint}"))),
            }
        }
        rows.push(merged_row(&mapped, values));
    }
    Ok(kata_model::skin_columns(rows, joints.width))
}

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use kata_model::Skeleton;

    use super::prune;

    #[test]
    fn prune_slices_bind_reference_and_safely_reparents_mirrored_or_rejects_singular() {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        let ref_m = |tag: f64| {
            [
                [1.0, 0.0, 0.0, tag],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ]
        };
        let mirrored = Skeleton {
            names: vec!["root".into(), "mid".into(), "tip".into()].into(),
            parents: vec![-1, 0, 1].into(),
            translations: vec![[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 3].into(),
            scales: vec![[1.0; 3], [-1.0, 1.0, 1.0], [1.0; 3]].into(),
            inverse_binds: vec![id; 3].into(),
            bind_reference: Some(vec![ref_m(1.0), ref_m(2.0), ref_m(3.0)].into()),
        };
        let pruned = prune(&mirrored, &["root".into(), "tip".into()]).expect("prunes mirrored middle");
        let refs = pruned.bind_reference.as_deref().expect("bind_reference sliced");
        assert_eq!(refs.len(), 2);
        assert!((refs[0][0][3] - 1.0).abs() < 1e-12);
        assert!((refs[1][0][3] - 3.0).abs() < 1e-12);
        assert!(pruned.rotations.as_flattened().iter().all(|v| v.is_finite()));
        assert!(pruned.scales.as_flattened().iter().all(|v| v.is_finite()));

        let mut singular_root = mirrored;
        singular_root.scales = vec![[0.0, 1.0, 1.0], [1.0; 3], [1.0; 3]].into();
        assert!(prune(&singular_root, &["root".into(), "tip".into()]).is_err());
    }

    #[test]
    fn prune_preserves_world_matrices_across_rotated_mirrored_ancestor() {
        let id = Mat4::IDENTITY.to_cols_array_2d();
        let roll_90 = glam::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2).to_array();
        let yaw_30 = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_6).to_array();
        let original = Skeleton {
            names: vec!["root".into(), "mid".into(), "tip".into()].into(),
            parents: vec![-1, 0, 1].into(),
            translations: vec![[0.1, 0.2, 0.3], [0.5, -0.25, 0.0], [0.0, 0.4, 0.2]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0], roll_90, yaw_30].into(),
            scales: vec![[1.0; 3], [-1.0, 1.0, 1.0], [1.0, 2.0, 1.0]].into(),
            inverse_binds: vec![id; 3].into(),
            bind_reference: None,
        };
        let pruned = prune(&original, &["root".into(), "tip".into()]).expect("prunes rotated mirrored mid");
        let orig_worlds = kata_kernel::world_matrices(&original);
        let pruned_worlds = kata_kernel::world_matrices(&pruned);
        for (orig_idx, pruned_idx) in [(0, 0), (2, 1)] {
            for (a, b) in orig_worlds[orig_idx]
                .as_flattened()
                .iter()
                .zip(pruned_worlds[pruned_idx].as_flattened())
            {
                assert!((a - b).abs() < 1e-5, "world mismatch: {a} vs {b}");
            }
        }
    }
}
