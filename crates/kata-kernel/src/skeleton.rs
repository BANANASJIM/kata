use std::collections::BTreeSet;

use glam::{Affine3A, Mat4, Quat, Vec3};
use kata_model::{Column, Skeleton};

pub fn append_chains(
    skeleton: &mut Skeleton,
    parent: Option<u16>,
    chains: &[Vec<(String, [f32; 3])>],
) -> Result<Vec<Column<u16>>, String> {
    let mut taken: BTreeSet<_> = skeleton.names.iter().map(String::as_str).collect();
    let mut names = skeleton.names.to_vec();
    let mut parents = skeleton.parents.to_vec();
    let mut translations = skeleton.translations.to_vec();
    let mut rotations = skeleton.rotations.to_vec();
    let mut scales = skeleton.scales.to_vec();
    let mut binds = skeleton.inverse_binds.to_vec();
    // Positions are in the current model space, which the inverse binds leave once the skeleton is posed.
    let to_parent = match parent {
        Some(id) => {
            let world = *crate::pose::worlds(skeleton)
                .get(usize::from(id))
                .ok_or_else(|| format!("no parent joint {id}"))?;
            crate::inverted(world).ok_or_else(|| {
                format!(
                    "parent joint {} has a world matrix without an inverse; give it and its ancestors finite nonzero \
                     scales",
                    skeleton.names[usize::from(id)]
                )
            })?
        }
        None => Affine3A::IDENTITY,
    };
    let mut paths = Vec::new();
    for chain in chains {
        let mut last = Vec3::ZERO;
        let mut previous = parent;
        let mut ids: Vec<_> = parent.into_iter().collect();
        for (joint, position) in chain {
            let id = u16::try_from(names.len()).map_err(|_| "joint indices must fit u16")?;
            if !taken.insert(joint) {
                return Err(format!("joint {joint} already exists; choose a unique joint name"));
            }
            let point = to_parent.transform_point3(Vec3::from(*position));
            names.push(joint.clone());
            parents.push(previous.map_or(-1, i32::from));
            translations.push((point - last).to_array());
            rotations.push(Quat::IDENTITY.to_array());
            scales.push(Vec3::ONE.to_array());
            binds.push(crate::rows(Mat4::from(Affine3A::from_translation(-point) * to_parent)));
            ids.push(id);
            previous = Some(id);
            last = point;
        }
        paths.push(ids.into());
    }
    *skeleton = Skeleton {
        names: names.into(),
        parents: parents.into(),
        translations: translations.into(),
        rotations: rotations.into(),
        scales: scales.into(),
        bind_reference: None,
        inverse_binds: binds.into(),
    };
    Ok(paths)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chains_land_on_their_model_space_positions_under_a_posed_parent() {
        let mut skeleton = Skeleton {
            names: ["head".into()].into(),
            parents: [-1].into(),
            translations: [[0.0, 1.0, 0.0]].into(),
            rotations: [Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array()].into(),
            scales: [[2.0; 3]].into(),
            bind_reference: None,
            inverse_binds: [crate::rows(Mat4::from_translation(Vec3::NEG_Y))].into(),
        };
        let targets = [[0.0, 1.0, 0.5], [0.1, 0.8, 0.6]];
        let chain = vec![("a".to_owned(), targets[0]), ("b".to_owned(), targets[1])];
        append_chains(&mut skeleton, Some(0), &[chain]).expect("appended");
        let worlds = crate::pose::worlds(&skeleton);
        for (at, target) in [1, 2].into_iter().zip(targets) {
            let placed = worlds[at].w_axis.truncate();
            assert!(placed.abs_diff_eq(Vec3::from(target), 1e-6), "{placed} vs {target:?}");
            let skinning = worlds[at] * crate::matrix(&skeleton.inverse_binds[at]);
            assert!(skinning.abs_diff_eq(Mat4::IDENTITY, 1e-5), "{skinning}");
        }
    }

    #[test]
    fn chains_under_a_parent_without_an_inverse_are_an_error() {
        for scale in [[0.0; 3], [1.0, 0.0, 1.0], [f32::NAN, 1.0, 1.0]] {
            let mut skeleton = Skeleton {
                names: ["head".into()].into(),
                parents: [-1].into(),
                translations: [[0.0; 3]].into(),
                rotations: [Quat::IDENTITY.to_array()].into(),
                scales: [scale].into(),
                bind_reference: None,
                inverse_binds: [crate::rows(Mat4::IDENTITY)].into(),
            };
            let chain = vec![("a".to_owned(), [0.0, 1.0, 0.0])];
            let error = append_chains(&mut skeleton, Some(0), &[chain]).expect_err("no inverse");
            assert!(error.contains("parent joint head"), "{error}");
            assert_eq!(skeleton.names.len(), 1);
        }
    }
}
