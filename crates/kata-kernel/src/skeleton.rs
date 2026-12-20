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
    let bind = match parent {
        Some(id) => {
            let row = binds
                .get(usize::from(id))
                .ok_or_else(|| format!("no parent joint {id}"))?;
            Affine3A::from_mat4(crate::matrix(row))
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
            let point = bind.transform_point3(Vec3::from(*position));
            names.push(joint.clone());
            parents.push(previous.map_or(-1, i32::from));
            translations.push((point - last).to_array());
            rotations.push(Quat::IDENTITY.to_array());
            scales.push(Vec3::ONE.to_array());
            binds.push(crate::rows(Mat4::from(Affine3A::from_translation(-point) * bind)));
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
