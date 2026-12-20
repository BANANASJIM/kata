//! Skeleton edits that keep every part's skin in step, joint coupling and sliding clearance fits.
pub mod coupling;
mod glide;
pub mod posing;

use std::collections::BTreeMap;

use glam::Mat4;
use kata_kernel::weights::merged_row;
use kata_kernel::{matrix, world_matrices};
use kata_model::{Skeleton, SkinColumns, SkinRows};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

pub fn prune(skeleton: &Skeleton, keep: &[String]) -> Result<Skeleton, Error> {
    known(skeleton, keep.iter())?;
    let kept: Vec<usize> = (0..skeleton.names.len())
        .filter(|&joint| keep.contains(&skeleton.names[joint]))
        .collect();
    let mut slot = vec![None; skeleton.names.len()];
    for (new, &old) in kept.iter().enumerate() {
        slot[old] = Some(new);
    }
    let worlds: Vec<Mat4> = world_matrices(skeleton).iter().map(matrix).collect();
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
            let parent = above.map_or(Mat4::IDENTITY, |above| worlds[above]);
            let (scale, rotation, translation) = (parent.inverse() * worlds[joint]).to_scale_rotation_translation();
            translations.push(translation.to_array());
            rotations.push(rotation.to_array());
            scales.push(scale.to_array());
        }
    }
    pruned.names = kept.iter().map(|&joint| skeleton.names[joint].clone()).collect();
    pruned.inverse_binds = kept.iter().map(|&joint| skeleton.inverse_binds[joint]).collect();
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
