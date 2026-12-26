use crate::{Error, Kind, Manifest, Profile, entry, invalid, profile::Bone};
use kata_model::PartTree;
use kata_model::protocol::protocol;
use kata_model::source::{SourceMap, source, sources};
use std::collections::BTreeMap;

pub fn edge(profile: &Profile) -> Result<&'static SourceMap, Error> {
    source(&profile.source).ok_or_else(|| {
        let known: Vec<&str> = sources().iter().map(|map| map.name.as_str()).collect();
        Error::Input(format!(
            "profile {} names source map {}; source maps: {}",
            profile.name,
            profile.source,
            known.join(", ")
        ))
    })
}

pub fn kata<'a>(profile: &Profile, bone: &'a str) -> &'a str {
    source(&profile.source)
        .and_then(|edge| edge.humanoid.get(bone))
        .map_or(bone, String::as_str)
}

fn named(profile: &Profile, bone: &str) -> String {
    format!("{} ({bone})", kata(profile, bone))
}

pub fn humanoid(tree: &PartTree, profile: &Profile, manifest: &mut Manifest) -> Result<BTreeMap<String, usize>, Error> {
    let mapping = &tree.mapping;
    let edge = edge(profile)?;
    let skeleton = tree.skeleton.as_ref();
    let joints: Vec<&str> =
        skeleton.map_or_else(Vec::new, |skeleton| skeleton.names.iter().map(String::as_str).collect());
    let protocol = protocol();
    let unknown: Vec<&str> = mapping
        .bones
        .keys()
        .map(String::as_str)
        .filter(|name| protocol.joint(name).is_none() && protocol.namespace(name).is_none())
        .collect();
    if !unknown.is_empty() {
        entry(
            manifest,
            Kind::Suspect,
            "mapping",
            format!(
                "not Kata standard joint names, so not exported as humanoid bones: {}",
                unknown.join(", ")
            ),
        );
    }
    let mapped: BTreeMap<&str, &str> = profile
        .humanoid
        .iter()
        .filter_map(|bone| {
            let joint = mapping.bones.get(edge.humanoid.get(&bone.name)?)?;
            Some((bone.name.as_str(), joint.as_str()))
        })
        .collect();
    let missing: Vec<String> = mapped
        .iter()
        .filter(|(_, joint)| !joints.contains(joint))
        .map(|(bone, joint)| format!("{} -> {joint}", kata(profile, bone)))
        .collect();
    if !missing.is_empty() {
        return invalid(format!(
            "mapping uses joints the skeleton does not have: {}; joints: {}",
            missing.join(", "),
            joints.join(", ")
        ));
    }
    check_mapped(profile, &mapped, &joints)?;
    let index: BTreeMap<String, usize> = mapped
        .iter()
        .map(|(bone, joint)| {
            (
                (*bone).to_owned(),
                joints
                    .iter()
                    .position(|name| name == joint)
                    .expect("mapped joints were checked"),
            )
        })
        .collect();
    check_hierarchy(tree, profile, &index)?;
    let absent: Vec<&str> = profile
        .humanoid
        .iter()
        .filter(|bone| !index.contains_key(&bone.name))
        .map(|bone| kata(profile, &bone.name))
        .collect();
    if !absent.is_empty() {
        entry(
            manifest,
            Kind::Defaulted,
            "skeleton",
            format!("humanoid bones without a joint: {}", absent.join(", ")),
        );
    }
    Ok(index)
}

fn check_mapped(profile: &Profile, mapped: &BTreeMap<&str, &str>, joints: &[&str]) -> Result<(), Error> {
    let mut by_joint: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for (bone, joint) in mapped {
        by_joint.entry(joint).or_default().push(kata(profile, bone));
    }
    if let Some((joint, bones)) = by_joint.iter().find(|(_, bones)| bones.len() > 1) {
        return invalid(format!(
            "joint {joint} is mapped to {}; each humanoid bone needs its own joint",
            bones.join(" and ")
        ));
    }
    let absent = |bone: &str| !mapped.contains_key(bone);
    let required: Vec<String> = profile
        .humanoid
        .iter()
        .filter(|bone| bone.required && absent(&bone.name))
        .map(|bone| named(profile, &bone.name))
        .collect();
    if !required.is_empty() {
        return invalid(format!(
            "missing required {} humanoid bones: {}; name the skeleton's joints by the standard (rig.rename_joints), \
             or say which joint each one is in mapping.bones (joints: {})",
            profile.name,
            required.join(", "),
            joints.join(", ")
        ));
    }
    if let Some((bone, parent)) = profile.humanoid.iter().find_map(|bone| {
        let parent = bone.parent.as_deref()?;
        (bone.requires_parent && !absent(&bone.name) && absent(parent)).then_some((&bone.name, parent))
    }) {
        return invalid(format!(
            "humanoid bone {} needs its parent {} mapped too",
            named(profile, bone),
            named(profile, parent)
        ));
    }
    Ok(())
}

fn check_hierarchy(tree: &PartTree, profile: &Profile, index: &BTreeMap<String, usize>) -> Result<(), Error> {
    let skeleton = tree.skeleton.as_ref();
    let joints: Vec<&str> =
        skeleton.map_or_else(Vec::new, |skeleton| skeleton.names.iter().map(String::as_str).collect());
    let by_name: BTreeMap<&str, &Bone> = profile.humanoid.iter().map(|bone| (bone.name.as_str(), bone)).collect();
    let scales = skeleton.map_or(&[][..], |skeleton| &skeleton.scales);
    for (bone, &joint) in index {
        let scale = scales[joint];
        let spread = scale
            .iter()
            .fold(0.0_f32, |spread, axis| spread.max((axis - scale[0]).abs()));
        if !scale.iter().all(|v| v.is_finite())
            || scale[0] <= 0.0
            || spread > profile.uniform_scale_tolerance * scale[0]
        {
            return invalid(format!(
                "joint {} of humanoid bone {} has scale {:?}; humanoid bones need a positive uniform scale \
                 (axes within {} of each other, relative)",
                joints[joint],
                named(profile, bone),
                scales[joint],
                profile.uniform_scale_tolerance
            ));
        }
        let mut above = by_name[bone.as_str()].parent.as_deref();
        while let Some(parent) = above.filter(|parent| !index.contains_key(*parent)) {
            above = by_name[parent].parent.as_deref();
        }
        let Some(ancestor) = above else { continue };
        let below = skeleton.is_some_and(|skeleton| skeleton.ancestors(joint).any(|up| up == index[ancestor]));
        if !below {
            return invalid(format!(
                "humanoid bone {} (joint {}) must be below {} (joint {}) in the skeleton",
                named(profile, bone),
                joints[joint],
                kata(profile, ancestor),
                joints[index[ancestor]]
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_model::{PartTree, Skeleton};

    use super::check_hierarchy;
    use crate::Profile;

    #[test]
    fn check_hierarchy_rejects_nonfinite_scales() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        let index = BTreeMap::from([("hips".to_owned(), 0_usize)]);
        for bad_scale in [[1.0, f32::NAN, 1.0], [f32::INFINITY; 3]] {
            let skeleton = Skeleton {
                names: vec!["Hips".into()].into(),
                parents: vec![-1].into(),
                translations: vec![[0.0; 3]].into(),
                rotations: vec![[0.0, 0.0, 0.0, 1.0]].into(),
                scales: vec![bad_scale].into(),
                inverse_binds: vec![[
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ]]
                .into(),
                bind_reference: None,
            };
            let tree = PartTree {
                skeleton: Some(skeleton),
                ..PartTree::default()
            };
            assert!(check_hierarchy(&tree, &profile, &index).is_err());
        }
    }
}
