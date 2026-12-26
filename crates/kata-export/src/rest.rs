use crate::{
    Error, Kind, Manifest, Profile, entry,
    humanoid::{edge, kata},
    profile::Aim,
};
use glam::Vec3;
use kata_kernel::{Aimed, NormalPolicy, facing_sign, joint_positions, rest_to};
use kata_lib::vrm::spring_bone::introduced_penetrations;
use kata_model::protocol::protocol;
use kata_model::{PartTree, SemanticPath};
use std::collections::BTreeMap;

pub fn faces_backward(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    manifest: &mut Manifest,
) -> Result<bool, Error> {
    let edge = edge(profile)?;
    let joint = |name: &str| {
        let (bone, _) = edge.humanoid.iter().find(|(_, kata)| *kata == name)?;
        humanoid.get(bone).copied()
    };
    let pair = protocol()
        .skeleton
        .facing
        .pairs
        .iter()
        .find_map(|[left, right]| Some(([left, right], [joint(left)?, joint(right)?])));
    let (Some(skeleton), Some(([left, right], joints))) = (&tree.skeleton, pair) else {
        return Ok(false);
    };
    let backward = facing_sign(&joint_positions(skeleton), joints) < 0.0;
    if backward {
        entry(
            manifest,
            Kind::Suspect,
            "skeleton",
            format!(
                "the character faces -Z: {left} lies at -X of {right}, as in VRM 0.x files; {} expects it to face +Z \
                 and export does not turn it (annotate does), so viewers show it from behind; rest-pose directions \
                 are mirrored to match",
                profile.name
            ),
        );
    }
    Ok(backward)
}

pub fn rest(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    backward: bool,
    normals: NormalPolicy,
    manifest: &mut Manifest,
) -> Result<PartTree, kata_gpu::Error> {
    if tree.skeleton.is_none() {
        return Ok(tree.clone());
    }
    let rest = &profile.rest;
    let (aims, unmapped): (Vec<&Aim>, Vec<&Aim>) = rest
        .aims
        .iter()
        .filter(|aim| humanoid.contains_key(&aim.bone))
        .partition(|aim| humanoid.contains_key(&aim.toward));
    let targets: Vec<_> = aims
        .iter()
        .map(|aim| {
            (
                [humanoid[&aim.bone], humanoid[&aim.toward]],
                mirrored(aim.direction, backward),
            )
        })
        .collect();
    let rested = rest_to(tree, &targets, rest.tolerance, normals)?;
    let results = &rested.results;
    let turned: Vec<_> = aims
        .iter()
        .zip(results)
        .filter_map(|(aim, result)| match result {
            Aimed::Turned(degrees) => Some((humanoid[&aim.bone], kata(profile, &aim.bone), *degrees)),
            _ => None,
        })
        .collect();
    let degenerate: Vec<&str> = aims
        .iter()
        .zip(results)
        .filter(|(_, result)| **result == Aimed::Degenerate)
        .map(|(aim, _)| kata(profile, &aim.bone))
        .collect();
    let unmapped: Vec<&str> = unmapped.iter().map(|aim| kata(profile, &aim.bone)).collect();
    let mut notes = Vec::new();
    if !turned.is_empty() {
        let carried = match normals {
            NormalPolicy::Transform => "positions, normals, morph deltas and inverse binds follow",
            NormalPolicy::Recompute => "positions, morph deltas and inverse binds follow",
        };
        notes.push(format!(
            "turned to the {} {} (degrees): {}; {carried}; each bone keeps its roll",
            profile.name,
            rest.name,
            turned
                .iter()
                .map(|(_, name, degrees)| format!("{name} {degrees:.1}"))
                .collect::<Vec<_>>()
                .join(", ")
        ));
        overlap_notes(tree, &rested.tree, &rest.name, &turned, &mut notes);
        if !unmapped.is_empty() {
            notes.push(format!(
                "not aimed, as the mapping names no bone they point toward: {}",
                unmapped.join(", ")
            ));
        }
    }
    if !degenerate.is_empty() {
        notes.push(format!(
            "not aimed, as each sits where the bone it points toward does: {}",
            degenerate.join(", ")
        ));
    }
    if !notes.is_empty() {
        let kind = if turned.is_empty() {
            Kind::Suspect
        } else {
            Kind::Converted
        };
        entry(manifest, kind, "rest pose", notes.join("; "));
    }
    left_note(&rested.left, profile, manifest);
    if !turned.is_empty() && normals == NormalPolicy::Recompute {
        let recomputed_parts = rested
            .tree
            .parts
            .values()
            .filter(|mesh| mesh.joints.is_some() && mesh.weights.is_some() && !mesh.indices.is_empty())
            .count();
        if recomputed_parts > 0 {
            entry(
                manifest,
                Kind::Converted,
                "rest pose normals",
                format!(
                    "recomputed smooth unit vertex normals on {recomputed_parts} baked part(s) after {} {} bake",
                    profile.name, rest.name
                ),
            );
        }
    }
    plane_notes(&rested.tree, profile, humanoid, backward, manifest);
    Ok(rested.tree)
}

fn overlap_notes(
    tree: &PartTree,
    rested: &PartTree,
    pose: &str,
    turned: &[(usize, &str, f32)],
    notes: &mut Vec<String>,
) {
    let springs = &tree.spring_bones;
    if springs.colliders.is_empty() {
        return;
    }
    let before = tree.skeleton.as_ref().expect("a skeleton");
    let after = rested.skeleton.as_ref().expect("a skeleton");
    for (tail, collider) in introduced_penetrations(before, after, springs) {
        let joint = &springs.colliders[collider].joint;
        let on_chain = |name: &str, index| {
            before
                .index(name)
                .is_some_and(|i| i == index || before.ancestors(i).any(|parent| parent == index))
        };
        let mut relative = turned
            .iter()
            .filter(|&&(index, _, _)| on_chain(joint, index) != on_chain(tail, index))
            .peekable();
        let arm = relative.peek().is_some()
            && relative.all(|&(_, name, _)| {
                protocol()
                    .regions
                    .iter()
                    .any(|(region, joints)| region.starts_with("arm.") && joints.iter().any(|bone| bone == name))
            });
        let change = if arm { "arm turn" } else { "rest conversion" };
        notes.push(format!(
            "{pose} {change} introduced rest-pose collider penetration at tail joint {tail:?} against collider \
             {collider:?} on {joint:?}"
        ));
    }
}

fn left_note(left: &[SemanticPath], profile: &Profile, manifest: &mut Manifest) {
    if left.is_empty() {
        return;
    }
    let left: Vec<&str> = left.iter().map(SemanticPath::as_str).collect();
    entry(
        manifest,
        Kind::Suspect,
        "rest pose",
        format!(
            "unskinned parts stay in the authored pose while the skinned ones turn to the {} {}: {}; bind them to a \
             joint to carry them",
            profile.name,
            profile.rest.name,
            left.join(", ")
        ),
    );
}

const fn mirrored([x, y, z]: [f32; 3], backward: bool) -> [f32; 3] {
    if backward { [-x, y, -z] } else { [x, y, z] }
}

fn plane_notes(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    backward: bool,
    manifest: &mut Manifest,
) {
    let positions = joint_positions(tree.skeleton.as_ref().expect("a skeleton"));
    let at = |bone: &String| positions[humanoid[bone]];
    for plane in &profile.rest.planes {
        if !plane.bones.iter().all(|bone| humanoid.contains_key(bone)) {
            continue;
        }
        let [origin, first, second] = [0, 1, 2].map(|corner| at(&plane.bones[corner]));
        let Some(normal) = (first - origin).cross(second - origin).try_normalize() else {
            continue;
        };
        let degrees = normal
            .angle_between(Vec3::from(mirrored(plane.normal, backward)))
            .to_degrees();
        if degrees > profile.rest.plane_tolerance {
            entry(
                manifest,
                Kind::Suspect,
                format!("rest pose {}", plane.name),
                format!(
                    "the plane through {} is {degrees:.1} degrees off the {} {}; Kata does not roll bones to fix it",
                    plane
                        .bones
                        .iter()
                        .map(|bone| kata(profile, bone))
                        .collect::<Vec<_>>()
                        .join(", "),
                    profile.name,
                    profile.rest.name
                ),
            );
        }
    }
}
