use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};
use kata_kernel::{Aimed, facing_sign, joint_positions, matrix, rest_to, rows};
use kata_model::standard::Standard;
use kata_model::{Attribute, Column, Mesh, Morph, PartTree, Skeleton};

use crate::report::{Facing, Rest};

pub fn compact(mesh: &Mesh) -> Option<Mesh> {
    let used = kata_kernel::field::referenced(mesh);
    if used.iter().all(|&kept| kept) {
        return None;
    }
    let kept: Vec<usize> = (0..used.len()).filter(|&vertex| used[vertex]).collect();
    let mut remap = vec![0u32; used.len()];
    for (new, &old) in kept.iter().enumerate() {
        remap[old] = u32::try_from(new).expect("vertex counts fit u32");
    }
    let take = |column: &[[f32; 3]]| -> Column<[f32; 3]> { kept.iter().map(|&vertex| column[vertex]).collect() };
    Some(Mesh {
        positions: take(&mesh.positions),
        indices: mesh
            .indices
            .iter()
            .map(|face| face.map(|vertex| remap[vertex as usize]))
            .collect(),
        normals: mesh.normals.as_deref().map(take),
        uvs: mesh
            .uvs
            .as_ref()
            .map(|uvs| kept.iter().map(|&vertex| uvs[vertex]).collect()),
        joints: mesh
            .joints
            .as_ref()
            .map(|joints| kept.iter().map(|&vertex| joints[vertex]).collect()),
        weights: mesh
            .weights
            .as_ref()
            .map(|weights| kept.iter().map(|&vertex| weights[vertex]).collect()),
        point_ids: mesh
            .point_ids
            .as_ref()
            .map(|ids| kept.iter().map(|&vertex| ids[vertex]).collect()),
        attributes: mesh
            .attributes
            .iter()
            .map(|(name, attribute)| {
                let width = attribute.width;
                let values = kept
                    .iter()
                    .flat_map(|&vertex| attribute.values[vertex * width..(vertex + 1) * width].iter().copied())
                    .collect();
                (name.clone(), Attribute { width, values })
            })
            .collect(),
        morphs: mesh
            .morphs
            .iter()
            .map(|(name, morph)| {
                let morph = Morph {
                    positions: take(&morph.positions),
                    normals: morph.normals.as_deref().map(take),
                };
                (name.clone(), morph)
            })
            .collect(),
        ..mesh.clone()
    })
}

fn rotate(column: &[[f32; 3]], rotation: Quat) -> Column<[f32; 3]> {
    column
        .iter()
        .map(|&value| (rotation * Vec3::from(value)).to_array())
        .collect()
}

pub fn facing(tree: &PartTree, bones: &BTreeMap<String, String>, standard: &Standard) -> (PartTree, Facing) {
    let Some(skeleton) = &tree.skeleton else {
        return (tree.clone(), Facing::default());
    };
    let positions = joint_positions(skeleton);
    let at = |name: &str| skeleton.index(bones.get(name)?);
    let decided = standard
        .skeleton
        .facing
        .pairs
        .iter()
        .find_map(|[left, right]| Some((left, right, [at(left)?, at(right)?])));
    let Some((left, right, joints)) = decided else {
        return (
            tree.clone(),
            Facing {
                turned: false,
                evidence: "no left and right joint pair is mapped; facing left as it is".into(),
                unskinned: Vec::new(),
            },
        );
    };
    let backward = facing_sign(&positions, joints) < 0.0;
    let evidence = format!(
        "{left} at x {:.3}, {right} at x {:.3}; the standard faces +Z with the character's left at +X",
        positions[joints[0]].x, positions[joints[1]].x
    );
    if !backward {
        return (
            tree.clone(),
            Facing {
                turned: false,
                evidence,
                unskinned: Vec::new(),
            },
        );
    }
    let turn = &standard.skeleton.facing.turn;
    let rotation = Quat::from_axis_angle(Vec3::from(turn.axis).normalize(), turn.degrees.to_radians());
    let unskinned: Vec<String> = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.joints.is_none())
        .map(|(path, _)| path.to_string())
        .collect();
    (
        turned(tree, skeleton, rotation),
        Facing {
            turned: true,
            evidence: format!("{evidence}; turned {} degrees about {:?}", turn.degrees, turn.axis),
            unskinned,
        },
    )
}

fn turned(tree: &PartTree, skeleton: &Skeleton, rotation: Quat) -> PartTree {
    let parts = tree
        .parts
        .iter()
        .map(|(path, mesh)| {
            let turned = Mesh {
                positions: rotate(&mesh.positions, rotation),
                normals: mesh.normals.as_deref().map(|normals| rotate(normals, rotation)),
                morphs: mesh
                    .morphs
                    .iter()
                    .map(|(name, morph)| {
                        let morph = Morph {
                            positions: rotate(&morph.positions, rotation),
                            normals: morph.normals.as_deref().map(|normals| rotate(normals, rotation)),
                        };
                        (name.clone(), morph)
                    })
                    .collect(),
                ..mesh.clone()
            };
            (path.clone(), turned)
        })
        .collect();
    let undo = Mat4::from_quat(rotation.inverse());
    let root = |joint: usize| skeleton.parents[joint] < 0;
    let skeleton = Skeleton {
        translations: (0..skeleton.names.len())
            .map(|joint| {
                let t = skeleton.translations[joint];
                if root(joint) {
                    (rotation * Vec3::from(t)).to_array()
                } else {
                    t
                }
            })
            .collect(),
        rotations: (0..skeleton.names.len())
            .map(|joint| {
                let q = skeleton.rotations[joint];
                if root(joint) {
                    (rotation * Quat::from_array(q)).normalize().to_array()
                } else {
                    q
                }
            })
            .collect(),
        bind_reference: None,
        inverse_binds: skeleton
            .inverse_binds
            .iter()
            .map(|bind| rows(matrix(bind) * undo))
            .collect(),
        ..skeleton.clone()
    };
    PartTree {
        parts,
        skeleton: Some(skeleton),
        ..tree.clone()
    }
}

pub fn rest(tree: &PartTree, bones: &BTreeMap<String, String>, standard: &Standard) -> (PartTree, Rest) {
    let rule = &standard.rest;
    let mut report = Rest {
        name: rule.name.clone(),
        ..Rest::default()
    };
    let Some(skeleton) = &tree.skeleton else {
        report.missing = rule.aims.iter().map(|aim| aim.joint.clone()).collect();
        return (tree.clone(), report);
    };
    let at = |name: &str| skeleton.index(bones.get(name)?);
    let mut targets = Vec::new();
    let mut aimed_names = Vec::new();
    for aim in &rule.aims {
        let (Some(joint), Some(toward), Some(side)) = (at(&aim.joint), at(&aim.toward), standard.side(&aim.joint))
        else {
            report.missing.push(aim.joint.clone());
            continue;
        };
        let direction = match (aim.down, aim.out) {
            (Some(down), _) => {
                let down = down.to_radians();
                [side * down.cos(), -down.sin(), 0.0]
            }
            (None, Some(out)) => {
                let out = out.to_radians();
                [side * out.sin(), -out.cos(), 0.0]
            }
            (None, None) => {
                report.missing.push(aim.joint.clone());
                continue;
            }
        };
        targets.push(([joint, toward], direction));
        aimed_names.push(aim.joint.clone());
    }
    let rested = rest_to(tree, &targets, rule.tolerance);
    for (name, result) in aimed_names.iter().zip(&rested.results) {
        match result {
            Aimed::Turned(degrees) => {
                report.turned.insert(name.clone(), *degrees);
            }
            Aimed::Within(_) => report.within.push(name.clone()),
            Aimed::Degenerate => report.missing.push(name.clone()),
        }
    }
    report.done = !targets.is_empty();
    report.carried = rested.carried.iter().map(ToString::to_string).collect();
    report.left = rested.left.iter().map(ToString::to_string).collect();
    (rested.tree, report)
}
