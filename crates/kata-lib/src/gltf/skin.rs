use std::collections::{BTreeMap, BTreeSet};

use glam::Mat4;
use gltf::{Document, Node};
use kata_model::{Report, Skeleton};

use crate::import::Names;

use super::{Error, IDENTITY, label};

pub(super) struct Skins {
    pub(super) skeleton: Option<Skeleton>,
    pub(super) nodes: BTreeSet<usize>,
    pub(super) named: BTreeMap<u64, String>,
    pub(super) remaps: Vec<Vec<u16>>,
}

struct Joint<'a> {
    node: Node<'a>,
    bind: [[f32; 4]; 4],
    rebinds: Option<usize>,
}

pub(super) fn read_skins<'s>(
    document: &Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Skins, Error> {
    let (joints, names, remaps) = union_of_skins(document, data, report)?;
    if joints.is_empty() {
        return Ok(Skins {
            skeleton: None,
            nodes: BTreeSet::new(),
            named: BTreeMap::new(),
            remaps,
        });
    }
    let (parents, trs) = rest_pose(document, &joints, report)?;
    let by_node = joints
        .iter()
        .zip(&names)
        .filter(|(joint, _)| joint.rebinds.is_none())
        .map(|(joint, name)| (joint.node.index() as u64, name.clone()))
        .collect();
    let skeleton = Skeleton {
        names: names.into(),
        parents: parents
            .into_iter()
            .map(|parent| parent.map_or(-1, |slot| i32::try_from(slot).expect("joint counts fit u16")))
            .collect(),
        translations: trs.iter().map(|(t, _, _)| *t).collect(),
        rotations: trs.iter().map(|(_, r, _)| *r).collect(),
        scales: trs.iter().map(|(_, _, s)| *s).collect(),
        bind_reference: None,
        inverse_binds: joints.iter().map(|joint| joint.bind).collect(),
    };
    Ok(Skins {
        skeleton: Some(skeleton),
        nodes: joints.iter().map(|joint| joint.node.index()).collect(),
        named: by_node,
        remaps,
    })
}

type Union<'a> = (Vec<Joint<'a>>, Vec<String>, Vec<Vec<u16>>);

fn union_of_skins<'a, 's>(
    document: &'a Document,
    data: impl Clone + Fn(gltf::Buffer) -> Option<&'s [u8]>,
    report: &mut Report,
) -> Result<Union<'a>, Error> {
    let mut joints: Vec<Joint<'a>> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut taken = Names::default();
    let mut remaps = Vec::new();
    for skin in document.skins() {
        let binds: Vec<_> = skin.reader(data.clone()).read_inverse_bind_matrices().map_or_else(
            || {
                report.defaults.push(format!(
                    "skin {} has no inverseBindMatrices; used identity matrices",
                    skin.index()
                ));
                vec![IDENTITY; skin.joints().len()]
            },
            |matrices| matrices.map(kata_model::transpose).collect(),
        );
        let mut rebound = Vec::new();
        let mut remap = Vec::new();
        for (node, bind) in skin.joints().zip(binds) {
            let index = joints
                .iter()
                .position(|joint| joint.node.index() == node.index() && joint.bind == bind)
                .unwrap_or_else(|| {
                    let rebinds = joints
                        .iter()
                        .position(|joint| joint.node.index() == node.index() && joint.rebinds.is_none());
                    let name = rebinds.map_or_else(
                        || node.name().map(str::to_owned),
                        |original| {
                            rebound.push(names[original].clone());
                            Some(format!("{}@skin{}", names[original], skin.index()))
                        },
                    );
                    names.push(taken.unique(name.as_deref().unwrap_or_default(), "joint", node.index(), report));
                    joints.push(Joint { node, bind, rebinds });
                    joints.len() - 1
                });
            remap.push(u16::try_from(index).map_err(|_| Error::Unsupported("skins have over 65536 joints".into()))?);
        }
        if !rebound.is_empty() {
            report.defaults.push(format!(
                "skin {0} binds joints {rebound:?} differently from an earlier skin; its meshes use added joints \
                 <joint>@skin{0}, children of those joints with identity transforms, that keep its binds",
                skin.index()
            ));
        }
        remaps.push(remap);
    }
    Ok((joints, names, remaps))
}

type Trs = ([f32; 3], [f32; 4], [f32; 3]);

fn rest_pose(
    document: &Document,
    joints: &[Joint],
    report: &mut Report,
) -> Result<(Vec<Option<usize>>, Vec<Trs>), Error> {
    let mut parent = vec![None; document.nodes().len()];
    for node in document.nodes() {
        for child in node.children() {
            parent[child.index()] = Some(node.index());
        }
    }
    let original = |node: usize| {
        joints
            .iter()
            .position(|joint| joint.node.index() == node && joint.rebinds.is_none())
    };
    let nodes: Vec<Node> = document.nodes().collect();
    let mut parents: Vec<Option<usize>> = Vec::with_capacity(joints.len());
    let mut trs = Vec::with_capacity(joints.len());
    for joint in joints {
        if let Some(rebinds) = joint.rebinds {
            parents.push(Some(rebinds));
            trs.push(([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3]));
            continue;
        }
        let mut between = Vec::new();
        let mut above = parent[joint.node.index()];
        while let Some(node) = above.filter(|&node| original(node).is_none()) {
            if between.len() == nodes.len() {
                return Err(Error::Unsupported(format!(
                    "the nodes above joint {} form a cycle; glTF nodes form trees",
                    label(&joint.node)
                )));
            }
            between.push(&nodes[node]);
            above = parent[node];
        }
        parents.push(above.and_then(original));
        if matches!(joint.node.transform(), gltf::scene::Transform::Matrix { .. }) {
            report.losses.push(format!(
                "joint {} matrix decomposed into translation, rotation, scale",
                label(&joint.node)
            ));
        }
        if between.iter().all(|node| node.transform().matrix() == IDENTITY) {
            trs.push(joint.node.transform().decomposed());
            continue;
        }
        let folded = between
            .iter()
            .rev()
            .chain([&&joint.node])
            .fold(Mat4::IDENTITY, |world, node| {
                world * Mat4::from_cols_array_2d(&node.transform().matrix())
            });
        let (scale, rotation, translation) = folded.to_scale_rotation_translation();
        trs.push((translation.to_array(), rotation.to_array(), scale.to_array()));
        report.losses.push(format!(
            "joint {}: transforms of nodes {} between it and its parent joint folded into its own",
            label(&joint.node),
            between.iter().map(|node| label(node)).collect::<Vec<_>>().join(", ")
        ));
    }
    Ok((parents, trs))
}
