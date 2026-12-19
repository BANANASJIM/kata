use glam::Vec3;
use kata_export::{Profile, export_mtoon};
use kata_lib::gltf;
use kata_model::{Mapping, Mesh, PartTree, RigidAttachment, Skeleton};
use serde_json::json;
use std::collections::BTreeMap;

const JOINTS: [(&str, Option<&str>, [f32; 3]); 16] = [
    ("pelvis", None, [0.0, 1.0, 0.0]),
    ("spine", Some("pelvis"), [0.0, 0.2, 0.0]),
    ("head", Some("spine"), [0.0, 0.5, 0.0]),
    ("upper_arm.L", Some("spine"), [0.2, 0.4, 0.0]),
    ("forearm.L", Some("upper_arm.L"), [0.23, -0.19, 0.0]),
    ("hand.L", Some("forearm.L"), [0.23, -0.19, 0.0]),
    ("upper_arm.R", Some("spine"), [-0.2, 0.4, 0.0]),
    ("forearm.R", Some("upper_arm.R"), [-0.23, -0.19, 0.0]),
    ("hand.R", Some("forearm.R"), [-0.23, -0.19, 0.0]),
    ("thigh.L", Some("pelvis"), [0.1, -0.05, 0.0]),
    ("shin.L", Some("thigh.L"), [0.0, -0.45, 0.0]),
    ("foot.L", Some("shin.L"), [0.0, -0.45, 0.0]),
    ("thigh.R", Some("pelvis"), [-0.1, -0.05, 0.0]),
    ("shin.R", Some("thigh.R"), [0.0, -0.45, 0.0]),
    ("foot.R", Some("shin.R"), [0.0, -0.45, 0.0]),
    ("tip", Some("hand.L"), [0.1, 0.0, 0.0]),
];

fn skeleton() -> Skeleton {
    let index = |name: &str| JOINTS.iter().position(|(joint, _, _)| *joint == name).expect(name);
    let mut world = vec![Vec3::ZERO; JOINTS.len()];
    for (at, (_, parent, offset)) in JOINTS.iter().enumerate() {
        world[at] = parent.map_or(Vec3::ZERO, |parent| world[index(parent)]) + Vec3::from(*offset);
    }
    Skeleton {
        names: JOINTS.iter().map(|(name, _, _)| (*name).to_owned()).collect(),
        parents: JOINTS
            .iter()
            .map(|(_, parent, _)| parent.map_or(-1, |parent| i32::try_from(index(parent)).expect("fits")))
            .collect(),
        translations: JOINTS.iter().map(|(_, _, offset)| *offset).collect(),
        rotations: vec![[0.0, 0.0, 0.0, 1.0]; JOINTS.len()].into(),
        scales: vec![[1.0; 3]; JOINTS.len()].into(),
        bind_reference: None,
        inverse_binds: world
            .iter()
            .map(|&at| glam::Mat4::from_translation(-at).transpose().to_cols_array_2d())
            .collect(),
    }
}

fn world(skeleton: &Skeleton, joint: &str) -> Vec3 {
    let worlds = kata_kernel::world_matrices(skeleton);
    let at = skeleton.names.iter().position(|name| name == joint).expect(joint);
    Vec3::new(worlds[at][0][3], worlds[at][1][3], worlds[at][2][3])
}

#[test]
fn the_rest_pose_carries_unskinned_parts_attached_to_a_turned_joint() {
    let skeleton = skeleton();
    let ring = Mesh {
        positions: vec![(world(&skeleton, "hand.L") + Vec3::new(0.0, 0.03, 0.0)).to_array(); 3].into(),
        indices: vec![[0, 1, 2]].into(),
        ..Mesh::default()
    };
    let mut tree = PartTree {
        parts: std::iter::once(("accessory.hand".parse().expect("path"), ring)).collect(),
        skeleton: Some(skeleton),
        ..PartTree::default()
    };
    tree.relations.rigid_attachments.push(RigidAttachment {
        part: "accessory.hand".parse().expect("path"),
        region: None,
        joint: "hand.L".into(),
        tolerance: 0.001,
    });
    let mapping = Mapping {
        bones: JOINTS
            .iter()
            .map(|(name, _, _)| ((*name).to_owned(), (*name).to_owned()))
            .collect(),
        ..Mapping::default()
    };
    let meta = json!({"name": "Synthetic", "authors": ["tests"]});
    let profile = Profile::builtin("vrm1").expect("profile");
    let (bytes, _) = export_mtoon(
        &tree,
        &profile,
        &mapping,
        meta.as_object().expect("object"),
        &BTreeMap::new(),
    )
    .expect("exports");
    let (back, _) = gltf::read(&bytes, None).expect("reads");
    let skeleton = back.skeleton.as_ref().expect("skeleton");
    let ring = Vec3::from(back.parts.values().next().expect("part").positions[0]);
    let hand = world(skeleton, "hand.L");
    assert!(ring.distance(hand) < 0.05, "{ring} vs {hand}");
    assert!(hand.y > 1.55, "{hand}");
}
