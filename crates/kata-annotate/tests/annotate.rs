use std::collections::BTreeMap;

use glam::{Mat4, Vec3};
use kata_annotate::{Annotation, Status, annotate};
use kata_kernel::{evaluate, world_matrices};
use kata_model::{Mesh, Morph, PartTree, RigidAttachment, SemanticPath, Skeleton};

type Joint<'a> = (&'a str, Option<&'a str>, [f32; 3]);

fn skeleton(joints: &[Joint]) -> Skeleton {
    let index = |name: &str| joints.iter().position(|(joint, _, _)| *joint == name).expect(name);
    let mut world = vec![Vec3::ZERO; joints.len()];
    for (at, (_, parent, offset)) in joints.iter().enumerate() {
        world[at] = parent.map_or(Vec3::ZERO, |parent| world[index(parent)]) + Vec3::from(*offset);
    }
    Skeleton {
        names: joints.iter().map(|(name, _, _)| (*name).to_owned()).collect(),
        parents: joints
            .iter()
            .map(|(_, parent, _)| parent.map_or(-1, |parent| i32::try_from(index(parent)).expect("fits")))
            .collect(),
        translations: joints.iter().map(|(_, _, offset)| *offset).collect(),
        rotations: vec![[0.0, 0.0, 0.0, 1.0]; joints.len()].into(),
        scales: vec![[1.0; 3]; joints.len()].into(),
        bind_reference: None,
        inverse_binds: world
            .iter()
            .map(|&at| kata_kernel::rows(Mat4::from_translation(-at)))
            .collect(),
    }
}

fn humanoid(names: [&str; 16], side: f32) -> Vec<Joint<'_>> {
    let [
        hips,
        spine,
        chest,
        neck,
        head,
        shoulder_l,
        arm_l,
        forearm_l,
        hand_l,
        shoulder_r,
        arm_r,
        forearm_r,
        hand_r,
        thigh_l,
        shin_l,
        foot_l,
    ] = names;
    vec![
        (hips, None, [0.0, 1.0, 0.0]),
        (spine, Some(hips), [0.0, 0.1, 0.0]),
        (chest, Some(spine), [0.0, 0.15, 0.0]),
        (neck, Some(chest), [0.0, 0.2, 0.0]),
        (head, Some(neck), [0.0, 0.1, 0.0]),
        (shoulder_l, Some(chest), [side * 0.05, 0.15, 0.0]),
        (arm_l, Some(shoulder_l), [side * 0.1, 0.0, 0.0]),
        (forearm_l, Some(arm_l), [side * 0.25, 0.0, 0.0]),
        (hand_l, Some(forearm_l), [side * 0.25, 0.0, 0.0]),
        (shoulder_r, Some(chest), [-side * 0.05, 0.15, 0.0]),
        (arm_r, Some(shoulder_r), [-side * 0.1, 0.0, 0.0]),
        (forearm_r, Some(arm_r), [-side * 0.25, 0.0, 0.0]),
        (hand_r, Some(forearm_r), [-side * 0.25, 0.0, 0.0]),
        (thigh_l, Some(hips), [side * 0.1, -0.05, 0.0]),
        (shin_l, Some(thigh_l), [0.0, -0.45, 0.0]),
        (foot_l, Some(shin_l), [0.0, -0.45, 0.0]),
    ]
}

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn strip(skeleton: &Skeleton, joint: &str, from: [f32; 3], to: [f32; 3], material: &str) -> Mesh {
    let at = u16::try_from(skeleton.names.iter().position(|name| name == joint).expect(joint)).expect("fits");
    let lerp = |t: f32| Vec3::from(from).lerp(Vec3::from(to), t);
    let positions: Vec<[f32; 3]> = (0..=4)
        .flat_map(|step| {
            #[allow(clippy::cast_precision_loss)]
            let point = lerp(step as f32 / 4.0);
            [
                (point + Vec3::new(0.0, 0.0, 0.03)).to_array(),
                (point - Vec3::new(0.0, 0.0, 0.03)).to_array(),
            ]
        })
        .collect();
    let indices: Vec<[u32; 3]> = (0..4u32)
        .flat_map(|step| {
            let base = step * 2;
            [[base, base + 1, base + 2], [base + 2, base + 1, base + 3]]
        })
        .collect();
    Mesh {
        joints: Some(vec![[at, 0, 0, 0]; positions.len()].into()),
        weights: Some(vec![[1.0, 0.0, 0.0, 0.0]; positions.len()].into()),
        positions: positions.into(),
        indices: indices.into(),
        material: Some(material.into()),
        ..Mesh::default()
    }
}

fn character(skeleton: Skeleton, parts: Vec<(&str, Mesh)>) -> PartTree {
    PartTree {
        parts: parts.into_iter().map(|(name, mesh)| (path(name), mesh)).collect(),
        skeleton: Some(skeleton),
        ..PartTree::default()
    }
}

fn bone<'a>(tree: &'a PartTree, name: &str) -> &'a str {
    tree.mapping.bones.get(name).map_or("", String::as_str)
}

fn role<'a>(report: &'a Annotation, from: &str) -> &'a str {
    let part = report.parts.iter().find(|part| part.from == from).expect(from);
    part.path.as_str()
}

const MIXAMO: [&str; 16] = [
    "mixamorig:Hips",
    "mixamorig:Spine",
    "mixamorig:Spine1",
    "mixamorig:Neck",
    "mixamorig:Head",
    "mixamorig:LeftShoulder",
    "mixamorig:LeftArm",
    "mixamorig:LeftForeArm",
    "mixamorig:LeftHand",
    "mixamorig:RightShoulder",
    "mixamorig:RightArm",
    "mixamorig:RightForeArm",
    "mixamorig:RightHand",
    "mixamorig:LeftUpLeg",
    "mixamorig:LeftLeg",
    "mixamorig:LeftFoot",
];

#[test]
fn mixamo_upleg_is_the_thigh_and_leg_the_shin() {
    let skeleton = skeleton(&humanoid(MIXAMO, 1.0));
    let body = strip(&skeleton, "mixamorig:Spine", [0.0, 1.0, 0.1], [0.0, 1.4, 0.1], "Body");
    let (tree, report) = annotate(&character(skeleton, vec![("Body", body)]), None, false).expect("annotates");
    assert_eq!(report.source.name, "mixamo");
    assert_eq!(bone(&tree, "thigh.L"), "mixamorig:LeftUpLeg");
    assert_eq!(bone(&tree, "shin.L"), "mixamorig:LeftLeg");
    assert_eq!(bone(&tree, "upper_arm.L"), "mixamorig:LeftArm");
    assert_eq!(bone(&tree, "chest"), "mixamorig:Spine1");
}

#[test]
fn mmd_english_leg_is_the_thigh_and_knee_the_shin() {
    let names = [
        "Hips_07",
        "Spine_08",
        "Chest_09",
        "Neck_10",
        "Head_11",
        "Left shoulder_12",
        "Left arm_13",
        "Left elbow_14",
        "Left wrist_15",
        "Right shoulder_16",
        "Right arm_17",
        "Right elbow_18",
        "Right wrist_19",
        "Left leg_20",
        "Left knee_21",
        "Left ankle_22",
    ];
    let skeleton = skeleton(&humanoid(names, 1.0));
    let body = strip(&skeleton, "Spine_08", [0.0, 1.0, 0.1], [0.0, 1.4, 0.1], "Body");
    let (tree, _) = annotate(&character(skeleton, vec![("Body", body)]), None, false).expect("annotates");
    assert_eq!(bone(&tree, "thigh.L"), "Left leg_20");
    assert_eq!(bone(&tree, "shin.L"), "Left knee_21");
    assert_eq!(bone(&tree, "forearm.L"), "Left elbow_14");
}

const MMD: [&str; 16] = [
    "\u{8170}",
    "\u{4e0a}\u{534a}\u{8eab}",
    "\u{4e0a}\u{534a}\u{8eab}2",
    "\u{9996}",
    "\u{982d}",
    "\u{5de6}\u{80a9}",
    "\u{5de6}\u{8155}",
    "\u{5de6}\u{3072}\u{3058}",
    "\u{5de6}\u{624b}\u{9996}",
    "\u{53f3}\u{80a9}",
    "\u{53f3}\u{8155}",
    "\u{53f3}\u{3072}\u{3058}",
    "\u{53f3}\u{624b}\u{9996}",
    "\u{5de6}\u{8db3}",
    "\u{5de6}\u{3072}\u{3056}",
    "\u{5de6}\u{8db3}\u{9996}",
];

#[test]
fn cjk_names_match_whole_tokens() {
    let skeleton = skeleton(&humanoid(MMD, 1.0));
    let piece = |material: &str| {
        let joint = if material == "\u{524d}\u{53d1}" {
            "\u{982d}"
        } else {
            "\u{4e0a}\u{534a}\u{8eab}2"
        };
        strip(&skeleton, joint, [0.0, 1.2, 0.1], [0.1, 1.3, 0.1], material)
    };
    let parts = [
        "\u{8896}\u{53e3}",
        "\u{9886}\u{53e3}",
        "\u{773c}\u{955c}",
        "\u{4f53}",
        "\u{9996}\u{9970}",
        "\u{9996}",
        "\u{524d}\u{53d1}",
    ];
    let tree = character(
        skeleton.clone(),
        parts.iter().map(|name| (*name, piece(name))).collect(),
    );
    let (_, report) = annotate(&tree, None, false).expect("annotates");
    assert_eq!(report.source.name, "mmd");
    for (from, expected) in [
        ("\u{773c}\u{955c}", "accessory.face"),
        ("\u{4f53}", "body.skin"),
        ("\u{9996}\u{9970}", "accessory.neck"),
        ("\u{524d}\u{53d1}", "hair.front"),
    ] {
        assert_eq!(role(&report, from), expected, "{from}");
    }
    assert!(role(&report, "\u{9996}").starts_with("body.skin"));
    for cuff in ["\u{8896}\u{53e3}", "\u{9886}\u{53e3}"] {
        assert!(!role(&report, cuff).starts_with("mouth"), "{cuff}");
    }
}

#[test]
fn a_part_mostly_on_body_joints_is_skin_even_with_a_few_face_vertices() {
    let mut joints = humanoid(MMD, 1.0);
    joints.push(("Face_Head", Some("\u{982d}"), [0.0, 0.05, 0.05]));
    let skeleton = skeleton(&joints);
    let mut body = strip(
        &skeleton,
        "\u{4e0a}\u{534a}\u{8eab}",
        [0.0, 1.0, 0.1],
        [0.0, 1.5, 0.1],
        "Object_1",
    );
    let face = u16::try_from(joints.len() - 1).expect("fits");
    body.joints
        .as_mut()
        .expect("skinned")
        .iter_mut()
        .next()
        .expect("first row")[0] = face;
    let (_, report) = annotate(&character(skeleton, vec![("Object_1", body)]), Some("mmd"), false).expect("annotates");
    assert_eq!(role(&report, "Object_1"), "body.skin");
}

const VROID: [&str; 16] = [
    "J_Bip_C_Hips",
    "J_Bip_C_Spine",
    "J_Bip_C_Chest",
    "J_Bip_C_Neck",
    "J_Bip_C_Head",
    "J_Bip_L_Shoulder",
    "J_Bip_L_UpperArm",
    "J_Bip_L_LowerArm",
    "J_Bip_L_Hand",
    "J_Bip_R_Shoulder",
    "J_Bip_R_UpperArm",
    "J_Bip_R_LowerArm",
    "J_Bip_R_Hand",
    "J_Bip_L_UpperLeg",
    "J_Bip_L_LowerLeg",
    "J_Bip_L_Foot",
];

#[test]
fn a_backward_rig_turns_with_its_unskinned_parts() {
    let skeleton = skeleton(&humanoid(VROID, -1.0));
    let body = strip(
        &skeleton,
        "J_Bip_C_Spine",
        [0.0, 1.0, 0.1],
        [0.0, 1.4, 0.1],
        "Body_SKIN",
    );
    let mut hat = strip(&skeleton, "J_Bip_C_Head", [0.1, 1.6, 0.2], [0.2, 1.6, 0.2], "Hat");
    (hat.joints, hat.weights) = (None, None);
    let tree = character(skeleton, vec![("Body", body), ("Hat", hat.clone())]);
    let (turned, report) = annotate(&tree, None, false).expect("annotates");
    assert!(report.facing.turned, "{}", report.facing.evidence);
    assert_eq!(report.facing.unskinned, ["accessory.head"]);
    let moved = turned.parts[&path("accessory.head")].positions.clone();
    for (was, now) in hat.positions.iter().zip(moved.iter()) {
        assert!((was[0] + now[0]).abs() < 1e-6 && (was[2] + now[2]).abs() < 1e-6 && (was[1] - now[1]).abs() < 1e-6);
    }
    let before = evaluate(&tree).expect("GPU");
    let after = evaluate(&turned).expect("GPU");
    for (was, now) in before[&path("Body")].iter().zip(after[&path("body.skin")].iter()) {
        assert!((was[0] + now[0]).abs() < 1e-5 && (was[2] + now[2]).abs() < 1e-5);
    }
    let worlds = world_matrices(turned.skeleton.as_ref().expect("skeleton"));
    let names = &turned.skeleton.as_ref().expect("skeleton").names;
    let x = |joint: &str| worlds[names.iter().position(|name| name == joint).expect(joint)][0][3];
    assert!(x("J_Bip_L_UpperArm") > x("J_Bip_R_UpperArm"));
}

#[test]
fn the_rest_pose_aims_arms_forty_degrees_down_and_carries_attached_rigid_parts() {
    let skeleton = skeleton(&humanoid(VROID, 1.0));
    let body = strip(
        &skeleton,
        "J_Bip_C_Spine",
        [0.0, 1.0, 0.1],
        [0.0, 1.4, 0.1],
        "Body_SKIN",
    );
    let mut ring = strip(&skeleton, "J_Bip_L_Hand", [0.75, 1.4, 0.0], [0.8, 1.4, 0.0], "Ring");
    (ring.joints, ring.weights) = (None, None);
    let mut tree = character(skeleton, vec![("Body", body), ("Ring", ring)]);
    tree.relations.rigid_attachments.push(RigidAttachment {
        part: path("Ring"),
        region: None,
        joint: "J_Bip_L_Hand".into(),
        tolerance: 0.001,
    });
    let (posed, report) = annotate(&tree, None, true).expect("annotates");
    assert!(report.rest.turned.contains_key("upper_arm.L"));
    let skeleton = posed.skeleton.as_ref().expect("skeleton");
    let worlds = world_matrices(skeleton);
    let at = |joint: &str| {
        let world = worlds[skeleton.names.iter().position(|name| name == joint).expect(joint)];
        Vec3::new(world[0][3], world[1][3], world[2][3])
    };
    let arm = (at("J_Bip_L_LowerArm") - at("J_Bip_L_UpperArm")).normalize();
    let down = 40f32.to_radians();
    assert!(arm.distance(Vec3::new(down.cos(), -down.sin(), 0.0)) < 1e-4, "{arm}");
    assert_eq!(report.rest.carried, ["accessory.hand"]);
    let ring = posed.parts[&path("accessory.hand")].positions[0];
    assert!(Vec3::from(ring).distance(at("J_Bip_L_Hand")) < 0.2);
    assert!(ring[1] < 1.3, "{ring:?}");
}

#[test]
fn morph_names_give_controls_and_controls_compose_compounds() {
    let skeleton = skeleton(&humanoid(VROID, 1.0));
    let mut face = strip(
        &skeleton,
        "J_Bip_C_Head",
        [-0.05, 1.6, 0.1],
        [0.05, 1.6, 0.1],
        "Face_00_SKIN",
    );
    let delta = Morph {
        positions: vec![[0.0, 0.001, 0.0]; face.positions.len()].into(),
        normals: None,
    };
    face.morphs = [
        "Face.M_F00_000_00_Fcl_EYE_Joy",
        "Face.M_F00_000_00_Fcl_MTH_Joy",
        "Fcl_BRW_Joy",
    ]
    .iter()
    .map(|name| ((*name).to_owned(), delta.clone()))
    .collect();
    let (tree, report) = annotate(&character(skeleton, vec![("Face", face)]), None, false).expect("annotates");
    let status = |name: &str| {
        report
            .expressions
            .iter()
            .find(|item| item.name == name)
            .map(|item| item.status)
    };
    assert_eq!(status("eye.smile"), Some(Status::Inferred));
    assert_eq!(status("mouth.open_smile"), Some(Status::Inferred));
    assert_eq!(status("happy"), Some(Status::Composed));
    assert_eq!(status("mouth.aa"), Some(Status::Missing));
    let weights: BTreeMap<&str, f32> = tree.mapping.expressions["happy"]
        .iter()
        .map(|bind| (bind.morph.as_str(), bind.weight))
        .collect();
    assert_eq!(weights["Fcl_BRW_Joy"], 0.5);
    assert_eq!(weights["Face.M_F00_000_00_Fcl_EYE_Joy"], 1.0);
}

#[test]
fn face_openings_give_corners_from_inner_to_outer_and_right_to_left() {
    let mut joints = humanoid(VROID, 1.0);
    joints.push(("J_Adj_L_FaceEye", Some("J_Bip_C_Head"), [0.04, -0.04, 0.0]));
    joints.push(("J_Adj_R_FaceEye", Some("J_Bip_C_Head"), [-0.04, -0.04, 0.0]));
    let skeleton = skeleton(&joints);
    let head = u16::try_from(
        skeleton
            .names
            .iter()
            .position(|name| name == "J_Bip_C_Head")
            .expect("head"),
    )
    .expect("fits");
    let step = 0.01;
    let (columns, rows) = (21u32, 21u32);
    let mut positions = Vec::new();
    for row in 0..rows {
        for column in 0..columns {
            #[allow(clippy::cast_precision_loss)]
            let (x, y) = ((column as f32).mul_add(step, -0.1), (row as f32).mul_add(step, 1.4));
            let nose = if x.abs() < 0.005 && (y - 1.48).abs() < 0.005 {
                0.02
            } else {
                0.0
            };
            positions.push([x, y, 0.05 + nose]);
        }
    }
    let hole = |x: f32, y: f32| {
        let eye = (0.02..0.06).contains(&x.abs()) && (1.50..1.52).contains(&y);
        eye || ((-0.02..0.02).contains(&x) && (1.44..1.45).contains(&y))
    };
    let mut indices = Vec::new();
    for row in 0..rows - 1 {
        for column in 0..columns - 1 {
            let corner = row * columns + column;
            let middle = Vec3::from(positions[corner as usize]) + Vec3::splat(step / 2.0);
            if !hole(middle.x, middle.y) {
                indices.push([corner, corner + 1, corner + columns]);
                indices.push([corner + columns, corner + 1, corner + columns + 1]);
            }
        }
    }
    let face = Mesh {
        joints: Some(vec![[head, 0, 0, 0]; positions.len()].into()),
        weights: Some(vec![[1.0, 0.0, 0.0, 0.0]; positions.len()].into()),
        positions: positions.into(),
        indices: indices.into(),
        material: Some("Face_00_SKIN".into()),
        ..Mesh::default()
    };
    let (tree, report) = annotate(&character(skeleton, vec![("Face", face)]), None, false).expect("annotates");
    let mesh = &tree.parts[&path("head.face")];
    let at = |name: &str| {
        let anchor = mesh
            .landmarks
            .get(name)
            .unwrap_or_else(|| panic!("{name}: {:?}", report.landmarks));
        let corners = mesh.indices[anchor.face as usize].map(|vertex| Vec3::from(mesh.positions[vertex as usize]));
        corners[0] * anchor.barycentric[0] + corners[1] * anchor.barycentric[1] + corners[2] * anchor.barycentric[2]
    };
    assert!(at("eye.L.inner").x > 0.0 && at("eye.L.inner").x < at("eye.L.outer").x);
    assert!(at("eye.R.inner").x < 0.0 && at("eye.R.inner").x > at("eye.R.outer").x);
    assert!(at("mouth.L").x > at("mouth.R").x);
    assert!(at("eye.L.upper.01").y > at("eye.L.lower.01").y);
    assert!(at("nose.tip").z > 0.06);
}

#[test]
fn annotating_twice_keeps_everything_as_authored() {
    let skeleton = skeleton(&humanoid(VROID, 1.0));
    let body = strip(
        &skeleton,
        "J_Bip_C_Spine",
        [0.0, 1.0, 0.1],
        [0.0, 1.4, 0.1],
        "Body_SKIN",
    );
    let (once, _) = annotate(&character(skeleton, vec![("Body", body)]), None, true).expect("annotates");
    let (twice, report) = annotate(&once, None, true).expect("annotates");
    assert_eq!(
        once.parts.keys().collect::<Vec<_>>(),
        twice.parts.keys().collect::<Vec<_>>()
    );
    assert_eq!(once.mapping, twice.mapping);
    assert!(report.parts.iter().all(|part| part.status == Status::Authored));
    assert!(report.joints.iter().all(|joint| joint.status != Status::Inferred));
    assert!(report.rest.turned.is_empty());
    assert!(!report.facing.turned);
}
