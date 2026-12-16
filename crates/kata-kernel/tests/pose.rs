use std::collections::BTreeMap;

use kata_kernel::{Aimed, Pose, PoseError, Turn, aim, bake, carry, evaluate, evaluate_normals, pose, world_matrices};
use kata_model::{Mapping, Mesh, Morph, MorphBind, PartTree, SemanticPath, Skeleton};

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn arm() -> PartTree {
    let root_frame = [0.707_106_77, 0.0, 0.0, 0.707_106_77];
    let skeleton = Skeleton {
        names: ["shoulder".into(), "elbow".into()].into(),
        parents: [-1, 0].into(),
        translations: [[0.0, 1.0, 0.0], [0.0, 1.0, 0.0]].into(),
        rotations: [root_frame, [0.0, 0.0, 0.0, 1.0]].into(),
        scales: [[1.0; 3]; 2].into(),
        bind_reference: None,
        inverse_binds: [
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, -1.0],
                [0.0, -1.0, 0.0, 1.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ]
        .into(),
    };
    let forearm = Mesh {
        positions: [[0.0, 1.0, 1.0], [0.0, 1.0, 2.0], [0.1, 1.0, 2.0]].into(),
        indices: [[0, 1, 2]].into(),
        joints: Some([[1, 0, 0, 0]; 3].into()),
        weights: Some([[1.0, 0.0, 0.0, 0.0]; 3].into()),
        morphs: vec![(
            "stretch".into(),
            Morph {
                positions: [[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.0, 0.0, 1.0]].into(),
                normals: None,
            },
        )],
        ..Mesh::default()
    };
    PartTree {
        parts: BTreeMap::from([(path("arm"), forearm)]),
        skeleton: Some(skeleton),
        ..PartTree::default()
    }
}

fn near(actual: &[[f32; 3]], expected: &[[f32; 3]]) -> bool {
    actual
        .iter()
        .flatten()
        .zip(expected.iter().flatten())
        .all(|(a, b)| (a - b).abs() < 1e-5)
}

fn bend(degrees: f32) -> Pose {
    Pose {
        name: "bend".into(),
        joints: BTreeMap::from([(
            "elbow".into(),
            Turn {
                axis: [1.0, 0.0, 0.0],
                degrees,
            },
        )]),
        ..Pose::default()
    }
}

#[test]
fn rest_evaluates_to_bind_positions() {
    let tree = arm();
    assert!(near(
        &evaluate(&tree)[&path("arm")],
        &tree.parts[&path("arm")].positions
    ));
}

#[test]
fn turns_about_model_axes_at_the_joint_whatever_its_local_frame() {
    let posed = pose(&arm(), &bend(90.0), None).expect("joints exist");
    let expected = [[0.0, 1.0, 1.0], [0.0, 0.0, 1.0], [0.1, 0.0, 1.0]];
    assert!(near(&evaluate(&posed)[&path("arm")], &expected));
}

#[test]
fn morphs_apply_before_skinning() {
    let stretched = Pose {
        morphs: vec![MorphBind {
            part: path("arm"),
            morph: "stretch".into(),
            weight: 0.5,
        }],
        ..bend(90.0)
    };
    let posed = pose(&arm(), &stretched, None).expect("names exist");
    let expected = [[0.0, 1.0, 1.0], [0.0, -0.5, 1.0], [0.1, -0.5, 1.0]];
    assert!(near(&evaluate(&posed)[&path("arm")], &expected));
}

#[test]
fn poses_on_top_of_each_other_turn_one_joint_in_order() {
    let twist = Pose {
        joints: BTreeMap::from([(
            "elbow".into(),
            Turn {
                axis: [0.0, 0.0, 1.0],
                degrees: 90.0,
            },
        )]),
        ..Pose::default()
    };
    let posed = pose(&arm(), &bend(90.0).then(twist), None).expect("joints exist");
    let expected = [[0.0, 1.0, 1.0], [1.0, 1.0, 1.0], [1.0, 1.1, 1.0]];
    assert!(near(&evaluate(&posed)[&path("arm")], &expected));
}

#[test]
fn carry_follows_a_joint_rigidly() {
    let rest = arm();
    let posed = pose(&rest, &bend(90.0), None).expect("joints exist");
    let [from, to] = [&rest, &posed].map(|tree| world_matrices(tree.skeleton.as_ref().expect("skeleton"))[1]);
    let carried = carry(&rest.parts[&path("arm")].positions, &from, &to);
    assert!(near(&carried, &evaluate(&posed)[&path("arm")]));
}

#[test]
fn unknown_names_are_listed() {
    let wrong = Pose {
        name: "reach".into(),
        joints: BTreeMap::from([(
            "wrist".into(),
            Turn {
                axis: [0.0, 1.0, 0.0],
                degrees: 10.0,
            },
        )]),
        morphs: vec![MorphBind {
            part: path("arm"),
            morph: "blink".into(),
            weight: 1.0,
        }],
        ..Pose::default()
    };
    let error = pose(&arm(), &wrong, None).expect_err("unknown names");
    assert_eq!(
        error,
        PoseError::Unresolved {
            pose: "reach".into(),
            joints: vec!["wrist".into()],
            morphs: vec!["arm/blink".into()],
        }
    );
}

#[test]
fn zero_or_non_finite_turns_are_rejected() {
    for (axis, degrees) in [
        ([0.0; 3], 30.0),
        ([f32::NAN, 0.0, 0.0], 30.0),
        ([1.0, 0.0, 0.0], f32::INFINITY),
    ] {
        let bad = Pose {
            joints: BTreeMap::from([("elbow".into(), Turn { axis, degrees })]),
            ..bend(0.0)
        };
        let error = pose(&arm(), &bad, None).expect_err("bad turn");
        assert!(matches!(error, PoseError::Turn { .. }), "{error}");
    }
}

fn stretch(weight: f32) -> MorphBind {
    MorphBind {
        part: path("arm"),
        morph: "stretch".into(),
        weight,
    }
}

#[test]
fn bones_and_expressions_resolve_through_the_mapping() {
    let mapping = Mapping {
        bones: BTreeMap::from([("leftLowerArm".into(), "elbow".into())]),
        expressions: BTreeMap::from([("reach".into(), vec![stretch(0.5)])]),
    };
    let named = Pose {
        name: "bend".into(),
        bones: bend(90.0)
            .joints
            .into_values()
            .map(|turn| ("leftLowerArm".into(), turn))
            .collect(),
        expressions: BTreeMap::from([("reach".into(), 2.0)]),
        ..Pose::default()
    };
    let by_joint = Pose {
        morphs: vec![stretch(1.0)],
        ..bend(90.0)
    };
    let [a, b] = [pose(&arm(), &named, Some(&mapping)), pose(&arm(), &by_joint, None)]
        .map(|posed| evaluate(&posed.expect("resolves"))[&path("arm")].clone());
    assert_eq!(a, b);
    assert_eq!(
        pose(&arm(), &named, None).expect_err("no mapping"),
        PoseError::Unmapped {
            pose: "bend".into(),
            names: vec!["bone leftLowerArm".into(), "expression reach".into()],
        }
    );
}

#[test]
fn bake_makes_the_posed_state_the_rest_and_carries_morphs_along() {
    let half = Pose {
        morphs: vec![stretch(0.5)],
        ..bend(90.0)
    };
    let posed = pose(&arm(), &half, None).expect("names exist");
    let baked = bake(&posed);
    let at_rest = evaluate(&baked)[&path("arm")].clone();
    assert!(near(&at_rest, &evaluate(&posed)[&path("arm")]));
    assert!(near(&at_rest, &baked.parts[&path("arm")].positions));
    let further = Pose {
        morphs: vec![stretch(0.5)],
        ..Pose::default()
    };
    let full = Pose {
        morphs: vec![stretch(1.0)],
        ..bend(90.0)
    };
    assert!(near(
        &evaluate(&pose(&baked, &further, None).expect("names exist"))[&path("arm")],
        &evaluate(&pose(&arm(), &full, None).expect("names exist"))[&path("arm")]
    ));
}

#[test]
fn aim_turns_a_joint_until_its_child_lies_along_a_direction() {
    let skeleton = arm().skeleton.expect("skeleton");
    let (aimed, turns) = aim(&skeleton, &[([0, 1], [1.0, 0.0, 0.0])], 0.5);
    assert!(
        matches!(turns[..], [Aimed::Turned(degrees)] if (degrees - 90.0).abs() < 1e-3),
        "{turns:?}"
    );
    let elbow = world_matrices(&aimed)[1];
    assert!(near(&[[elbow[0][3], elbow[1][3], elbow[2][3]]], &[[1.0, 1.0, 0.0]]));
    let (_, again) = aim(&aimed, &[([0, 1], [1.0, 0.0, 0.0]), ([1, 1], [1.0, 0.0, 0.0])], 0.5);
    assert!(matches!(again[..], [Aimed::Within(_), Aimed::Degenerate]), "{again:?}");
}

#[test]
fn baked_inverse_binds_keep_an_exact_affine_last_row() {
    let posed = pose(&arm(), &bend(37.0), None).expect("joints exist");
    let skeleton = bake(&posed).skeleton.expect("skeleton");
    let last = [0.0_f32, 0.0, 0.0, 1.0].map(f32::to_bits);
    assert!(
        skeleton
            .inverse_binds
            .iter()
            .all(|matrix| matrix[3].map(f32::to_bits) == last)
    );
}

#[test]
fn normals_follow_the_inverse_transpose_of_a_stretched_joint() {
    let skeleton = Skeleton {
        names: ["root".into()].into(),
        parents: [-1].into(),
        translations: [[0.0; 3]].into(),
        rotations: [[0.0, 0.0, 0.0, 1.0]].into(),
        scales: [[2.0, 1.0, 1.0]].into(),
        bind_reference: None,
        inverse_binds: [[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]]
        .into(),
    };
    let tilted = std::f32::consts::FRAC_1_SQRT_2;
    let plane = Mesh {
        positions: [[0.0; 3], [1.0, -1.0, 0.0], [0.0, 0.0, 1.0]].into(),
        indices: [[0, 1, 2]].into(),
        normals: Some([[tilted, tilted, 0.0]; 3].into()),
        joints: Some([[0, 0, 0, 0]; 3].into()),
        weights: Some([[1.0, 0.0, 0.0, 0.0]; 3].into()),
        ..Mesh::default()
    };
    let tree = PartTree {
        parts: BTreeMap::from([(path("plane"), plane)]),
        skeleton: Some(skeleton),
        ..PartTree::default()
    };
    let [x, y, _] = evaluate_normals(&tree)[&path("plane")][0];
    assert!((y / x - 2.0).abs() < 1e-5, "{x} {y}");
}
