use std::collections::BTreeMap;

use kata_kernel::{Pose, PoseError, Turn, carry, evaluate, pose, world_matrices};
use kata_model::{Mesh, Morph, MorphBind, PartTree, SemanticPath, Skeleton};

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
    let posed = pose(&arm(), &bend(90.0)).expect("joints exist");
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
    let posed = pose(&arm(), &stretched).expect("names exist");
    let expected = [[0.0, 1.0, 1.0], [0.0, -0.5, 1.0], [0.1, -0.5, 1.0]];
    assert!(near(&evaluate(&posed)[&path("arm")], &expected));
}

#[test]
fn carry_follows_a_joint_rigidly() {
    let rest = arm();
    let posed = pose(&rest, &bend(90.0)).expect("joints exist");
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
    };
    let error = pose(&arm(), &wrong).expect_err("unknown names");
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
        let error = pose(&arm(), &bad).expect_err("bad turn");
        assert!(matches!(error, PoseError::Turn { .. }), "{error}");
    }
}
