use std::collections::BTreeMap;

use glam::{Mat4, Quat, Vec3};
use kata_kernel::{evaluate, world_matrices};
use kata_model::{Mesh, PartTree, Relations, RigidAttachment, SemanticPath, Skeleton};
use kata_rig::{prune, rename, retarget};

const TOLERANCE: f32 = 1e-5;

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|&name| name.to_owned()).collect()
}

fn rig() -> PartTree {
    let parents = [-1, 0, 1, 2, 0];
    let translations = [
        [0.0, 1.0, 0.0],
        [0.0, 0.2, 0.0],
        [0.1, 0.3, 0.0],
        [0.0, 0.25, 0.0],
        [0.2, 0.0, 0.0],
    ];
    let turn = Quat::from_rotation_z(0.4).to_array();
    let rotations = [
        [0.0, 0.0, 0.0, 1.0],
        turn,
        [0.0, 0.0, 0.0, 1.0],
        turn,
        [0.0, 0.0, 0.0, 1.0],
    ];
    let skeleton = Skeleton {
        names: names(&["root", "a", "b", "c", "d"]).into(),
        parents: parents.into(),
        translations: translations.into(),
        rotations: rotations.into(),
        scales: [[1.0; 3]; 5].into(),
        bind_reference: None,
        inverse_binds: [[[0.0; 4]; 4]; 5].into(),
    };
    let inverse_binds = world_matrices(&skeleton)
        .iter()
        .map(|rows| {
            let world = Mat4::from_cols_array_2d(rows).transpose();
            world.inverse().transpose().to_cols_array_2d()
        })
        .collect();
    let part = Mesh {
        positions: [[0.0, 1.5, 0.0], [0.0, 1.2, 0.0], [0.2, 1.0, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        joints: Some([[2, 3, 0, 0], [1, 0, 0, 0], [4, 0, 0, 0]].into()),
        weights: Some([[0.5, 0.5, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0], [1.0, 0.0, 0.0, 0.0]].into()),
        ..Mesh::default()
    };
    let path: SemanticPath = "body".parse().expect("path");
    PartTree {
        skeleton: Some(Skeleton {
            inverse_binds,
            ..skeleton
        }),
        parts: BTreeMap::from([(path.clone(), part)]),
        relations: Relations {
            rigid_attachments: vec![RigidAttachment {
                part: path,
                region: None,
                joint: "b".into(),
                tolerance: 0.01,
            }],
            ..Relations::default()
        },
        ..PartTree::default()
    }
}

fn body(tree: &PartTree) -> &Mesh {
    &tree.parts[&"body".parse::<SemanticPath>().expect("path")]
}

fn rest_unchanged(before: &PartTree, after: &PartTree) -> bool {
    let (before, after) = (evaluate(before), evaluate(after));
    before.iter().all(|(path, points)| {
        points
            .iter()
            .zip(after[path].iter())
            .all(|(a, b)| Vec3::from(*a).distance(Vec3::from(*b)) < TOLERANCE)
    })
}

#[test]
fn prune_merges_weights_into_the_nearest_kept_ancestor_and_keeps_the_rest_pose() {
    let tree = rig();
    let (pruned, moves) = prune(&tree, &names(&["root", "a", "c", "d"])).expect("prune");
    let skeleton = pruned.skeleton.as_ref().expect("skeleton");
    assert_eq!(&*skeleton.names, ["root", "a", "c", "d"]);
    assert_eq!(&*skeleton.parents, [-1, 0, 1, 0]);
    let before = tree.skeleton.as_ref().expect("skeleton");
    assert_eq!(skeleton.translations[1], before.translations[1]);
    let worlds = world_matrices(skeleton);
    let was = world_matrices(before);
    for (new, old) in [(0, 0), (1, 1), (2, 3), (3, 4)] {
        let (a, b) = (
            Mat4::from_cols_array_2d(&worlds[new]),
            Mat4::from_cols_array_2d(&was[old]),
        );
        assert!(a.abs_diff_eq(b, TOLERANCE), "joint {new}");
    }
    let part = body(&pruned);
    assert_eq!(part.joints.as_ref().expect("joints")[0], [1, 2, 0, 0]);
    assert_eq!(part.weights.as_ref().expect("weights")[0], [0.5, 0.5, 0.0, 0.0]);
    assert_eq!(moves, BTreeMap::from([("b".to_owned(), Some("a".to_owned()))]));
    assert_eq!(pruned.relations.rigid_attachments[0].joint, "a");
    assert!(rest_unchanged(&tree, &pruned));
}

#[test]
fn pruning_a_weighted_joint_with_no_kept_ancestor_is_refused() {
    let error = prune(&rig(), &names(&["a", "b", "c"]))
        .expect_err("d has nowhere to go")
        .to_string();
    assert!(error.contains(r#"joints ["d"] carry weight"#), "{error}");
    let (rootless, _) = prune(&rig(), &names(&["a", "b", "c", "d"])).expect("root carries no weight");
    assert_eq!(&*rootless.skeleton.expect("skeleton").parents, [-1, 0, 1, -1]);
    let error = prune(&rig(), &names(&["root", "z"])).expect_err("unknown").to_string();
    assert!(
        error.contains(r#"no joints ["z"]; joints: root, a, b, c, d"#),
        "{error}"
    );
}

#[test]
fn rename_follows_the_mapping_and_moves_attachments() {
    let renamed = rename(&rig(), &BTreeMap::from([("b".to_owned(), "toe1-1.L".to_owned())])).expect("rename");
    assert_eq!(
        &*renamed.skeleton.expect("skeleton").names,
        ["root", "a", "toe1-1.L", "c", "d"]
    );
    assert_eq!(renamed.relations.rigid_attachments[0].joint, "toe1-1.L");
}

#[test]
fn retarget_binds_each_joint_to_its_mapping_or_its_nearest_mapped_ancestor() {
    let tree = rig();
    let (pruned, _) = prune(&tree, &names(&["root", "a", "c", "d"])).expect("prune");
    let target = pruned.skeleton.as_ref().expect("skeleton");
    let (by_name, moves) = retarget(&tree, target, None).expect("retarget");
    assert_eq!(body(&by_name).joints, body(&pruned).joints);
    assert_eq!(moves["b"].as_deref(), Some("a"));
    let mapping = BTreeMap::from([("b".to_owned(), "c".to_owned()), ("root".to_owned(), "root".to_owned())]);
    let (mapped, moves) = retarget(&tree, target, Some(&mapping)).expect("retarget");
    assert_eq!(body(&mapped).joints.as_ref().expect("joints")[0], [2, 0, 0, 0]);
    assert_eq!(
        body(&mapped).weights.as_ref().expect("weights")[0],
        [1.0, 0.0, 0.0, 0.0]
    );
    assert_eq!(
        (moves["a"].as_deref(), moves["c"].as_deref()),
        (Some("root"), Some("c"))
    );
    let missing = BTreeMap::from([("b".to_owned(), "tail".to_owned())]);
    let error = retarget(&tree, target, Some(&missing)).expect_err("tail").to_string();
    assert!(
        error.contains("maps to tail, which the target skeleton lacks"),
        "{error}"
    );
}
