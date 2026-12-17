use kata_model::{Diff, Mesh, PartTree, Skeleton};
use kata_ops::{diff, with_part, with_skeleton, without_part};

fn triangle() -> Mesh {
    Mesh {
        positions: [[0.0; 3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
        indices: [[0, 1, 2]].into(),
        joints: Some([[0; 4]; 3].into()),
        weights: Some([[1.0, 0.0, 0.0, 0.0]; 3].into()),
        ..Mesh::default()
    }
}

fn root() -> Skeleton {
    Skeleton {
        names: ["root".parse().expect("path")].into(),
        parents: [-1].into(),
        translations: [[0.0; 3]].into(),
        rotations: [[0.0, 0.0, 0.0, 1.0]].into(),
        scales: [[1.0; 3]].into(),
        bind_reference: None,
        inverse_binds: [[
            [1.0, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ]]
        .into(),
    }
}

fn strings(items: &[&str]) -> Vec<String> {
    items.iter().map(|&item| item.to_owned()).collect()
}

#[test]
fn diff_reports_fields_bit_for_bit() {
    let error = with_part(&PartTree::default(), "hair.bangs", triangle()).expect_err("no skeleton");
    assert!(error.to_string().contains("with_skeleton"), "{error}");

    let empty = with_skeleton(&PartTree::default(), Some(root()), []).expect("skeleton");
    let tree = with_part(&empty, "hair.bangs", triangle()).expect("add");
    assert_eq!(
        diff(&empty, &tree).created,
        strings(&[
            "hair.bangs/indices",
            "hair.bangs/joints",
            "hair.bangs/positions",
            "hair.bangs/recipe",
            "hair.bangs/weights"
        ])
    );

    let rebuilt = with_part(&tree, "hair.bangs", triangle()).expect("same values");
    assert_eq!(diff(&tree, &rebuilt), Diff::default());

    let moved = Mesh {
        positions: [[0.0; 3], [-0.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
        ..triangle()
    };
    let edited = with_part(&tree, "hair.bangs", moved).expect("edit");
    assert_eq!(
        diff(&tree, &edited),
        Diff {
            changed: strings(&["hair.bangs/positions"]),
            ..Diff::default()
        }
    );

    let removed = without_part(&edited, "hair.bangs").expect("remove");
    assert_eq!(diff(&edited, &removed).removed.len(), 5);
}

#[test]
fn structural_errors_say_what_is_valid() {
    let broken = Mesh {
        indices: [[0, 1, 3]].into(),
        ..triangle()
    };
    let tree = with_skeleton(&PartTree::default(), Some(root()), []).expect("skeleton");
    let error = with_part(&tree, "body", broken).expect_err("bad index").to_string();
    assert_eq!(error, "indices reference vertex 3; valid vertices are 0..3");
    let error = without_part(&tree, "body").expect_err("missing").to_string();
    assert!(error.starts_with("no part body"), "{error}");
}

#[test]
fn a_binding_added_after_the_mesh_recipe_survives_replay() {
    use kata_ops::recipe::{edit, replay};
    use std::sync::Arc;
    let skin = triangle();
    let rest = Mesh {
        joints: None,
        weights: None,
        ..skin.clone()
    };
    let mut moved = rest.clone();
    Arc::make_mut(&mut moved.positions)[0][2] = 0.1;
    edit::record(&rest, &mut moved, &["positions"]);
    moved.joints = skin.joints;
    moved.weights = skin.weights;
    let path = "panel".parse::<kata_model::SemanticPath>().expect("path");
    for order in [None, Some(1)] {
        let step = Arc::make_mut(moved.recipe.last_mut().expect("edit"));
        step.before = None;
        step.order = order;
        let name = step.name(1);
        let mut tree = PartTree {
            skeleton: Some(root()),
            ..PartTree::default()
        };
        tree.parts.insert(path.clone(), moved.clone());
        let (result, _, _) = replay::revise(&tree, "panel", &name, &serde_json::json!({}), None).expect("refill");
        assert_eq!(result.parts[&path].weights, moved.weights);
        assert_eq!(result.parts[&path].joints, moved.joints);
    }
}
