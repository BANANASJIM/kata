use std::sync::Arc;

use kata_model::{Mesh, PartTree, SemanticPath, Step};
use kata_ops::domain::history::revise_edit;
use kata_ops::domain::sculpt::{Change, sculpt};
use kata_ops::glb;
use kata_ops::recipe::replay;
use serde_json::{Value, json};

const PLATE: &str = "plate";

/// A 3 by 3 grid of points in the XY plane, two triangles per cell.
fn plate() -> Mesh {
    let positions: Vec<[f32; 3]> = (0..9)
        .map(|i: u8| [f32::from(i % 3) * 0.1, f32::from(i / 3) * 0.1, 0.0])
        .collect();
    let mut indices = Vec::new();
    for (x, y) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
        let at = |dx: u32, dy: u32| (y + dy) * 3 + x + dx;
        indices.push([at(0, 0), at(1, 0), at(1, 1)]);
        indices.push([at(0, 0), at(1, 1), at(0, 1)]);
    }
    Mesh {
        positions: positions.into(),
        indices: indices.into(),
        ..Mesh::default()
    }
}

fn key() -> SemanticPath {
    PLATE.parse().expect("a path")
}

fn tree(mesh: Mesh) -> PartTree {
    let mut tree = PartTree::default();
    tree.parts.insert(key(), mesh);
    tree
}

fn grab(tree: &PartTree, by: [f32; 3]) -> PartTree {
    let change = Change {
        brush: Some(serde_json::from_value(json!({"grab": by})).expect("a brush")),
        selection: Some(serde_json::from_value(json!({})).expect("a selection")),
        ..Change::default()
    };
    sculpt(tree, PLATE, "lift", change).expect("sculpts").value
}

fn layers(by: [f32; 3], tree: &PartTree) -> Value {
    let mut layers = tree.parts[&key()].step("sculpt").expect("a sculpt step").params["layers"].clone();
    layers[0]["brush"]["grab"] = json!(by);
    json!({"layers": layers})
}

#[test]
fn a_revised_step_replays_and_a_dry_run_only_reports() {
    let lifted = grab(&tree(plate()), [0.0, 0.0, 0.01]);
    let (again, report, _) = replay::revise(&lifted, PLATE, "sculpt#0", &json!({})).expect("replays");
    assert_eq!(again.parts[&key()], lifted.parts[&key()]);
    assert_eq!(report.rebuilt, ["plate:sculpt#0"]);
    let patch = layers([0.0, 0.02, 0.0], &lifted);
    let preview = revise_edit(&lifted, PLATE, "sculpt#0", &patch, true).expect("previews");
    assert_eq!(preview.value.parts[&key()], lifted.parts[&key()]);
    let revised = revise_edit(&lifted, PLATE, "sculpt#0", &patch, false).expect("revises");
    assert_eq!(preview.receipt.diff, revised.receipt.diff);
    let mesh = &revised.value.parts[&key()];
    assert!((mesh.positions[0][1] - 0.02).abs() < 1e-6 && mesh.positions[0][2] == 0.0);
}

#[test]
fn a_loaded_sculpt_replays_from_its_rest_rows() {
    let lifted = grab(&tree(plate()), [0.0, 0.0, 0.01]);
    let (loaded, _) = kata_lib::gltf::read(&glb(&lifted).expect("writes"), None).expect("reads");
    let (again, _, _) = replay::revise(&loaded, PLATE, "sculpt#0", &json!({})).expect("replays");
    assert_eq!(again.parts[&key()].positions, lifted.parts[&key()].positions);
}

#[test]
fn kept_outputs_save_and_load_unchanged() {
    let mut kept = plate();
    kept.positions = kept.positions.iter().map(|&[x, y, _]| [x, y, 0.5]).collect();
    let mut import = Step::new("import", json!({}));
    import.output = Some(Arc::new(kept));
    let mesh = Mesh {
        recipe: vec![Arc::new(import)],
        ..plate()
    };
    let original = tree(mesh);
    let bytes = glb(&original).expect("writes");
    let (loaded, report) = kata_lib::gltf::read(&bytes, None).expect("reads");
    assert_eq!((report.defaults.len(), report.losses.len()), (0, 0));
    assert_eq!(loaded.parts[&key()], original.parts[&key()]);
    assert_eq!(glb(&loaded).expect("writes again"), bytes);
}

#[test]
fn a_step_that_cannot_run_keeps_its_parameters() {
    let mesh = Mesh {
        recipe: vec![Arc::new(Step::new("import", json!({})))],
        ..plate()
    };
    let error = replay::revise(&tree(mesh), PLATE, "import#0", &json!({"x": 1})).expect_err("import has no replay");
    assert!(error.to_string().contains("cannot run again"), "{error}");
}
