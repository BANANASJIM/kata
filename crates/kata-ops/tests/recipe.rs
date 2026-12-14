use std::sync::Arc;

use kata_model::{Freeze, Mesh, PartTree, SemanticPath, Step};
use kata_ops::domain::history::revise_edit;
use kata_ops::domain::sculpt::{Change, sculpt};
use kata_ops::recipe::replay::{self, Replayed};
use kata_ops::{glb, invalidate};
use serde_json::{Value, json};

const PLATE: &str = "plate";
const CENTER: usize = 4;

/// A 3 by 3 grid of points in the XY plane, two triangles per cell, with chosen IDs.
fn plate(points: [u64; 9], faces: [u64; 8]) -> Mesh {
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
        point_ids: Some(points.into()),
        face_ids: Some(faces.into()),
        ..Mesh::default()
    }
}

const POINTS: [u64; 9] = [10, 11, 12, 13, 14, 15, 16, 17, 18];
const FACES: [u64; 8] = [100, 101, 102, 103, 104, 105, 106, 107];

/// A plate some step that cannot run again made, such as an import.
fn imported(points: [u64; 9], faces: [u64; 8]) -> Mesh {
    Mesh {
        recipe: vec![Arc::new(Step::new("import", json!({})))],
        ..plate(points, faces)
    }
}

fn tree(mesh: Mesh) -> PartTree {
    let mut tree = PartTree::default();
    tree.parts.insert(key(), mesh);
    tree
}

fn key() -> SemanticPath {
    PLATE.parse().expect("a path")
}

fn grab(tree: &PartTree, by: [f32; 3]) -> PartTree {
    let change = Change {
        brush: Some(serde_json::from_value(json!({"grab": by})).expect("a brush")),
        selection: Some(serde_json::from_value(json!({})).expect("a selection")),
        ..Change::default()
    };
    sculpt(tree, PLATE, "lift", change).expect("sculpts").value
}

/// Moves the center point by hand, as an agent writing arrays back would.
fn hand_edit(tree: &PartTree, offset: [f32; 3]) -> PartTree {
    let old = &tree.parts[&key()];
    let mut mesh = old.clone();
    let mut positions = mesh.positions.to_vec();
    positions[CENTER] = std::array::from_fn(|axis| positions[CENTER][axis] + offset[axis]);
    mesh.positions = positions.into();
    invalidate(old, &mut mesh);
    let mut tree = tree.clone();
    tree.parts.insert(key(), mesh);
    tree
}

fn layers(by: [f32; 3], tree: &PartTree) -> Value {
    let mut layers = tree.parts[&key()].step("sculpt").expect("a sculpt step").params["layers"].clone();
    layers[0]["brush"]["grab"] = json!(by);
    json!({"layers": layers})
}

fn step_names(tree: &PartTree) -> Vec<String> {
    let mesh = &tree.parts[&key()];
    mesh.recipe.iter().enumerate().map(|(i, step)| step.name(i)).collect()
}

#[test]
fn a_hand_edit_becomes_an_edit_layer_that_replays_bit_for_bit() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let edited = hand_edit(&lifted, [0.003, -0.002, 0.005]);
    assert_eq!(step_names(&edited), ["sculpt#0", "edit#1"]);
    let mesh = &edited.parts[&key()];
    assert!(
        mesh.recipe[0].output.is_some(),
        "the sculpt keeps the output the edit was made on"
    );
    let (again, report, _) = replay::revise(&edited, PLATE, "sculpt#0", &json!({}), None).expect("replays");
    assert_eq!(again.parts[&key()].positions, mesh.positions);
    assert_eq!(report.rebuilt, ["plate:sculpt#0", "plate:edit#1"]);
    assert_eq!(report.notes["plate:edit#1"]["applied"], 1);
}

#[test]
fn an_edit_layer_rides_on_a_revised_upstream_step_by_point_id() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let edited = hand_edit(&lifted, [0.003, -0.002, 0.005]);
    let patch = layers([0.0, 0.02, 0.03], &edited);
    let revised = revise_edit(&edited, PLATE, "sculpt#0", &patch, None, false).expect("revises");
    let mesh = &revised.value.parts[&key()];
    let center = mesh.positions[CENTER];
    let expected = [0.1 + 0.003, 0.1 + 0.02 - 0.002, 0.03 + 0.005];
    for axis in 0..3 {
        assert!(
            (center[axis] - expected[axis]).abs() < 1e-6,
            "{center:?} vs {expected:?}"
        );
    }
    assert!((mesh.positions[0][1] - 0.02).abs() < 1e-6);
    assert_eq!(revised.receipt.extras["orphans"], 0);
    let preview = revise_edit(&edited, PLATE, "sculpt#0", &patch, None, true).expect("previews");
    assert_eq!(preview.value.parts[&key()].positions, edited.parts[&key()].positions);
    assert_eq!(preview.receipt.diff, revised.receipt.diff);
}

fn upstream(edited: &PartTree, base: Mesh) -> (PartTree, Replayed) {
    let mesh = &edited.parts[&key()];
    let mut first = mesh.recipe[0].as_ref().clone();
    first.output = Some(Arc::new(base));
    let mut edit = mesh.recipe[1].as_ref().clone();
    edit.before = None;
    let steps = [Arc::new(first), Arc::new(edit)];
    let mut report = Replayed::default();
    let value = replay::replay(edited, &key(), 0, &steps, &mut report).expect("replays");
    (value, report)
}

#[test]
fn an_edit_turns_with_its_point_frame() {
    let edited = hand_edit(&tree(imported(POINTS, FACES)), [0.01, 0.0, 0.0]);
    let mut turned = plate(POINTS, FACES);
    turned.positions = turned.positions.iter().map(|&[x, y, z]| [-y, x, z]).collect();
    let (value, report) = upstream(&edited, turned);
    let center = value.parts[&key()].positions[CENTER];
    for (axis, want) in [-0.1, 0.1 + 0.01, 0.0].into_iter().enumerate() {
        assert!((center[axis] - want).abs() < 1e-6, "{center:?}");
    }
    assert_eq!(report.notes["plate:edit#1"]["applied"], 1);
}

#[test]
fn a_lost_point_moves_with_its_polygon_and_a_lost_polygon_leaves_an_orphan() {
    let edited = hand_edit(&tree(imported(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let mut renamed = POINTS;
    renamed[CENTER] = 99;
    let (carried, report) = upstream(&edited, plate(renamed, FACES));
    assert_eq!(
        report.notes["plate:edit#1"]["transported"],
        json!([{"id": 14, "to": [99]}])
    );
    assert!((carried.parts[&key()].positions[CENTER][2] - 0.01).abs() < 1e-7);

    let (lost, report) = upstream(&edited, plate(renamed, FACES.map(|id| id + 1000)));
    let orphans = &report.notes["plate:edit#1"]["orphans"];
    assert_eq!(orphans[0]["id"], 14);
    assert_eq!(orphans[0]["reason"], "point and polygon gone");
    assert_eq!(lost.parts[&key()].positions[CENTER][2], 0.0);
    assert_eq!(report.orphans(), 1);

    let (back, report) = upstream(&lost, plate(POINTS, FACES));
    assert_eq!(report.orphans(), 0);
    assert_eq!(back.parts[&key()].positions, edited.parts[&key()].positions);
}

#[test]
fn a_frozen_step_hides_upstream_changes_and_says_so() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let edited = hand_edit(&lifted, [0.0, 0.0, 0.005]);
    let frozen = revise_edit(&edited, PLATE, "edit#1", &json!({}), Some(Freeze::Whole(true)), false)
        .expect("freezes")
        .value;
    let patch = layers([0.0, 0.0, 0.05], &frozen);
    let revised = revise_edit(&frozen, PLATE, "sculpt#0", &patch, None, false).expect("revises");
    assert_eq!(revised.value.parts[&key()].positions, edited.parts[&key()].positions);
    assert_eq!(
        revised.receipt.extras["replay"]["masked"]["plate:edit#1"],
        json!(["plate:sculpt#0"])
    );
    assert!(revised.receipt.warnings.iter().any(|w| w.contains("frozen")));

    let thawed = revise_edit(
        &revised.value,
        PLATE,
        "edit#1",
        &json!({}),
        Some(Freeze::Whole(false)),
        false,
    )
    .expect("thaws")
    .value;
    assert!((thawed.parts[&key()].positions[0][2] - 0.05).abs() < 1e-6);
}

#[test]
fn frozen_points_stay_and_their_border_jump_is_reported() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let edited = hand_edit(&lifted, [0.0, 0.0, 0.005]);
    let held = Freeze::Ids { ids: vec![POINTS[0]] };
    let frozen = revise_edit(&edited, PLATE, "edit#1", &json!({}), Some(held), false)
        .expect("freezes")
        .value;
    let patch = layers([0.0, 0.0, 0.05], &frozen);
    let revised = revise_edit(&frozen, PLATE, "sculpt#0", &patch, None, false).expect("revises");
    let mesh = &revised.value.parts[&key()];
    assert_eq!(mesh.positions[0], edited.parts[&key()].positions[0]);
    assert!((mesh.positions[8][2] - 0.05).abs() < 1e-6);
    let notes = &revised.receipt.extras["replay"]["notes"]["plate:edit#1"]["frozen"];
    assert_eq!(notes["held"], 1);
    assert!((notes["seam_m"].as_f64().unwrap_or_default() - 0.04).abs() < 1e-6);
}

#[test]
fn recipes_with_kept_outputs_save_and_load_unchanged() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let edited = hand_edit(&lifted, [0.0, 0.0, 0.005]);
    let bytes = glb(&edited).expect("writes");
    let (loaded, _) = kata_lib::gltf::read(&bytes, None).expect("reads");
    assert_eq!(loaded.parts[&key()], edited.parts[&key()]);
    assert_eq!(glb(&loaded).expect("writes again"), bytes);
    let (again, report, _) = replay::revise(&loaded, PLATE, "sculpt#0", &json!({}), None).expect("replays after load");
    assert_eq!(again.parts[&key()].positions, edited.parts[&key()].positions);
    assert_eq!(report.rebuilt, ["plate:sculpt#0", "plate:edit#1"]);
}

#[test]
fn a_step_that_cannot_run_keeps_its_parameters() {
    let edited = hand_edit(&tree(imported(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let error = replay::revise(&edited, PLATE, "import#0", &json!({"x": 1}), None).expect_err("import has no replay");
    assert!(error.to_string().contains("cannot run again"), "{error}");
}

#[test]
fn hand_edits_to_data_no_step_made_record_nothing() {
    let edited = hand_edit(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    assert_eq!(edited.parts[&key()].recipe.len(), 0);
}

#[test]
fn a_loaded_sculpt_replays_from_its_rest_rows() {
    let lifted = grab(&tree(plate(POINTS, FACES)), [0.0, 0.0, 0.01]);
    let (loaded, _) = kata_lib::gltf::read(&glb(&lifted).expect("writes"), None).expect("reads");
    let (again, _, _) = replay::revise(&loaded, PLATE, "sculpt#0", &json!({}), None).expect("replays");
    assert_eq!(again.parts[&key()].positions, lifted.parts[&key()].positions);
}
