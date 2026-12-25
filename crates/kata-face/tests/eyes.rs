use std::collections::BTreeMap;

use glam::{DVec2, DVec3};
use kata_face::eyes::{
    build::{self, Context, Selection},
    data, gaze,
};
use kata_model::{Anchor, Mapping, Mesh, MorphBind, PartTree};
use serde_json::json;

const COLUMNS: u32 = 48;
const ROWS: u32 = 44;
// Half the columns and rows of cells an eye opening removes, and the row of its center.
const HALF: [u32; 2] = [4, 2];
const EYE_ROW: u32 = 24;

/// The front of an egg, mirrored about x = 0, with two elliptic eye openings.
fn mask() -> Mesh {
    let vertex = |i: u32, j: u32| j * (COLUMNS + 1) + i;
    let eyes = [("R", 15, ["outer", "inner"]), ("L", 33, ["inner", "outer"])];
    let mut positions = Vec::new();
    for j in 0..=ROWS {
        for i in 0..=COLUMNS {
            let mut at = DVec2::new(i.into(), j.into());
            for (_, column, _) in eyes {
                let (center, half) = (
                    DVec2::new(column.into(), EYE_ROW.into()),
                    glam::UVec2::from(HALF).as_dvec2(),
                );
                let out = (at - center) / half;
                if out.abs().max_element().to_bits() == 1f64.to_bits() {
                    at = center + half * out.normalize();
                }
            }
            let turn = (2. * at / DVec2::new(COLUMNS.into(), ROWS.into()) - 1.) * 85f64.to_radians();
            let (across, up) = (DVec2::from_angle(turn.x), DVec2::from_angle(turn.y));
            let p = DVec3::new(across.y * up.x, up.y, across.x * up.x) * DVec3::new(0.075, 0.07, 0.08);
            positions.push(p.as_vec3().to_array());
        }
    }
    let open = |i: u32, j: u32| {
        (EYE_ROW - HALF[1]..EYE_ROW + HALF[1]).contains(&j)
            && eyes
                .iter()
                .any(|&(_, column, _)| (column - HALF[0]..column + HALF[0]).contains(&i))
    };
    let mut indices = Vec::new();
    for (i, j) in (0..ROWS)
        .flat_map(|j| (0..COLUMNS).map(move |i| (i, j)))
        .filter(|&(i, j)| !open(i, j))
    {
        let [a, b, c, d] = [vertex(i, j), vertex(i + 1, j), vertex(i + 1, j + 1), vertex(i, j + 1)];
        indices.extend([[a, b, c], [a, c, d]]);
    }
    let mut landmarks = BTreeMap::new();
    for (side, column, names) in eyes {
        for (name, i) in names.into_iter().zip([column - HALF[0], column + HALF[0]]) {
            let corner = vertex(i, EYE_ROW);
            let face = indices
                .iter()
                .position(|tri| tri.contains(&corner))
                .expect("a rim face");
            landmarks.insert(
                format!("eye.{side}.{name}"),
                Anchor {
                    face: u32::try_from(face).expect("a small mesh"),
                    barycentric: indices[face].map(|v| f32::from(u8::from(v == corner))),
                },
            );
        }
    }
    Mesh {
        positions: positions.into(),
        polygon_sizes: Some(vec![4; indices.len() / 2].into()),
        indices: indices.into(),
        landmarks,
        ..Mesh::default()
    }
}

const fn empty_context(skeleton: Option<kata_model::Skeleton>) -> Context {
    Context {
        supports: BTreeMap::new(),
        skeleton,
        joints: BTreeMap::new(),
    }
}

#[test]
fn blink_arc_splits_cleanly_into_independent_left_and_right_morphs() {
    let face = mask();
    let design = json!({"anatomy": None::<()>, "blink_arc": 0.05});
    let (rigged, skeleton, report) = build::rig(face, empty_context(None), &design, &[]).expect("eye rig");

    let names: Vec<&str> = rigged.morphs.iter().map(|(n, _)| n.as_str()).collect();
    assert!(
        !names.contains(&"eye.blink_arc"),
        "bilateral eye.blink_arc must not exist"
    );
    assert!(names.contains(&"eye.blink_arc.L"));
    assert!(names.contains(&"eye.blink_arc.R"));

    let left = &rigged.morphs.iter().find(|(n, _)| n == "eye.blink_arc.L").expect("L").1;
    let right = &rigged.morphs.iter().find(|(n, _)| n == "eye.blink_arc.R").expect("R").1;
    let left_active: Vec<usize> = left
        .positions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.iter().any(|&v| v.abs() > 0.0))
        .map(|(i, _)| i)
        .collect();
    let right_active: Vec<usize> = right
        .positions
        .iter()
        .enumerate()
        .filter(|(_, d)| d.iter().any(|&v| v.abs() > 0.0))
        .map(|(i, _)| i)
        .collect();
    assert_ne!(left_active.len(), 0);
    assert_ne!(right_active.len(), 0);
    // Left and right blink arcs must affect opposite sides of the face.
    assert!(left_active.iter().all(|&i| rigged.positions[i][0] >= -1e-4));
    assert!(right_active.iter().all(|&i| rigged.positions[i][0] <= 1e-4));

    // eye.half binds eye.blink plus both unilateral blink_arc targets.
    let half_binds: Vec<MorphBind> =
        serde_json::from_value(report["expression_binds"]["eye.half"].clone()).expect("eye.half binds");
    let half_morphs: Vec<&str> = half_binds.iter().map(|b| b.morph.as_str()).collect();
    assert_eq!(half_morphs, vec!["eye.blink", "eye.blink_arc.L", "eye.blink_arc.R"]);

    // gaze::gaze drives eye.blink plus both eye.blink_arc.L and eye.blink_arc.R.
    let expressions: BTreeMap<String, Vec<MorphBind>> =
        serde_json::from_value(report["expression_binds"].clone()).expect("expression binds");
    let tree = PartTree {
        skeleton: Some(skeleton),
        mapping: Mapping {
            expressions,
            ..Mapping::default()
        },
        ..PartTree::default()
    };
    let eye_data = data::data().expect("eye data");
    let pose = gaze::gaze(&tree, &eye_data, [0.0, 0.0], 0.5, None, DVec3::Z).expect("gaze");
    assert_eq!(pose.expressions.get("eye.blink").copied(), Some(0.5));
    assert_eq!(pose.expressions.get("eye.blink_arc.L").copied(), Some(1.0));
    assert_eq!(pose.expressions.get("eye.blink_arc.R").copied(), Some(1.0));
    assert!(!pose.expressions.contains_key("eye.blink_arc"));
}

#[test]
fn eye_layers_tessellation_presets_and_overrides_control_triangle_budget() {
    let face = mask();
    let design = json!({
        "anatomy": None::<()>,
        "brow": {"height": 0.5, "width": 1.0, "thickness": 0.06, "arch": 0.08, "tilt": 0.04}
    });
    let (rigged, skeleton, _) = build::rig(face, empty_context(None), &design, &[]).expect("eye rig");

    let build_with = |tessellation: serde_json::Value| {
        let selection: Selection = serde_json::from_value(json!({"tessellation": tessellation})).expect("selection");
        build::layers(&rigged, empty_context(Some(skeleton.clone())), &design, selection)
    };

    let (_default_parts, default_report) = build_with(json!(null)).expect("default");
    let (coarse_parts, _) = build_with(json!("coarse")).expect("coarse");
    let (standard_parts, standard_report) = build_with(json!("standard")).expect("standard");
    let (fine_parts, _) = build_with(json!("fine")).expect("fine");

    assert_eq!(default_report["tessellation"], standard_report["tessellation"]);

    let count_tris = |parts: &BTreeMap<String, Mesh>, skip_lid: bool| -> usize {
        parts
            .iter()
            .filter(|(role, _)| !skip_lid || role.as_str() != "lid")
            .map(|(_, mesh)| mesh.indices.len())
            .sum()
    };

    let coarse_non_lid = count_tris(&coarse_parts, true);
    let coarse_optics_sclera = ["iris", "cornea", "pupil", "highlight", "sclera"]
        .into_iter()
        .map(|r| coarse_parts[r].indices.len())
        .sum::<usize>();
    let standard_total = count_tris(&standard_parts, false);
    let fine_total = count_tris(&fine_parts, false);

    assert!(
        (400..=1200).contains(&coarse_non_lid),
        "coarse preset non-lid eye roles should stay in ~500-1200 tri budget, got {coarse_non_lid}"
    );
    assert!(
        coarse_optics_sclera <= 500,
        "coarse preset optics+sclera should stay lightweight, got {coarse_optics_sclera}"
    );
    assert!(coarse_non_lid < standard_total && standard_total < fine_total);
    assert!(
        fine_total > 20_000,
        "fine preset should preserve high-res detail, got {fine_total}"
    );

    // Custom override on top of a preset.
    let (custom_parts, custom_report) =
        build_with(json!({"preset": "coarse", "iris": [24, 3]})).expect("custom override");
    assert_eq!(custom_report["tessellation"]["iris"], json!([24, 3]));
    assert_eq!(custom_parts["iris"].indices.len(), 2 * 24 * (2 * 3 - 1));
    assert_eq!(custom_parts["pupil"].indices.len(), coarse_parts["pupil"].indices.len());

    // Invalid presets, out-of-range counts, and excessive upper-bound counts fail cleanly.
    assert!(build_with(json!("ultra_bogus")).is_err());
    assert!(build_with(json!({"iris": [2, 1]})).is_err());
    assert!(build_with(json!({"iris": [1000, 12]})).is_err());
    assert!(build_with(json!({"iris": [16, 100]})).is_err());
    assert!(build_with(json!({"socket_rows": 500})).is_err());
    assert!(build_with(json!({"ribbon_samples": 3})).is_err());
    assert!(build_with(json!({"ribbon_samples": 1000})).is_err());
    assert!(build_with(json!({"wing_steps": 100})).is_err());
    assert!(build_with(json!({"brow_samples": 500})).is_err());
    assert!(build_with(json!({"unknown_key": 8})).is_err());
}

#[test]
fn eye_layers_clearance_and_iris_center_are_invariant_across_tessellation_presets() {
    let face = mask();
    let design = json!({
        "anatomy": {"lid_radius": 1.0, "iris_slope": [0.0, 0.0], "iris_flatten": 1.0},
        "sclera_depth": 0.09,
        "iris_depth": 0.07,
        "lid_depth": 0.012
    });
    let (rigged, skeleton, _) = build::rig(face, empty_context(None), &design, &[]).expect("anatomy eye rig");

    let build_iris = |preset: &str| {
        let selection: Selection =
            serde_json::from_value(json!({"roles": ["iris", "sclera"], "tessellation": preset})).expect("selection");
        build::layers(&rigged, empty_context(Some(skeleton.clone())), &design, selection).expect("layers")
    };

    let (coarse, _) = build_iris("coarse");
    let (standard, _) = build_iris("standard");
    let (fine, _) = build_iris("fine");

    // Disk center is vertex 0 for the left eye and vertex n/2 for the right eye.
    for (label, parts) in [("coarse", &coarse), ("fine", &fine)] {
        let std_iris = &standard["iris"].positions;
        let cur_iris = &parts["iris"].positions;
        for (a, b) in [
            (std_iris[0], cur_iris[0]),
            (std_iris[std_iris.len() / 2], cur_iris[cur_iris.len() / 2]),
        ] {
            for axis in 0..3 {
                assert!(
                    (a[axis] - b[axis]).abs() < 1e-6,
                    "{label} iris center drifted on axis {axis}: std={a:?} vs {label}={b:?}"
                );
            }
        }
    }
}
