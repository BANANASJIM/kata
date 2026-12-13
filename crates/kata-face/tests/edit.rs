use std::collections::BTreeMap;

use kata_face::{Rig, edit, measure, rest};
use kata_model::{Anchor, Mesh, Morph, PartTree};

fn rig() -> Rig {
    serde_json::from_value(serde_json::json!({
        "part": "face",
        "parts": ["face"],
        "features": {"slit": {"marks": ["slit.upper", "slit.lower"]}},
        "controls": {
            "grow": {"help": "", "unit": "ratio", "range": [0, 1], "features": ["slit"], "scale": [1, 1, 1], "falloff": [1, 2]}
        },
        "measured": ["slit"],
        "gap": 0.0001,
        "tolerance": {"length": 0.00001, "angle": 0.001},
        "iterations": 32,
        "folds": {"step": 0.00002, "factor": 0.5, "attempts": 12, "min_area_ratio": 0.00001},
        "occlusion": 0.001,
        "markers": {"render": [0, 0, 0, 255], "reference": [0, 0, 0, 255], "size": 1},
        "sheet": {"rows": [], "views": [], "size": [1, 1]}
    }))
    .expect("a valid rig")
}

fn slit() -> PartTree {
    let mut positions = vec![[-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, -0.5, 0.0]];
    positions.push([10.0, 0.0, 0.0]);
    let indices = vec![[0, 3, 1], [1, 3, 2], [2, 4, 1]];
    let mut close = vec![[0.0; 3]; 5];
    close[1] = [0.0, -0.5, 0.0];
    close[3] = [0.0, 0.5, 0.0];
    let corner = |face, at: usize| {
        let mut barycentric = [0.0; 3];
        barycentric[at] = 1.0;
        Anchor { face, barycentric }
    };
    let landmarks = BTreeMap::from([
        ("slit.upper.00".to_owned(), corner(0, 0)),
        ("slit.upper.01".to_owned(), corner(0, 2)),
        ("slit.upper.02".to_owned(), corner(1, 2)),
        ("slit.lower.00".to_owned(), corner(0, 0)),
        ("slit.lower.01".to_owned(), corner(0, 1)),
        ("slit.lower.02".to_owned(), corner(1, 2)),
    ]);
    let mesh = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        morphs: vec![(
            "close".into(),
            Morph {
                positions: close.into(),
                normals: None,
            },
        )],
        landmarks,
        ..Mesh::default()
    };
    PartTree {
        parts: BTreeMap::from([("face".parse().expect("a path"), mesh)]),
        ..PartTree::default()
    }
}

#[test]
fn zero_is_identity_far_points_stay_and_closed_shapes_stay_closed() {
    let (rig, tree) = (rig(), slit());
    let path = rig.part.clone();
    assert_eq!(
        edit(&tree, &rig, &BTreeMap::from([("grow".into(), 0.0)]))
            .expect("edits")
            .parts,
        tree.parts
    );
    let grown = edit(&tree, &rig, &BTreeMap::from([("grow".into(), 0.5)])).expect("edits");
    let (before, after) = (&tree.parts[&path], &grown.parts[&path]);
    assert_eq!(after.positions[4], before.positions[4]);
    assert_eq!(after.positions[0], [-1.5, 0.0, 0.0]);
    let shut: Vec<[f32; 3]> = after
        .positions
        .iter()
        .zip(after.morphs[0].1.positions.iter())
        .map(|(p, d)| [p[0] + d[0], p[1] + d[1], p[2] + d[2]])
        .collect();
    assert_eq!(shut[1], shut[3]);
    let width = |tree: &PartTree| measure(&rig, tree, &rest(tree)).expect("measures").features["slit"].width;
    assert!(1.5f32.mul_add(-width(&tree), width(&grown)).abs() < 1e-6);
}
