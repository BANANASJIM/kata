use std::collections::BTreeMap;

use kata_face::{Positions, Rig, measure};
use kata_model::{Anchor, Mesh, PartTree};

fn rig() -> Rig {
    serde_json::from_value(serde_json::json!({
        "part": "face",
        "features": {"slit": {"marks": ["slit.upper", "slit.lower"]}},
        "measured": ["slit"],
        "closure": 0.25,
        "iterations": 32,
        "occlusion": 0.001,
        "markers": {"render": [0, 0, 0, 255], "reference": [0, 0, 0, 255], "size": 1},
        "sheet": {"rows": [], "views": [], "size": [1, 1]}
    }))
    .expect("a valid rig")
}

fn slit() -> PartTree {
    let positions = vec![[-1.0, 0.0, 0.0], [0.0, 0.5, 0.0], [1.0, 0.0, 0.0], [0.0, -0.5, 0.0]];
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
        indices: vec![[0, 3, 1], [1, 3, 2]].into(),
        landmarks,
        ..Mesh::default()
    };
    PartTree {
        parts: BTreeMap::from([("face".parse().expect("a path"), mesh)]),
        ..PartTree::default()
    }
}

fn positions(tree: &PartTree, lift: f32) -> Positions {
    tree.parts
        .iter()
        .map(|(path, mesh)| {
            let mut rows = mesh.positions.to_vec();
            rows[3][1] += lift;
            (path.clone(), rows.into())
        })
        .collect()
}

#[test]
fn the_opening_is_how_far_the_upper_mark_rises_above_the_lower_and_overlap_closes_it() {
    let (rig, tree) = (rig(), slit());
    let open = measure(&rig, &tree, &positions(&tree, 0.0)).expect("measures").features["slit"].clone();
    assert!((open.width - 2.0).abs() < 1e-6);
    assert!((open.opening.expect("an opening") - 1.0).abs() < 1e-6);
    assert!(open.tilt.abs() < 1e-6);
    for lift in [1.0, 1.2] {
        let shut = measure(&rig, &tree, &positions(&tree, lift))
            .expect("measures")
            .features["slit"]
            .clone();
        assert!(shut.opening.expect("an opening").abs() < 1e-6);
    }
}
