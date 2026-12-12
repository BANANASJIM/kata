use std::collections::BTreeMap;

use kata_lib::gltf;
use kata_model::{Anchor, Attribute, Mesh, Morph, PartTree, SemanticPath, Skeleton};

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn skinned_character() -> PartTree {
    let mesh = Mesh {
        positions: [[0.0, 0.0, 0.0], [1.0, -0.0, 0.1], [0.0, 1.0, 1e-30], [1.5, 1.25, -3.75]].into(),
        indices: [[0, 1, 2], [2, 1, 3]].into(),
        normals: Some([[0.0, 0.0, 1.0]; 4].into()),
        uvs: Some([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [0.3, 0.7]].into()),
        joints: Some([[0, 1, 0, 0], [1, 0, 0, 0], [0, 1, 0, 0], [1, 0, 0, 0]].into()),
        weights: Some(
            [
                [0.75, 0.25, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.6, 0.4, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
            ]
            .into(),
        ),
        attributes: BTreeMap::from([(
            "_face_source".into(),
            Attribute {
                width: 2,
                values: [1.0, 0.5].repeat(4).into(),
            },
        )]),
        morphs: vec![
            (
                "blink".into(),
                Morph {
                    positions: [[0.0, -0.01, 0.0]; 4].into(),
                    normals: None,
                },
            ),
            (
                "aa".into(),
                Morph {
                    positions: [[0.1, 0.2, 0.3]; 4].into(),
                    normals: Some([[0.0, 0.1, -0.1]; 4].into()),
                },
            ),
        ],
        regions: BTreeMap::from([("scalp".into(), [1u32].into())]),
        landmarks: BTreeMap::from([(
            "brow".into(),
            Anchor {
                face: 1,
                barycentric: [0.2, 0.3, 0.5],
            },
        )]),
    };
    let skeleton = Skeleton {
        names: [path("hips"), path("spine"), path("head")].into(),
        parents: [-1, 0, 1].into(),
        translations: [[0.0, 1.0, 0.0], [0.0, 0.2, 0.01], [0.0, 0.3, 0.0]].into(),
        rotations: [
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.382_683_43, 0.923_879_5],
            [0.0, 0.0, 0.0, 1.0],
        ]
        .into(),
        scales: [[1.0; 3], [1.0, 1.0, 1.0], [0.5, 0.5, 0.5]].into(),
        inverse_binds: [
            [
                [1.0, 0.0, 0.0, 0.1],
                [0.0, 1.0, 0.0, -1.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, -1.2],
                [0.0, 0.0, 1.0, 0.3],
                [0.0, 0.0, 0.0, 1.0],
            ],
            [
                [2.0, 0.0, 0.0, 0.0],
                [0.0, 2.0, 0.0, -3.0],
                [0.0, 0.0, 2.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        ]
        .into(),
    };
    PartTree {
        parts: BTreeMap::from([(path("head.face"), mesh.clone()), (path("hair.bangs.L"), mesh)]),
        skeleton: Some(skeleton),
    }
}

#[test]
fn skinned_morphed_mesh_round_trips_bit_identically() {
    let tree = skinned_character();
    let bytes = gltf::write(&tree).expect("write");
    let (back, report) = gltf::read(&bytes, None).expect("read");
    assert_eq!(format!("{tree:?}"), format!("{back:?}"));
    assert!(report.losses.is_empty() && report.defaults.is_empty(), "{report:?}");
    assert_eq!(gltf::write(&back).expect("rewrite"), bytes);
}

#[test]
fn invalid_attribute_name_names_part_and_fix() {
    let mut tree = skinned_character();
    let part = tree.parts.get_mut(&path("head.face")).expect("part");
    part.attributes = BTreeMap::from([(
        "face".into(),
        Attribute {
            width: 1,
            values: [0.0; 4].into(),
        },
    )]);
    let error = gltf::write(&tree).expect_err("invalid name").to_string();
    assert!(error.contains("part head.face") && error.contains("_face"), "{error}");
}
