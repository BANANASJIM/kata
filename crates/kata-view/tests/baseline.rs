//! Pins the single-pass renderer's camera, clay, toon, ID and crop output so later passes can be compared with it.

use std::collections::BTreeMap;

use kata_model::{Material, Mesh, PartTree, SemanticPath};
use kata_view::{Camera, Geometry, Options, Recipe, Render, Setup};

const RECIPE: &str = r#"{"msaa": false}"#;
const OPTIONS: &str = r#"{
    "size": [8, 8],
    "shading": {
        "program": "toon", "lighting": "key", "base": [0.5, 0.5, 0.5], "background": [0.5, 0.5, 0.5],
        "blend_pick": 0.5
    },
    "lighting": {"key": {
        "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0
    }},
    "frames": {},
    "highlight": {
        "colors": {"intersection": [1, 0, 0]}, "strength": 1.0, "min_width": 2,
        "legend": {"scale": 1, "margin": 0, "padding": 0, "color": [0, 0, 0], "backdrop": [255, 255, 255]}
    }
}"#;
/// The bundled clay colour, 0.62, fully lit and lit at 0.2 over ambient 0.2, in sRGB.
const CLAY: u8 = 206;
const DIM: u8 = 130;
const CENTER: usize = 3 * 8 + 3;

fn quad(material: Option<Material>) -> (PartTree, BTreeMap<SemanticPath, Geometry>) {
    let path: SemanticPath = "quad".parse().expect("path");
    let mesh = Mesh {
        positions: vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0], [2.0, 1.0, 0.0]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        material: material.as_ref().map(|_| "m".to_owned()),
        ..Mesh::default()
    };
    let geometry = Geometry {
        positions: mesh.positions.clone(),
        normals: None,
    };
    let mut tree = PartTree::default();
    tree.parts.insert(path.clone(), mesh);
    tree.materials
        .extend(material.map(|material| ("m".to_owned(), material)));
    (tree, BTreeMap::from([(path, geometry)]))
}

fn draw(material: Option<Material>, recipe: &str, options: &str) -> Render {
    let (tree, geometry) = quad(material);
    let camera = serde_json::json!({"position": [1, 0.5, 3], "look_at": [1, 0.5, 0], "height": 2});
    kata_view::render(
        &tree,
        &geometry,
        &Camera::read(&camera).expect("camera"),
        &serde_json::from_str::<Recipe>(recipe).expect("recipe"),
        &serde_json::from_str::<Options>(options).expect("options"),
        &Setup::default(),
    )
    .expect("render")
}

fn toon(shade: [f32; 3]) -> Material {
    Material {
        toon: Some(serde_json::from_value(serde_json::json!({"channels": {"shade": {"value": shade}}})).expect("toon")),
        ..Material::default()
    }
}

fn light(direction: &str) -> String {
    OPTIONS.replace(r#""direction": [0, 0, 1]"#, &format!(r#""direction": {direction}"#))
}

fn close(actual: [u8; 4], expected: [u8; 4]) {
    assert!(
        actual.iter().zip(expected).all(|(a, e)| a.abs_diff(e) <= 1),
        "{actual:?} != {expected:?}"
    );
}

#[test]
fn clay_is_the_clay_colour_lit_by_the_lights() {
    close(
        draw(None, r#"{"shading": "clay"}"#, OPTIONS).color[CENTER],
        [CLAY, CLAY, CLAY, 255],
    );
    let dim = OPTIONS.replace(r#""intensity": 1.0"#, r#""intensity": 0.2"#);
    close(
        draw(None, r#"{"shading": "clay"}"#, &dim).color[CENTER],
        [DIM, DIM, DIM, 255],
    );
}

#[test]
fn a_toon_material_blends_from_its_shade_colour_to_the_base_with_the_light() {
    let shade = [0.0, 0.0, 1.0];
    for (direction, expected) in [
        ("[0, 0, 1]", [187, 187, 187]),
        ("[0, 0, -1]", [0, 0, 255]),
        ("[1, 0, 0]", [137, 137, 225]),
    ] {
        close(
            draw(Some(toon(shade)), RECIPE, &light(direction)).color[CENTER],
            [expected[0], expected[1], expected[2], 255],
        );
    }
}

#[test]
fn ids_are_pinned() {
    let full = draw(None, RECIPE, OPTIONS);
    assert_eq!(full.pixels, [32]);
    assert_eq!(full.id[CENTER], [0, 1]);
    assert_eq!(full.id[0], [-1, -1]);
}
