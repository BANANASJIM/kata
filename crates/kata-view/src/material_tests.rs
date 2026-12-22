use std::collections::BTreeMap;

use kata_model::{ColorSpace, Mesh};
use serde_json::{Value, json};

use crate::{Frames, Options, Output, PartInput, Recipe, SceneInput, Source, TextureData, render_values};

fn draw_quad(recipe: &Recipe, material: Value) -> Output {
    let mesh = Mesh {
        positions: vec![[-1., -1., 0.], [1., -1., 0.], [-1., 1., 0.], [1., 1., 0.]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        uvs: Some(vec![[0., 1.], [1., 1.], [0., 0.], [1., 0.]].into()),
        ..Mesh::default()
    };
    let slots = ["material/m".into()];
    let input = SceneInput {
        parts: vec![PartInput {
            name: "quad",
            slots: &slots,
            assignments: &[0, 0],
            mesh: &mesh,
            positions: &mesh.positions,
            normals: None,
            edges: &[],
            triangle_colors: &[],
            edge_colors: &[],
        }],
        materials: &BTreeMap::from([("material/m".into(), material)]),
        images: &BTreeMap::from([(
            "image/t".into(),
            TextureData::Rgba8 {
                size: [2, 1],
                pixels: vec![255, 0, 0, 255, 0, 255, 0, 255],
                color_space: ColorSpace::Srgb,
            },
        )]),
    };
    let mut options = Options::bundled().expect("options");
    options.size = [8, 8];
    let camera = json!({"position": [0, 0, 3], "look_at": [0, 0, 0], "height": 2});
    render_values(&input, &camera, recipe, &options, &Frames::new()).expect("render")
}

#[test]
fn a_nearest_sampler_gives_hard_texel_edges_where_the_default_blends() {
    let blended = |sampler: Option<Value>| {
        let recipe = serde_json::from_value(json!({"shading": "flat", "msaa": false})).expect("recipe");
        let mut binding = json!({"image": "image/t"});
        if let Some(s) = sampler {
            binding["sampler"] = s;
        }
        draw_quad(&recipe, json!({"open_pbr": {"base_color": binding}})).color[3 * 8..4 * 8]
            .iter()
            .filter(|pixel| pixel[0] > 0 && pixel[1] > 0)
            .count()
    };
    assert!(blended(None) > 0);
    assert_eq!(blended(Some(json!({"magFilter": "nearest"}))), 0);
    assert_eq!(blended(Some(json!({"filtertype": "closest"}))), 0);
}

#[test]
fn an_agent_input_reads_its_texture_decoded_by_scale_and_offset() {
    let manifest = json!({
        "abi": "kata.shading/1",
        "name": "studio.probe",
        "source": "probe.wgsl",
        "inputs": {
            "level": {
                "path": "kata_toon.studio_level",
                "type": "f32",
                "default": 0.25,
                "sampling": "nearest"
            }
        },
        "passes": [{"id": "surface", "entry": "shade"}]
    });
    let source = "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {\n    \
                  return ShadeResult(vec3<f32>(read_level(g.uv0)), 1.0);\n}\n";
    let shading = json!({"manifest": manifest, "source": source});
    let recipe = serde_json::from_value(json!({"shading": shading, "msaa": false})).expect("recipe");

    let constant = draw_quad(&recipe, json!({"open_pbr": {"base_color": [1, 1, 1]}}));
    assert!((constant.linear[3 * 8 + 3][0] - 0.25).abs() < 1e-3);
    assert_eq!(constant.coverage[0].defaults[0].source, Source::Manifest);

    let textured = draw_quad(
        &recipe,
        json!({
            "open_pbr": {"base_color": [1, 1, 1]},
            "kata_toon": {
                "studio_level": {
                    "image": "image/t",
                    "component": "g",
                    "scale": 0.5,
                    "offset": 0.1
                }
            }
        }),
    );
    let [left, right] = [3 * 8 + 1, 3 * 8 + 6].map(|pixel| textured.linear[pixel][0]);
    assert!(
        (left - 0.1).abs() < 1e-3 && (right - 0.6).abs() < 1e-3,
        "{left} {right}"
    );
    assert_eq!(textured.coverage[0].defaults, []);
}
