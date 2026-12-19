use crate::{
    Camera, Frames, Options, Output, PartInput, Recipe, Scene, SceneInput, TextureData, render_core, structured,
};
use kata_model::{ColorSpace, Material, Mesh};
use serde_json::json;
use std::collections::BTreeMap;

fn draw(recipe: &Recipe, configure: impl FnOnce(&mut Material)) -> Output {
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
        }],
        materials: &BTreeMap::from([(
            "material/m".into(),
            json!({"open_pbr":{"base_color":{"image":"image/t"}}}),
        )]),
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
    let scene = Scene::from_parts(&input.parts, recipe).expect("scene");
    let batches = scene.batches().expect("batches");
    let mut prepared = structured::prepare(&input, &batches, options.shading.base).expect("materials");
    configure(prepared.materials.get_mut("material/m").expect("material"));
    let camera = Camera::read(&json!({"position":[0,0,3],"look_at":[0,0,0],"height":2})).expect("camera");
    render_core(&scene, &batches, prepared, &camera, recipe, &options, &Frames::new()).expect("render")
}

#[test]
fn a_nearest_sampler_gives_hard_texel_edges_where_the_default_blends() {
    let blended = |sampler: Option<kata_model::Sampler>| {
        let recipe = serde_json::from_value(json!({"shading":"flat","msaa":false})).expect("recipe");
        draw(&recipe, |material| {
            material
                .pbr_metallic_roughness
                .as_mut()
                .and_then(|pbr| pbr.base_color_texture.as_mut())
                .expect("texture")
                .sampler = sampler;
        })
        .color[3 * 8..4 * 8]
            .iter()
            .filter(|pixel| pixel[0] > 0 && pixel[1] > 0)
            .count()
    };
    let nearest = kata_model::Sampler {
        mag_filter: Some(kata_model::MagFilter::Nearest),
        ..kata_model::Sampler::default()
    };
    assert!(blended(None) > 0);
    assert_eq!(blended(Some(nearest)), 0);
}

#[test]
fn an_agent_input_reads_its_texture_decoded_by_scale_and_offset() {
    let manifest = json!({
        "abi": "kata.shading/1", "name": "studio.probe", "source": "probe.wgsl",
        "inputs": {"level": {"semantic": "studio.level", "type": "f32", "default": 0.25, "sampling": "nearest"}},
        "passes": [{"id": "surface", "entry": "shade"}]
    });
    let source = "fn shade(g: Geometry, s: Surface, ctx: ShadingContext) -> ShadeResult {\n    \
                  return ShadeResult(vec3<f32>(read_level(g.uv0)), 1.0);\n}\n";
    let shading = json!({"manifest": manifest, "source": source});
    let recipe = serde_json::from_value(json!({"shading":shading,"msaa":false})).expect("recipe");
    let constant = draw(&recipe, |_| {});
    assert!((constant.linear[3 * 8 + 3][0] - 0.25).abs() < 1e-3);
    assert_eq!(constant.coverage[0].defaults[0].source, crate::Source::Manifest);
    let textured = draw(&recipe, |material| {
        material.toon = Some(
            serde_json::from_value(json!({"channels": {"studio.level": {
                "texture": {"image": "image/t"}, "component": "g", "scale": 0.5, "offset": 0.1
            }}}))
            .expect("toon"),
        );
    });
    let [left, right] = [3 * 8 + 1, 3 * 8 + 6].map(|pixel| textured.linear[pixel][0]);
    assert!(
        (left - 0.1).abs() < 1e-3 && (right - 0.6).abs() < 1e-3,
        "{left} {right}"
    );
    assert_eq!(textured.coverage[0].defaults, []);
}
