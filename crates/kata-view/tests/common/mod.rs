use kata_model::Mesh;
use kata_view::{Frames, Options, Output, PartInput, Recipe, SceneInput, TextureData, render_values};
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const RECIPE: &str = r#"{"msaa": false}"#;
pub const OPTIONS: &str = r#"{
    "size": [8, 8],
    "shading": {
        "program": "toon", "lighting": "key", "base": [0.5, 0.5, 0.5], "background": [0.5, 0.5, 0.5],
        "blend_pick": 0.5,
        "hard_edge_deg": 5
    },
    "lighting": {"key": {
        "lights": [{"frame": "camera", "direction": [0, 0, 1], "color": [1, 1, 1], "intensity": 1.0}],
        "ambient": {"color": [1, 1, 1], "intensity": 0.2}, "time": 0, "seed": 0
    }}
}"#;

pub fn quad(z: f32) -> Mesh {
    Mesh {
        positions: vec![[0.0, 0.0, z], [2.0, 0.0, z], [0.0, 1.0, z], [2.0, 1.0, z]].into(),
        indices: vec![[0, 1, 2], [2, 1, 3]].into(),
        ..Mesh::default()
    }
}

pub fn front() -> Value {
    json!({"position":[1,0.5,3],"look_at":[1,0.5,0],"height":2})
}

#[derive(Default)]
pub struct Fixture {
    pub parts: BTreeMap<String, Mesh>,
    pub materials: BTreeMap<String, Value>,
    pub images: BTreeMap<String, TextureData>,
}

pub fn scene(parts: &[(&str, Mesh)]) -> Fixture {
    Fixture {
        parts: parts
            .iter()
            .map(|(name, mesh)| ((*name).into(), mesh.clone()))
            .collect(),
        ..Fixture::default()
    }
}

impl Fixture {
    pub fn draw(
        &self,
        camera: &Value,
        recipe: &Recipe,
        options: &Options,
        frames: &Frames,
    ) -> Result<Output, kata_view::Error> {
        let assignments: Vec<Vec<usize>> = self
            .parts
            .values()
            .map(|mesh| {
                if mesh.material.is_some() {
                    vec![0; mesh.indices.len()]
                } else {
                    Vec::new()
                }
            })
            .collect();
        let parts = self
            .parts
            .iter()
            .zip(&assignments)
            .map(|((name, mesh), part_assignments)| PartInput {
                name,
                mesh,
                positions: &mesh.positions,
                normals: None,
                slots: mesh.material.as_slice(),
                assignments: part_assignments,
                edges: &[],
                triangle_colors: &[],
                edge_colors: &[],
            })
            .collect();
        render_values(
            &SceneInput {
                parts,
                materials: &self.materials,
                images: &self.images,
            },
            camera,
            recipe,
            options,
            frames,
        )
    }
}

pub fn render(scene: &Fixture, recipe: &Recipe, options: &Options) -> Result<Output, kata_view::Error> {
    scene.draw(&front(), recipe, options, &Frames::new())
}
