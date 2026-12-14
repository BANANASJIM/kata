use glam::Vec3;
use kata_hair::sheet::{Batch, Style};
use kata_kernel::spec::point;
use kata_model::{Anchor, Mesh, PartTree};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::recipe::{replay, sculpt};

pub(super) fn steps(mesh: &Mesh, anchor: Anchor, point_ids: [u64; 3]) -> Value {
    let vertices = mesh.indices[anchor.face as usize];
    let mut rows = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate() {
        let mut row = replay::lineage(index, step);
        if step.op == crate::recipe::SCULPT
            && let Ok(layers) = sculpt::layers(step, mesh.positions.len())
        {
            for layer in layers {
                let weight: f32 = vertices
                    .into_iter()
                    .zip(anchor.barycentric)
                    .map(|(v, b)| layer.mask.iter().find(|e| e.0 == v as usize).map_or(0., |e| b * e.1))
                    .sum();
                if weight > 0. {
                    row["sculpt"][layer.name] = json!({"mask":weight,"enabled":layer.enabled,"scale":layer.scale});
                }
            }
        }
        if step.op == crate::recipe::edit::EDIT
            && let Some(ids) = step.stash["ids"].as_array()
        {
            let weights: Vec<_> = point_ids
                .into_iter()
                .zip(anchor.barycentric)
                .filter(|(id, _)| ids.iter().any(|v| v == id))
                .collect();
            row["edited_points"] = json!(weights);
        }
        rows.push(row);
    }
    Value::Array(rows)
}

// Forks and curved rails make a control's actual response nonlinear.
pub(super) fn hair(tree: &PartTree, mesh: &Mesh, anchor: Anchor, batch: &Value) -> Result<Vec3, String> {
    let original = Style::deserialize(&mesh.top().expect("live hair").params["style"]).map_err(|e| e.to_string())?;
    let edit = Batch::deserialize(batch).map_err(|e| e.to_string())?;
    let (_, built) = original.edited(&edit, mesh, tree.skeleton.as_ref())?;
    Ok(point(&built.mesh, &built.mesh.positions, anchor) - point(mesh, &mesh.positions, anchor))
}
