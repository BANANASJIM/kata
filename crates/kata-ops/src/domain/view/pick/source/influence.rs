use kata_model::{Anchor, Mesh};
use serde_json::{Value, json};

use crate::recipe::{replay, sculpt};

pub(super) fn steps(mesh: &Mesh, support: &[(usize, f64)]) -> Value {
    let point_ids = mesh.point_keys();
    let mut rows = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate() {
        let mut row = replay::lineage(mesh, index);
        if step.params["patch"]["curves"].is_object() {
            let keys: Vec<_> = support.iter().map(|&(i, w)| (point_ids[i], w)).collect();
            row["strongest_station_uv"] = json!(crate::core::patch::material(&step.params["patch"], &keys));
        }
        if step.op == crate::recipe::SCULPT
            && let Ok(layers) = sculpt::layers(step, mesh.positions.len())
        {
            for layer in layers {
                let weight: f64 = support
                    .iter()
                    .map(|&(v, b)| layer.mask.iter().find(|e| e.0 == v).map_or(0., |e| b * f64::from(e.1)))
                    .sum();
                if weight > 0. {
                    row["sculpt"][layer.name] = json!({"mask":weight,"enabled":layer.enabled,"scale":layer.scale});
                }
            }
        }
        if step.op == crate::recipe::edit::EDIT
            && let Some(ids) = step.stash["ids"].as_array()
        {
            let weights: Vec<_> = support
                .iter()
                .map(|&(v, w)| (point_ids[v], w))
                .filter(|(id, _)| ids.iter().any(|v| v == id))
                .collect();
            row["edited_points"] = json!(weights);
        }
        rows.push(row);
    }
    Value::Array(rows)
}

pub(super) fn station(
    cage: &Mesh,
    basis: Option<&kata_lib::subd::Basis>,
    polygon: u32,
    anchor: Anchor,
) -> Option<Value> {
    let (columns, rows) = crate::core::patch::axes(cage).ok()?;
    let (uv, lining) = kata_lib::subd::patch::locate(cage, basis, &columns, &rows, polygon as usize, anchor)?;
    Some(json!({"uv":uv,"lining":lining}))
}
