use glam::Vec3;
use kata_kernel::spec::point;
use kata_model::{Anchor, Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use crate::recipe::{replay, sculpt};

pub(super) fn steps(mesh: &Mesh, support: &[(usize, f64)]) -> Value {
    let point_ids = mesh.point_keys();
    let mut rows = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate() {
        let mut row = replay::lineage(index, step);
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

pub(super) fn hair_response(tree: &PartTree, path: &SemanticPath, anchor: Anchor, result: &mut Value) {
    if let Some(edit) = result.get("hair_edit") {
        result["hair_response"] = match hair(tree, path, anchor, edit) {
            Ok(delta) => json!({"bind_delta_m":delta.to_array(),"distance_m":delta.length()}),
            Err(reason) => {
                result.as_object_mut().expect("sample fields").remove("hair_edit");
                json!({"unknown":reason.to_string()})
            }
        };
    }
}

// Replaying the proposal accounts for forks and for hand offsets rotating with their local frames.
fn hair(tree: &PartTree, path: &SemanticPath, anchor: Anchor, edit: &Value) -> Result<Vec3, crate::Error> {
    let mesh = &tree.parts[path];
    let built = replay::call(tree, path, &Step::new("hair_edit", edit.clone()))?;
    if built.mesh.point_keys() != mesh.point_keys() {
        return Err(crate::input(
            "hair_edit would replace the point IDs. Use kata.sculpt(character, name='lift', **hit['sculpt']) to preserve hand edits",
        ));
    }
    Ok(point(mesh, &built.mesh.positions, anchor) - point(mesh, &mesh.positions, anchor))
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
