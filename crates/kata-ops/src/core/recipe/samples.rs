//! Explicit samples live outside the recipe. Keep their input stamps across ordinary replay.
use crate::core::{connections, diff};
use kata_model::{Field, PartTree, Step};
use serde_json::{Map, Value, json};
use std::sync::Arc;

pub(crate) fn inputs(tree: &PartTree) -> Value {
    let rig = PartTree {
        skeleton: tree.skeleton.clone(),
        ..PartTree::default()
    };
    let mut inputs = json!({"skeleton": diff::fingerprint(&rig)});
    // Positions supplied as arrays carry no dependency list. Any existing surface could be a collider.
    // Weights and morphs are outputs of the bake itself.
    for (path, mesh) in &tree.parts {
        for (name, field) in mesh.fields() {
            if matches!(name.as_str(), "positions" | "indices" | "point_ids") || name.starts_with("attributes.soft_") {
                inputs[format!("{path}/{name}")] = json!(diff::field_signature(&field));
            }
        }
        if let Some((index, ..)) = connections::binding(mesh) {
            let link = Field::Recipe(&mesh.recipe[index..=index]);
            inputs[format!("{path}/attachments")] = json!(diff::field_signature(&link));
        }
        for (i, step) in mesh
            .recipe
            .iter()
            .enumerate()
            .filter(|(_, s)| s.op == super::JOINT_POSE)
        {
            let pose = Field::Recipe(&mesh.recipe[i..=i]);
            inputs[format!("{path}/{}", step.name(i))] = json!(diff::field_signature(&pose));
        }
    }
    inputs
}

pub(crate) fn frozen(step: &Step) -> Value {
    let mut positions = vec![];
    let mut matrices = vec![];
    for sample in step.params["samples"].as_array().into_iter().flatten() {
        let name = &sample["pose"]["name"];
        positions.push(name);
        if sample["matrices"].is_object() {
            matrices.push(name);
        }
    }
    json!({"positions":positions,"matrices":matrices})
}

pub(crate) fn stale(tree: &PartTree) -> Map<String, Value> {
    let mut now = None;
    let mut stale = Map::new();
    for (path, mesh) in &tree.parts {
        for (index, step) in mesh.recipe.iter().enumerate() {
            let Some(saved) = step.stash.get("sample_inputs").and_then(Value::as_object) else {
                continue;
            };
            let current = now.get_or_insert_with(|| inputs(tree));
            let mut changed: Vec<_> = saved.keys().filter(|k| saved[*k] != current[*k]).collect();
            // A new material or attachment on an existing collider also changes the solve.
            if let Some(fields) = current.as_object() {
                changed.extend(fields.keys().filter(|k| {
                    !saved.contains_key(*k)
                        && k.split_once('/')
                            .is_some_and(|(part, _)| saved.contains_key(&format!("{part}/positions")))
                }));
            }
            if !changed.is_empty() {
                let mut row = frozen(step);
                row["changed"] = json!(changed);
                row["op"] = json!(step.op);
                stale.insert(format!("{path}:{}", step.name(index)), row);
            }
        }
    }
    stale
}

// Only an explicit replacement of samples can acknowledge a new input state. Updating
// fit parameters or replaying the step as a consequence of another edit cannot do so.
pub(crate) fn refresh(tree: &mut PartTree, path: &kata_model::SemanticPath, index: usize) {
    let step = &tree.parts[path].recipe[index];
    if step.stash.get("sample_inputs").is_some() && step.freeze.is_off() {
        let fresh = inputs(tree);
        let mesh = tree.parts.get_mut(path).expect("revised part");
        Arc::make_mut(&mut mesh.recipe[index]).stash["sample_inputs"] = fresh;
    }
}
