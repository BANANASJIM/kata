//! A part's recipe: the steps that made it, how ops record them, and how derived parts replay from them.
pub mod algorithms;
pub mod edit;
pub mod expression;
pub mod fields;
pub(crate) mod inputs;
pub mod layer;
pub mod paint;
pub(crate) mod pending;
pub mod picked;
pub mod replay;
pub(crate) mod samples;
pub mod sculpt;
mod seat;
pub(crate) mod stale;
pub mod stations;

use std::sync::Arc;

use kata_model::{Attachment, Mesh, OpSpec, PartTree, SemanticPath, Step};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::receipt::Receipt;
use crate::{Error, insert_part, part};

/// The ops whose steps other ops read back and replay.
pub const JOINT_POSE: &str = "joint_pose";
pub const DEFORM: &str = "deform";
pub const SCULPT: &str = "sculpt";
/// Version 2 moves a soft part's rest shape with its layers.
pub const SCULPT_VERSION: u32 = 2;
pub const LAYER_BIND: &str = "layer_bind";
pub const EXPRESSION_BIND: &str = "expression_bind";
pub const SHEETS: &str = "sheets";
pub const FREEFORM: &str = "freeform";
/// The replay version of freeform steps. Steps recorded at an earlier one hand on their sample.
pub const FREEFORM_VERSION: u32 = 2;
pub const AGENT: &str = "agent";

/// Steps the recipe itself records.
pub const CORE: &[replay::Replay] = &[
    replay::Replay::new(edit::EDIT, edit::run).takes(&["normals"]),
    replay::Replay::new(fields::FIELDS, fields::run).takes(&["changed"]),
];

#[must_use]
pub fn attached(mut tree: PartTree, path: &SemanticPath, surface: Option<&SemanticPath>) -> PartTree {
    let links = &mut tree.relations.attachments;
    let index = links.iter().position(|link| link.part == *path).unwrap_or(links.len());
    links.retain(|link| link.part != *path);
    if let Some(surface) = surface {
        links.insert(
            index,
            Attachment {
                part: path.clone(),
                surface: surface.clone(),
            },
        );
    }
    tree
}

pub fn generated(
    tree: PartTree,
    path: SemanticPath,
    mut mesh: Mesh,
    op: &OpSpec,
    params: &impl Serialize,
) -> Result<PartTree, Error> {
    let field = op.params.last().expect("generator parameters").name;
    stamp(&mut mesh, op.name, json!({"path":path, (field):params}));
    let old = tree.parts.get(&path).and_then(|old| old.smooth_grazing);
    mesh.smooth_grazing = mesh.smooth_grazing.or(old);
    insert_part(tree, path, mesh)
}

/// Starts the recipe over with this step.
pub fn stamp(mesh: &mut Mesh, op: &str, params: Value) {
    mesh.recipe = vec![Arc::new(Step::new(op, params))];
}

/// Adds a step over the part's earlier ones.
pub fn append(mesh: &mut Mesh, op: &str, params: Value) {
    mesh.recipe.push(Arc::new(Step::new(op, params)));
}

pub fn mark_edited(mesh: &mut Mesh) {
    stamp(mesh, AGENT, json!({}));
}

/// An edit under an unchanged recipe must survive a later replay of its inputs.
pub fn invalidate(old: &Mesh, mesh: &mut Mesh) {
    let owned = [
        ("positions", old.positions == mesh.positions),
        ("indices", old.indices == mesh.indices),
        ("polygon_sizes", old.polygon_sizes == mesh.polygon_sizes),
        ("point_ids", old.point_ids == mesh.point_ids),
        ("face_ids", old.face_ids == mesh.face_ids),
        ("normals", old.normals == mesh.normals),
        ("uvs", old.uvs == mesh.uvs),
        ("joints", old.joints == mesh.joints),
        ("weights", old.weights == mesh.weights),
        ("attributes", old.attributes == mesh.attributes),
        ("morphs", old.morphs == mesh.morphs),
        ("regions", old.regions == mesh.regions),
        ("landmarks", old.landmarks == mesh.landmarks),
    ];
    let changed: Vec<_> = owned.iter().filter(|(_, same)| !same).map(|(name, _)| *name).collect();
    if changed.is_empty()
        || mesh.recipe != old.recipe
        || old.top().is_none_or(|step| step.op == AGENT && step.output.is_none())
    {
        return;
    }
    // Some controls address vertices independently of their skin. Record a
    // skin override so edits can keep those rows and disclose a sampling change.
    if let Some(top) = old.top().filter(|step| step.params.is_object())
        && let Some(mark) = replay::of(&top.op).and_then(|replay| replay.hand_skin)
        && changed.iter().all(|key| matches!(*key, "joints" | "weights"))
    {
        let mut step = top.clone();
        step.params[mark] = json!(true);
        *mesh.recipe.last_mut().expect("generator step") = Arc::new(step);
        return;
    }
    edit::record(old, mesh, &changed);
}

pub fn generation_receipt(
    op: &'static str,
    tree: &PartTree,
    edited: &PartTree,
    path: &str,
    flag: &str,
    raw: &Value,
) -> Result<Receipt, Error> {
    let mut receipt = Receipt::new(op, tree, edited);
    let mesh = part(edited, path)?;
    let step = mesh
        .top()
        .ok_or_else(|| Error::Input(format!("{path} has no recipe")))?;
    flatten(flag, &defaults_used(raw, &step.params[flag]), &mut receipt.defaults);
    if let Some(loss) = mesh.attributes.get(kata_model::DROPPED_WEIGHT) {
        let unweighted = mesh
            .weights
            .iter()
            .flat_map(|w| w.iter())
            .filter(|row| row.iter().all(|&w| w == 0.0))
            .count();
        let dropped = loss.as_floats().unwrap_or_default().iter().sum::<f32>();
        if unweighted > 0 {
            receipt
                .losses
                .push(format!("{path}: {unweighted} vertices found no weight on the body"));
        }
        receipt = receipt.with("skin", json!({"unweighted": unweighted, "dropped": dropped}));
    }
    Ok(receipt)
}

/// Apply a step and surface its own replay notes on the edit receipt.
pub fn append_reported(
    tree: &PartTree,
    path: &SemanticPath,
    op: &'static str,
    step: Step,
    field: &str,
) -> Result<crate::Out, Error> {
    let (value, report) = replay::append_step(tree, path, step)?;
    let steps = &value.parts[path].recipe;
    let i = steps.len() - 1;
    let label = format!("{path}:{}", steps[i].name(i));
    let mut receipt = Receipt::new(op, tree, &value).with(field, &report.notes[&label]);
    report.annotate(&mut receipt);
    if crate::core::connections::is_link(&steps[i]) {
        receipt
            .warnings
            .extend(crate::core::connections::drivers::stacked(&value, path, None));
    }
    Ok(crate::Out::edit(receipt.into_edit(value)))
}

pub fn flatten(prefix: &str, value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                flatten(&format!("{prefix}.{key}"), item, out);
            }
        }
        leaf => out.push(format!("{prefix}: {leaf}")),
    }
}

#[must_use]
pub fn defaults_used(input: &Value, resolved: &Value) -> Value {
    let mut defaults = serde_json::Map::new();
    if let Value::Object(object) = resolved {
        for (key, value) in object {
            if let Some(given) = input.get(key) {
                if value.is_object() {
                    let nested = defaults_used(given, value);
                    if nested != json!({}) {
                        defaults.insert(key.clone(), nested);
                    }
                }
            } else {
                defaults.insert(key.clone(), value.clone());
            }
        }
    }
    Value::Object(defaults)
}

#[must_use]
pub fn defaults<T: Serialize + DeserializeOwned>(input: &Value) -> Value {
    let resolved: T = serde_json::from_value(input.clone()).expect("required parameters");
    defaults_used(input, &json!(resolved))
}
