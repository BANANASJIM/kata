//! How a part records the op and parameters that made it, and how derived parts replay from it.
pub mod expression;
pub mod layer;
pub mod sculpt;

use kata_model::{Attachment, Mesh, OpSpec, PartTree, SemanticPath, Source};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::input;
use crate::receipt::Receipt;
use crate::{Error, insert_part, part};

/// The ops whose sources other ops read back and replay.
pub const DEFORM: &str = "deform";
pub const SCULPT: &str = "sculpt";
pub const LAYER_BIND: &str = "layer_bind";
pub const EXPRESSION_BIND: &str = "expression_bind";
pub const GARMENT_DRAPE: &str = "garment_drape";
pub const HAIR_LAYOUT: &str = "hair_layout";

/// The pattern a draped garment part was made from, through any later sources wrapped around it.
pub fn garment_pattern(mesh: &Mesh) -> Result<&Value, Error> {
    let s = mesh.source.as_ref().ok_or_else(|| input("give a garment_drape part"))?;
    if s.op == GARMENT_DRAPE {
        return Ok(&s.params["pattern"]);
    }
    let mut prior = &s.params["on"];
    while let Some(op) = prior.get("op") {
        if op == GARMENT_DRAPE {
            return Ok(&prior["params"]["pattern"]);
        }
        prior = &prior["params"]["on"];
    }
    Err(input("give a garment_drape part with its saved pattern"))
}

#[must_use]
pub fn attached(mut tree: PartTree, path: &SemanticPath, surface: Option<&SemanticPath>) -> PartTree {
    tree.relations.attachments.retain(|attachment| attachment.part != *path);
    if let Some(surface) = surface {
        tree.relations.attachments.push(Attachment {
            part: path.clone(),
            surface: surface.clone(),
        });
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
    insert_part(tree, path, mesh)
}

pub fn stamp(mesh: &mut Mesh, op: &str, params: Value) {
    mesh.source = Some(Source { op: op.into(), params }.into());
}

pub fn mark_edited(mesh: &mut Mesh) {
    stamp(mesh, "agent", json!({}));
}

/// A source owns the data its op produced; appearance (material, layer) and the source itself stay editable.
///
/// Replacing owned data under an unchanged generator source turns it into `agent`, recording what changed.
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
    let changed: Vec<_> = owned.iter().filter(|(_, same)| !same).map(|(name, _)| name).collect();
    if let Some(was) = old.source.as_ref().filter(|source| source.op != "agent")
        && !changed.is_empty()
        && mesh.source == old.source
    {
        // Hair controls address chart vertices independently of their skin. Record a
        // skin override so edits can keep those rows and disclose a sampling change.
        if was.op == HAIR_LAYOUT
            && was.params.is_object()
            && changed.iter().all(|key| matches!(**key, "joints" | "weights"))
        {
            let mut source = was.as_ref().clone();
            source.params["skin_override"] = json!(true);
            mesh.source = Some(source.into());
            return;
        }
        let mut params = json!({"changed": changed, "was": was.op});
        if garment_pattern(old).is_ok() {
            params["on"] = json!(was);
        }
        stamp(mesh, "agent", params);
    }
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
    let source = mesh
        .source
        .as_ref()
        .ok_or_else(|| Error::Input(format!("{path} has no source")))?;
    flatten(flag, &defaults_used(raw, &source.params[flag]), &mut receipt.defaults);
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
        if dropped > 0.0 {
            receipt.losses.push(format!(
                "{path}: weight {dropped} beyond four joints dropped (per vertex in {})",
                kata_model::DROPPED_WEIGHT
            ));
        }
        receipt = receipt.with("skin", json!({"unweighted": unweighted, "dropped": dropped}));
    }
    Ok(receipt)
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
