//! What each step says about a picked point. Geometry remains editable without provenance.
use glam::Vec3;
use kata_model::{Anchor, PartTree};
use serde_json::{Value, json};

use super::super::Element;
use crate::recipe::{picked::Picked, replay};

pub(super) fn describe(
    tree: &PartTree,
    element: Element,
    anchor: Anchor,
    uv: Option<[f32; 2]>,
    grab: Option<Vec3>,
    out: &mut Value,
) {
    let picked = Picked {
        tree,
        path: element.path,
        regions: element.regions,
        anchor,
        uv,
        grab,
    };
    let mesh = &tree.parts[element.path];
    let mut stack = Vec::new();
    let mut handles = Value::Null;
    let mut edits = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate().rev() {
        let (op, params) = (step.op.as_str(), &step.params);
        stack.push(op);
        match op {
            "agent" if params.get("was").is_some() => {
                out["replaced"] = json!({"op":params["was"],"changed":params["changed"]});
            }
            "edit" => edits.push(step.name(index)),
            "layer_bind" => {
                let layer = &params["layer"];
                let anchors = mesh.indices[anchor.face as usize].map(|v| &layer["anchors"][v as usize]);
                out["driver"] = json!({"path":layer["driver"],"seam":layer["seam"],"anchors":anchors});
            }
            "sculpt" => {
                let layers = params["layers"].as_array().into_iter().flatten();
                out["layers"] = json!(layers.map(|l| &l["name"]).collect::<Vec<_>>());
            }
            _ => {
                let described = replay::of(op)
                    .and_then(|replay| replay.describe)
                    .and_then(|describe| describe(&picked, step, out));
                handles = described.unwrap_or(handles);
            }
        }
    }
    out["recipe"] = json!(stack);
    if !edits.is_empty() {
        out["edits"] = json!(edits);
    }
    out["handles"] = handles;
    out["attachments"] = json!(
        tree.relations
            .attachments
            .iter()
            .filter(|a| a.surface == *element.path || a.part == *element.path)
            .collect::<Vec<_>>()
    );
}
