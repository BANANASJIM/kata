//! A layout and a rig can name the same centre differently. Preserve the
//! offset from the solved landmark, including on rigs added after the layout.
use crate::{Error, input, typed};

use kata_anatomy::{proportion, structure::Landmarks};
use kata_kernel::joints::Joints;
use kata_model::{PartTree, Step};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub layout: proportion::Layout,
    #[serde(default)]
    controls: proportion::Controls,
}

impl Settings {
    pub fn solve(&self) -> Result<proportion::Solution, Error> {
        proportion::solve(&self.layout, &self.controls).map_err(input)
    }
}

pub fn settings(step: &Step) -> Result<Settings, Error> {
    typed("body_proportion", &step.params)
}

pub fn revise(tree: &mut PartTree, prior: &Step, next: &Step) -> Result<(), Error> {
    if tree.skeleton.is_some() {
        carry(
            tree,
            &settings(prior)?.solve()?.joints,
            &settings(next)?.solve()?.joints,
            next,
        );
    }
    Ok(())
}

pub fn carry(tree: &mut PartTree, from: &Landmarks, to: &Landmarks, step: &Step) {
    if let Some(rig) = &tree.skeleton {
        let meshes = tree
            .parts
            .iter()
            .filter(|(path, _)| {
                step.stash
                    .as_array()
                    .is_some_and(|paths| paths.iter().any(|v| v == path.as_str()))
            })
            .map(|(_, mesh)| mesh);
        tree.skeleton = Some(proportion::carry(rig, meshes, from, to));
    }
}
// A rigid assembly may have no skin and no skeleton. Remember the chosen
// landmark by name so even a large length change cannot switch endpoints.
pub fn anchors(tree: &PartTree, step: &Step, input: &Joints, sources: &Joints) -> Result<Value, Error> {
    let mut anchors = json!({});
    if input.keys().all(|name| sources.contains_key(name)) {
        return Ok(anchors);
    }
    let Some(objects) = step.params["objects"].as_object() else {
        return Ok(anchors);
    };
    for root in tree
        .parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter(|s| super::super::members::is_layout(s) && s.reads.is_empty())
    {
        let Some(paths) = root.stash.as_array() else { continue };
        if !objects
            .values()
            .filter_map(Value::as_array)
            .flatten()
            .any(|p| paths.contains(p))
        {
            continue;
        }
        let layout = settings(root)?;
        let points = layout.solve()?.joints;
        for (name, j) in input {
            if sources.contains_key(name) {
                continue;
            }
            let old = &step.stash["anchors"][name];
            let candidates = if old.is_null() && step.stash.get("source").is_some() {
                &layout.layout.landmarks
            } else {
                &points
            };
            if let Some((key, p)) = old["name"]
                .as_str()
                .or_else(|| proportion::anchor(candidates, name, j.pivot.into()).map(|(k, _)| k.as_str()))
                .and_then(|k| points.get_key_value(k))
            {
                anchors[name] = json!({"name":key,"pivot":p,"rest":root.params["layout"]["landmarks"][key]});
            }
        }
    }
    Ok(anchors)
}
