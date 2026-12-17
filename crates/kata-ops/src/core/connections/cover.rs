//! Project cover captures into the same support and point selections as other links.
use super::{COVER, binding};
use crate::{
    Error, input,
    recipe::{
        edit::rows_by_id,
        replay::{self, Replayed},
    },
};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{collections::BTreeMap, sync::Arc};

fn sites(step: &Step) -> impl Iterator<Item = (&str, u64)> {
    step.stash["sites"].as_array().into_iter().flatten().filter_map(|s| {
        let i = usize::try_from(s["support"].as_u64()?).ok()?;
        Some((step.stash["supports"][i].as_str()?, s["point_id"].as_u64()?))
    })
}

pub fn list(path: &SemanticPath, mesh: &Mesh, key: &SemanticPath, details: bool, rows: &mut Vec<Value>) {
    for (index, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| s.op == COVER) {
        let mut groups: BTreeMap<&str, Vec<u64>> = BTreeMap::new();
        for name in step.stash["supports"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
        {
            if key == path || name == key.as_str() {
                groups.insert(name, Vec::new());
            }
        }
        if groups.is_empty() {
            continue;
        }
        for (name, id) in sites(step) {
            if let Some(ids) = groups.get_mut(name) {
                ids.push(id);
            }
        }
        for (name, ids) in groups {
            let mut row = json!({"path":path,"step":step.name(index),"support":name,"count":ids.len(),"paused":step.stash["held"].get(name).is_some()});
            if details {
                row["point_ids"] = json!(ids);
            }
            rows.push(row);
        }
    }
}

pub fn hold(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    step: &mut Step,
    removed: &SemanticPath,
) -> Result<(), Error> {
    let mut report = Replayed::default();
    let before = replay::rewind(tree, path, index, &mut report)?;
    let after = replay::rewind(tree, path, index + 1, &mut report)?;
    let rows = rows_by_id(&before);
    let mut offsets = BTreeMap::new();
    for (_, id) in sites(step).filter(|(name, _)| *name == removed.as_str()) {
        if let Some(&row) = rows.get(&id).and_then(|v| v.first()) {
            offsets.insert(
                id,
                (glam::Vec3::from(after.positions[row]) - glam::Vec3::from(before.positions[row])).to_array(),
            );
        }
    }
    step.stash["held"][removed.as_str()] = json!(offsets);
    Ok(())
}

// An explicit attachment wins over an automatic cover site on the same support.
// The suppression is derived on each run so pause, detach and reconnect stay reversible.
pub fn overlap(state: &Mesh, later: &[Arc<Step>], step: &Step) -> Result<Vec<u64>, Error> {
    let future = later
        .iter()
        .find_map(|s| Some((s.as_ref(), replay::available(s)?.connections?)));
    let Some((link, adapter)) = future.or_else(|| binding(state).map(|(_, s, a)| (s, a))) else {
        return Ok(Vec::new());
    };
    let saved = (adapter.load)(&link.stash).map_err(input)?;
    let groups = saved.list(true);
    let mut owners = BTreeMap::new();
    for group in groups.iter().filter(|g| g["paused"] == false) {
        for id in group["point_ids"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
        {
            owners.insert(id, &group["support"]);
        }
    }
    Ok(sites(step)
        .filter_map(|(name, id)| owners.get(&id).is_some_and(|s| *s == name).then_some(id))
        .collect())
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Change {
    cover: String,
    paused: Option<bool>,
    support: Option<String>,
}

pub fn update(tree: &PartTree, path: &SemanticPath, change: &Value) -> Result<(PartTree, crate::Receipt), Error> {
    let Change { cover, paused, support } = crate::typed("cover change", change)?;
    let index = tree.parts[path]
        .recipe
        .iter()
        .position(|s| s.op == COVER)
        .ok_or_else(|| input(format!("no cover on {path}")))?;
    let mut steps = tree.parts[path].recipe[index..].to_vec();
    let s = Arc::make_mut(&mut steps[0]);
    let i = s.stash["supports"]
        .as_array()
        .and_then(|a| a.iter().position(|v| v == cover.as_str()))
        .ok_or_else(|| input(format!("unknown cover support {cover}")))?;
    let mut before = Vec::new();
    list(path, &tree.parts[path], path, false, &mut before);
    match (paused, support) {
        (Some(true), None) => {
            if s.stash["held"].get(&cover).is_none() {
                hold(tree, path, index, s, &crate::parse(&cover)?)?;
            }
        }
        (Some(false), None) | (None, Some(_)) => {
            let target = change["support"].as_str().unwrap_or(&cover);
            crate::part(tree, target)?;
            if target == path.as_str()
                || (target != cover
                    && s.stash["supports"]
                        .as_array()
                        .is_some_and(|a| a.iter().any(|v| v == target)))
            {
                return Err(input("use a distinct cover support"));
            }
            s.stash["supports"][i] = json!(target);
            s.params["settings"]["supports"][i] = json!(target);
            if let Some(held) = s.stash["held"].as_object_mut() {
                held.remove(&cover);
            }
        }
        _ => return Err(input("give cover and either paused or support")),
    }
    let mut report = Replayed::default();
    let value = replay::replay(tree, path, index, &steps, &mut report)?;
    let mut after = Vec::new();
    list(path, &value.parts[path], path, false, &mut after);
    let mut receipt = crate::Receipt::new(super::EDIT.name, tree, &value)
        .with("was", before)
        .with("now", after);
    report.annotate(&mut receipt);
    Ok((value, receipt))
}
