//! Project cover captures into the same support and point selections as other links.
use super::{
    COVER,
    frozen::Holds,
    trace::{Sites, Trace},
};
use crate::{
    Error, input,
    recipe::{
        edit::rows_by_id,
        replay::{self, Replayed},
    },
};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

fn sites(step: &Step) -> impl Iterator<Item = (&str, u64, &Value)> {
    step.stash["sites"].as_array().into_iter().flatten().filter_map(|s| {
        let i = usize::try_from(s["support"].as_u64()?).ok()?;
        Some((step.stash["supports"][i].as_str()?, s["point_id"].as_u64()?, s))
    })
}

pub fn paused_counts(step: &Step) -> BTreeMap<&str, usize> {
    let mut counts = BTreeMap::new();
    if let Some(held) = step.stash["held"].as_object() {
        for (name, _, _) in sites(step) {
            if held.contains_key(name) {
                *counts.entry(name).or_default() += 1;
            }
        }
    }
    counts
}

pub(super) fn list(
    trace: &Trace<'_>,
    path: &SemanticPath,
    key: &SemanticPath,
    selected: Option<&BTreeSet<u64>>,
) -> Result<Vec<Value>, Error> {
    let mesh = trace.mesh;
    let mut rows = Vec::new();
    for (index, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| s.op == COVER) {
        let mut groups: BTreeMap<&str, Vec<_>> = BTreeMap::new();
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
        for (name, id, site) in sites(step) {
            if let Some(group) = groups.get_mut(name)
                && selected.is_none_or(|ids| ids.contains(&id))
            {
                group.push(site);
            }
        }
        let flags = trace.details.then(|| Flags::new(mesh, step)).transpose()?;
        let holds = Holds::new(mesh, index)?;
        for (name, group) in groups {
            if group.is_empty() && selected.is_some() {
                continue;
            }
            let mut row = json!({"path":path,"step":step.name(index),"support":name,"count":group.len(),"paused":step.stash["held"].get(name).is_some()});
            let ids = || group.iter().filter_map(|s| s["point_id"].as_u64());
            holds.describe(&mut row, ids(), trace.details);
            if let Some(flags) = &flags {
                row["fixed"] = ids().filter(|id| flags.fixed.contains(id)).map(Value::from).collect();
                row["suppressed"] = ids()
                    .filter(|id| flags.suppressed.contains(id))
                    .map(Value::from)
                    .collect();
            }
            trace.describe(&mut row, Sites::Cover(&group))?;
            rows.push(row);
        }
    }
    Ok(rows)
}

struct Flags {
    fixed: BTreeSet<u64>,
    suppressed: BTreeSet<u64>,
}

impl Flags {
    fn new(mesh: &Mesh, step: &Step) -> Result<Self, Error> {
        let fixed = step.params["settings"]
            .get("fixed")
            .map(|v| crate::typed("fixed", v))
            .transpose()?
            .unwrap_or_default();
        let suppressed = if let Some((_, link, adapter)) = super::binding(mesh)
            && !replay::passes(step)
            && !replay::passes(link)
        {
            (adapter.load)(&link.stash).map_err(input)?.active_ids()
        } else {
            BTreeSet::new()
        };
        Ok(Self { fixed, suppressed })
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
    let index = super::origin(&tree.parts[path].recipe, index);
    let before = replay::rewind(tree, path, index, &mut report)?;
    let after = replay::rewind(tree, path, index + 1, &mut report)?;
    let rows = rows_by_id(&before);
    let mut offsets = BTreeMap::new();
    for (_, id, _) in sites(step).filter(|(name, ..)| *name == removed.as_str()) {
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

/// The cover sites that move the part, by support: only active supports that are present, and
/// neither fixed sites nor sites an explicit connection takes over.
pub fn moving(tree: &PartTree, mesh: &Mesh, step: &Step) -> Result<BTreeMap<String, BTreeSet<u64>>, Error> {
    let flags = Flags::new(mesh, step)?;
    let mut by_support: BTreeMap<String, BTreeSet<u64>> = BTreeMap::new();
    for (name, id, _) in sites(step) {
        let active =
            step.stash["held"].get(name).is_none() && crate::parse(name).is_ok_and(|p| tree.parts.contains_key(&p));
        if active && !flags.fixed.contains(&id) && !flags.suppressed.contains(&id) {
            by_support.entry(name.to_owned()).or_default().insert(id);
        }
    }
    Ok(by_support)
}

pub fn ids(step: &Step) -> BTreeSet<u64> {
    sites(step).map(|(_, id, _)| id).collect()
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
    let summary = |state| list(&Trace::new(state, path, false), path, path, None);
    let before = summary(tree)?;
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
    let after = summary(&value)?;
    let mut receipt = crate::Receipt::new(super::EDIT.name, tree, &value)
        .with("was", before)
        .with("now", after);
    report.annotate(&mut receipt);
    Ok((value, receipt))
}
