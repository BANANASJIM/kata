//! Move ownership without moving geometry or changing the order of later edits.
mod returning;
use super::{available, ordered};
pub use returning::rejoin;

use crate::{Error, input, typed};
use kata_model::{Mesh, PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

pub fn grouped(s: &Step) -> bool {
    is_layout(s) || s.stash.get("transform").is_some()
}

pub fn owner<'a>(tree: &'a PartTree, step: &'a Step) -> Result<&'a Step, Error> {
    let Some(driver) = step.reads.first() else {
        return Ok(step);
    };
    if step.params != json!({}) {
        return Err(input(format!("revise the shared {} on {driver}", step.op)));
    }
    crate::part(tree, driver.as_str())?
        .recipe
        .iter()
        .find(|s| same_group(s, step) && s.reads.is_empty())
        .map(AsRef::as_ref)
        .ok_or_else(|| {
            input(format!(
                "missing shared {} on {driver}. Restore the original part or use freeform(..., replace=True) on the original character.",
                step.op
            ))
        })
}

fn same_group(a: &Step, b: &Step) -> bool {
    a.op == b.op && a.stash["transform"] == b.stash["transform"]
}
/// Group numbers are local to one character. Never import a foreign
/// membership just because its number happens to be in use here.
pub fn same_fields(old: Option<&Mesh>, new: &Mesh) -> bool {
    fn fields(mesh: &Mesh) -> impl Iterator<Item = (&Value, &Value, &[SemanticPath])> {
        mesh.recipe
            .iter()
            .filter(|s| s.stash.get("transform").is_some())
            .map(|s| (&s.stash, &s.params, s.reads.as_slice()))
    }
    old.into_iter().flat_map(fields).eq(fields(new))
}

pub fn is_layout(step: &Step) -> bool {
    available(step).is_some_and(|r| r.membership.is_some())
}

fn discard(list: &mut Value, removed: &SemanticPath) {
    if let Some(paths) = list.as_array_mut() {
        paths.retain(|v| v != removed.as_str());
    }
}

pub(super) fn pin(value: &mut Value, removed: &SemanticPath, tree: &PartTree) -> Result<(), Error> {
    match value {
        Value::Array(items) => {
            for item in items {
                pin(item, removed, tree)?;
            }
        }
        Value::Object(map)
            if map.get("center").is_some_and(|v| v == removed.as_str())
                || ["landmark", "region"]
                    .iter()
                    .any(|k| map.get(*k).is_some_and(|v| v[0] == removed.as_str())) =>
        {
            let point = typed("field anchor", value)?;
            let position = kata_kernel::spec::locate(tree, &tree.mapping.bones, &point).map_err(input)?;
            *value = json!({"point":position.to_array()});
        }
        Value::Object(map) => {
            for child in map.values_mut() {
                pin(child, removed, tree)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn shrink(root: &mut Step, removed: &SemanticPath) -> Result<BTreeSet<SemanticPath>, Error> {
    if is_layout(root) {
        discard(&mut root.stash, removed);
        for segment in root.params["layout"]["segments"].as_array_mut().into_iter().flatten() {
            discard(&mut segment["parts"], removed);
        }
        typed("members", &root.stash)
    } else {
        discard(&mut root.stash["members"], removed);
        if super::articulation::motion::is_motion(root) {
            return typed("members", &root.stash["members"]);
        }
        if root.op == crate::recipe::JOINT_POSE {
            discard(&mut root.params["skin"], removed);
            for parts in root.params["objects"]
                .as_object_mut()
                .into_iter()
                .flat_map(serde_json::Map::values_mut)
            {
                discard(parts, removed);
            }
            return typed("members", &root.stash["members"]);
        }
        let field = &mut root.params["field"];
        discard(&mut field["parts"], removed);
        if let Some(fixed) = field.get_mut("fixed") {
            discard(fixed, removed);
        }
        for term in field["terms"].as_array_mut().into_iter().flatten() {
            discard(&mut term["parts"], removed);
        }
        typed("members", &root.stash["members"])
    }
}

// Copy a removed anchor from the step's resolved input, even if its part
// has moved again since that field was applied.
fn retain_anchor(raw: &mut Value, resolved: &Value, path: &SemanticPath) {
    match raw {
        Value::Array(items) => {
            for (i, item) in items.iter_mut().enumerate() {
                retain_anchor(item, &resolved[i], path);
            }
        }
        Value::Object(map)
            if resolved.get("point").is_some()
                && (map.get("center").is_some_and(|v| v == path.as_str())
                    || ["landmark", "region"]
                        .iter()
                        .any(|k| map.get(*k).is_some_and(|v| v[0] == path.as_str()))) =>
        {
            raw.clone_from(resolved);
        }
        Value::Object(map) => {
            for (key, child) in map {
                retain_anchor(child, &resolved[key], path);
            }
        }
        _ => {}
    }
}

pub fn remove(tree: &mut PartTree, removed: &SemanticPath) -> Result<(), Error> {
    let original = tree.clone();
    for mesh in tree.parts.values_mut() {
        for step in &mut mesh.recipe {
            if step.op != crate::recipe::DEFORM || step.params["field"].is_null() {
                continue;
            }
            if step.stash.get("resolved").is_some() {
                let step = Arc::make_mut(step);
                retain_anchor(&mut step.params["field"], &step.stash["resolved"], removed);
            } else if super::reads(step).contains(removed) {
                pin(&mut Arc::make_mut(step).params["field"], removed, &original)?;
            }
        }
    }
    // Pinning a pivot can rewrite the departing owner's own field.
    // Match the part the caller saved, before that rewrite.
    change(tree, removed, |_| true, Some(&original.parts[removed]))
}

pub fn leave(tree: &mut PartTree, removed: &SemanticPath, include: impl Fn(&Step) -> bool) -> Result<(), Error> {
    change(tree, removed, include, None)
}

fn change(
    tree: &mut PartTree,
    removed: &SemanticPath,
    include: impl Fn(&Step) -> bool,
    original: Option<&Mesh>,
) -> Result<(), Error> {
    let groups = tree.parts[removed].recipe.clone();
    for member in groups.iter().filter(|s| grouped(s) && include(s)) {
        let driver = member.reads.first().unwrap_or(removed);
        let same = |s: &Step| same_group(member, s);
        let Some(owner) = tree
            .parts
            .get(driver)
            .and_then(|m| m.recipe.iter().find(|s| same(s) && s.reads.is_empty()))
        else {
            // A copied member may have no owner in this character.
            continue;
        };
        let mut root = owner.as_ref().clone();
        if let Some(mesh) = original {
            returning::remember(&mut root, removed, mesh);
        }
        let mut remaining = shrink(&mut root, removed)?;
        for p in remaining.clone() {
            if !tree.parts.get(&p).is_some_and(|m| {
                m.recipe
                    .iter()
                    .any(|s| same(s) && s.reads.first().unwrap_or(&p) == driver)
            }) {
                remaining = shrink(&mut root, &p)?;
            }
        }
        if remaining.is_empty() {
            continue;
        }
        let new = if removed == driver {
            let order = ordered(tree, &tree.parts.keys().cloned().collect())?;
            order
                .into_iter()
                .find(|p| remaining.contains(p))
                .ok_or_else(|| input("missing group members"))?
        } else {
            driver.clone()
        };
        write_group(tree, remaining, &root, &new)?;
    }
    Ok(())
}

fn write_group(
    tree: &mut PartTree,
    remaining: BTreeSet<SemanticPath>,
    root: &Step,
    new: &SemanticPath,
) -> Result<(), Error> {
    for path in remaining {
        let mesh = tree
            .parts
            .get_mut(&path)
            .ok_or_else(|| input(format!("missing member {path}")))?;
        let target = mesh
            .recipe
            .iter_mut()
            .find(|s| same_group(root, s))
            .ok_or_else(|| input(format!("missing binding on {path}")))?;
        let s = Arc::make_mut(target);
        if &path == new {
            s.departed.clone_from(&root.departed);
            s.params.clone_from(&root.params);
            s.stash.clone_from(&root.stash);
            if s.stash.get("transform").is_some() {
                s.stash["part"] = json!(path);
            }
            s.reads.clear();
        } else {
            if s.reads.is_empty() {
                s.departed.clear();
                s.params = json!({});
                s.stash = if is_layout(s) {
                    Value::Null
                } else {
                    json!({"transform":root.stash["transform"],"part":path})
                };
            }
            s.reads = vec![new.clone()];
        }
    }
    Ok(())
}

/// Pairs of binding ID and support. A cover uses the support as its ID.
pub(super) fn paused(step: &Step) -> impl Iterator<Item = (&str, &str)> {
    let paused = step.params["connections"]
        .as_array()
        .into_iter()
        .flatten()
        .filter(|row| row["paused"] == true)
        .filter_map(|row| Some((row["id"].as_str()?, row["support"].as_str()?)));
    let held = step.stash["held"]
        .as_object()
        .into_iter()
        .flat_map(|o| o.keys().map(|name| (name.as_str(), name.as_str())));
    paused.chain(held)
}

/// Report only known barriers. A live connection can legitimately leave
/// a part still (for example, at the center of a rotation).
fn inactive(tree: &PartTree, mesh: &Mesh) -> Vec<Value> {
    let mut reasons = Vec::new();
    for (i, step) in mesh.recipe.iter().enumerate() {
        if !crate::core::connections::is_link(step) {
            continue;
        }
        let name = step.name(i);
        if !step.freeze.is_off() {
            reasons.push(json!({"step":name, "state":"frozen"}));
        }
        for (_, support) in paused(step) {
            let present = crate::parse(support).is_ok_and(|p| tree.parts.contains_key(&p));
            let state = if present { "paused" } else { "missing" };
            reasons.push(json!({"step":name,"support":support,"state":state}));
        }
    }
    reasons
}

/// Classify direct inputs separately from the parts changed by replay.
pub fn selection(tree: &PartTree, changed: &PartTree, paths: &BTreeSet<SemanticPath>, fixed: &[SemanticPath]) -> Value {
    let mut result = json!({"direct":[],"fixed":[],"followed":[],"unchanged":[],"moved":[]});
    for (path, mesh) in &changed.parts {
        let moved = tree.parts[path].positions != mesh.positions;
        if moved {
            result["moved"].as_array_mut().expect("selection").push(json!(path));
        }
        let key = if fixed.contains(path) {
            "fixed"
        } else if paths.contains(path) {
            "direct"
        } else if !moved {
            let reasons = inactive(changed, mesh);
            if !reasons.is_empty() {
                result["inactive"][path.as_str()] = json!(reasons);
            }
            "unchanged"
        } else {
            "followed"
        };
        result[key].as_array_mut().expect("selection").push(json!(path));
    }
    result
}

pub fn describe(
    tree: &PartTree,
    changed: &PartTree,
    path: &str,
    step: &Step,
    index: usize,
) -> Result<Option<Value>, Error> {
    let (paths, fixed) = if step.stash.get("members").is_some() && step.stash.get("transform").is_some() {
        let fixed: Vec<SemanticPath> = step.params["field"]
            .get("fixed")
            .map(|v| typed("fixed", v))
            .transpose()?
            .unwrap_or_default();
        (typed("members", &step.stash["members"])?, fixed)
    } else if is_layout(step) && step.reads.is_empty() {
        (typed("members", &step.stash)?, Vec::new())
    } else {
        return Ok(None);
    };
    let mut summary = selection(tree, changed, &paths, &fixed);
    summary["driver"] = json!(path);
    summary["step"] = json!(step.name(index));
    Ok(Some(summary))
}
