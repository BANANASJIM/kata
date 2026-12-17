//! Move ownership without moving geometry or changing the order of later edits.
use super::{available, ordered};
use crate::{Error, input, part, typed};
use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

pub fn is_layout(step: &Step) -> bool {
    available(step).is_some_and(|r| r.membership.is_some())
}

fn discard(list: &mut Value, removed: &SemanticPath) {
    if let Some(paths) = list.as_array_mut() {
        paths.retain(|v| v != removed.as_str());
    }
}

fn pin(value: &mut Value, removed: &SemanticPath, tree: &PartTree) -> Result<(), Error> {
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

pub fn remove(tree: &mut PartTree, removed: &SemanticPath) -> Result<(), Error> {
    let original = tree.clone();
    for (path, mesh) in &mut tree.parts {
        for (i, step) in mesh.recipe.iter_mut().enumerate() {
            if step.op != crate::recipe::DEFORM
                || step.params["field"].is_null()
                || !(super::reads(step).contains(removed) || path == removed && step.stash["local"] == true)
            {
                continue;
            }
            let mut view = original.clone();
            if path == removed {
                let before = super::rewind(&original, removed, i, &mut super::Replayed::default())?;
                view.parts.insert(removed.clone(), before);
            }
            let step = Arc::make_mut(step);
            pin(&mut step.params["field"], removed, &view)?;
            if path == removed {
                step.stash["local"] = json!(false);
            }
        }
    }
    let groups = tree.parts[removed].recipe.clone();
    for member in groups
        .iter()
        .filter(|s| is_layout(s) || s.stash.get("transform").is_some())
    {
        let driver = member.reads.first().unwrap_or(removed);
        let same = |s: &Step| s.op == member.op && s.stash["transform"] == member.stash["transform"];
        let mut root = part(tree, driver.as_str())?
            .recipe
            .iter()
            .find(|s| same(s))
            .ok_or_else(|| input(format!("missing group on {driver}")))?
            .as_ref()
            .clone();
        let remaining = shrink(&mut root, removed)?;
        if remaining.is_empty() {
            continue;
        }
        let new = if removed == driver {
            let order = ordered(tree, tree.parts.keys().cloned().collect())?;
            order
                .into_iter()
                .find(|p| remaining.contains(p))
                .ok_or_else(|| input("missing group members"))?
        } else {
            driver.clone()
        };
        for path in remaining {
            let mesh = tree
                .parts
                .get_mut(&path)
                .ok_or_else(|| input(format!("missing member {path}")))?;
            let target = mesh
                .recipe
                .iter_mut()
                .find(|s| same(s))
                .ok_or_else(|| input(format!("missing binding on {path}")))?;
            let s = Arc::make_mut(target);
            if path == new {
                s.params.clone_from(&root.params);
                s.stash.clone_from(&root.stash);
                if s.stash.get("transform").is_some() {
                    s.stash["part"] = json!(path);
                }
                s.reads.clear();
            } else {
                s.reads = vec![new.clone()];
            }
        }
    }
    Ok(())
}

/// Classify direct inputs separately from the parts changed by replay.
pub fn selection(tree: &PartTree, changed: &PartTree, paths: &BTreeSet<SemanticPath>, fixed: &[SemanticPath]) -> Value {
    let mut result = json!({"direct":[],"fixed":[],"followed":[],"unchanged":[]});
    for (path, mesh) in &changed.parts {
        let key = if fixed.contains(path) {
            "fixed"
        } else if paths.contains(path) {
            "direct"
        } else if tree.parts[path].positions == mesh.positions {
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
