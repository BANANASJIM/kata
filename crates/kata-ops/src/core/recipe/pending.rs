//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};

pub fn request(path: &SemanticPath, step: &Step) -> Option<Value> {
    let p = &step.params;
    (step.op == FREEFORM && p["name"].is_string()).then(|| {
        let (params, reads) = super::inputs::effective(step);
        let mut job = json!({"path":path,"name":p["name"],"reads":reads,"params":params});
        if step.stash["changed"].is_object() {
            job["changed"] = step.stash["changed"].clone();
        }
        job
    })
}

/// A caller's step that Kata can ask to recompute: named and not frozen.
pub fn asks(step: &Step) -> bool {
    step.op == FREEFORM && step.params["name"].is_string() && step.freeze.is_off()
}

/// Records what differs for a caller's step, from `inputs::changed`: waiting when anything does, else current.
pub fn settle(step: &mut Step, changed: &Value) {
    if changed.is_null() {
        if let Some(stash) = step.stash.as_object_mut() {
            stash.shift_remove("pending");
            stash.shift_remove("changed");
        }
    } else {
        step.stash["pending"] = json!(true);
        step.stash["changed"] = changed.clone();
    }
}

pub fn waiting(step: &Step) -> bool {
    step.op == FREEFORM && step.stash["pending"] == true && step.freeze.is_off()
}

pub fn paths(tree: &PartTree) -> Vec<&SemanticPath> {
    tree.parts
        .iter()
        .filter_map(|(path, mesh)| mesh.recipe.first().is_some_and(|step| waiting(step)).then_some(path))
        .collect()
}

pub fn warnings(paths: &[&SemanticPath]) -> Vec<String> {
    paths
        .iter()
        .map(|path| format!("{path}: pending freeform sample. Using prior geometry. See recipe(character)['requests']"))
        .collect()
}

pub fn status(tree: &PartTree) -> (Vec<SemanticPath>, Vec<String>) {
    let names = paths(tree);
    (names.iter().copied().cloned().collect(), warnings(&names))
}

pub fn report(tree: &PartTree, report: &mut Value) {
    let names = paths(tree);
    if !names.is_empty() {
        report["pending"] = json!(names);
        let mut said = warnings(&names);
        said.extend(
            report["warnings"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(|w| w.as_str().map(str::to_owned)),
        );
        report["warnings"] = json!(said);
    }
}

/// Marks a caller's sample as waiting, without replaying, because these parts or its own parameters change.
pub fn requests(tree: &PartTree, paths: &[&SemanticPath]) -> Vec<Value> {
    // Include intermediate built-in readers when ordering the pending sources.
    let mut selected: BTreeSet<_> = paths.iter().copied().cloned().collect();
    let mut todo = Vec::from_iter(selected.iter().cloned());
    while let Some(path) = todo.pop() {
        for input in tree.parts[&path].recipe.iter().flat_map(|s| replay::reads(s)) {
            if tree.parts.contains_key(&input) && selected.insert(input.clone()) {
                todo.push(input);
            }
        }
    }
    replay::ordered(tree, &selected)
        .unwrap_or_else(|_| paths.iter().copied().cloned().collect())
        .into_iter()
        .filter(|p| paths.contains(&p))
        .filter_map(|p| request(&p, tree.parts[&p].recipe.first()?))
        .collect()
}

/// Decides a caller's step at `index` of `path` by the rule a replay uses.
pub fn check(
    tree: &mut PartTree,
    path: &SemanticPath,
    index: usize,
    moved: &BTreeMap<SemanticPath, usize>,
) -> Result<(), crate::Error> {
    let changed = super::inputs::changed(tree, &tree.parts[path].recipe[index], moved, true)?;
    settle(
        Arc::make_mut(&mut tree.parts.get_mut(path).expect("part").recipe[index]),
        &changed,
    );
    Ok(())
}

/// Decides every caller's step on the finished character, each after the parts it reads. A replay decides on
/// the character as it stands midway; this is the decision that holds.
pub fn recheck(tree: &mut PartTree) -> Result<(), crate::Error> {
    let callers: BTreeSet<SemanticPath> = tree
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.recipe.iter().any(|s| asks(s) || waiting(s)))
        .map(|(path, _)| path.clone())
        .collect();
    if callers.is_empty() {
        return Ok(());
    }
    let none = BTreeMap::new();
    for path in replay::ordered(tree, &tree.parts.keys().cloned().collect())? {
        if callers.contains(&path) {
            for index in 0..tree.parts[&path].recipe.len() {
                if asks(&tree.parts[&path].recipe[index]) {
                    check(tree, &path, index, &none)?;
                }
            }
        }
    }
    Ok(())
}

/// Warnings for caller's steps that read a step their read part does not have.
pub fn dangling(tree: &PartTree) -> Vec<String> {
    let mut said = Vec::new();
    for (path, mesh) in &tree.parts {
        for (index, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| waiting(s)) {
            for (part, name) in super::inputs::missing(tree, step) {
                said.push(crate::core::recipe_file::check::missing_read(
                    path,
                    &step.name(index),
                    part.as_str(),
                    &name,
                ));
            }
        }
    }
    said
}

/// The step from which a part that reads changed parts at `index` changes its own output, if it does.
/// A caller's sample or a step that hands on a fixed output stops the change; a later step reading a changed
/// part restarts it.
pub fn moves(tree: &PartTree, path: &SemanticPath, index: usize, changed: &BTreeSet<SemanticPath>) -> Option<usize> {
    let steps = &tree.parts[path].recipe;
    if !asks(&steps[index]) && !replay::passes(&steps[index]) {
        return Some(index);
    }
    (index + 1..steps.len()).find(|&i| replay::reads(&steps[i]).iter().any(|read| changed.contains(read)))
}

/// A low-level replacement does not run recipes. Check the replaced part's own caller steps against the
/// character it now sits in, then the caller's steps that read it, directly or not. A built-in reader in
/// between does not run either, so its output counts as changed.
pub fn invalidate(tree: &mut PartTree, input: SemanticPath) -> Result<(), crate::Error> {
    if tree
        .parts
        .values()
        .any(|m| m.recipe.first().is_some_and(|s| s.op == FREEFORM))
    {
        let mut moved = BTreeMap::new();
        for index in 0..tree.parts[&input].recipe.len() {
            if asks(&tree.parts[&input].recipe[index]) {
                check(tree, &input, index, &moved)?;
            }
        }
        let mut changed = BTreeSet::from([input.clone()]);
        for (path, index) in replay::schedule(tree, replay::whole_parts([input]), None)? {
            if asks(&tree.parts[&path].recipe[index]) {
                check(tree, &path, index, &moved)?;
            }
            if let Some(from) = moves(tree, &path, index, &changed) {
                moved.insert(path.clone(), from);
                changed.insert(path);
            }
        }
    }
    Ok(())
}
