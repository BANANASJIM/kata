//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::BTreeSet;
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};

pub fn request(path: &SemanticPath, step: &Step) -> Option<Value> {
    let p = &step.params;
    if step.op != FREEFORM || !p["name"].is_string() {
        return None;
    }
    let mut job = json!({"path":path,"name":p["name"],"reads":p["reads"],"params":p["params"]});
    if let Some(params) = step.stash.get("reference_request") {
        job["params"] = params.clone();
        job["reference"] = json!(true);
    }
    Some(job)
}

// A fresh invalidation supersedes both halves of a pair of samples.
pub(super) fn restart(step: &mut Step) {
    if let Some(stash) = step.stash.as_object_mut() {
        stash.remove("reference_request");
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
        report["warnings"] = json!(warnings(&names));
    }
}

pub fn mark(tree: &mut PartTree, path: &SemanticPath, index: usize) {
    let step = &mut tree.parts.get_mut(path).expect("reader").recipe[index];
    if step.op == FREEFORM && step.params["name"].is_string() && step.freeze.is_off() {
        let step = Arc::make_mut(step);
        restart(step);
        step.stash["pending"] = json!(true);
    }
}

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
    replay::ordered(tree, selected)
        .unwrap_or_else(|_| paths.iter().copied().cloned().collect())
        .into_iter()
        .filter(|p| paths.contains(&p))
        .filter_map(|p| request(&p, tree.parts[&p].recipe.first()?))
        .collect()
}

/// A low-level replacement does not run recipes. Invalidate external readers, including indirect ones.
pub fn invalidate(tree: &mut PartTree, input: SemanticPath) -> Result<(), crate::Error> {
    if tree
        .parts
        .values()
        .any(|m| m.recipe.first().is_some_and(|s| s.op == FREEFORM))
    {
        for (path, index) in replay::schedule(tree, BTreeSet::from([input]), None)? {
            mark(tree, &path, index);
        }
    }
    Ok(())
}
