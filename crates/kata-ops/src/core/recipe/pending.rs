//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::BTreeSet;
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};

pub fn request(path: &SemanticPath, step: &Step) -> Option<Value> {
    let p = &step.params;
    (step.op == FREEFORM && p["name"].is_string())
        .then(|| json!({"path":path,"name":p["name"],"reads":p["reads"],"params":p["params"]}))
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

// A caller can answer after other edits or a native save. Keep the origins of
// this request so later connections can distinguish shared from independent motion.
pub(super) fn causes(step: &Step) -> BTreeSet<SemanticPath> {
    serde_json::from_value(step.stash["pending_inputs"].clone()).unwrap_or_default()
}

pub(super) fn remember(step: &mut Step, inputs: &BTreeSet<SemanticPath>) {
    let mut all = causes(step);
    all.extend(inputs.iter().cloned());
    step.stash["pending_inputs"] = json!(all);
}

pub fn mark(tree: &mut PartTree, path: &SemanticPath, index: usize) {
    let step = &mut tree.parts.get_mut(path).expect("reader").recipe[index];
    if step.op == FREEFORM && step.params["name"].is_string() && step.freeze.is_off() {
        Arc::make_mut(step).stash["pending"] = json!(true);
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
        let roots = BTreeSet::from([input]);
        for (path, index) in replay::schedule(tree, roots.clone(), None)? {
            mark(tree, &path, index);
            let step = &mut tree.parts.get_mut(&path).expect("reader").recipe[index];
            if waiting(step) {
                remember(Arc::make_mut(step), &roots);
            }
        }
    }
    Ok(())
}
