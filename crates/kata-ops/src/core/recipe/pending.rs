//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};
use crate::core::diff::part_signature;

/// On a built-in step a low-level replacement skipped: what each read part was when the step last ran.
pub const UNREPLAYED: &str = "unreplayed";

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

/// Brings a replay note on the step named `key` (`path:step`) in line with the finished character: a waiting
/// caller's step carries its final request, a current one drops the request and the block. Gives whether the
/// step still waits, or None when the note is not a caller's request.
pub fn settle_note(tree: &PartTree, key: &str, note: &mut Value) -> Option<bool> {
    note.get("request")?;
    let (path, name) = key.rsplit_once(':')?;
    let path = crate::parse(path).ok()?;
    let mesh = tree.parts.get(&path)?;
    let step = &mesh.recipe[replay::find(mesh, path.as_str(), name).ok()?];
    let still = waiting(step);
    if let Some(job) = request(&path, step).filter(|_| still) {
        note["request"] = job;
    } else if let Some(map) = note.as_object_mut() {
        map.shift_remove("request");
        map.shift_remove("blocked");
    }
    Some(still)
}

/// Whether the character has caller's steps that Kata may ask to recompute.
fn has_callers(tree: &PartTree) -> bool {
    tree.parts.values().any(|m| m.recipe.iter().any(|s| s.op == FREEFORM))
}

/// Decides every caller's step on the finished character, each after the parts it reads. A replay decides on
/// the character as it stands midway; this is the decision that holds. A built-in step a low-level replacement
/// skipped counts as changing its part until it runs again or its inputs are back.
pub fn recheck(tree: &mut PartTree) -> Result<(), crate::Error> {
    if !has_callers(tree) {
        return Ok(());
    }
    let moved = held(tree)?;
    for path in replay::ordered(tree, &tree.parts.keys().cloned().collect())? {
        for index in 0..tree.parts[&path].recipe.len() {
            if asks(&tree.parts[&path].recipe[index]) {
                check(tree, &path, index, &moved)?;
            }
        }
    }
    Ok(())
}

/// The parts whose output a skipped built-in step leaves out of date, from that step on. A skipped step stays
/// skipped while a part it read differs from what it last ran on, or is itself out of date; otherwise its
/// inputs are back and the mark is dropped.
pub fn held(tree: &mut PartTree) -> Result<BTreeMap<SemanticPath, usize>, crate::Error> {
    let mut moved = BTreeMap::new();
    for path in replay::ordered(tree, &tree.parts.keys().cloned().collect())? {
        for index in 0..tree.parts[&path].recipe.len() {
            let Some(was) = tree.parts[&path].recipe[index].stash[UNREPLAYED].as_object() else {
                continue;
            };
            let live = was.iter().any(|(read, signature)| {
                crate::parse(read).ok().is_none_or(|read| {
                    moved.contains_key(&read)
                        || tree.parts.get(&read).map(part_signature).as_deref() != signature.as_str()
                })
            });
            if live {
                moved.entry(path.clone()).or_insert(index);
            } else {
                let step = Arc::make_mut(&mut tree.parts.get_mut(&path).expect("part").recipe[index]);
                step.stash.as_object_mut().expect("stash").shift_remove(UNREPLAYED);
            }
        }
    }
    Ok(moved)
}

/// Warnings for caller's steps whose reads the character cannot give: a part it does not have, or a step of a
/// part that the part does not have.
pub fn dangling(tree: &PartTree) -> Vec<String> {
    let mut said = Vec::new();
    for (path, mesh) in &tree.parts {
        for (index, step) in mesh.recipe.iter().enumerate().filter(|(_, s)| waiting(s)) {
            for (part, name) in super::inputs::missing(tree, step) {
                let at = step.name(index);
                said.push(name.map_or_else(
                    || {
                        format!(
                            "{path}:{at} reads {part}, which the character does not have. Put {part} back with \
                             with_part, or point the read at another part with revise"
                        )
                    },
                    |name| crate::core::recipe_file::check::missing_read(path, &at, part.as_str(), &name),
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

/// A low-level replacement of `input` (as `before` held it) does not run recipes. Each built-in step that would
/// have followed it keeps what its changed reads were when it last ran, then every caller's step is checked.
pub fn invalidate(tree: &mut PartTree, before: &PartTree, input: &SemanticPath) -> Result<(), crate::Error> {
    if !has_callers(tree) {
        return Ok(());
    }
    let mut changed = BTreeSet::from([input.clone()]);
    for (path, index) in replay::schedule(tree, replay::whole_parts([input.clone()]), None)? {
        let Some(from) = moves(tree, &path, index, &changed) else {
            continue;
        };
        let was: Vec<(String, String)> = replay::reads(&tree.parts[&path].recipe[from])
            .into_iter()
            .filter(|read| changed.contains(read))
            .map(|read| {
                let source = if read == *input {
                    before.parts.get(&read)
                } else {
                    tree.parts.get(&read)
                };
                (read.to_string(), source.map_or_else(String::new, part_signature))
            })
            .collect();
        let step = Arc::make_mut(&mut tree.parts.get_mut(&path).expect("reader").recipe[from]);
        if !step.stash.is_object() {
            step.stash = json!({});
        }
        let held = step.stash[UNREPLAYED].as_object().cloned().unwrap_or_default();
        let mut merged = held;
        for (read, signature) in was {
            merged.entry(read).or_insert(json!(signature));
        }
        step.stash[UNREPLAYED] = Value::Object(merged);
        changed.insert(path);
    }
    recheck(tree)
}
