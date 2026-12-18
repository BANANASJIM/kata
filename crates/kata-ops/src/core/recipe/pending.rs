//! Pending samples belong to the character. A receipt must also include work left by earlier calls.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{FREEFORM, replay};
use crate::core::diff::part_signature;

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

/// A built-in step that reads other parts, whose `inputs` keep what it read when it last ran.
fn follows(step: &Step) -> bool {
    step.op != FREEFORM && !replay::reads(step).is_empty()
}

/// What a built-in step reads as the tree holds it now: `{reads: {part: signature}}`.
pub fn read_signatures(tree: &PartTree, step: &Step) -> Value {
    let reads: serde_json::Map<String, Value> = replay::reads(step)
        .into_iter()
        .filter_map(|read| Some((read.to_string(), json!(part_signature(tree.parts.get(&read)?)))))
        .collect();
    json!({"reads": reads})
}

/// Records what each built-in step that has no record yet reads as the tree holds it now. The op that made
/// the step has just run it on these inputs.
pub fn stamp(tree: &mut PartTree) {
    let stamps: Vec<(SemanticPath, usize, Value)> = tree
        .parts
        .iter()
        .flat_map(|(path, mesh)| {
            mesh.recipe
                .iter()
                .enumerate()
                .filter(|(_, step)| step.inputs.is_null() && follows(step))
                .map(|(index, step)| (path.clone(), index, read_signatures(tree, step)))
                .collect::<Vec<_>>()
        })
        .collect();
    for (path, index, signatures) in stamps {
        Arc::make_mut(&mut tree.parts.get_mut(&path).expect("part").recipe[index]).inputs = signatures;
    }
}

/// Decides every caller's step on the finished character, each after the parts it reads. A replay decides on
/// the character as it stands midway; this is the decision that holds.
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

/// The parts that caller's steps depend on whose output is out of date, from which step on: a built-in step
/// that reads a part now different from what it last ran on, or out of date itself. A read without a record
/// counts as current. A step that hands on a
/// fixed output, such as a frozen one, stops this. Only parts that caller's steps read, directly or not, are
/// looked at.
pub fn held(tree: &PartTree) -> Result<BTreeMap<SemanticPath, usize>, crate::Error> {
    let mut upstream: BTreeSet<SemanticPath> = BTreeSet::new();
    let mut todo: Vec<SemanticPath> = tree
        .parts
        .values()
        .flat_map(|mesh| mesh.recipe.iter().filter(|s| asks(s)))
        .flat_map(|step| super::inputs::read_parts(step))
        .collect();
    while let Some(path) = todo.pop() {
        if let Some(mesh) = tree.parts.get(&path)
            && upstream.insert(path)
        {
            todo.extend(mesh.recipe.iter().flat_map(|s| replay::reads(s)));
        }
    }
    let mut moved = BTreeMap::new();
    for path in replay::ordered(tree, &tree.parts.keys().cloned().collect())?
        .into_iter()
        .filter(|path| upstream.contains(path))
    {
        for (index, step) in tree.parts[&path].recipe.iter().enumerate() {
            if asks(step) || replay::passes(step) {
                continue;
            }
            let Some(was) = step.inputs["reads"].as_object() else {
                continue;
            };
            // Only what the step reads now counts: a paused or detached connection reads nothing.
            let stale = replay::reads(step).iter().any(|read| {
                was.get(read.as_str()).is_some_and(|signature| {
                    moved.contains_key(read)
                        || tree.parts.get(read).map(part_signature).as_deref() != signature.as_str()
                })
            });
            if stale {
                moved.insert(path.clone(), index);
                break;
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

/// A low-level replacement does not run recipes, so the built-in steps that follow the replaced part keep what
/// they last ran on and count as out of date. Decide every caller's step.
pub fn invalidate(tree: &mut PartTree) -> Result<(), crate::Error> {
    recheck(tree)
}
