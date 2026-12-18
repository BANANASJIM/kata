//! What a caller's step was made from. A step keeps a signature of its algorithm, of each read and, after
//! the first step, of the part as it found it, so a replay, a rebuild from the recipe alone, a low-level
//! replacement and a preview can all tell whether that output still holds, by the same rule.

use kata_model::{PartTree, Read, SemanticPath, Step};
use serde_json::{Map, Value, json};

use super::pending::waiting;
use super::replay::{Replayed, find, rewind};
use super::stale::Stale;
use crate::core::diff::{part_signature, value_signature};
use crate::{Error, part};

const ALGORITHM: &str = "algorithm";
const READS: &str = "reads";
const INPUT: &str = "input";

/// The parameters and reads a caller's step takes effect with: absent ones are empty.
pub fn effective(step: &Step) -> (Value, Value) {
    let or = |value: &Value, empty: Value| if value.is_null() { empty } else { value.clone() };
    (
        or(&step.params["params"], json!({})),
        or(&step.params["reads"], json!([])),
    )
}

/// The algorithm a caller's step names (its key, or its asset with the pinned hash and packages, version,
/// parameters, reads and the columns it writes) and the reads themselves.
fn source(step: &Step) -> (Value, Vec<Read>) {
    let (params, reads) = effective(step);
    let p = &step.params;
    let algorithm = json!({
        "name": p["name"], "asset": p["asset"], "sha256": p["sha256"], "requires": p["requires"], "version": p["version"],
        "params": params, "reads": reads, "writes": p["writes"],
    });
    (algorithm, serde_json::from_value(reads).unwrap_or_default())
}

/// The part as step `index` of `path` found it: none for a first step.
pub fn found(tree: &PartTree, path: &SemanticPath, index: usize) -> Result<Option<kata_model::Mesh>, Error> {
    (index > 0)
        .then(|| rewind(tree, path, index, &mut Replayed::scratch()))
        .transpose()
}

/// Whether the output these steps make waits for a caller's sample: walking back from the last, a waiting
/// step reaches it unless a step that hands on a fixed output comes first.
fn awaits(steps: &[std::sync::Arc<Step>]) -> bool {
    for step in steps.iter().rev() {
        if waiting(step) {
            return true;
        }
        if super::replay::passes(step) {
            return false;
        }
    }
    false
}

/// What a caller's step at `index` of `path` waits for before Kata may run it: a read, or the part before it,
/// that passes on a caller's sample still waiting for its own. None when nothing it reads waits.
#[must_use]
pub fn awaited(tree: &PartTree, path: &SemanticPath, index: usize, step: &Step) -> Option<String> {
    let (_, reads) = source(step);
    reads
        .iter()
        .find(|read| seen(tree, read).is_some_and(|end| awaits(&tree.parts[read.part()].recipe[..end])))
        .map(|read| {
            format!(
                "it reads {}, which waits for its own new sample; answer that first",
                read.key()
            )
        })
        .or_else(|| {
            tree.parts
                .get(path)
                .filter(|mesh| awaits(&mesh.recipe[..index.min(mesh.recipe.len())]))
                .map(|_| "a step before it waits for its own new sample; answer that first".to_owned())
        })
}

/// How many steps of the read part a read sees: up to the named step, or all of them. None while the
/// character does not have the part, or the part does not have that step.
fn seen(tree: &PartTree, read: &Read) -> Option<usize> {
    let mesh = tree.parts.get(read.part())?;
    match read {
        Read::Part(_) => Some(mesh.recipe.len()),
        Read::Step { part, step } => find(mesh, part.as_str(), step).ok().map(|i| i + 1),
    }
}

/// A caller's step holding a result handed in by hand, made from `found`: it records what it found, so a
/// change there asks for a new result, and which columns the hand changed.
pub fn handed(found: &kata_model::Mesh, made: &kata_model::Mesh, columns: &[&str]) -> Step {
    let mut step = Step::new(super::FREEFORM, json!({"reads": [], "params": {}, "joint": null}));
    step.version = super::FREEFORM_VERSION;
    step.output = Some(std::sync::Arc::new(made.bare()));
    step.stash = json!({"handed": columns});
    step.inputs = json!({
        ALGORITHM: value_signature(&source(&step).0),
        READS: {},
        INPUT: part_signature(found),
    });
    step
}

/// The output a read gives, as the tree holds it now; none when the character lacks its part or step.
pub fn read_output(tree: &PartTree, read: &Read) -> Option<Result<kata_model::Mesh, Error>> {
    let end = seen(tree, read)?;
    Some(rewind(tree, read.part(), end, &mut Replayed::scratch()))
}

fn read_signature(tree: &PartTree, read: &Read, end: usize) -> Result<String, Error> {
    Ok(part_signature(&rewind(
        tree,
        read.part(),
        end,
        &mut Replayed::scratch(),
    )?))
}

/// The signatures of the step's algorithm, of each read and of the part it finds, step `index` of `path`, as
/// the tree holds them now.
pub fn signatures(tree: &PartTree, path: &SemanticPath, index: usize, step: &Step) -> Result<Value, Error> {
    let (algorithm, reads) = source(step);
    let mut now = Map::new();
    for read in &reads {
        part(tree, read.part().as_str())?;
        let end = seen(tree, read)
            .ok_or_else(|| crate::input(format!("{} has no step for read {}", read.part(), read.key())))?;
        now.insert(read.key(), json!(read_signature(tree, read, end)?));
    }
    let mut signed = json!({ALGORITHM: value_signature(&algorithm), READS: now});
    if let Some(found) = found(tree, path, index)? {
        signed[INPUT] = json!(part_signature(&found));
    }
    Ok(signed)
}

/// What differs for a caller's step `index` of `path`: `{algorithm, reads}` and, after the first step, `input`
/// for the part it finds; or null when its output still holds. A read or the found part differs when its data
/// changed, `stale` finds it out of date, or a step it sees still waits for the caller; a read also when the
/// character lacks the part or step it names. Midway through a replay (`complete` false) a read part may not
/// have reached the step yet, so the step keeps its state until the character is complete.
pub fn changed(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    step: &Step,
    stale: &Stale,
    complete: bool,
) -> Result<Value, Error> {
    let (algorithm, reads) = source(step);
    let algorithm = step.inputs[ALGORITHM] != json!(value_signature(&algorithm));
    let mut differ = Vec::new();
    for read in &reads {
        let Some(end) = seen(tree, read) else {
            if !complete {
                return Ok(if waiting(step) {
                    step.stash["changed"].clone()
                } else {
                    Value::Null
                });
            }
            differ.push(read.key());
            continue;
        };
        let steps = &tree.parts[read.part()].recipe[..end];
        let differs = stale.through(tree, read.part(), end)
            || awaits(steps)
            || step.inputs[READS][read.key()] != json!(read_signature(tree, read, end)?);
        if differs {
            differ.push(read.key());
        }
    }
    let input = found(tree, path, index)?.map(|found| {
        stale.through(tree, path, index)
            || awaits(&tree.parts[path].recipe[..index])
            || step.inputs[INPUT] != json!(part_signature(&found))
    });
    if !algorithm && differ.is_empty() && input != Some(true) {
        return Ok(Value::Null);
    }
    let mut changed = json!({ALGORITHM: algorithm, READS: differ});
    if let Some(input) = input {
        changed[INPUT] = json!(input);
    }
    Ok(changed)
}

/// The reads the character cannot give: a part it does not have, as `(part, None)`, or a step the part does not
/// have, as `(part, Some(step))`.
pub fn missing(tree: &PartTree, step: &Step) -> Vec<(SemanticPath, Option<String>)> {
    source(step)
        .1
        .into_iter()
        .filter(|read| seen(tree, read).is_none())
        .map(|read| match read {
            Read::Part(part) => (part, None),
            Read::Step { part, step } => {
                let has = tree.parts.contains_key(&part);
                (part, has.then_some(step))
            }
        })
        .collect()
}
