//! What an output computed outside Kata was made from. A step keeps a signature of its algorithm
//! and of each read, so a replay, a rebuild from the recipe alone, a low-level replacement and a
//! preview can all tell whether that output still holds, by the same rule.
use std::collections::BTreeMap;

use kata_model::{PartTree, Read, SemanticPath, Step};
use serde_json::{Map, Value, json};

use super::pending::waiting;
use super::replay::{Replayed, find, rewind};
use crate::core::diff::{part_signature, value_signature};
use crate::{Error, part};

const ALGORITHM: &str = "algorithm";
const READS: &str = "reads";

/// The parameters and reads a caller's step takes effect with: absent ones are empty.
pub fn effective(step: &Step) -> (Value, Value) {
    let or = |value: &Value, empty: Value| if value.is_null() { empty } else { value.clone() };
    (
        or(&step.params["params"], json!({})),
        or(&step.params["reads"], json!([])),
    )
}

/// The algorithm a caller's step names (its key, parameters and reads) and the reads themselves.
fn source(step: &Step) -> (Value, Vec<Read>) {
    let (params, reads) = effective(step);
    let algorithm = json!({"name": step.params["name"], "params": params, "reads": reads});
    (algorithm, serde_json::from_value(reads).unwrap_or_default())
}

/// How many steps of the read part a read sees: up to the named step, or all of them. None while the part
/// does not have that step.
fn seen(tree: &PartTree, read: &Read) -> Result<Option<usize>, Error> {
    let mesh = part(tree, read.part().as_str())?;
    Ok(match read {
        Read::Part(_) => Some(mesh.recipe.len()),
        Read::Step { part, step } => find(mesh, part.as_str(), step).ok().map(|i| i + 1),
    })
}

fn read_signature(tree: &PartTree, read: &Read, end: usize) -> Result<String, Error> {
    Ok(part_signature(&rewind(
        tree,
        read.part(),
        end,
        &mut Replayed::scratch(),
    )?))
}

/// The signatures of the step's algorithm and of each read as the tree holds it now.
pub fn signatures(tree: &PartTree, step: &Step) -> Result<Value, Error> {
    let (algorithm, reads) = source(step);
    let mut now = Map::new();
    for read in &reads {
        let end = seen(tree, read)?
            .ok_or_else(|| crate::input(format!("{} has no step for read {}", read.part(), read.key())))?;
        now.insert(read.key(), json!(read_signature(tree, read, end)?));
    }
    Ok(json!({ALGORITHM: value_signature(&algorithm), READS: now}))
}

/// What differs for a caller's step: `{algorithm, reads}`, or null when its output still holds.
/// A read differs when its data changed or a step it sees still waits for the caller. `moved` names parts
/// whose output this edit changes from a step on, for a preview that does not recompute them.
pub fn changed(tree: &PartTree, step: &Step, moved: &BTreeMap<SemanticPath, usize>) -> Result<Value, Error> {
    let (algorithm, reads) = source(step);
    let algorithm = step.inputs[ALGORITHM] != json!(value_signature(&algorithm));
    let mut differ = Vec::new();
    for read in &reads {
        let Some(end) = seen(tree, read)? else {
            // Midway through a replay the read part may not have reached that step yet. Decide once it has.
            return Ok(if waiting(step) {
                step.stash["changed"].clone()
            } else {
                Value::Null
            });
        };
        let steps = &tree.parts[read.part()].recipe[..end];
        let differs = moved.get(read.part()).is_some_and(|&from| from < end)
            || steps.iter().any(|s| waiting(s))
            || step.inputs[READS][read.key()] != json!(read_signature(tree, read, end)?);
        if differs {
            differ.push(read.key());
        }
    }
    Ok(if algorithm || !differ.is_empty() {
        json!({ALGORITHM: algorithm, READS: differ})
    } else {
        Value::Null
    })
}
