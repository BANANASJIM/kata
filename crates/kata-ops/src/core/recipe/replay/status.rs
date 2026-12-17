//! Per-record replay capability is stricter than the operation catalog.
use std::sync::Arc;

use kata_model::{Mesh, Step};
use serde_json::{Value, json};

use super::{Replay, Undo, of, passes, reads};
use crate::recipe::{AGENT, DEFORM, edit};

pub fn available(step: &Step) -> Option<&'static Replay> {
    // Version 1 kept only the counts of displacements.
    if step.op == DEFORM && (step.version == 1 || step.stash.get("blocked").is_some()) {
        return None;
    }
    of(&step.op)
}

pub const fn retention(step: &Step) -> &'static str {
    if step.output.is_some() {
        "kept but not replayable"
    } else {
        "not replayable"
    }
}

pub fn reason(step: &Step) -> String {
    if let Some(recover) = crate::spec::domains()
        .flat_map(|domain| domain.ops)
        .find(|op| op.spec.name == step.op)
        .and_then(|op| op.recovery)
    {
        return recover(step);
    }
    if step.op == AGENT && step.output.is_some() {
        return edit::kept_reason(step);
    }
    let next = if step.op == AGENT || crate::lookup(&step.op).is_ok() {
        "Rebuild the part from the original inputs and reapply this step."
    } else if step.output.is_some() {
        "Kata has no function of that name. Later edits can use the saved output."
    } else {
        "Kata has no function of that name and the file lacks this step's output. \
         To reshape a surface this part follows, deform both together. To revise later steps, freeze this step \
         in a version that can run it and save again."
    };
    format!("{} is {}. {next}", step.op, retention(step))
}

// A step's input survives only in memory. A checkpoint must also work after saving.
pub fn restart(steps: &[Arc<Step>], in_memory: bool) -> Result<usize, String> {
    for (i, step) in steps.iter().enumerate().rev() {
        if step.output.is_some() {
            return Ok(i);
        }
        let Some(rule) = available(step) else {
            return Err(format!("{} cannot run again. {}", step.name(i), reason(step)));
        };
        if rule.start || (in_memory && step.before.is_some()) {
            return Ok(i);
        }
    }
    Err("no earlier step keeps its output or starts the part".into())
}

pub enum Origin<'a> {
    Input(&'a Mesh),
    Undo(Undo, &'a Mesh),
    Earlier(usize),
}

pub fn origin(mesh: &Mesh, index: usize) -> Result<Origin<'_>, String> {
    let step = &mesh.recipe[index];
    if let Some(before) = &step.before {
        return Ok(Origin::Input(before));
    }
    let rule = available(step);
    if rule.map_or_else(|| passes(step), |r| r.start) {
        return Ok(Origin::Input(mesh));
    }
    let Some(rule) = rule else {
        return Err(format!("{} cannot run again. {}", step.name(index), reason(step)));
    };
    if let Some(undo) = rule.undo {
        if index + 1 == mesh.recipe.len() {
            return Ok(Origin::Undo(undo, mesh));
        }
        if let Some(output) = &step.output {
            return Ok(Origin::Undo(undo, output));
        }
    }
    restart(&mesh.recipe[..index], true).map(Origin::Earlier)
}

#[must_use]
pub fn lineage(mesh: &Mesh, index: usize) -> Value {
    let step = &mesh.recipe[index];
    let blocked = if available(step).is_none() {
        Some(reason(step))
    } else {
        origin(mesh, index).err()
    };
    let mut row = json!({
        "step": step.name(index), "op": format!("{}@{}",step.op,step.version),
        "reads": reads(step), "freeze":step.freeze, "kept":step.output.is_some(),
        "replayable":blocked.is_none()
    });
    if let Some(reason) = blocked {
        row["blocked"] = json!(reason);
    }
    row
}
