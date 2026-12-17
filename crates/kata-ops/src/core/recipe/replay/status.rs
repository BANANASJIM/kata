//! Per-record replay capability is stricter than the operation catalog.
use kata_model::{Mesh, Step};
use serde_json::{Value, json};

use super::{Replay, of, reads};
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
    } else {
        "Kata has no function of that name. Edits on top of the saved shape work. To reshape a surface this part \
         follows, deform both together or bind this part to it with layer_bind first."
    };
    format!("{} is {}. {next}", step.op, retention(step))
}

#[must_use]
pub fn lineage(mesh: &Mesh, index: usize) -> Value {
    let step = &mesh.recipe[index];
    let blocked = available(step).is_none().then(|| reason(step));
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
