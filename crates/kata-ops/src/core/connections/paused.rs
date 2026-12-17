//! Short recovery instructions for the same pauses at removal and on later replay.
use super::{COVER, binding, cover, query};
use kata_model::{PartTree, SemanticPath};

const UNDO: &str = "To undo, use the character from before removal.";

pub fn notice(path: &SemanticPath, support: &str, count: u64, id: Option<&str>, missing: bool) -> String {
    let kind = id.map_or_else(|| "cover".to_owned(), |id| format!("attachment {id}"));
    let advice = if missing {
        UNDO
    } else {
        "Inspect the pause with kata.connections."
    };
    let plural = if count == 1 { "" } else { "s" };
    format!(
        "{path} {kind} on {support} is paused for {count} point{plural}. Other connections can still move them. {advice}"
    )
}

#[must_use]
pub fn removal_warnings(before: &PartTree, tree: &PartTree, removed: &str) -> Vec<String> {
    let mut messages: Vec<_> = query::memberships(before, removed)
        .map(|(driver, name, ..)| format!("{removed} left {driver}:{name}. {UNDO}"))
        .collect();
    for (path, mesh) in &tree.parts {
        if let Some(step) = mesh.step(COVER)
            && step.stash["held"].get(removed).is_some()
            && let Some(&count) = cover::paused_counts(step).get(removed)
        {
            messages.push(notice(path, removed, count as u64, None, true));
        }
        if let Some((_, step, _)) = binding(mesh) {
            for group in step.params["connections"].as_array().into_iter().flatten() {
                if group["paused"] == true && group["support"] == removed {
                    let id = group["id"].as_str().expect("stored connection id");
                    let count = group["count"].as_u64().expect("stored point count");
                    messages.push(notice(path, removed, count, Some(id), true));
                }
            }
        }
    }
    messages
}
