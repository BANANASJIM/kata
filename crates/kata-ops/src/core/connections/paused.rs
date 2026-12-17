//! Short recovery instructions for the same pauses at removal and on later replay.
use super::{COVER, binding, cover};
use kata_model::{PartTree, SemanticPath};

pub fn notice(path: &SemanticPath, support: &str, count: u64, id: Option<&str>, missing: bool) -> String {
    let (kind, key, name) = id.map_or(("cover", "cover", support), |id| ("attachment", "id", id));
    let restore = if missing {
        "Restore the original support, then call"
    } else {
        "Call"
    };
    let plural = if count == 1 { "" } else { "s" };
    let path = path.as_str();
    format!(
        "{path} has {count} {kind} point{plural} paused on {support}. {restore} kata.edit_connection(ch, {path:?}, {{'{key}': {name:?}, 'paused': False}}) to resume."
    )
}

#[must_use]
pub fn removal_warnings(tree: &PartTree, removed: &str) -> Vec<String> {
    let mut messages = Vec::new();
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
