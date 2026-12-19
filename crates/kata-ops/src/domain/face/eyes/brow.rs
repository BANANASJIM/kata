use kata_model::{PartTree, SemanticPath};
pub(super) fn authored(tree: &PartTree, path: &SemanticPath) -> bool {
    tree.parts.iter().any(|(key, mesh)| {
        (key == path || matches!(key.as_str(), "brow.L" | "brow.R")) && mesh.params(super::SPEC.name).is_none()
    })
}

pub(super) fn remove(tree: &mut PartTree, face: &str, report: &mut crate::recipe::replay::Replayed) {
    let paths: Vec<_> = tree
        .parts
        .iter()
        .filter(|(_, m)| {
            m.regions.contains_key("brow.L") && m.params(super::SPEC.name).is_some_and(|p| p["face"] == face)
        })
        .map(|(path, _)| path.clone())
        .collect();
    for path in paths {
        report.losses.push(format!("removed {path} and its edits and bindings"));
        tree.parts.remove(&path);
        super::binding::clear(tree, &path);
    }
}
