//! Change membership at the original recipe position. Leaving a group converts
//! the placement to a local edit, so later changes and connections stay live.
use super::{SPEC, validate_links};
use crate::recipe::{
    edit,
    replay::{self, Replayed},
};
use crate::{Error, input, part};
use kata_model::{PartTree, SemanticPath, Step};
use std::{collections::BTreeSet, sync::Arc};

pub(super) fn index(tree: &PartTree, path: &SemanticPath) -> Result<usize, Error> {
    part(tree, path.as_str())?
        .recipe
        .iter()
        .position(|s| s.op == SPEC.name)
        .ok_or_else(|| input(format!("{path} has no {}", SPEC.name)))
}

fn release(tree: &PartTree, path: &SemanticPath, report: &mut Replayed) -> Result<kata_model::Mesh, Error> {
    let i = index(tree, path)?;
    let prior = &tree.parts[path];
    // Once the member leaves, its links will see the full support motion.
    // Only the difference from that placement belongs in the local edit.
    let rest = if let Some(start) = prior.recipe[..i]
        .iter()
        .position(|s| crate::core::connections::is_link(s))
    {
        let ungrouped = replay::rebuild(tree, path, start, &prior.recipe[start..i], report)?;
        ungrouped.parts[path].clone()
    } else {
        replay::rewind(tree, path, i, report)?
    };
    let mut current = replay::rewind(tree, path, i + 1, report)?;
    edit::record(&rest, &mut current, &["positions"]);
    let mut mesh = prior.clone();
    mesh.recipe = current.recipe;
    for (idx, s) in prior.recipe.iter().enumerate().skip(i + 1) {
        let mut kept = s.as_ref().clone();
        kept.id = Some(s.name(idx));
        mesh.recipe.push(Arc::new(kept));
    }
    Ok(mesh)
}

pub fn change(
    tree: &PartTree,
    driver: &SemanticPath,
    paths: &BTreeSet<SemanticPath>,
    mut root: Step,
    child: &Step,
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let i = index(tree, driver)?;
    let original = &tree.parts[driver].recipe[i];
    if let Some(owner) = original.reads.first() {
        return Err(input(format!("regroup on {owner}")));
    }
    let prior = validate_links(tree, driver, original)?;
    let mut work = tree.clone();
    for path in prior.difference(paths) {
        work.parts.insert(path.clone(), release(tree, path, report)?);
    }
    for path in paths.difference(&prior) {
        let mesh = part(tree, path.as_str())?;
        if mesh.step(SPEC.name).is_some() {
            return Err(input(format!("{path} already has {}", SPEC.name)));
        }
        let item = work.parts.get_mut(path).expect("new member");
        edit::checkpoint(&mut item.recipe, mesh);
        let mut step = child.clone();
        step.before = Some(Arc::new(mesh.bare()));
        item.recipe.push(Arc::new(step));
    }
    root.id.clone_from(&original.id);
    let mut steps = tree.parts[driver].recipe[i..].to_vec();
    steps[0] = Arc::new(root);
    replay::replay(&work, driver, i, &steps, report)
}
