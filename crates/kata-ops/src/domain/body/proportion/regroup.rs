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
    let is_link = |s: &Arc<Step>| crate::core::connections::is_link(s);
    let end = prior.recipe.iter().rposition(is_link).unwrap_or(i).max(i) + 1;
    let start = prior.recipe.iter().position(is_link).unwrap_or(i).min(i);
    let mut steps = prior.recipe[start..end].to_vec();
    steps.remove(i - start);
    let rest = replay::rebuild(tree, path, start, &steps, report)?.parts[path].clone();
    let mut current = replay::rewind(tree, path, end, report)?;
    // The local remainder replaces this member's part of the layout.
    // Its readers in the same layout are already selected at this time.
    replay::timeline::hold(&rest, &mut current, prior.recipe[i].order);
    let mut mesh = prior.clone();
    mesh.recipe = current.recipe;
    for (idx, s) in prior.recipe.iter().enumerate().skip(end) {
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
    // Measure the departing member in the layout's own frame.
    if let Some(start) = prior
        .iter()
        .filter_map(|p| replay::timeline::after_layout(tree, p, index(tree, p).ok()?))
        .min()
    {
        let (base, stages) = replay::timeline::Stages::take(tree, start)?;
        let value = change(&base, driver, paths, root, child, report)?;
        return stages.replay(value, report);
    }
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
        step.order = original.order;
        step.before = Some(Arc::new(mesh.bare()));
        item.recipe.push(Arc::new(step));
    }
    root.id.clone_from(&original.id);
    root.order = original.order;
    if let Some(start) = replay::timeline::first(&work)
        && original.order.is_some_and(|at| at >= start)
    {
        return replay::timeline::revise(&work, driver, i, root, start, report);
    }
    super::frames::revise(&mut work, original, &root)?;
    let mut steps = tree.parts[driver].recipe[i..].to_vec();
    steps[0] = Arc::new(root);
    replay::replay(&work, driver, i, &steps, report)
}
