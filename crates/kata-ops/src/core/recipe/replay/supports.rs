//! Follow live inputs in dependency order. A shared field's owner stores
//! parameters, but its final geometry is not an input to the other members.
use super::{Members, available, reads};
use crate::{Error, input};
use kata_model::{PartTree, SemanticPath, Step};
use std::collections::BTreeSet;

pub(super) fn inputs(step: &Step) -> Vec<SemanticPath> {
    if super::timeline::order(step).is_some() {
        Vec::new()
    } else {
        reads(step)
    }
}

pub fn schedule(
    tree: &PartTree,
    changed: BTreeSet<SemanticPath>,
    members: Option<&Members>,
) -> Result<Vec<(SemanticPath, usize)>, Error> {
    plan(tree, changed, members, |_| true)
}

/// Layout members read the driver's parameters. Moving its geometry
/// does not change those parameters.
pub(super) fn motion(tree: &PartTree, changed: BTreeSet<SemanticPath>) -> Result<Vec<(SemanticPath, usize)>, Error> {
    plan(tree, changed, None, |s| !super::members::is_layout(s))
}

fn plan(
    tree: &PartTree,
    changed: BTreeSet<SemanticPath>,
    members: Option<&Members>,
    include: impl Fn(&Step) -> bool,
) -> Result<Vec<(SemanticPath, usize)>, Error> {
    let scoped = members.map(|group| (group, changed.clone()));
    let affected = |path: &SemanticPath, step: &Step, read: &SemanticPath| {
        let Some((group, _)) = scoped.as_ref().filter(|(_, roots)| roots.contains(read)) else {
            return true;
        };
        if step.op == group.op {
            return !group.unchanged.contains(path);
        }
        !group.unchanged.contains(read) || !available(step).is_some_and(|op| op.geometry_reads)
    };
    let first = |tree: &PartTree, path: &SemanticPath, changed: &BTreeSet<SemanticPath>| {
        tree.parts[path].recipe.iter().position(|step| {
            include(step)
                && inputs(step)
                    .iter()
                    .any(|read| changed.contains(read) && affected(path, step, read))
        })
    };
    let mut reached = changed.clone();
    loop {
        let more: Vec<_> = tree
            .parts
            .keys()
            .filter(|path| !reached.contains(*path) && first(tree, path, &reached).is_some())
            .cloned()
            .collect();
        if more.is_empty() {
            break;
        }
        reached.extend(more);
    }
    // Keep the edited roots in the sort so a path back to one is a cycle.
    let mut done = changed;
    let mut order = Vec::new();
    for next in ordered(tree, reached)? {
        if !done.contains(&next) {
            let index = first(tree, &next, &done).expect("a reading step");
            order.push((next.clone(), index));
        }
        done.insert(next);
    }
    Ok(order)
}

pub fn ordered(tree: &PartTree, mut pending: BTreeSet<SemanticPath>) -> Result<Vec<SemanticPath>, Error> {
    let mut order = Vec::new();
    while !pending.is_empty() {
        let next = pending
            .iter()
            .find(|path| {
                tree.parts[*path]
                    .recipe
                    .iter()
                    .flat_map(|step| inputs(step))
                    .all(|read| !pending.contains(&read) || read == **path)
            })
            .cloned()
            .ok_or_else(|| input(format!("parts read each other in a cycle: {pending:?}")))?;
        pending.remove(&next);
        order.push(next);
    }
    Ok(order)
}
