//! A member already receives its own transform from a shared operation. Read
//! only the independent motion of its supports, including through other parts.
use super::{Replayed, available, reads, rewind, run};
use crate::{Error, input};
use kata_model::{PartTree, SemanticPath, Step};
use std::{
    borrow::Cow,
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

pub fn group(steps: &[Arc<Step>]) -> Option<&Step> {
    steps
        .iter()
        .find(|s| available(s).is_some_and(|op| op.membership.is_some()))
        .map(AsRef::as_ref)
}

/// A retained output stops live propagation. Its stored sample still
/// represents its declared inputs when measuring shared motion.
pub fn inputs_of(
    tree: &PartTree,
    mut todo: Vec<SemanticPath>,
    stop: &BTreeSet<SemanticPath>,
    live: bool,
) -> BTreeSet<SemanticPath> {
    let mut seen = BTreeSet::new();
    while let Some(path) = todo.pop() {
        if seen.insert(path.clone())
            && !stop.contains(&path)
            && let Some(mesh) = tree.parts.get(&path)
        {
            todo.extend(
                mesh.recipe
                    .iter()
                    .rev()
                    .take_while(|s| !live || !super::passes(s))
                    .flat_map(|s| reads(s)),
            );
        }
    }
    seen
}

/// Find the group members behind a support using only the reads available to a plan.
pub fn sources(tree: &PartTree, support: SemanticPath, members: &BTreeSet<SemanticPath>) -> BTreeSet<SemanticPath> {
    let mut seen = inputs_of(tree, vec![support], members, true);
    seen.retain(|path| members.contains(path));
    seen
}

pub fn inputs<'a>(
    tree: &'a PartTree,
    path: &SemanticPath,
    member: Option<&Step>,
    supports: impl IntoIterator<Item = SemanticPath>,
) -> Result<Cow<'a, PartTree>, Error> {
    let mut view = Cow::Borrowed(tree);
    if let Some(member) = member {
        let driver = member.reads.first().unwrap_or(path);
        let mut visited = BTreeMap::from([(path.clone(), None)]);
        for support in supports {
            project(&mut view, &support, &member.op, driver, &mut visited)?;
        }
    }
    Ok(view)
}

fn project(
    view: &mut Cow<'_, PartTree>,
    path: &SemanticPath,
    op: &str,
    driver: &SemanticPath,
    visited: &mut BTreeMap<SemanticPath, Option<bool>>,
) -> Result<bool, Error> {
    if let Some(prior) = visited.get(path) {
        return prior.ok_or_else(|| input(format!("cycle through {path} in the {op} group on {driver}")));
    }
    let Some(mesh) = view.parts.get(path) else {
        return Ok(false);
    };
    visited.insert(path.clone(), None);
    let steps = mesh.recipe.clone();
    let member = steps
        .iter()
        .position(|step| step.op == op && step.reads.first().unwrap_or(path) == driver);
    let mut start = member;
    for (index, step) in steps.iter().enumerate() {
        if Some(index) == member {
            continue;
        }
        for parent in reads(step) {
            if &parent != path && project(view, &parent, op, driver, visited)? {
                start = Some(start.map_or(index, |prior| prior.min(index)));
            }
        }
    }
    if let Some(index) = start {
        let mut work = view.as_ref().clone();
        work.parts.insert(path.clone(), rewind(view, path, index)?);
        let mut tail = steps[index..].to_vec();
        if let Some(i) = member {
            tail.remove(i - index);
        }
        let projected = run(work, path, &tail, &mut Replayed::default(), None)?;
        view.to_mut().parts.insert(path.clone(), projected.parts[path].clone());
    }
    visited.insert(path.clone(), Some(start.is_some()));
    Ok(start.is_some())
}
