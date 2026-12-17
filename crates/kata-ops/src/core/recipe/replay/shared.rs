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

/// Find the group members behind a support using only the reads available to a plan.
pub fn sources(tree: &PartTree, support: SemanticPath, members: &BTreeSet<SemanticPath>) -> BTreeSet<SemanticPath> {
    let mut seen = BTreeSet::new();
    let mut next = vec![support];
    while let Some(path) = next.pop() {
        if seen.insert(path.clone())
            && !members.contains(&path)
            && let Some(mesh) = tree.parts.get(&path)
        {
            next.extend(mesh.recipe.iter().flat_map(|step| reads(step)));
        }
    }
    seen.retain(|path| members.contains(path));
    seen
}

pub fn inputs<'a>(
    tree: &'a PartTree,
    path: &SemanticPath,
    context: &[Arc<Step>],
    index: usize,
    supports: impl IntoIterator<Item = SemanticPath>,
    report: &mut Replayed,
) -> Result<Cow<'a, PartTree>, Error> {
    let mut view = Cow::Borrowed(tree);
    let layout = group(context);
    let groups: Vec<_> = context
        .iter()
        .skip(index)
        .filter_map(|s| s.stash["transform"].as_u64())
        .collect();
    if layout.is_some() || !groups.is_empty() {
        let owner = layout.map(|s| s.reads.first().unwrap_or(path));
        let common = |p: &SemanticPath, step: &Step| {
            if let Some(id) = step.stash["transform"].as_u64() {
                return groups.contains(&id);
            }
            layout.is_some_and(|l| step.op == l.op && Some(step.reads.first().unwrap_or(p)) == owner)
        };
        let mut visited = BTreeMap::from([(path.clone(), None)]);
        for support in supports {
            project(&mut view, &support, &common, &mut visited, report)?;
        }
    }
    Ok(view)
}

fn project(
    view: &mut Cow<'_, PartTree>,
    path: &SemanticPath,
    common: &impl Fn(&SemanticPath, &Step) -> bool,
    visited: &mut BTreeMap<SemanticPath, Option<bool>>,
    report: &mut Replayed,
) -> Result<bool, Error> {
    if let Some(prior) = visited.get(path) {
        return prior.ok_or_else(|| input(format!("cycle through {path} in a shared operation")));
    }
    let Some(mesh) = view.parts.get(path) else {
        return Ok(false);
    };
    visited.insert(path.clone(), None);
    let steps = mesh.recipe.clone();
    let mut start = steps.iter().position(|step| common(path, step));
    for (index, step) in steps.iter().enumerate() {
        if common(path, step) {
            continue;
        }
        for parent in reads(step) {
            if &parent != path && project(view, &parent, common, visited, report)? {
                start = Some(start.map_or(index, |prior| prior.min(index)));
            }
        }
    }
    if let Some(index) = start {
        let mut work = view.as_ref().clone();
        work.parts.insert(path.clone(), rewind(view, path, index, report)?);
        let mut tail = steps[index..].to_vec();
        tail.retain(|s| !common(path, s));
        let mut earlier = Replayed::default();
        let projected = run(work, path, &tail, &mut earlier, &[])?;
        report.absorb(earlier);
        view.to_mut().parts.insert(path.clone(), projected.parts[path].clone());
    }
    visited.insert(path.clone(), Some(start.is_some()));
    Ok(start.is_some())
}
