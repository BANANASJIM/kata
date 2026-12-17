//! A shared field reads a snapshot. Replay its members together, then let
//! other readers see the result before resolving the next field's anchors.
use super::{Replayed, downstream, extend, members, ordered, reads, rebuild, rewind};
use crate::{Error, typed};
use kata_model::{PartTree, SemanticPath, Step};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};

type Parts = BTreeMap<SemanticPath, Vec<Arc<Step>>>;
#[derive(Default)]
pub struct Stages(BTreeMap<u64, Parts>);

pub(super) fn order(step: &Step) -> Option<u64> {
    if step.op != crate::recipe::DEFORM {
        return None;
    }
    step.stash["order"]
        .as_u64()
        .or_else(|| step.stash["transform"].as_u64())
}

pub fn next(tree: &PartTree) -> u64 {
    tree.parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter_map(|s| order(s))
        .max()
        .unwrap_or(0)
        + 1
}

pub fn resolve(tree: &PartTree, step: &mut Step) -> Result<(), Error> {
    let mut raw = step.params["field"].clone();
    let field: crate::reshape::FieldSpec = typed("field", &raw)?;
    let mut refs = Vec::new();
    for term in field.terms {
        term.collect_parts(&mut refs);
    }
    if let Some(stash) = step.stash.as_object_mut() {
        stash.remove("resolved");
    }
    if !refs.is_empty() {
        for input in refs {
            members::pin(&mut raw, &input, tree)?;
        }
        step.stash["resolved"] = raw;
    }
    Ok(())
}

pub fn first_group(tree: &PartTree) -> Option<u64> {
    tree.parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter(|s| s.stash.get("transform").is_some())
        .filter_map(|s| order(s))
        .min()
}

pub fn after_layout(tree: &PartTree, driver: &SemanticPath, index: usize) -> Option<u64> {
    tree.parts[driver].recipe[index + 1..]
        .iter()
        .filter_map(|s| order(s))
        .min()
}

impl Stages {
    pub fn take(tree: &PartTree, start: u64) -> Result<(PartTree, Self), Error> {
        let mut base = tree.clone();
        let mut stages = Self::default();
        let mut changed = BTreeSet::new();
        let mut discarded = Replayed::default();
        for path in ordered(tree, tree.parts.keys().cloned().collect())? {
            let mesh = &tree.parts[&path];
            let cut = mesh
                .recipe
                .iter()
                .position(|s| order(s).is_some_and(|i| i >= start))
                .unwrap_or(mesh.recipe.len());
            let mut key = start;
            for (index, s) in mesh.recipe.iter().enumerate().skip(cut) {
                if let Some(id) = order(s) {
                    key = id;
                }
                let mut kept = s.clone();
                Arc::make_mut(&mut kept).id = Some(s.name(index));
                stages
                    .0
                    .entry(key)
                    .or_default()
                    .entry(path.clone())
                    .or_default()
                    .push(kept);
            }
            let from = mesh.recipe[..cut].iter().position(|s| {
                s.stash.get("transform").is_none()
                    && s.op != crate::recipe::FREEFORM
                    && reads(s).iter().any(|p| changed.contains(p))
            });
            if let Some(from) = from {
                base = rebuild(&base, &path, from, &mesh.recipe[from..cut], &mut discarded)?;
            } else if cut < mesh.recipe.len() {
                let prior = rewind(&base, &path, cut, &mut discarded)?;
                base.parts.insert(path.clone(), prior);
            } else {
                continue;
            }
            changed.insert(path);
        }
        Ok((base, stages))
    }

    pub fn replay(self, mut tree: PartTree, report: &mut Replayed) -> Result<PartTree, Error> {
        for (_, mut parts) in self.0 {
            for steps in parts.values_mut() {
                if let Some(s) = steps.first_mut().filter(|s| s.stash.get("members").is_some()) {
                    resolve(&tree, Arc::make_mut(s))?;
                }
            }
            let roots: BTreeSet<_> = parts.keys().cloned().collect();
            // Every driver must be present before a member looks up its field.
            for children in [false, true] {
                for (path, steps) in &parts {
                    if steps[0].reads.is_empty() == children {
                        continue;
                    }
                    tree = extend(tree, path, &steps[..1], report)?;
                }
            }
            tree = downstream(tree, roots, report)?;
            // The selection ends with the field. A later local edit (including
            // one that holds a lost support) also reaches fellow members.
            for (path, steps) in parts {
                if steps.len() > 1 {
                    tree = extend(tree, &path, &steps[1..], report)?;
                    tree = downstream(tree, BTreeSet::from([path]), report)?;
                }
            }
        }
        Ok(tree)
    }
}

pub fn revise(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    next: Step,
    start: u64,
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let mut original = tree.clone();
    original.parts.get_mut(path).expect("selected").recipe[index] = Arc::new(next);
    let (base, stages) = Stages::take(&original, start)?;
    stages.replay(base, report)
}
