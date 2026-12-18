//! A binding keeps the shapes it was made on. A later revision of a step it read becomes an
//! adjustment the bound part follows, so the binding records what that step was when it bound.
use super::{Replayed, available, find, reads, timeline};
use crate::{Error, input};
use kata_model::{PartTree, SemanticPath, Step};
use serde_json::{Value, json};
use std::{collections::BTreeSet, sync::Arc};

fn binds(step: &Step) -> bool {
    available(step).is_some_and(|replay| replay.bind.is_some())
}

/// The parts that read this one, directly or through others, and the part itself.
fn readers(tree: &PartTree, path: &SemanticPath) -> BTreeSet<SemanticPath> {
    let mut reached = BTreeSet::from([path.clone()]);
    loop {
        let more: Vec<_> = tree
            .parts
            .iter()
            .filter(|(p, mesh)| {
                !reached.contains(*p) && mesh.recipe.iter().any(|s| reads(s).iter().any(|r| reached.contains(r)))
            })
            .map(|(p, _)| p.clone())
            .collect();
        if more.is_empty() {
            return reached;
        }
        reached.extend(more);
    }
}

/// Before step `index` of `path` takes new parameters, each binding made on top of it keeps the old ones.
#[must_use]
pub fn remember(tree: &PartTree, path: &SemanticPath, index: usize) -> PartTree {
    let prior = &tree.parts[path].recipe[index];
    let label = format!("{path}:{}", prior.name(index));
    let mut marked = tree.clone();
    for reader in readers(tree, path) {
        let steps = &mut marked.parts.get_mut(&reader).expect("reader").recipe;
        for (at, step) in steps.iter_mut().enumerate() {
            let own = reader == *path && at == index;
            let after = if reader == *path {
                at > index
            } else {
                match (timeline::order(prior), timeline::order(step)) {
                    (Some(made), Some(bound)) => made < bound,
                    _ => true,
                }
            };
            if !binds(step) || !(own || after) {
                continue;
            }
            let step = Arc::make_mut(step);
            if !step.bound.is_object() {
                step.bound = json!({});
            }
            let bound = step.bound.as_object_mut().expect("bound record");
            let slot = if own {
                bound.entry("params")
            } else {
                let earlier = bound.entry("earlier").or_insert_with(|| json!({}));
                earlier.as_object_mut().expect("earlier inputs").entry(label.clone())
            };
            slot.or_insert_with(|| prior.params.clone());
        }
    }
    marked
}

fn earlier(step: &Step) -> Option<&serde_json::Map<String, Value>> {
    step.bound["earlier"].as_object().filter(|map| !map.is_empty())
}

/// Fills the captures a recipe file left out where a step the binding read was revised after it:
/// each comes from the character rebuilt with the parameters it was bound on, earliest binding first.
pub fn restore(tree: &PartTree) -> Result<PartTree, Error> {
    let mut waiting: Vec<(Option<u64>, SemanticPath, String)> = tree
        .parts
        .iter()
        .flat_map(|(path, mesh)| {
            mesh.recipe
                .iter()
                .enumerate()
                .filter(|(_, s)| s.stash.is_null() && binds(s) && earlier(s).is_some())
                .map(move |(i, s)| (timeline::order(s), path.clone(), s.name(i)))
        })
        .collect();
    waiting.sort_by_key(|(order, _, _)| order.unwrap_or(u64::MAX));
    let mut filled = tree.clone();
    for (n, (_, path, name)) in waiting.iter().enumerate() {
        let mut past = filled.clone();
        for (_, later, label) in &waiting[n..] {
            let at = find(&past.parts[later], later.as_str(), label)?;
            let binding = Arc::make_mut(&mut past.parts.get_mut(later).expect("binding").recipe[at]);
            if let Some(map) = binding.bound.as_object_mut() {
                map.remove("earlier");
            }
        }
        let index = find(&tree.parts[path], path.as_str(), name)?;
        for (label, params) in earlier(&tree.parts[path].recipe[index]).expect("revised inputs") {
            let (owner, step) = label
                .rsplit_once(':')
                .ok_or_else(|| input(format!("{path}:{name}: bound input {label} is not path:step")))?;
            let owner = crate::parse(owner)?;
            let mesh = past
                .parts
                .get_mut(&owner)
                .ok_or_else(|| input(format!("{path}:{name}: bound input {label} names no part")))?;
            let at = find(mesh, owner.as_str(), step)?;
            Arc::make_mut(&mut mesh.recipe[at]).params = params.clone();
        }
        let built = timeline::from_empty(&past, &mut Replayed::scratch())?;
        let mesh = &built.parts[path];
        let stash = mesh.recipe[find(mesh, path.as_str(), name)?].stash.clone();
        Arc::make_mut(&mut filled.parts.get_mut(path).expect("binding").recipe[index]).stash = stash;
    }
    Ok(filled)
}
