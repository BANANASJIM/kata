//! An inherited morph plays with the expressions that play its support's morph, at the same weight.
//! Kata keeps the binds it added in step with the connections after every edit: it adds binds for
//! morphs a support gained, drops them when a connection stops inheriting, pauses or detaches, and
//! never touches binds the author made.
use super::{EDIT, binding, resolved, store, support};
use kata_model::{MorphBind, PartTree, SemanticPath};
use std::collections::BTreeSet;
use std::sync::Arc;

type Bind = (String, String);

/// Brings every part's generated expression binds in step. Returns the expressions that gained one.
pub fn reconcile(tree: &mut PartTree) -> Vec<String> {
    let paths: Vec<SemanticPath> = tree.parts.keys().cloned().collect();
    let mut added = Vec::new();
    for path in paths {
        let Some((index, step, _)) = binding(&tree.parts[&path]) else {
            continue;
        };
        if step.op != EDIT.name {
            continue;
        }
        let Ok(Some(mut saved)) = resolved(step) else { continue };
        let Ok(inherited) = saved.inherited(|s| support(tree, &path, s)) else {
            continue;
        };
        let driven = &tree.parts[&path];
        let here = &path;
        let expected: Vec<(String, MorphBind)> = inherited
            .iter()
            .filter(|(_, morph)| driven.morphs.iter().any(|(n, _)| n == morph))
            .flat_map(|(owner, morph)| {
                tree.mapping.expressions.iter().filter_map(move |(expression, binds)| {
                    let b = binds.iter().find(|b| b.part.as_str() == owner && b.morph == *morph)?;
                    Some((
                        expression.clone(),
                        MorphBind {
                            part: here.clone(),
                            ..b.clone()
                        },
                    ))
                })
            })
            .collect();
        let previous: BTreeSet<Bind> = saved.generated().iter().cloned().collect();
        let wanted: BTreeSet<Bind> = expected.iter().map(|(e, b)| (e.clone(), b.morph.clone())).collect();
        for (expression, morph) in previous.difference(&wanted) {
            if let Some(binds) = tree.mapping.expressions.get_mut(expression) {
                binds.retain(|b| !(b.part == path && b.morph == *morph));
            }
        }
        let mut owned = Vec::new();
        for (expression, bind) in expected {
            let key = (expression.clone(), bind.morph.clone());
            let binds = tree.mapping.expressions.entry(expression.clone()).or_default();
            match binds.iter_mut().find(|b| b.part == path && b.morph == bind.morph) {
                Some(existing) if previous.contains(&key) => existing.weight = bind.weight,
                Some(_) => continue,
                None => {
                    binds.push(bind);
                    added.push(expression);
                }
            }
            if !owned.contains(&key) {
                owned.push(key);
            }
        }
        if owned != saved.generated() {
            saved.set_generated(owned);
            let steps = &mut tree.parts.get_mut(&path).expect("part").recipe;
            store(Arc::make_mut(&mut steps[index]), &saved);
        }
    }
    added
}
