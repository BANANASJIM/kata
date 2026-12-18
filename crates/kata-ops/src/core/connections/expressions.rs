//! An inherited morph plays with the expressions that play its support's morph, at the same weight.
//! Kata keeps the binds it added in step with the connections after every edit: it adds binds for
//! morphs a support gained, drops them when a connection stops inheriting, pauses or detaches, and
//! never touches binds the author made.
use super::{EDIT, binding, resolved, store, support};
use kata_model::{MorphBind, PartTree, SemanticPath};
use std::collections::BTreeSet;
use std::sync::Arc;

type Bind = (String, String);

/// Brings every part's generated expression binds in step. A part that inherits from a part
/// that itself inherits needs that part's binds first, so passes repeat until nothing changes.
/// Returns the expressions that gained a bind.
pub fn reconcile(tree: &mut PartTree) -> Vec<String> {
    let mut added = Vec::new();
    for _ in 0..=tree.parts.len() {
        let before = tree.mapping.expressions.clone();
        added.extend(pass(tree));
        if tree.mapping.expressions == before {
            break;
        }
    }
    added.sort();
    added.dedup();
    added
}

/// The morph names of `path`, and those of them a connection inherits.
fn morph_names(tree: &PartTree, path: &SemanticPath) -> (BTreeSet<String>, BTreeSet<String>) {
    let Some(mesh) = tree.parts.get(path) else {
        return Default::default();
    };
    let inherited = binding(mesh)
        .filter(|(_, step, _)| step.op == EDIT.name)
        .and_then(|(_, step, _)| resolved(step).ok().flatten())
        .and_then(|saved| saved.inherited(|s| support(tree, path, s)).ok())
        .into_iter()
        .flatten()
        .map(|(_, morph)| morph)
        .collect();
    (mesh.morphs.iter().map(|(name, _)| name.clone()).collect(), inherited)
}

/// After an op, the expressions of each part with a caller's step follow its morphs from the character the op
/// was given to the one it returns: a binding whose morph the finished part lacks goes, and a new morph that
/// nothing binds binds to the like-named expression. A name that comes or goes through a connection is the connection's to
/// bind, so turning inheritance on or off leaves a morph of the same name, its custom bindings and explicit
/// unbinds as they were. Running it again changes nothing. Returns whether the mapping changed.
pub fn follow_morphs(before: &PartTree, after: &mut PartTree) -> bool {
    let paths: Vec<SemanticPath> = after
        .parts
        .iter()
        .filter(|(_, mesh)| mesh.recipe.iter().any(|s| s.op == crate::recipe::FREEFORM))
        .map(|(path, _)| path.clone())
        .collect();
    let was_mapping = after.mapping.expressions.clone();
    for path in paths {
        let (now, inherited_now) = morph_names(after, &path);
        let (was, inherited_was) = morph_names(before, &path);
        let new: Vec<&String> = now
            .difference(&was)
            .filter(|m| !inherited_now.contains(*m) && !inherited_was.contains(*m))
            .collect();
        // A binding whose morph the finished part no longer has plays nothing: it goes.
        let expressions = &mut after.mapping.expressions;
        expressions.retain(|_, binds| {
            let empty = binds.is_empty();
            binds.retain(|b| b.part != path || now.contains(&b.morph));
            empty || !binds.is_empty()
        });
        for name in new {
            let bound = expressions
                .values()
                .flatten()
                .any(|b| b.part == path && b.morph == *name);
            if !bound {
                expressions.entry(name.clone()).or_default().push(MorphBind {
                    part: path.clone(),
                    morph: name.clone(),
                    weight: 1.0,
                });
            }
        }
    }
    after.mapping.expressions != was_mapping
}

/// Every part that inherits one morph name from two supports that different expressions play.
/// The two would merge into one morph on that part and play together.
pub fn conflicts(tree: &PartTree) -> BTreeSet<Clash> {
    tree.parts.keys().flat_map(|path| clashes(tree, path)).collect()
}

/// One clash: the driven part, the morph name and the two supports, in order.
#[derive(Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct Clash {
    pub path: SemanticPath,
    pub morph: String,
    pub supports: (String, String),
}

impl std::fmt::Display for Clash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let Self {
            path,
            morph,
            supports: (a, b),
        } = self;
        write!(
            f,
            "{path} would inherit morph {morph} from both {a} and {b}, which different expressions play. \
             Inherit it from one support, or rename one of the morphs"
        )
    }
}

fn clashes(tree: &PartTree, path: &SemanticPath) -> Vec<Clash> {
    let Some((_, step, _)) = tree.parts.get(path).and_then(binding) else {
        return Vec::new();
    };
    let Ok(Some(saved)) = resolved(step) else {
        return Vec::new();
    };
    let Ok(inherited) = saved.inherited(|s| support(tree, path, s)) else {
        return Vec::new();
    };
    let plays = |owner: &str, morph: &str| -> BTreeSet<(String, String)> {
        tree.mapping
            .expressions
            .iter()
            .flat_map(|(e, binds)| {
                binds
                    .iter()
                    .filter(|b| b.part.as_str() == owner && b.morph == morph)
                    .map(move |b| (e.clone(), b.weight.to_string()))
            })
            .collect()
    };
    let mut found = Vec::new();
    for (i, (owner, morph)) in inherited.iter().enumerate() {
        for (other, same) in &inherited[i + 1..] {
            if same == morph && other != owner && plays(owner, morph) != plays(other, morph) {
                let supports = if owner < other {
                    (owner.clone(), other.clone())
                } else {
                    (other.clone(), owner.clone())
                };
                found.push(Clash {
                    path: path.clone(),
                    morph: morph.clone(),
                    supports,
                });
            }
        }
    }
    found
}

fn pass(tree: &mut PartTree) -> Vec<String> {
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
