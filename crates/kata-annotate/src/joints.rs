use std::collections::BTreeMap;

use kata_model::source::SourceMap;
use kata_model::standard::Standard;
use kata_model::{PartTree, Skeleton};

use crate::names::{Matcher, leaf};
use crate::report::{Item, Status};

pub struct Joints {
    pub bones: BTreeMap<String, String>,
    pub items: Vec<Item>,
    pub secondary: BTreeMap<String, usize>,
    pub classes: Vec<Option<String>>,
    pub standard: Vec<Option<String>>,
}

fn mapped_above<'a>(standard: &'a Standard, bones: &BTreeMap<String, usize>, name: &str) -> Option<(&'a str, usize)> {
    let mut parent = standard.joint(name)?.parent.as_deref();
    while let Some(up) = parent {
        if let Some(&at) = bones.get(up) {
            return Some((up, at));
        }
        parent = standard.joint(up)?.parent.as_deref();
    }
    None
}

fn weighted(tree: &PartTree, count: usize) -> Vec<bool> {
    let mut out = vec![false; count];
    for mesh in tree.parts.values() {
        let (Some(joints), Some(weights)) = (&mesh.joints, &mesh.weights) else {
            continue;
        };
        for (&id, &weight) in joints.values.iter().zip(weights.values.iter()) {
            if weight > 0.
                && let Some(used) = out.get_mut(usize::from(id))
            {
                *used = true;
            }
        }
    }
    out
}

fn infer(
    skeleton: &Skeleton,
    matcher: &Matcher,
    standard: &Standard,
    seed: &BTreeMap<String, usize>,
    skin: &[bool],
) -> BTreeMap<String, (usize, String)> {
    let pivots = kata_kernel::joint_positions(skeleton);
    let forms: Vec<Vec<String>> = skeleton.names.iter().map(|name| matcher.forms(name)).collect();
    let mut found: BTreeMap<String, (usize, String)> = BTreeMap::new();
    let mut at = seed.clone();
    for joint in &standard.skeleton.joints {
        if at.contains_key(&joint.name) {
            continue;
        }
        let above = mapped_above(standard, &at, &joint.name);
        let fits = |candidate: usize| {
            !at.values().any(|&taken| taken == candidate)
                && above.is_none_or(|(_, parent)| skeleton.ancestors(candidate).any(|up| up == parent))
        };
        let find = |at_pivot: Option<usize>| {
            matcher.aliases(&joint.name).iter().find_map(|alias| {
                (0..2).find_map(|pass| {
                    (0..skeleton.names.len())
                        .find(|&candidate| {
                            forms[candidate].get(pass).is_some_and(|form| alias.is_match(form))
                                && fits(candidate)
                                && at_pivot.is_none_or(|at| {
                                    skin[candidate]
                                        && pivots[at] == pivots[candidate]
                                        && !skeleton.ancestors(candidate).any(|j| j == at)
                                        && !skeleton.ancestors(at).any(|j| j == candidate)
                                })
                        })
                        .map(|candidate| (candidate, alias.as_str().to_owned()))
                })
            })
        };
        if let Some((mut candidate, mut alias)) = find(None) {
            // A parallel control chain can share every pivot with the chain that carries the mesh.
            if skin.get(candidate) == Some(&false)
                && let Some((other, rule)) = find(Some(candidate))
            {
                candidate = other;
                alias = format!("{rule} with skin influence at the same pivot");
            }
            at.insert(joint.name.clone(), candidate);
            found.insert(joint.name.clone(), (candidate, alias));
        }
    }
    found
}

pub fn map(skeleton: &Skeleton, tree: &PartTree, matcher: &Matcher, map: &SourceMap, standard: &Standard) -> Joints {
    let mut bones: BTreeMap<String, String> = tree
        .mapping
        .bones
        .iter()
        .filter(|(_, joint)| skeleton.index(joint).is_some())
        .map(|(name, joint)| (name.clone(), joint.clone()))
        .collect();
    let seed = seed(skeleton, &bones);
    let inferred = infer(
        skeleton,
        matcher,
        standard,
        &seed,
        &weighted(tree, skeleton.names.len()),
    );
    let mut items = Vec::new();
    for joint in &standard.skeleton.joints {
        let name = &joint.name;
        if let Some(target) = bones.get(name) {
            items.push(Item::new(name, Status::Authored, 1.0, "given by the character's mapping").value(target));
            continue;
        }
        let taken = |candidate: usize| bones.values().any(|joint| *joint == skeleton.names[candidate]);
        match inferred.get(name) {
            Some((candidate, alias)) if !taken(*candidate) => {
                let target = skeleton.names[*candidate].clone();
                items.push(
                    Item::new(
                        name,
                        Status::Inferred,
                        1.0,
                        format!("{} source name matches {alias}", matcher.name),
                    )
                    .value(&target),
                );
                bones.insert(name.clone(), target);
            }
            _ => items.push(Item::new(name, Status::Missing, 0.0, "no joint matches its names")),
        }
    }
    let secondary = place_secondary(skeleton, matcher, map, standard, &mut bones);
    let by_joint: BTreeMap<&str, &str> = bones
        .iter()
        .map(|(name, joint)| (joint.as_str(), name.as_str()))
        .collect();
    let names: Vec<Option<String>> = skeleton
        .names
        .iter()
        .map(|joint| by_joint.get(joint.as_str()).map(|name| (*name).to_owned()))
        .collect();
    let classes = classes(skeleton, &names, standard);
    Joints {
        bones,
        items,
        secondary,
        classes,
        standard: names,
    }
}

fn place_secondary(
    skeleton: &Skeleton,
    matcher: &Matcher,
    map: &SourceMap,
    standard: &Standard,
    bones: &mut BTreeMap<String, String>,
) -> BTreeMap<String, usize> {
    let under = |joint: usize, name: &str| {
        bones
            .get(name)
            .and_then(|target| skeleton.index(target))
            .is_some_and(|target| skeleton.ancestors(joint).any(|up| up == target))
    };
    let placed: Vec<(String, String)> = skeleton
        .names
        .iter()
        .enumerate()
        .filter(|(_, joint)| !bones.values().any(|known| known == *joint))
        .map(|(at, joint)| {
            let tokens = matcher.tokens(joint);
            let space = map
                .secondary
                .iter()
                .filter(|rule| rule.under.as_deref().is_none_or(|name| under(at, name)))
                .find(|rule| rule.tokens.iter().any(|token| tokens.contains(token)))
                .map_or(&standard.skeleton.unmapped, |rule| &rule.namespace);
            (joint.clone(), space.clone())
        })
        .collect();
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for (joint, space) in placed {
        let key = leaf(&joint, bones, &space);
        *counts.entry(space).or_default() += 1;
        bones.insert(key, joint);
    }
    counts
}

fn classes(skeleton: &Skeleton, names: &[Option<String>], standard: &Standard) -> Vec<Option<String>> {
    let own = |joint: usize| -> Option<String> {
        let name = names[joint].as_deref()?;
        standard.joint(name).map_or_else(
            || standard.namespace(name).and_then(|space| space.class.clone()),
            |joint| Some(joint.class.clone()),
        )
    };
    (0..skeleton.names.len())
        .map(|joint| own(joint).or_else(|| skeleton.ancestors(joint).find_map(own)))
        .collect()
}

pub fn seed(skeleton: &Skeleton, bones: &BTreeMap<String, String>) -> BTreeMap<String, usize> {
    bones
        .iter()
        .filter_map(|(name, joint)| Some((name.clone(), skeleton.index(joint)?)))
        .collect()
}

pub fn score(skeleton: &Skeleton, matcher: &Matcher, standard: &Standard) -> usize {
    infer(skeleton, matcher, standard, &BTreeMap::new(), &[]).len()
}
