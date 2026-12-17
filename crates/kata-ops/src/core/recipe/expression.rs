//! Editable, per-part expression profiles, kept as recipe steps. Native targets stay available when a mapping changes.
use std::collections::{BTreeMap, BTreeSet};

use kata_kernel::{
    curves::{Graph, Target},
    field::morph_target,
};
use kata_model::{Mesh, MorphBind, PartTree, SemanticPath, Step};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::append;
use super::replay::Ran;
use crate::{Edit, Error, Receipt, input, parse, part};

type Mixes = BTreeMap<String, kata_face::Expression>;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Profile {
    iterations: usize,
    #[serde(default)]
    controls: BTreeMap<String, Target>,
    #[serde(default)]
    mixes: Mixes,
}

fn saved(mesh: &Mesh) -> Option<&Value> {
    mesh.params(super::EXPRESSION_BIND)?.get("profile")
}

fn bake(mesh: &mut Mesh, profile: &Profile) -> Result<BTreeMap<String, f32>, Error> {
    let graph = Graph::new(mesh);
    let mut error = BTreeMap::new();
    for (name, control) in &profile.controls {
        if control.basis.keys().any(|k| {
            k.strip_prefix("expression.")
                .is_some_and(|other| profile.controls.contains_key(other))
        }) {
            return Err(input(format!(
                "{name}: give native basis targets, use mixes for authored controls"
            )));
        }
        let (deltas, residual) = graph.solve(mesh, control, profile.iterations)?;
        let key = format!("expression.{name}");
        let target = morph_target(mesh, deltas);
        if let Some((_, old)) = mesh.morphs.iter_mut().find(|(k, _)| k == &key) {
            *old = target;
        } else {
            mesh.morphs.push((key, target));
        }
        error.insert(name.clone(), residual);
    }
    Ok(error)
}

pub(crate) fn refresh_mesh(mesh: &mut Mesh) -> Result<(), Error> {
    if let Some(raw) = saved(mesh) {
        let profile = Profile::deserialize(raw).map_err(input)?;
        bake(mesh, &profile)?;
    }
    Ok(())
}

pub fn refresh(tree: &mut PartTree) -> Result<(), Error> {
    for mesh in tree.parts.values_mut() {
        refresh_mesh(mesh)?;
    }
    super::layer::refresh(tree)
}

pub fn bind(tree: &PartTree, path: &str, raw: Option<&Value>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let old = part(tree, path)?;
    if old.top().is_some_and(|s| s.op == super::LAYER_BIND) {
        return Err(input(format!(
            "use responses on the bound layer {path} or edit its driver"
        )));
    }
    let recipe = raw
        .or_else(|| saved(old))
        .ok_or_else(|| input(format!("give a profile for {path}")))?;
    let mut profile = Profile::deserialize(recipe).map_err(input)?;
    if raw.is_some()
        && let Some(previous) = saved(old)
    {
        let mut previous = Profile::deserialize(previous).map_err(input)?;
        previous.controls.append(&mut profile.controls);
        previous.mixes.append(&mut profile.mixes);
        profile.controls = previous.controls;
        profile.mixes = previous.mixes;
    }
    let mut value = tree.clone();
    let mesh = value.parts.get_mut(&key).expect("part exists");
    let residual = bake(mesh, &profile)?;
    if raw.is_some() {
        if old.top().is_some_and(|s| s.op == super::EXPRESSION_BIND) {
            mesh.recipe.pop();
        }
        append(mesh, super::EXPRESSION_BIND, json!({"profile":profile}));
    }
    for name in profile.controls.keys() {
        let binds = value.mapping.expressions.entry(name.clone()).or_default();
        let morph = format!("expression.{name}");
        let bind = MorphBind {
            part: key.clone(),
            morph,
            weight: 1.0,
        };
        let local = binds.iter().filter(|b| b.part == key);
        if !local.eq([&bind]) {
            binds.retain(|b| b.part != key);
            binds.push(bind);
        }
    }
    let mut pending = profile.mixes;
    let changed: BTreeSet<_> = profile.controls.keys().chain(pending.keys()).cloned().collect();
    while !pending.is_empty() {
        let name = pending
            .iter()
            .find(|(_, recipe)| !recipe.keys().any(|k| pending.contains_key(k)))
            .map(|(name, _)| name.clone())
            .ok_or_else(|| input(format!("cycle in expression mixes: {:?}", pending.keys())))?;
        let recipe = pending.remove(&name).expect("pending recipe");
        let pose = crate::expression_pose(&value, &name, &recipe)?;
        let resolved = kata_kernel::resolve(&pose, Some(&value.mapping)).map_err(input)?;
        value.mapping.expressions.insert(name, resolved.morphs);
    }
    super::layer::refresh(&mut value)?;
    let mut replaced = Vec::new();
    for name in changed {
        if let Some(old) = tree.mapping.expressions.get(&name) {
            let current = &value.mapping.expressions[&name];
            replaced.extend(
                old.iter()
                    .filter(|b| !current.iter().any(|now| now.part == b.part && now.morph == b.morph))
                    .cloned(),
            );
        }
    }
    let mut receipt = Receipt::new(super::EXPRESSION_BIND, tree, &value).with("residual_m", residual);
    if !replaced.is_empty() {
        receipt
            .losses
            .push(format!("replaced {} binds, original morphs retained", replaced.len()));
        receipt = receipt.with("replaced", replaced);
    }
    Ok(receipt.into_edit(value))
}

/// Solves an expression profile step again on the part as the tree holds it.
pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let profile = Profile::deserialize(&step.params["profile"]).map_err(input)?;
    let mut mesh = tree.parts[path].clone();
    bake(&mut mesh, &profile)?;
    Ok(mesh.into())
}
