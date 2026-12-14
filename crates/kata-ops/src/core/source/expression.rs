//! Editable, per-part expression sources. Native targets stay available when a mapping changes.
use std::collections::BTreeMap;

use kata_kernel::{
    curves::{Graph, Target},
    field::morph_target,
};
use kata_model::{Mesh, MorphBind, PartTree};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::stamp;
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
    let source = mesh.source.as_ref()?;
    let mut op = source.op.as_str();
    let mut params = &source.params;
    while op != super::EXPRESSION_BIND {
        let on = params.get("on")?;
        op = on.get("op")?.as_str()?;
        params = on.get("params")?;
    }
    params.get("profile")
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

pub fn refresh(tree: &mut PartTree) -> Result<(), Error> {
    for mesh in tree.parts.values_mut() {
        if let Some(raw) = saved(mesh) {
            let profile = Profile::deserialize(raw).map_err(input)?;
            bake(mesh, &profile)?;
        }
    }
    super::layer::refresh(tree)
}

pub fn bind(tree: &PartTree, path: &str, raw: Option<&Value>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let old = part(tree, path)?;
    if old.source.as_ref().is_some_and(|s| s.op == super::LAYER_BIND) {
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
        let on = old.source.as_ref().map(|s| {
            if s.op == super::EXPRESSION_BIND {
                s.params["on"].clone()
            } else {
                json!(s)
            }
        });
        stamp(mesh, super::EXPRESSION_BIND, json!({"profile":profile,"on":on}));
    }
    let mut replaced = Vec::new();
    for name in profile.controls.keys() {
        let binds = value.mapping.expressions.entry(name.clone()).or_default();
        let morph = format!("expression.{name}");
        let bind = MorphBind {
            part: key.clone(),
            morph,
            weight: 1.0,
        };
        let local = binds.iter().filter(|b| b.part == key);
        if !local.clone().eq([&bind]) {
            replaced.extend(local.cloned());
            binds.retain(|b| b.part != key);
            binds.push(bind);
        }
    }
    let mut pending = profile.mixes;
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
    let mut receipt = Receipt::new(super::EXPRESSION_BIND, tree, &value).with("residual_m", residual);
    if !replaced.is_empty() {
        receipt.losses.push(format!(
            "replaced {} binds on {path}, original morphs retained",
            replaced.len()
        ));
        receipt = receipt.with("replaced", replaced);
    }
    Ok(receipt.into_edit(value))
}
