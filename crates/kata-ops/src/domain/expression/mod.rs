//! Editable, per-part expression sources. Native targets stay available when a mapping changes.
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::{
    curves::{Graph, Target, reversals},
    field::morph_target,
};
use kata_model::{EDIT_TY, JSON_TY, Mesh, MorphBind, OpSpec, PartTree, Ty, standard::standard};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Edit, Error, Receipt, face, input, layer, modeling::stamp, parse, part};

pub const BIND: OpSpec = op(
    "expression_bind",
    "Bake a part's semantic expression profile to named morph targets. Keep original targets, replace the binding on \
     this part per authored control and flatten optional mixes. Param and deform edits solve the curves again",
    &[CHARACTER,PATH,param("profile",
        "JSON object (file in CLI) {iterations, controls: {expression: {curves: {chain: {toward, amount, nearest, offsets}}, \
         regions: {region: {move, scale}}, basis: {native morph: weight}, min_area_ratio, offsets}}, \
         mixes: {expression: {control: weight}}}. Curve offsets are \
         linearly interpolated by mark index, toward blends to another chain. Scale is additive about the region mean. \
         Control offsets are one per vertex. Basis starts from transported native targets. Nearest projects \
         onto the posed chain instead of matching indices. Optional min_area_ratio iteratively corrects signed \
         projected area along the blend from rest. Inspect reversed and residual_m for unresolved constraints. \
         Keys update the saved profile by name. None replays it")
         .of(Ty::Object("ExpressionProfile")).unit("move and offsets in m, scale and amount in ratios").optional()],
    &["<path>/morphs","<path>/source","mapping/expressions","<dependent layers>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["edit = kata.expression_bind(character, 'head.face', {'iterations': 12, 'controls': {'shut': {'curves': {'eye.L.upper': {'toward': 'eye.L.lower', 'amount': 1}}}}})"]);

pub const CHECK: OpSpec = op(
    "expression_check",
    "Audit the standard controls, compounds and additional mapped expressions. Report missing and stationary \
     controls, absent or unmoving ingredients in standard recipes, peak motion in meters per part and faces \
     with nonpositive projected area anywhere along the blend, as [face, weight at minimum]. Supply additional \
     combined expressions by name",
    &[
        CHARACTER,
        param(
            "expressions",
            "{name: {mapped expression or morph: weight}}, JSON file in CLI",
        )
        .of(Ty::Map(&Ty::Map(&Ty::Float)))
        .unit("expression or morph weight")
        .optional(),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

type Mixes = BTreeMap<String, face::Expression>;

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
    while op != BIND.name {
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
    layer::refresh(tree)
}

pub fn bind(tree: &PartTree, path: &str, raw: Option<&Value>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let old = part(tree, path)?;
    if old.source.as_ref().is_some_and(|s| s.op == layer::BIND.name) {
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
            if s.op == BIND.name {
                s.params["on"].clone()
            } else {
                json!(s)
            }
        });
        stamp(mesh, BIND.name, json!({"profile":profile,"on":on}));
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
        let pose = face::expression(&value, &name, &recipe)?;
        let resolved = kata_kernel::resolve(&pose, Some(&value.mapping)).map_err(input)?;
        value.mapping.expressions.insert(name, resolved.morphs);
    }
    layer::refresh(&mut value)?;
    let mut receipt = Receipt::new(BIND.name, tree, &value).with("residual_m", residual);
    if !replaced.is_empty() {
        receipt.losses.push(format!(
            "replaced {} binds on {path}, original morphs retained",
            replaced.len()
        ));
        receipt = receipt.with("replaced", replaced);
    }
    Ok(receipt.into_edit(value))
}

#[must_use]
pub fn check(tree: &PartTree, expressions: Option<Mixes>) -> Value {
    let library = &standard().expressions;
    let names = library
        .controls
        .values()
        .flatten()
        .chain(library.compounds.keys())
        .chain(tree.mapping.expressions.keys());
    let mut samples: Mixes = names
        .map(|name| (name.clone(), BTreeMap::from([(name.clone(), 1.)])))
        .collect();
    samples.extend(expressions.unwrap_or_default());
    let mut missing = BTreeSet::new();
    let mut stationary = Vec::new();
    let mut moved = BTreeMap::new();
    let mut turns = BTreeMap::new();
    for (name, weights) in samples {
        let Ok(frame) = face::expression(tree, &name, &weights).and_then(|pose| crate::pose(tree, &pose, None)) else {
            missing.insert(name);
            continue;
        };
        let mut parts = BTreeMap::new();
        let mut faces = BTreeMap::new();
        for (path, mesh) in &frame.parts {
            let before = &tree.parts[path].positions;
            if !std::sync::Arc::ptr_eq(before, &mesh.positions) {
                let peak = before
                    .iter()
                    .zip(mesh.positions.iter())
                    .map(|(&a, &b)| Vec3::from(a).distance(Vec3::from(b)))
                    .fold(0., f32::max);
                if peak > 0. {
                    parts.insert(path.clone(), peak);
                    let ids = reversals(&tree.parts[path], mesh);
                    if !ids.is_empty() {
                        faces.insert(path.clone(), ids);
                    }
                }
            }
        }
        if parts.is_empty() && !library.compounds.get(&name).is_some_and(BTreeMap::is_empty) {
            stationary.push(name.clone());
        }
        if !faces.is_empty() {
            turns.insert(name.clone(), faces);
        }
        moved.insert(name, parts);
    }
    let mut incomplete = BTreeMap::new();
    for (name, recipe) in &library.compounds {
        let absent: Vec<_> = recipe
            .keys()
            .filter(|k| {
                missing.contains(*k)
                    || stationary.contains(k)
                    || moved[*k]
                        .keys()
                        .any(|p| !moved.get(name).is_some_and(|parts| parts.contains_key(p)))
            })
            .collect();
        if !absent.is_empty() {
            incomplete.insert(name, absent);
        }
    }
    json!({"missing":missing,"stationary":stationary,"incomplete":incomplete,"moved_m":moved,"reversed":turns})
}

fn run_bind(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let profile: Option<Value> = args.json_opt("profile")?;
    bind(args.character("character")?, args.str("path")?, profile.as_ref()).map(crate::Out::edit)
}

fn run_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let report = check(args.character("character")?, args.json_opt("expressions")?);
    Ok(crate::Out::json(&report))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "expression",
    summary: "bake and audit semantic expression profiles as morph targets",
    ops: &[crate::Op::new(BIND, run_bind), crate::Op::new(CHECK, run_check)],
};
