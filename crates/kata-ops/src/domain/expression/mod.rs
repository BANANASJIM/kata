//! Editable, per-part expression profiles, kept as recipe steps. Native targets stay available when a mapping changes.
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::curves::reversals;
use kata_model::{EDIT_TY, JSON_TY, OpSpec, PartTree, Ty, standard::standard};
use serde_json::{Value, json};

type Mixes = BTreeMap<String, kata_face::Expression>;

use crate::Error;
use crate::recipe::expression::bind;
use crate::spec::{CHARACTER, PATH, op, param};

pub const BIND: OpSpec = op(
    crate::recipe::EXPRESSION_BIND,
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
    &["<path>/morphs","<path>/recipe","mapping/expressions","<dependent layers>/*"],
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
        let Ok(frame) = crate::expression_pose(tree, &name, &weights).and_then(|pose| crate::pose(tree, &pose, None))
        else {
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
    replays: &[crate::recipe::replay::Replay::new(
        crate::recipe::EXPRESSION_BIND,
        crate::recipe::expression::run,
    )],
    ops: &[crate::Op::new(BIND, run_bind), crate::Op::new(CHECK, run_check)],
};
