//! A part recipe can repeat one mesh write, but cannot transact other meshes or joints.
use std::collections::BTreeMap;
use std::sync::Arc;

use kata_model::{Mapping, PartTree, SemanticPath, Step};
use serde::Deserialize;
use serde_json::{Value, json};

use super::{ControlSet, Displacements, FieldSpec, Request, Transport, apply, control_set};
use crate::recipe::replay::{Ran, Replay, retention};
use crate::recipe::{DEFORM, edit, expression, fields, layer};
use crate::{Error, input, typed};

pub const REPLAY: Replay = Replay {
    // Version 4 moves a soft part's rest shape with the surface.
    version: 4,
    revised: Some(super::group::revised),
    ..Replay::new(DEFORM, run).reads(reads).reshapes_rest()
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Inputs {
    field: Option<FieldSpec>,
    controls: Option<BTreeMap<String, f64>>,
    control_set: Option<ControlSet>,
    displacements: Option<Displacements>,
    transport: Option<Transport>,
    mapping: Option<Mapping>,
}

pub(super) fn params(request: &Request, set: &ControlSet, local: Option<&SemanticPath>) -> Value {
    let mut args = json!({
        "field": request.field, "controls": request.controls,
        "control_set": (!set.bundled).then_some(set), "mapping": request.mapping,
        "transport": request.transport,
    });
    // The receipt retains the whole transaction. Repeating every array on each
    // blocked part would make multi-bone edits quadratic in the number of bones.
    args["displacements"] = match (local, request.displacements) {
        (Some(path), Some(arrays)) => arrays
            .get(path.as_str())
            .map_or(Value::Null, |rows| json!({(path.as_str()): rows})),
        _ => json!(request.displacements),
    };
    args
}

pub(super) fn annotate(
    receipt: &mut crate::Receipt,
    request: &Request,
    set: &ControlSet,
    blocked: BTreeMap<String, String>,
) {
    receipt.repeat_with(params(request, set, None));
    if let Some((first, _)) = blocked.first_key_value() {
        receipt.warnings.push(format!(
            "Deform applied. Steps that cannot be revised later: {} (first: {first}). See scope.blocked for reasons.",
            blocked.len()
        ));
        receipt.extras.insert("blocked".into(), json!(blocked));
        receipt.scope.blocked = blocked;
        receipt.next = receipt.repeat.clone();
        receipt.next["on"] = json!("pre-deform character");
    }
}

fn reads(step: &Step) -> Vec<SemanticPath> {
    let mut paths = Vec::new();
    if step.stash.get("transform").is_some() {
        // Group anchors read an earlier state, not the support's final output.
        return paths;
    }
    if let Ok(field) = FieldSpec::deserialize(&step.params["field"]) {
        for term in field.terms {
            term.collect_parts(&mut paths);
        }
        for group in field.rigid.into_iter().flatten() {
            paths.extend(group.parts);
        }
    }
    if let Some(values) = step.params["controls"].as_object()
        && let Ok(custom) = Option::<ControlSet>::deserialize(&step.params["control_set"])
        && let Ok(set) = control_set(custom)
    {
        for control in values.keys().filter_map(|name| set.controls.get(name)) {
            for term in &control.terms {
                term.collect_parts(&mut paths);
            }
        }
    }
    paths.retain(|path| path.as_str() != step.stash["part"]);
    paths
}

fn affected(tree: &PartTree, edited: &PartTree) -> Vec<SemanticPath> {
    edited
        .parts
        .iter()
        .filter_map(|(path, mesh)| {
            let old = &tree.parts[path];
            (layer::active(mesh).is_none() && (mesh.positions != old.positions || mesh.morphs != old.morphs))
                .then(|| path.clone())
        })
        .collect()
}

fn coupled(tree: &PartTree, edited: &PartTree, paths: &[SemanticPath], request: &Request) -> Option<&'static str> {
    if tree.skeleton.as_ref().map(|s| &s.translations) != edited.skeleton.as_ref().map(|s| &s.translations) {
        Some("the skeleton")
    } else if paths.len() > 1 || request.displacements.is_some_and(|arrays| arrays.len() > 1) {
        Some("multiple parts")
    } else {
        None
    }
}

#[must_use]
pub fn recover(step: &Step) -> String {
    let scope = step.stash["blocked"].as_str().unwrap_or_default();
    let state = retention(step);
    format!(
        "deform {state}: a single-part recipe cannot update {scope}. Run kata.deform(original, **inputs) on the pre-deform character with the original field, controls and any displacement arrays."
    )
}

pub(super) fn stamp(
    tree: &PartTree,
    edited: &mut PartTree,
    request: &Request,
    set: &ControlSet,
    order: u64,
) -> Result<BTreeMap<String, String>, Error> {
    let paths = affected(tree, edited);
    let scope = coupled(tree, edited, &paths, request);
    let mut blocked = BTreeMap::new();
    if paths.is_empty() && scope.is_some() {
        blocked.insert(
            "skeleton:deform".into(),
            "No mesh step can replay a skeleton-only change. Run kata.deform again on the pre-deform character.".into(),
        );
    }
    for (index, path) in paths.into_iter().enumerate() {
        let before = &tree.parts[&path];
        let mut step = Step::new(DEFORM, params(request, set, scope.map(|_| &path)));
        step.version = REPLAY.version;
        if index == 0 && scope.is_some() && tree.skeleton != edited.skeleton {
            crate::recipe::replay::articulation::motion::remember(&mut step, tree, edited);
        }
        let mesh = edited.parts.get_mut(&path).expect("affected mesh");
        mesh.recipe.clone_from(&before.recipe);
        edit::checkpoint(&mut mesh.recipe, before);
        if let Some(scope) = scope {
            // Install all retained outputs before any follower can read them.
            step.order = Some(order);
            step.stash["blocked"] = json!(scope);
            step.output = Some(Arc::new(mesh.bare()));
        } else {
            step.stash = json!({"topology": fields::topology(before), "part": path});
            if request.field.is_some() || request.displacements.is_some() {
                step.order = Some(order);
                if request.field.is_some() {
                    crate::recipe::replay::timeline::resolve(tree, &mut step)?;
                }
            }
        }
        edit::push(&mut mesh.recipe, step, before.bare());
        if scope.is_some() {
            let step = mesh.top().expect("stamped deform");
            blocked.insert(format!("{path}:{}", step.name(mesh.recipe.len() - 1)), recover(step));
        }
    }
    Ok(blocked)
}

fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if step.stash.get("transform").is_some() {
        return super::group::run(tree, path, step);
    }
    let mut args: Inputs = typed("deform", &step.params)?;
    if let Some(raw) = step.stash.get("resolved") {
        args.field = Some(typed("field", raw)?);
    }
    let request = Request {
        field: args.field.as_ref(),
        controls: args.controls.as_ref(),
        mapping: args.mapping.as_ref(),
        displacements: args.displacements.as_ref(),
        transport: args.transport,
    };
    let mesh = &tree.parts[path];
    if let Some(arrays) = &args.displacements {
        if arrays.keys().any(|key| key != path.as_str()) {
            return Err(input(format!(
                "displacements must address {path} alone. Run kata.deform on the pre-deform character to change other parts."
            )));
        }
        if step.stash["topology"] != fields::topology(mesh) {
            let mut ran = Ran::from(mesh.clone());
            ran.notes = json!({"blocked":"Displacement topology changed. Restore the previous sampling or remove displacements with revise(..., {'displacements': None}) and use kata.deform with rows for the new mesh."});
            return Ok(ran);
        }
    }
    let mut result = apply(tree, tree, &request, &control_set(args.control_set)?, None)?;
    let paths = affected(tree, &result.value);
    if coupled(tree, &result.value, &paths, &request).is_some() || paths.iter().any(|p| p != path) {
        return Err(input(format!(
            "deform on {path} would also write other parts or joints. Run kata.deform on the pre-deform character to apply all changes together."
        )));
    }
    // The replay warns about unsure rows from the step's notes.
    result
        .receipt
        .warnings
        .retain(|w| !w.ends_with(crate::core::rest::UNSURE));
    let mut ran = Ran::from(result.value.parts.remove(path).expect("deformed mesh"));
    expression::refresh_mesh(&mut ran.mesh)?;
    ran.notes = result.receipt.replay_notes(json!({
        "folds": result.receipt.extras["folds"],
        "transport": result.receipt.extras.get("transport"),
    }));
    // The write turned the rest shape back already, so the replay loop cannot see it.
    if result.receipt.extras.contains_key("rest_turned_from_pose") {
        ran.notes["rest_turned_from_pose"] = json!(true);
    }
    if let Some(rows) = result
        .receipt
        .extras
        .get("rest_unsure_rows")
        .and_then(|r| r.get(path.as_str()))
    {
        ran.notes["rest_unsure_rows"] = rows.clone();
    }
    Ok(ran)
}
