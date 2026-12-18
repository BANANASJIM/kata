use super::{bindings, connections};
use crate::receipt::Readings;
use crate::recipe::{
    append_reported,
    edit::rows_by_id,
    replay::{Ran, Replay},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part, typed};
use kata_anatomy::muscle::follow::{Link, Settings};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub const ATTACH: OpSpec = op(
    "muscle_attach",
    concat!(
        "Attach a rest muscle or tendon to one or more support surfaces. Each pin follows its captured triangle ",
        "with a rotated and scaled offset. Each shell fits local affine motion to its pins in rest space. ",
        "Overlapping shells sharing a captured triangle in one patch include each other's pins. ",
        "Shells without a patch stay in place. Inspect receipt.attachment and replay notes for bound point count, ",
        "patches with bind offset_m (median, p95, max), components, unbound_component_ids, moved and peak_move_m. ",
        "Apply once after optional muscle_profile. Check collisions separately.",
    ),
    &[
        CHARACTER,
        PATH,
        param(
            "settings",
            concat!(
                "patches is a nonempty list of {support: part path, point_ids: stable IDs on the driven muscle}. ",
                "Optional support_ids and bary list one oriented support triangle by stable point IDs and three ",
                "barycentric weights per driven ID. Omit both to bind nearest faces. To change patches use ",
                "connections and edit_connection. Optional fixed lists driven IDs to leave stationary. All selections must ",
                "be disjoint. To protect pins during local shape edits, also include the attached IDs in the ",
                "upstream muscle_profile fixed list.",
            ),
        )
        .of(Ty::Object("MuscleAttachments"))
        .defaults(|| crate::recipe::defaults::<Settings>(&json!({"patches": []}))),
    ],
    &[
        "{path}/positions",
        "{path}/normals",
        "{path}/recipe",
        "<dependent layers>/*",
    ],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["linked = kata.muscle_attach(ch, path, {'patches': [{'support': bone, 'point_ids': ids}]})"]);

pub const ATTACH_REPLAY: Replay = Replay {
    connections: Some(super::ADAPTER),
    ..Replay::new(ATTACH.name, rebuild).binds(bind).reads(|step| {
        if step.stash.is_object() {
            return connections::reads(step);
        }
        step.params["settings"]["patches"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|p| parse(p["support"].as_str()?).ok())
            .collect()
    })
};

fn supports<'a>(tree: &'a PartTree, path: &SemanticPath, settings: &Settings) -> Result<Vec<&'a Mesh>, Error> {
    settings
        .patches
        .iter()
        .map(|patch| {
            if parse(&patch.support)? == *path {
                return Err(input("a muscle cannot attach to itself"));
            }
            part(tree, &patch.support)
        })
        .collect()
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if let Some(name) = step
        .params
        .as_object()
        .and_then(|p| p.keys().find(|k| *k != "settings" && *k != "connections"))
    {
        return Err(input(format!(
            "unknown muscle_attach parameter {name}. Revise controls under settings"
        )));
    }
    let settings: Settings = typed("settings", &step.params["settings"])?;
    let source = &tree.parts[path];
    let rows = rows_by_id(source);
    let (mesh, mut notes) = if let Some(saved) = connections::resolved(step)? {
        bindings::attach(&saved, &settings, source, &rows, |s| {
            connections::support(tree, path, s)
        })
    } else {
        let links: Vec<Link> = typed("muscle attachment binding", &step.stash)?;
        settings.edit(source, &supports(tree, path, &settings)?, &links, &rows)
    }
    .map_err(input)?;
    let unbound = notes["unbound_component_ids"].as_array().expect("unbound shells").len();
    let mut readings = Readings::default();
    readings.effect("unbound muscle shells", Value::Null, unbound, "shells");
    readings.effect("peak attachment motion", Value::Null, &notes["peak_move_m"], "m");
    notes["readings"] = json!(readings);
    if unbound > 0 {
        notes["warnings"] = json!([format!("{unbound} unbound muscle shells. Check unbound_component_ids.")]);
    }
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

/// Each patch captures its support triangles on the muscle and supports as the tree holds them.
fn bind(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Value, Error> {
    let mesh = &tree.parts[path];
    let settings: Settings = typed("settings", &step.params["settings"])?;
    let links = settings
        .bind(mesh, &supports(tree, path, &settings)?, &rows_by_id(mesh))
        .map_err(input)?;
    Ok(json!(links))
}

pub fn run_attach(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    if let Some((_, step, _)) = connections::binding(mesh)
        && (step.op != connections::EDIT.name || step.params["connections"] != json!([]))
    {
        return Err(input(format!(
            "{path} already has {}. Use kata.connections to find ids and kata.edit_connection to edit one.",
            step.op
        )));
    }
    let raw: Value = args.json("settings")?;
    let mut step = Step::new(ATTACH.name, json!({"settings":raw}));
    step.stash = bind(tree, &key, &step)?;
    append_reported(tree, &key, ATTACH.name, step, "attachment")
}
