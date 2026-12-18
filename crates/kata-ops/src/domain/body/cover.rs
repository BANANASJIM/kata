use crate::core::connections::{cover, paused};
use crate::receipt::{Readings, Status};
use crate::recipe::replay::{Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part, typed};
use kata_anatomy::cover::Settings;
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    crate::core::connections::COVER,
    concat!(
        "Bind a rest skin to outward-facing bone or muscle surfaces. Each point follows its original triangle on replay. ",
        "Inspect cover.bound, moved, peak_m and min_gap_m. Set details: true for per-point cover.samples with point_id, support, gap_m (nearest distance to that support, signed by winding on open surfaces), ",
        "fat_m (assigned coverage), fixed and miss_m (unrealized motion). Inspect conflicts and lost point IDs. ",
        "On replay paused lists held supports and paused_counts gives the number of captured points on each. ",
        "A pause on a missing support is excluded from lost. Check crossings and other supports separately.",
    ),
    &[
        CHARACTER,
        PATH,
        param(
            "settings",
            concat!(
                "{supports: distinct part paths, reach_m: positive search radius, optional point_ids: subset of character.part(path).point_ids}. ",
                "Bind the nearest eligible support once per skin. To change these three inputs call body_cover on the pre-bind character. ",
                "Editable settings: fat_m allocates part of the initial gap to fat without moving skin (default zero). ",
                "Revise fat_m to increase or decrease that allocation relative to its initial value. ",
                "Optional patches: {name: {point_id, fade_m: [inner,outer] surface distances, delta_m: positive thickens, negative thins}}. ",
                "Changes add. Fat clamps at zero. Optional fixed: skin point IDs to pin, smooth: displacement averaging passes (default zero).",
            ),
        )
        .of(Ty::Object("Cover"))
        .unit("m")
        .defaults(||crate::recipe::defaults::<Settings>(&json!({"supports":[],"reach_m":0}))),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe","<dependent layers>/*"],
)
.examples(&[
    "covered = kata.body_cover(ch, 'skin', {'supports': ['muscle'], 'reach_m': 0.03, 'fat_m': 0.004, 'patches': {'pad': {'point_id': int(ch.part('skin').point_ids[0]), 'fade_m': [0.01, 0.04], 'delta_m': 0.001}}})\nkata.revise(covered, 'skin', kata.recipe(covered,'skin')['steps'][-1]['step'], {'settings': {'patches': {'pad': {'delta_m': 0.002}}}})",
])
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name"]);

pub const REPLAY: Replay = Replay::new(SPEC.name, rebuild)
    .binds(bind)
    .unmeasured(|tree, path, step| solve(tree, path, step, false))
    .reads(|step| {
        step.params["settings"]["supports"]
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(|path| parse(path.as_str()?).ok())
            .filter(|path| step.stash["held"].get(path.as_str()).is_none())
            .collect()
    });

fn supports<'a>(tree: &'a PartTree, path: &SemanticPath, settings: &Settings) -> Result<Vec<&'a Mesh>, Error> {
    settings
        .supports
        .iter()
        .map(|name| {
            if parse(name)? == *path {
                return Err(input("select a cover support other than the skin"));
            }
            part(tree, name)
        })
        .collect()
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    solve(tree, path, step, true)
}

fn solve(tree: &PartTree, path: &SemanticPath, step: &Step, measure: bool) -> Result<Ran, Error> {
    if let Some(name) = step
        .params
        .as_object()
        .and_then(|params| params.keys().find(|key| *key != "settings"))
    {
        return Err(input(format!(
            "unknown body_cover parameter {name}; revise controls under settings"
        )));
    }
    let settings: Settings = typed("settings", &step.params["settings"])?;
    let mut mesh = tree.parts[path].clone();
    let binding: kata_anatomy::cover::Binding = typed("cover binding", &step.stash)?;
    let active = settings
        .supports
        .iter()
        .map(|name| {
            if binding.held.contains_key(name) {
                Ok(None)
            } else {
                part(tree, name).map(Some)
            }
        })
        .collect::<Result<Vec<_>, _>>()?;
    let (positions, mut notes) = settings
        .solve_active(&mesh, &active, &binding, measure)
        .map_err(input)?;
    if notes["moved"] != 0 {
        mesh.positions = positions.into();
        mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    }
    if !measure {
        return Ok(Ran {
            mesh,
            notes,
            params: None,
        });
    }
    let mut readings = Readings::default();
    let mut warnings = Vec::new();
    let conflicts = notes["conflicts"].as_array().expect("conflicting point IDs").len();
    readings.check(
        "cover conflicts",
        Status::tested(conflicts == 0),
        0,
        conflicts,
        "points",
    );
    readings.effect("minimum support gap", Value::Null, &notes["min_gap_m"], "m");
    let counts = cover::paused_counts(step);
    for (&name, &count) in &counts {
        let missing = !tree.parts.contains_key(&parse(name)?);
        warnings.push(paused::notice(path, name, count as u64, None, missing));
    }
    notes["paused_counts"] = json!(counts);
    if notes["bound"] == 0 && counts.is_empty() {
        warnings.push("No eligible cover points. Check selection, reach and winding.".to_owned());
    }
    if conflicts > 0 {
        warnings.push(format!(
            "{conflicts} cover conflicts. Inspect conflicts for lost anchors, fixed points or insufficient clearance."
        ));
    }
    notes["readings"] = json!(readings);
    notes["warnings"] = json!(warnings);
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

/// Each selected skin point captures its nearest support triangle on the skin and supports as the tree holds them.
fn bind(tree: &PartTree, key: &SemanticPath, step: &Step) -> Result<Value, Error> {
    let mesh = &tree.parts[key];
    let settings: Settings = typed("settings", &step.params["settings"])?;
    let mut binding = settings.bind(mesh, &supports(tree, key, &settings)?).map_err(input)?;
    let index = crate::core::connections::origin(&mesh.recipe, mesh.recipe.len());
    if index < mesh.recipe.len() {
        use crate::recipe::replay::{Replayed, rewind};
        let mut report = Replayed::default();
        let start = rewind(tree, key, index, &mut report)?;
        let placed = rewind(tree, key, index + 1, &mut report)?;
        binding.origin = Some(
            start
                .point_keys()
                .iter()
                .zip(start.positions.iter().zip(placed.positions.iter()))
                .filter(|(_, (a, b))| glam::Vec3::from(**a) != glam::Vec3::from(**b))
                .map(|(&id, (&a, &b))| (id, (glam::Vec3::from(b) - glam::Vec3::from(a)).to_array()))
                .collect(),
        );
    }
    Ok(json!(binding))
}

pub fn run_cover(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    if let Some((i, step)) = mesh.recipe.iter().enumerate().find(|(_, step)| step.op == SPEC.name) {
        return Err(input(format!(
            "{key} already has body_cover. Use revise on {} or call body_cover on the pre-bind character",
            step.name(i)
        )));
    }
    let raw: Value = args.json("settings")?;
    let mut step = Step::new(SPEC.name, json!({"settings":raw}));
    step.stash = bind(tree, &key, &step)?;
    crate::recipe::append_reported(tree, &key, SPEC.name, step, "cover")
}
