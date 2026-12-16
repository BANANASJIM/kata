use crate::recipe::edit::rows_by_id;
use crate::recipe::replay::{self, Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, part, typed};
use kata_anatomy::muscle::{Binding, Profile, Shape};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "muscle_shape",
    "Shape one rest muscle. Each patch follows its named bone triangle and rotated local offset. \
     receipt.muscle gives per-end point_ids, center_m and offset_m (median, p95, max at binding), \
     width_axis, depth_axis, peak_move_m and signed volume_ratio (null on open meshes). \
     Inspect collisions separately. Bind once per muscle. Keep both selections fixed. To change only width, revise \
     the saved step with {'shape': {'width_scale': scale}}. Replay notes give the updated measurements.",
    &[
        CHARACTER,
        PATH,
        param(
            "shape",
            "origin and insertion each give {bone: path, point_ids: [id, ...]}. Select disjoint patches \
             of at least two distinct stable muscle IDs from character.part(path).point_ids. \
             Convert selected rows with character.part(path).point_ids[rows].tolist(). \
             Use a mesh without morphs. Every component needs both ends and the muscle needs free interior vertices. \
             width_axis is a bind-space XYZ width direction projected perpendicular to the origin-to-insertion \
             axis. Depth runs along axis cross width. Optional width_scale and depth_scale are positive mid-belly \
             multipliers (both default 1). guide_m moves the middle by bind-space XYZ metres (default zero). \
             Influence tapers to zero at both patches using surface distances.",
        ).of(Ty::Object("MuscleShape")).defaults(Shape::defaults),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edited = kata.muscle_shape(ch, path, {'origin': {'bone': start, 'point_ids': start_ids}, 'insertion': {'bone': end, 'point_ids': end_ids}, 'width_axis': [1, 0, 0], 'width_scale': scale})"]);

pub const PROFILE: OpSpec = op(
    "muscle_profile",
    "Shape one rest mesh locally without attaching it to bones. Each connected shell tapers independently. \
     On a preset, find muscle_profile@1 with kata.recipe(character, path) and revise its step with \
     {'profile': {'width_scale': scale}}. Use dry_run='exact' to preview. receipt.profile and replay notes \
     give the resolved axes and controls, fixed IDs, movable and moved point counts, peak_move_m, components \
     and a representative ID per inactive shell. Inspect collisions separately.",
    &[
        CHARACTER,
        PATH,
        param(
            "profile",
            "Supply long_axis and width_axis as XYZ directions. Width projects perpendicular to the long axis. \
             Depth runs along long_axis cross width. Supply fixed as distinct stable IDs from \
             character.part(path).point_ids, or [] to protect only the ends. Each shell scales around its fitted \
             centre line, tapering to zero at the axial extremes and fixed points. Use a mesh without morphs \
             with at least one free interior point. Optional width_scale and depth_scale are positive midsection \
             multipliers (both default 1). guide_m moves the middle by XYZ metres (default zero)."
        ).of(Ty::Object("MuscleProfile")).defaults(Shape::defaults),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edited = kata.muscle_profile(ch, path, {'long_axis': [0, 1, 0], 'width_axis': [1, 0, 0], 'fixed': []})\nstep = kata.recipe(edited, path)['steps'][-1]['step']\nkata.revise(edited, path, step, {'profile': {'width_scale': scale}}, dry_run='exact')"]);

pub const PROFILE_REPLAY: Replay = Replay::new(PROFILE.name, rebuild_profile);

fn rebuild_profile(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if let Some(name) = step.params.as_object().and_then(|p| p.keys().find(|k| *k != "profile")) {
        return Err(input(format!(
            "unknown muscle_profile parameter {name}. Revise controls under profile"
        )));
    }
    let profile: Profile = typed("profile", &step.params["profile"])?;
    let source = &tree.parts[path];
    let (mesh, notes) = profile.edit(source, &rows_by_id(source)).map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

pub const REPLAY: Replay = Replay::new(SPEC.name, rebuild).reads(|step| {
    let mut paths = replay::named(step, "/shape/origin/bone");
    paths.extend(replay::named(step, "/shape/insertion/bone"));
    paths
});

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if let Some(name) = step.params.as_object().and_then(|p| p.keys().find(|k| *k != "shape")) {
        return Err(input(format!(
            "unknown muscle_shape parameter {name}; revise controls under shape"
        )));
    }
    let shape: Shape = typed("shape", &step.params["shape"])?;
    let bindings = typed("muscle bindings", &step.stash)?;
    let bones = [part(tree, &shape.origin.bone)?, part(tree, &shape.insertion.bone)?];
    let (mesh, notes) = shape
        .edit(&tree.parts[path], bones, &bindings, &rows_by_id(&tree.parts[path]))
        .map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

fn unshaped<'a>(tree: &'a PartTree, path: &str) -> Result<&'a Mesh, Error> {
    let mesh = part(tree, path)?;
    for (i, step) in mesh.recipe.iter().enumerate() {
        let name = if step.op == SPEC.name {
            "shape"
        } else if step.op == PROFILE.name {
            "profile"
        } else {
            continue;
        };
        return Err(input(format!(
            "{path} already has {}. Read the current {name} in kata.recipe(character, '{path}'). \
             Use kata.revise(character, '{path}', '{}', {{'{name}': {{'width_scale': scale}}}}, dry_run='exact') \
             with your own scale. Check crossings after applying it. To switch methods start from the character before binding or profiling.",
            step.op,
            step.name(i)
        )));
    }
    Ok(mesh)
}

pub fn run_profile(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    unshaped(tree, path)?;
    let profile: Value = args.json("profile")?;
    let step = Step::new(PROFILE.name, json!({"profile":profile}));
    append(tree, &parse(path)?, step)
}

pub fn run_muscle(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let mesh = unshaped(tree, path)?;
    let raw: Value = args.json("shape")?;
    let shape: Shape = typed("shape", &raw)?;
    let mut bindings = Vec::new();
    let rows = rows_by_id(mesh);
    for region in [&shape.origin, &shape.insertion] {
        if parse(&region.bone)? == key {
            return Err(input("a muscle cannot attach to itself"));
        }
        bindings.push(Binding::capture(mesh, part(tree, &region.bone)?, region, &rows).map_err(input)?);
    }
    let mut step = Step::new(SPEC.name, json!({"shape":raw}));
    step.stash = json!(bindings);
    append(tree, &key, step)
}

fn append(tree: &PartTree, key: &SemanticPath, step: Step) -> Result<Out, Error> {
    let (name, field) = if step.op == SPEC.name {
        (SPEC.name, "muscle")
    } else {
        (PROFILE.name, "profile")
    };
    let (value, report) = replay::append_step(tree, key, step)?;
    let steps = &value.parts[key].recipe;
    let i = steps.len() - 1;
    let label = format!("{key}:{}", steps[i].name(i));
    let mut receipt = Receipt::new(name, tree, &value).with(field, &report.notes[&label]);
    report.annotate(&mut receipt);
    Ok(Out::edit(receipt.into_edit(value)))
}
