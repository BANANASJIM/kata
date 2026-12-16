use crate::recipe::edit::rows_by_id;
use crate::recipe::replay::{self, Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, part, typed};
use kata_anatomy::muscle::{Binding, Shape};
use kata_model::{EDIT_TY, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "muscle_shape",
    "Shape one rest muscle. Each patch follows its named bone triangle and rotated local offset. \
     receipt.muscle gives per-end point_ids, center_m and offset_m (median, p95, max at binding), \
     width_axis, depth_axis, peak_move_m and signed volume_ratio (null on open meshes). \
     Inspect collisions separately. Bind once per muscle. Keep both selections fixed. To change only width, revise \
     the saved step with {'shape': {'width_scale': 1.1}}. Replay notes give the updated measurements.",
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
.examples(&["edited = kata.muscle_shape(ch, path, {'origin': {'bone': start, 'point_ids': start_ids}, 'insertion': {'bone': end, 'point_ids': end_ids}, 'width_axis': [1, 0, 0], 'width_scale': 1.1})"]);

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

pub fn run_muscle(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    if let Some((i, step)) = mesh.recipe.iter().enumerate().find(|(_, step)| step.op == SPEC.name) {
        return Err(input(format!(
            "{path} already has a muscle binding. Use kata.revise(character, '{path}', '{}', {{'shape': {{'width_scale': 1.1}}}}) or start from the character before binding to select new attachments.",
            step.name(i)
        )));
    }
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
    let (value, report) = replay::append_step(tree, &key, step)?;
    let steps = &value.parts[&key].recipe;
    let i = steps.len() - 1;
    let label = format!("{key}:{}", steps[i].name(i));
    let mut receipt = Receipt::new(SPEC.name, tree, &value).with("muscle", &report.notes[&label]);
    report.annotate(&mut receipt);
    Ok(Out::edit(receipt.into_edit(value)))
}
