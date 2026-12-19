mod attach;
use crate::core::connections;
use crate::recipe::edit::rows_by_id;
use crate::recipe::replay::{Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part, typed};
pub use attach::{ATTACH, ATTACH_REPLAY, run_attach};
use kata_anatomy::muscle::connections as bindings;
use kata_anatomy::muscle::{Binding, Profile, Shape};
use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

macro_rules! with_sections {
    ($base:literal) => {
        concat!($base, " Optional sections is an ordered list of {at, width_scale, depth_scale, roll_deg, guide_m}. ",
            "Give strictly increasing at fractions inside (0, 1). ",
            "Only at is required. Scale the existing section (positive multipliers, default 1), then rotate ",
            "width toward depth in degrees and shift in model-space metres (defaults zero). Smooth interpolation ",
            "through neutral ends. Use an empty list to clear. Attach intermediate points separately with edit_connection.")
    };
}

pub const SPEC: OpSpec = op(
    "muscle_shape",
    "Shape one rest muscle. Each patch follows its named bone triangle and rotated local offset. \
     receipt.muscle gives per-end point_ids, center_m and offset_m (median, p95, max at binding), \
     width_axis, depth_axis, peak_move_m and signed volume_ratio (null on open meshes). \
     Inspect collisions separately. Bind once. Use connections and edit_connection to change links. To change only width, revise \
     the saved step with {'shape': {'width_scale': scale}}. Replay notes give the updated measurements.",
    &[
        CHARACTER,
        PATH,
        param(
            "shape",
            with_sections!("origin and insertion each give {bone: path, point_ids: [id, ...]}. Select disjoint patches \
             of at least two distinct stable muscle IDs from character.part(path).point_ids. \
             Convert selected rows with character.part(path).point_ids[rows].tolist(). \
             Use a mesh without morphs. Every component needs both ends and the muscle needs free interior vertices. \
             width_axis is a bind-space XYZ width direction projected perpendicular to the origin-to-insertion \
             axis. Depth runs along axis cross width. Optional width_scale and depth_scale are positive mid-belly \
             multipliers (both default 1). guide_m moves the middle by bind-space XYZ metres (default zero). \
             Influence tapers to zero at both patches. For sections, at is surface distance from origin \
             divided by the sum of surface distances to origin and insertion."),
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
     On a preset, find muscle_profile@2 with kata.recipe(character, path) and revise its step with \
     {'profile': {'width_scale': scale}}. Use dry_run='exact' to preview. receipt.profile and replay notes \
     give the resolved axes and controls, fixed IDs, movable and moved point counts, peak_move_m, components \
     and a representative ID per inactive shell. Inspect collisions separately.",
    &[
        CHARACTER,
        PATH,
        param(
            "profile",
            with_sections!("Supply long_axis and width_axis as XYZ directions. Width projects perpendicular to the long axis. \
             Depth runs along long_axis cross width. Supply fixed as distinct stable IDs from \
             character.part(path).point_ids, or [] to protect only the ends. Each shell scales around its fitted \
             centre line, tapering to zero at axial extremes and spatially around fixed points. Use a mesh without morphs \
             with at least one free interior point. Optional width_scale and depth_scale are positive midsection \
             multipliers of local offsets, not overall extents (both default 1). guide_m moves the middle by XYZ metres (default zero). \
             For sections, at goes from the lowest to the highest projection on long_axis within each shell.")
        ).of(Ty::Object("MuscleProfile")).defaults(Shape::defaults),
        crate::core::rest::KEEP,
    ],
    &["{path}/positions", "{path}/normals", "{path}/attributes/soft_rest_m", "{path}/recipe", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edited = kata.muscle_profile(ch, path, {'long_axis': [0, 1, 0], 'width_axis': [1, 0, 0], 'fixed': []})\nstep = kata.recipe(edited, path)['steps'][-1]['step']\nkata.revise(edited, path, step, {'profile': {'width_scale': scale}}, dry_run='exact')"]);

/// Version 2 moves a soft part's rest shape with the profile.
const PROFILE_VERSION: u32 = 2;

pub const PROFILE_REPLAY: Replay = Replay {
    version: PROFILE_VERSION,
    ..Replay::new(PROFILE.name, rebuild_profile)
}
.keeps(solvable)
.reshapes_rest();

// Continuous controls of the profile: its scales, roll angles and guide offsets.
fn solvable(pointer: &str) -> bool {
    let tokens: Vec<&str> = pointer.split('/').skip(1).collect();
    matches!(
        tokens.as_slice(),
        ["profile", "width_scale" | "depth_scale"]
            | ["profile", "guide_m", "0" | "1" | "2"]
            | ["profile", "sections", _, "width_scale" | "depth_scale" | "roll_deg"]
            | ["profile", "sections", _, "guide_m", "0" | "1" | "2"]
    )
}

fn rebuild_profile(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let profile: Profile = typed("profile", &step.params["profile"])?;
    let source = &tree.parts[path];
    let (mesh, notes) = profile.edit(source, &rows_by_id(source)).map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

const ADAPTER: connections::Adapter = connections::Adapter {
    load: bindings::load,
    release: bindings::release,
};

pub const REPLAY: Replay = Replay {
    connections: Some(ADAPTER),
    takes: Some(&["shape"]),
    ..Replay::new(SPEC.name, rebuild).binds(bind).reads(|step| {
        if step.params.get("connections").is_some() {
            return connections::reads(step);
        }
        let mut paths = crate::recipe::replay::named(step, "/shape/origin/bone");
        paths.extend(crate::recipe::replay::named(step, "/shape/insertion/bone"));
        paths
    })
};

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let shape: Shape = typed("shape", &step.params["shape"])?;
    let source = &tree.parts[path];
    let rows = rows_by_id(source);
    let saved = if step.params.get("connections").is_some() {
        connections::resolved(step)?.ok_or_else(|| input("missing connection captures"))?
    } else {
        bindings::load(&step.stash).map_err(input)?
    };
    let (mesh, notes) =
        bindings::shape(&saved, &shape, source, &rows, |s| connections::support(tree, path, s)).map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

/// Refuses a part bound by `muscle_attach`, and with `binding` also one bound by `muscle_shape`.
fn unbound<'a>(tree: &'a PartTree, path: &str, binding: bool) -> Result<&'a Mesh, Error> {
    let mesh = part(tree, path)?;
    for (i, step) in mesh.recipe.iter().enumerate() {
        if step.op == ATTACH.name {
            return Err(input(format!(
                "{path} already has {}. Use kata.edit_connection to edit its connections. Shape the muscle before binding.",
                step.op
            )));
        }
        if binding && step.op == SPEC.name {
            return Err(input(format!(
                "{path} already has {}. Read the current shape in kata.recipe(character, '{path}'). \
                 Use kata.revise(character, '{path}', '{}', {{'shape': {{'width_scale': scale}}}}, dry_run='exact') \
                 with your own scale. Check crossings after applying it. To bind other ends start from the character before binding.",
                step.op,
                step.name(i)
            )));
        }
    }
    Ok(mesh)
}

/// Both ends capture their bone triangles on the muscle and bones as the tree holds them.
fn capture(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<kata_connections::Connections, Error> {
    let mesh = &tree.parts[path];
    let shape: Shape = typed("shape", &step.params["shape"])?;
    let rows = rows_by_id(mesh);
    let mut ends = Vec::with_capacity(2);
    for region in [&shape.origin, &shape.insertion] {
        if parse(&region.bone)? == *path {
            return Err(input("a muscle cannot attach to itself"));
        }
        ends.push(Binding::capture(mesh, part(tree, &region.bone)?, region, &rows).map_err(input)?);
    }
    let pair: [Binding; 2] = ends.try_into().map_err(|_| input("expected origin and insertion"))?;
    bindings::from_bindings(pair).map_err(input)
}

fn bind(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Value, Error> {
    capture(tree, path, step).map(|saved| json!(saved))
}

pub fn run_profile(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    unbound(tree, path, false)?;
    let profile: Value = args.json("profile")?;
    let mut params = json!({"profile":profile});
    if let Some(keep) = args.json_opt::<Value>("keep")? {
        params["keep"] = keep;
    }
    let step = Step {
        version: PROFILE_VERSION,
        ..Step::new(PROFILE.name, params)
    };
    crate::recipe::append_reported(tree, &parse(path)?, PROFILE.name, step, "profile")
}

pub fn run_muscle(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let mesh = unbound(tree, path, true)?;
    if let Some(step) = mesh.step(connections::EDIT.name)
        && step.params["connections"] != json!([])
    {
        return Err(input(
            "Use kata.edit_connection to release the current connections before binding new ends.",
        ));
    }
    let raw: Value = args.json("shape")?;
    let mut step = Step::new(SPEC.name, json!({"shape":raw}));
    let saved = capture(tree, &key, &step)?;
    connections::store(&mut step, &saved);
    crate::recipe::append_reported(tree, &key, SPEC.name, step, "muscle")
}
