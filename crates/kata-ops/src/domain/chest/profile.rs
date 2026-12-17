use crate::receipt::{Readings, Status};
use crate::recipe::{
    append_reported,
    edit::{hold, rows_by_id, selection},
    replay::{Ran, Replay},
};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part, typed};
use kata_anatomy::chest::Profile;
use kata_model::{EDIT_TY, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "chest_profile",
    "Blend named rest-space offsets on a skin and solve for added volume per side. Apply once, after body_cover \
     if present. Revise the saved step to change weights or volume_scale. Inspect receipt.chest or replay notes \
     for weights, base_ml, target_ml, actual_ml, met, multiplier, moved (ID count), peak_m and conflicts (IDs held or \
     on triangles turning at least 90 degrees during a straight blend). Check collisions separately.",
    &[
        CHARACTER,
        PATH,
        param(
            "profile",
            "Supply left, right or both. Each side needs distinct stable point_ids and offset_m, one XYZ vector \
             per ID from a fitted wall to the input skin. Use outward winding and positive signed volume. Leave \
             a row of unselected points between sides. Optional basis_m maps names to additive XYZ offsets in ID \
             order. weights maps those names to unitless factors (default zero). volume_scale multiplies the \
             signed volume swept from the wall (default 1, zero returns to the wall). Replay subtracts offset_m \
             from the current upstream skin to recover the wall. All vectors stay in the same rest axes.",
        ).of(Ty::Object("ChestProfile")).unit("m for vectors, ratios for weights and volume_scale")
        .defaults(|| {
            let side = json!({"point_ids":[],"offset_m":[]});
            crate::recipe::defaults::<Profile>(&json!({"left":side,"right":side}))
        }),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "<dependent layers>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&["edited = kata.chest_profile(ch, path, {'left': {'point_ids': ids, 'offset_m': offsets, 'basis_m': {'width': wider}}})\nstep = kata.recipe(edited, path)['steps'][-1]['step']\nkata.revise(edited, path, step, {'profile': {'left': {'weights': {'width': 0.5}}}}, dry_run='exact')"]);

pub const REPLAY: Replay = Replay {
    handles_freeze: true,
    ..Replay::new(SPEC.name, rebuild)
};

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    if let Some(name) = step.params.as_object().and_then(|p| p.keys().find(|k| *k != "profile")) {
        return Err(input(format!(
            "unknown chest_profile parameter {name}. Revise controls under profile"
        )));
    }
    let profile: Profile = typed("profile", &step.params["profile"])?;
    let source = &tree.parts[path];
    let mut draft = profile.prepare(source, &rows_by_id(source)).map_err(input)?;
    let frozen = if let Some(output) = &step.output
        && !step.freeze.is_off()
    {
        Some(hold(&mut draft.mesh, output, &selection(output, step)?, step)?)
    } else {
        None
    };
    let (mesh, sides) = draft.finish();
    let mut readings = Readings::default();
    let mut warnings = Vec::new();
    for (name, side) in &sides {
        readings.check(
            &format!("{name} added volume"),
            Status::tested(side.met),
            side.target_ml,
            side.actual_ml,
            "mL",
        );
        let conflicts = side.conflicts.len();
        readings.check(
            &format!("{name} chest conflicts"),
            Status::tested(conflicts == 0),
            0,
            conflicts,
            "points",
        );
        if !side.met {
            warnings.push(format!(
                "{name} volume target missed. Inspect actual_ml and adjust the weights or volume_scale."
            ));
        }
        if conflicts > 0 {
            warnings.push(format!(
                "{name} has {conflicts} points blocked by a freeze or on turning triangles. Inspect conflicts."
            ));
        }
    }
    let mut notes = json!(sides);
    notes["readings"] = json!(readings);
    notes["warnings"] = json!(warnings);
    if let Some(seam) = frozen {
        notes["frozen"] = seam;
    }
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

pub fn run_profile(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let mesh = part(tree, path)?;
    if let Some((i, step)) = mesh.recipe.iter().enumerate().find(|(_, step)| step.op == SPEC.name) {
        return Err(input(format!(
            "{path} already has chest_profile. Use kata.revise on {} under profile",
            step.name(i)
        )));
    }
    let profile: Value = args.json("profile")?;
    let step = Step::new(SPEC.name, json!({"profile":profile}));
    append_reported(tree, &parse(path)?, SPEC.name, step, "chest")
}
