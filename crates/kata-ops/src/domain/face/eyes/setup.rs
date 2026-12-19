use std::sync::Arc;

use kata_model::{EDIT_TY, Mesh, OpSpec, PartTree, SemanticPath, Step};
use serde_json::{Value, json};

use super::{
    binding,
    data::{Data, data},
    motion, opening, rim, surfaces,
};
use crate::recipe::{
    edit,
    replay::{self, Ran, Replay, Replayed},
};
use crate::spec::{CHARACTER, op};
use crate::{Args, Error, Out, Receipt, parse, part};

pub(in crate::domain::face) const RIG: OpSpec = op(
    "eye_rig",
    "Fit the marked lid arcs, install pivots and lid expressions, and record one shared design on the face. \
     Repeating this op revises that step and its dependent layers. The receipt includes the two directed \
     structure curves of each eye, keyed by stable point ID, in meters. An upstream curve_bind on a lid \
     drives that opening and takes precedence over shared contour and depth offsets.",
    &[CHARACTER, super::FACE, super::DESIGN],
    &["<face>/*", "skeleton/*", "mapping/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["rig = kata.eye_rig(head)"]);

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let data = data()?;
    let d = data.resolve(Some(&step.params["design"]))?;
    let own = surfaces::gather(tree, path.as_str(), &d, &data)?;
    let mut mesh = tree.parts[path].clone();
    let openings = opening::openings(&mesh)?;
    let drivers = rim::drivers(&mesh, &openings)?;
    let report = motion::fit(&mut mesh, &openings, &d, &data, &drivers, own.as_ref())?;
    let mut notes = json!({"curves":rim::describe(&mesh,&openings),"bound_rims":drivers});
    report.annotate(&mut notes);
    Ok(Ran {
        mesh,
        notes,
        params: Some(json!({"design":d})),
    })
}

fn sync(tree: &mut PartTree, path: &SemanticPath, step: &Step) -> Result<Option<String>, Error> {
    let data = data()?;
    let d = data.resolve(Some(&step.params["design"]))?;
    let own = surfaces::gather(tree, path.as_str(), &d, &data)?;
    let mut mesh = tree.parts[path].clone();
    let openings = opening::openings(&mesh)?;
    super::material::sync_lid(tree, &data, path, d.anatomy.is_some())?;
    kata_face::eyes::build::sync(tree, &mut mesh, &d, &data, &openings, own.as_ref())?;
    tree.parts.insert(path.clone(), mesh);
    Ok(None)
}

// Rig replay runs before later hand-authored targets are restored. The mapping
// belongs to the finished face. Change defaults only on an explicit preset switch.
fn after_revision(tree: &mut PartTree, path: &SemanticPath, prior: &Step, changes: &Value, report: &mut Replayed) {
    let current = &tree.parts[path].params(RIG.name).expect("installed")["design"];
    let enabled = current["lid_poses"].is_object();
    if enabled != prior.params["design"]["lid_poses"].is_object() {
        binding::poses(tree, path, enabled, &data().expect("bundled eyes"), report);
    }
    let design = &changes["design"];
    // An unchanged null in a saved rig says nothing about a later, local brow.
    if design.get("brow").is_some_and(Value::is_null)
        && (prior.params["design"]["brow"].is_object() || !Data::recorded(design))
    {
        super::brow::remove(tree, path.as_str(), report);
    }
}

/// The parts a rig's lids close over, so editing them refits the lids.
fn supports(step: &Step) -> Vec<SemanticPath> {
    step.params["design"]["support"]["parts"]
        .as_array()
        .into_iter()
        .flatten()
        .filter_map(|path| path.as_str().and_then(|path| parse(path).ok()))
        .collect()
}

pub(in crate::domain::face) const RIG_REPLAY: Replay = Replay {
    version: 3,
    after_revision: Some(after_revision),
    reads: Some(supports),
    ..Replay::new(RIG.name, rebuild).apply(sync)
};

/// The face's latest rig step that still runs, with its index.
pub(super) fn rig(face: &Mesh) -> Option<(usize, &Step)> {
    face.recipe
        .iter()
        .enumerate()
        .rev()
        .find(|(_, step)| step.op == RIG.name && replay::available(step).is_some())
        .map(|(i, step)| (i, step.as_ref()))
}

pub(super) fn install(
    tree: &PartTree,
    face: &str,
    design: Option<&Value>,
    data: &Data,
) -> Result<(PartTree, Replayed), Error> {
    let mesh = part(tree, face)?;
    let mut report = Replayed::default();
    if let Some((i, step)) = rig(mesh) {
        if let Some(patch) = design {
            let mut changes = json!({"design":patch});
            if Data::recorded(patch) {
                changes["design"] = json!(data.resolve(Some(patch))?);
                if patch.get("brow").is_none() {
                    changes["design"]["brow"] = step.params["design"]["brow"].clone();
                }
            }
            // Naming one construction leaves the other. A null removes the field from the step.
            let design = &mut changes["design"];
            if design.get("anatomy").is_some() && design.get("support").is_none() {
                design["support"] = Value::Null;
            } else if design.get("support").is_some_and(Value::is_object) && design.get("anatomy").is_none() {
                design["anatomy"] = Value::Null;
            }
            let (work, changes, _) = replay::revise(tree, face, &step.name(i), &changes, None)?;
            return Ok((work, changes));
        }
        return Ok((tree.clone(), report));
    }
    let key = parse(face)?;
    let mut work = tree.clone();
    edit::checkpoint(&mut work.parts.get_mut(&key).expect("face").recipe, mesh);
    let initial = data.construct(design)?;
    binding::face(&mut work, &key, data, &mut report);
    if initial.lid_poses.is_some() {
        binding::poses(&mut work, &key, true, data, &mut report);
    }
    let mut step = Step::new(RIG.name, json!({"design":initial}));
    step.version = RIG_REPLAY.version;
    let work = replay::extend(work, &key, &[Arc::new(step)], &mut report)?;
    let work = replay::downstream(work, [key].into(), &mut report)?;
    Ok((work, report))
}

pub(in crate::domain::face) fn run_rig(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let data = data()?;
    let face = args.str_opt("face")?.unwrap_or(&data.face);
    let design = args.json_opt("design")?;
    let (work, report) = install(tree, face, design.as_ref(), &data)?;
    let mesh = part(&work, face)?;
    let pair = opening::openings(mesh)?;
    let resolved = &rig(mesh).expect("installed").1.params["design"];
    let mut receipt = Receipt::new(RIG.name, tree, &work)
        .with("curves", rim::describe(mesh, &pair))
        .with("bound_rims", rim::drivers(mesh, &pair)?)
        .with("design", resolved);
    report.annotate(&mut receipt);
    if let Some(given) = design {
        super::warn_unused(&data, &mut receipt, &given, resolved);
    }
    Ok(Out::edit(receipt.into_edit(work)))
}
