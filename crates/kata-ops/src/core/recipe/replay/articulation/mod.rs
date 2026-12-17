//! A pose consumes frames in the same space as its input geometry. Track the
//! source separately so editing its pivots does not pin later poses in space.
mod anchors;
pub mod history;
pub mod layout;
pub mod motion;
pub mod rig;
mod static_field;
use crate::{Error, input, recipe::JOINT_POSE, typed};
use glam::{DQuat, DVec3};
use kata_kernel::joints::{self, Joints};
use kata_model::{PartTree, Step};
use serde_json::{Value, json};

pub fn solve(params: &Value, previous: &Value) -> Result<Value, Error> {
    let joints = typed("joints", &params["joints"])?;
    let transforms = typed("transforms", &params["transforms"])?;
    let targets: Vec<_> = typed("targets", &params["targets"])?;
    let turns = previous
        .get("turns")
        .map(|v| typed("turns", v))
        .transpose()?
        .unwrap_or_default();
    Ok(json!(
        joints::solve(&joints, &transforms, &targets, &turns).map_err(input)?
    ))
}

fn turn(solution: &Value, name: &str) -> Result<DQuat, Error> {
    if let Some(v) = solution["rotations"].get(name) {
        return Ok(DQuat::from_array(typed("turn", v)?));
    }
    // Poses saved before rotation was stored separately from stretch.
    if let Some(v) = solution["matrices"].get(name) {
        let m = kata_kernel::matrix(&typed("matrix", v)?).as_dmat4();
        return Ok(DQuat::from_mat3(&kata_kernel::field::polar_rotation(
            glam::DMat3::from_mat4(m),
        )));
    }
    Ok(DQuat::IDENTITY)
}

pub fn current(tree: &PartTree) -> Result<Joints, Error> {
    let rig = tree.skeleton.as_ref().map_or_default(rig::frames);
    let mut frames = rig.clone();
    let mut poses: Vec<_> = tree
        .parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter(|s| s.op == JOINT_POSE && s.reads.is_empty())
        .collect();
    poses.sort_by_key(|s| s.order);
    let last = poses.last().and_then(|s| s.order);
    for s in poses {
        let solved = &s.stash["solution"];
        let original = match (&tree.skeleton, &s.stash["rig"]) {
            (Some(sk), data) if !data.is_null() => rig::frames(&rig::read(sk, data)?),
            _ => Joints::default(),
        };
        for (name, mut frame) in typed::<Joints>("joints", &s.params["joints"])? {
            if let (Some(before), Some(live)) = (original.get(&name), rig.get(&name)) {
                frame.pivot = live.pivot;
                frame.rotate(live.axes().map_err(input)? * before.axes().map_err(input)?.inverse());
            } else {
                frame.pivot = typed("pivot", &solved["positions_m"][&name])?;
                frame.rotate(turn(solved, &name)?);
            }
            frames.insert(name, frame);
        }
    }
    let mut fields: Vec<_> = tree
        .parts
        .values()
        .flat_map(|m| &m.recipe)
        .filter(|s| {
            s.op == crate::recipe::DEFORM
                && s.reads.is_empty()
                && s.order > last
                && s.params["field"]["joints"].is_array()
        })
        .collect();
    fields.sort_by_key(|s| s.order);
    for field in fields {
        static_field::carry(tree, field, &mut frames)?;
    }
    Ok(frames)
}

pub fn settings(tree: &PartTree, explicit: Option<Value>) -> Result<Value, Error> {
    if let Some(input) = explicit {
        return Ok(input);
    }
    let frames = current(tree)?;
    if frames.is_empty() {
        return Err(input("give joints with pivot positions or supply a skeleton"));
    }
    Ok(json!(frames))
}

pub fn capture(tree: &PartTree, step: &mut Step) -> Result<(), Error> {
    let mut joints: Joints = typed("joints", &step.params["joints"])?;
    let source = current(tree)?;
    let anchors = layout::anchors(tree, step, &joints, &source)?;
    if let Some(previous) = step.stash.get("source") {
        let previous: Joints = typed("previous frames", previous)?;
        for (name, j) in &mut joints {
            if let (Some(a), Some(b)) = (previous.get(name), source.get(name)) {
                if a == b {
                    continue;
                }
                if j == a {
                    j.clone_from(b);
                    continue;
                }
                let rotation = b.axes().map_err(input)? * a.axes().map_err(input)?.inverse();
                let offset = DVec3::from(j.pivot) - DVec3::from(a.pivot);
                j.pivot = (DVec3::from(b.pivot) + rotation * offset).to_array();
                j.rotate(rotation);
            } else if let (Some(a), Some(b)) = (
                step.stash["anchors"][name]
                    .get("pivot")
                    .or_else(|| anchors[name].get("rest")),
                anchors[name].get("pivot"),
            ) {
                let vector = |v| typed::<[f64; 3]>("landmark", v).map(DVec3::from);
                j.pivot = (DVec3::from(j.pivot) + (vector(b)? - vector(a)?)).to_array();
            }
        }
        step.params["joints"] = json!(joints);
    }
    step.stash["source"] = json!(source);
    step.stash["anchors"] = anchors;
    if let Some(s) = &tree.skeleton {
        step.stash["rig"] = rig::capture(s);
    }
    step.stash["solution"] = solve(&step.params, &step.stash["solution"])?;
    rig::palette(tree, step)
}
