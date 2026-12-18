//! Articulated edits carry bind geometry and matching rig frames together.
mod record;
pub(super) mod trace;
pub use record::REPLAY;

use crate::core::connections;
use crate::recipe::replay::articulation;
use crate::recipe::{JOINT_POSE, replay};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Mode, Out, Receipt};
use kata_model::{EDIT_TY, JSON_TY, OpSpec, Param, PartTree, Ty};
use serde_json::{Value, json};

const JOINTS: Param = param(
    "joints",
    "Name to {pivot: XYZ metres, parent?, x?, y?, inherit_scale?, follow?: {source, weight}}. \
     Frames in the current input space. Y is primary, X projected perpendicular, default model axes. \
     False for inherit_scale carries the pivot but drops inherited stretch and shear. \
     Follow shares the source's model turn, displacement and scale change by fraction. \
     Omit joints to continue from the carried frames or the current skeleton. Give the full map to replace them.",
)
.of(Ty::Map(&Ty::Object("JointFrame")))
.optional();
const TRANSFORMS: Param = param(
    "transforms",
    "Name to {move?: XYZ metres, rotation?: XYZ extrinsic degrees or XYZW quaternion or {axis, degrees}, \
     scale?: positive multiplier or XYZ multipliers, local?: bool, near?: {axis, degrees}}. Scale in joint axes, rotate, then move. \
     Rotation and move use model axes carried by parents, or joint axes with local=True. \
     Axis-angle preserves full revolutions for fractional followers. For Euler, quaternion or reach, near selects \
     the equivalent turn closest to this model-space rotation vector. Revisions use the saved turn by default.",
)
.of(Ty::Map(&Ty::Object("JointTransform")))
.optional();
const TARGETS: Param = param(
    "targets",
    "Ordered list of {middle, end, at, pole, normal?, orient?}. Rotate middle and its parent to aim end \
     (a descendant) at a model point. Pole is a point on the bend side. Points in metres. \
     Optional normal sets the input bend plane normal (pole direction cross reach direction). Omit to keep the input bend direction, even near straight. Collinear links use the pole. \
     Orient supplies the end's overall model turn from the input, excluding scale. Check final errors_m.",
)
.of(Ty::List(&Ty::Object("JointTarget")))
.keyword()
.optional();

pub const FRAMES: OpSpec = op(
    "joint_frames",
    "Inspect or solve body joints without changing meshes. Returns editable joints and solution \
     {positions_m, turns (axis and degrees before parent motion), rotations (XYZW), matrices (row-major input to posed model space), errors_m by target end, warnings for nearly straight or collinear links without a normal}.",
    &[CHARACTER, JOINTS, TRANSFORMS, TARGETS],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

pub const POSE: OpSpec = op(
    JOINT_POSE,
    "Pose connected objects as one editable step. Move bind geometry and carry matching rig joints. Use pose for \
     a live rig turn. Unselected parts follow their connections. Inspect solution, selection and replay. \
     Use revise on selection.driver and selection.step to change this pose.",
    &[
        CHARACTER,
        JOINTS,
        TRANSFORMS,
        TARGETS,
        param("objects", "Joint name to list of whole part paths to carry with it. Assign each direct part once. Without skin weights or a new selection, continue the last assignment.")
            .of(Ty::Map(&Ty::List(&Ty::Str))).keyword().optional(),
        param(
            "skin",
            "Paths to carry by existing joint names and skin weights. Defaults to all weighted parts if objects is omitted, otherwise none.",
        )
            .of(Ty::List(&Ty::Str)).keyword().optional(),
        connections::PREVIEW,
    ],
    &["<part>/positions", "<part>/normals", "<part>/morphs.*", "<part>/recipe","skeleton/translations","skeleton/rotations","skeleton/inverse_binds","skeleton/bind_reference"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "bent = kata.joint_pose(ch, {'pin': {'pivot': [0, 1, 0]}}, {'pin': {'rotation': [0, 0, 45]}}, objects={'pin': ['bar']})",
]);

fn settings(tree: &PartTree, args: &Args<'_>) -> Result<Value, Error> {
    let joints = articulation::settings(tree, args.json_opt("joints")?)?;
    Ok(json!({
        "joints": joints,
        "transforms": args.json_opt::<Value>("transforms")?.unwrap_or_else(||json!({})),
        "targets": args.json_opt::<Value>("targets")?.unwrap_or_else(||json!([])),
    }))
}

pub fn frames(args: &Args<'_>) -> Result<Out, Error> {
    let params = settings(args.character("character")?, args)?;
    Ok(Out::json(
        &json!({"joints": params["joints"], "solution": articulation::solve(&params, &Value::Null)?}),
    ))
}

pub fn pose(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let dry: Value = args.json("dry_run")?;
    let preview = connections::preview(&dry)?;
    let mut params = settings(tree, args)?;
    let objects = args.json_opt::<Value>("objects")?;
    let skin = args.json_opt::<Value>("skin")?;
    let continuing = objects.is_none() && skin.is_none();
    params["skin"] = skin.unwrap_or_else(|| {
        let weighted: Vec<_> = tree
            .parts
            .iter()
            .filter(|(_, m)| objects.is_none() && m.joints.is_some())
            .map(|(p, _)| p)
            .collect();
        json!(weighted)
    });
    params["objects"] = objects.unwrap_or_else(|| json!({}));
    if continuing
        && params["skin"] == json!([])
        && let Some(last) = tree
            .parts
            .values()
            .flat_map(|m| &m.recipe)
            .filter(|s| s.op == JOINT_POSE && s.reads.is_empty())
            .max_by_key(|s| s.order)
    {
        params["objects"] = last.params["objects"].clone();
    }
    let (value, replay, driver) = record::install(tree, params)?;
    let mesh = &value.parts[&driver];
    let step = mesh.top().expect("joint pose");
    let selection = replay::members::describe(tree, &value, driver.as_str(), step, mesh.recipe.len() - 1)?;
    let mut receipt = Receipt::new(JOINT_POSE, tree, &value)
        .with("solution", &step.stash["solution"])
        .with("selection", selection);
    replay.annotate(&mut receipt);
    receipt.repeat_with(step.params.clone());
    if preview {
        receipt.mode = Mode::Exact;
        receipt.preview = Value::Null;
        receipt.next = receipt.repeat.clone();
        receipt.repeat["args"]["dry_run"] = dry;
    }
    let value = if preview {
        crate::recipe::pending::previewed(&value, tree)?
    } else {
        value
    };
    Ok(Out::edit(receipt.into_edit(value)))
}
