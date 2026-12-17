//! One articulated edit on the body, before a downstream rig poses its skin.
mod record;
pub use record::REPLAY;

use crate::core::connections;
use crate::recipe::{JOINT_POSE, replay};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Mode, Out, Receipt, input, typed};
use glam::DVec3;
use kata_kernel::joints;
use kata_model::{EDIT_TY, JSON_TY, OpSpec, Param, PartTree, Ty};
use serde_json::{Value, json};

const JOINTS: Param = param(
    "joints",
    "Name to {pivot: XYZ metres, parent?, x?, y?, inherit_scale?, follow?: {source, weight}}. \
     Absolute rest frames. Y is primary, X projected perpendicular, default model axes. \
     False for inherit_scale carries the pivot but drops inherited stretch and shear. \
     Follow shares the source's model turn, displacement and scale change by fraction. \
     Omit joints to copy current skeleton centres and axes. Give the full map to replace them.",
)
.of(Ty::Map(&Ty::Object("JointFrame")))
.optional();
const TRANSFORMS: Param = param(
    "transforms",
    "Name to {move?: XYZ metres, rotation?: XYZ extrinsic degrees or XYZW quaternion or {axis, degrees}, \
     scale?: positive multiplier or XYZ multipliers, local?: bool}. Scale in joint axes, rotate, then move. \
     Rotation and move use model axes carried by parents, or joint axes with local=True.",
)
.of(Ty::Map(&Ty::Object("JointTransform")))
.optional();
const TARGETS: Param = param(
    "targets",
    "Ordered list of {middle, end, at, pole, normal?, orient?}. Rotate middle and its parent to aim end \
     (a descendant) at a model point. Pole is a point on the bend side. Points in metres. \
     Optional normal sets the rest bend plane normal (pole direction cross reach direction). \
     Orient supplies the end's absolute model turn from rest, excluding scale. Check final errors_m.",
)
.of(Ty::List(&Ty::Object("JointTarget")))
.keyword()
.optional();

pub const FRAMES: OpSpec = op(
    "joint_frames",
    "Inspect or solve body joints without changing meshes. Returns editable joints and solution \
     {positions_m, matrices (row-major rest to posed model space), errors_m by target end}.",
    &[CHARACTER, JOINTS, TRANSFORMS, TARGETS],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"]);

pub const POSE: OpSpec = op(
    JOINT_POSE,
    "Pose connected objects as one editable step. Move bind geometry, leave the downstream skeleton and \
     weights in place. Unselected parts follow their connections. Inspect solution, selection and replay. \
     Use revise on selection.driver and selection.step to change this pose.",
    &[
        CHARACTER,
        JOINTS,
        TRANSFORMS,
        TARGETS,
        param("objects", "Joint name to list of whole part paths to carry with it. Assign each direct part once.")
            .of(Ty::Map(&Ty::List(&Ty::Str))).keyword().optional(),
        param(
            "skin",
            "Paths to carry by existing joint names and skin weights. Defaults to all weighted parts if objects is omitted, otherwise none.",
        )
            .of(Ty::List(&Ty::Str)).keyword().optional(),
        connections::PREVIEW,
    ],
    &["<part>/positions", "<part>/normals", "<part>/morphs.*", "<part>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "bent = kata.joint_pose(ch, {'pin': {'pivot': [0, 1, 0]}}, {'pin': {'rotation': [0, 0, 45]}}, objects={'pin': ['bar']})",
]);

fn skeleton(tree: &PartTree) -> Result<Value, Error> {
    let sk = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| input("give joints with pivot positions or supply a skeleton"))?;
    let mut result = json!({});
    for (i, world) in kata_kernel::world_matrices(sk).iter().enumerate() {
        let m = kata_kernel::matrix(world).as_dmat4();
        let rotation = kata_kernel::field::polar_rotation(glam::DMat3::from_mat4(m));
        let mut frame = json!({
            "pivot": m.w_axis.truncate().to_array(),
            "x": (rotation * DVec3::X).to_array(), "y": (rotation * DVec3::Y).to_array()
        });
        if let Ok(parent) = usize::try_from(sk.parents[i]) {
            frame["parent"] = json!(sk.names[parent]);
        }
        result[&sk.names[i]] = frame;
    }
    Ok(result)
}

fn settings(tree: &PartTree, args: &Args<'_>) -> Result<Value, Error> {
    let joints = match args.json_opt::<Value>("joints")? {
        Some(frames) => frames,
        None => skeleton(tree)?,
    };
    Ok(json!({
        "joints": joints,
        "transforms": args.json_opt::<Value>("transforms")?.unwrap_or_else(||json!({})),
        "targets": args.json_opt::<Value>("targets")?.unwrap_or_else(||json!([])),
    }))
}

fn solve(params: &Value) -> Result<Value, Error> {
    let joints = typed("joints", &params["joints"])?;
    let transforms = typed("transforms", &params["transforms"])?;
    let targets: Vec<_> = typed("targets", &params["targets"])?;
    Ok(json!(joints::solve(&joints, &transforms, &targets).map_err(input)?))
}

pub fn frames(args: &Args<'_>) -> Result<Out, Error> {
    let params = settings(args.character("character")?, args)?;
    Ok(Out::json(
        &json!({"joints": params["joints"], "solution": solve(&params)?}),
    ))
}

pub fn pose(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let dry: Value = args.json("dry_run")?;
    let preview = connections::preview(&dry)?;
    let mut params = settings(tree, args)?;
    let objects = args.json_opt::<Value>("objects")?;
    params["skin"] = args.json_opt::<Value>("skin")?.unwrap_or_else(|| {
        let weighted: Vec<_> = tree
            .parts
            .iter()
            .filter(|(_, m)| objects.is_none() && m.joints.is_some())
            .map(|(p, _)| p)
            .collect();
        json!(weighted)
    });
    params["objects"] = objects.unwrap_or_else(|| json!({}));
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
    Ok(Out::edit(receipt.into_edit(if preview { tree.clone() } else { value })))
}
