use super::data::data;
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out};
use glam::DVec3;
use kata_model::{OpSpec, Ty};
use serde_json::json;
pub(in crate::domain::face) const GAZE: OpSpec = op(
    "eye_gaze",
    "Make an editable pose for pose(). Turn both eyes from their resting directions or converge on a world \
     point. For flattened eyes the pose includes signed morph weights to reduce iris tilt on horizontal \
     turns. The mapped lids track vertical gaze and fade to the blink shape at full closure.",
    &[
        CHARACTER,
        param("yaw", "Horizontal turn toward +X.")
            .of(Ty::Float)
            .unit("degrees")
            .keyword()
            .or("0.0"),
        param("pitch", "Vertical turn toward +Y.")
            .of(Ty::Float)
            .unit("degrees")
            .keyword()
            .or("0.0"),
        param("blink", "Closure from 0 (open) to 1 (shut).")
            .of(Ty::Float)
            .unit("weight")
            .keyword()
            .or("0.0"),
        param(
            "forward_axis",
            "Rest sight direction in each eye joint's local frame. Use the axis pointing through the iris.",
        )
        .of(Ty::Tuple(&[Ty::Float; 3]))
        .unit("direction")
        .keyword()
        .or("[0.0, 0.0, 1.0]"),
        param(
            "target",
            "World point [x,y,z] for both eyes. Leave yaw and pitch at zero.",
        )
        .of(Ty::Tuple(&[Ty::Float; 3]))
        .unit("m")
        .optional()
        .keyword(),
    ],
    &[],
)
.returns(Ty::Object("Pose"))
.errors(&["invalid_input", "bundled_data"])
.examples(&["posed = kata.pose(character, kata.eye_gaze(character, yaw=8, pitch=4, blink=0.2))"]);

use kata_face::eyes::gaze::gaze;
pub(in crate::domain::face) fn run_gaze(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let data = data()?;
    let yaw: f64 = args.json("yaw")?;
    let pitch: f64 = args.json("pitch")?;
    let blink: f64 = args.json("blink")?;
    let target = args.json_opt::<[f64; 3]>("target")?.map(DVec3::from);
    let forward_axis = DVec3::from(args.json::<[f64; 3]>("forward_axis")?);
    let pose = gaze(tree, &data, [yaw, pitch], blink, target, forward_axis)?;
    let mut result = json!(pose);
    result["bones"] = json!(pose.bones);
    result["expressions"] = json!(pose.expressions);
    Ok(Out::json(&result))
}
