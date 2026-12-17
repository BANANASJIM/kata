//! Explain a pose using the input at that edit, even after revisions and later writes.
use super::record;
use crate::recipe::{JOINT_POSE, edit::rows_by_id, replay::timeline::Stages};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, input, parse, part};
use kata_model::{JSON_TY, OpSpec, Ty};
use serde_json::json;

pub const SPEC: OpSpec = op(
    "joint_trace",
    "Replay the latest joint_pose on the character. Return its driver and step, the part's route \
     (skin, object, followed or unchanged) and points with stable point_id, input row, before_m, after_m \
     and influences. Each influence gives the joint, weight and its unblended target_m. Direct routes \
     use these influences instead of following surface connections. For indirect routes inspect connections \
     with the same IDs. Positions are bind geometry at that step, excluding later edits and live rig turns.",
    &[
        CHARACTER,
        PATH,
        param(
            "point_ids",
            "Stable IDs on this part at the pose. All input rows for each selected ID are included.",
        )
        .of(Ty::List(&Ty::Int))
        .unit("point ID"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    part(tree, path)?;
    let key = parse(path)?;
    let ids: Vec<u64> = args.json("point_ids")?;
    let (driver, index, pose) = tree
        .parts
        .iter()
        .flat_map(|(p, m)| m.recipe.iter().enumerate().map(move |(i, s)| (p, i, s)))
        .filter(|(_, _, s)| s.op == JOINT_POSE && s.reads.is_empty())
        .max_by_key(|(_, _, s)| s.order)
        .ok_or_else(|| input("no joint_pose to trace"))?;
    let at = pose.order.ok_or_else(|| input("joint_pose has no recorded order"))?;
    let (before, stages) = Stages::take(tree, at)?;
    let after = stages.first_write(&before, at)?;
    let a = &before.parts[&key];
    let b = &after.parts[&key];
    let object = record::object(pose, &key)?;
    let skin = pose.params["skin"]
        .as_array()
        .is_some_and(|paths| paths.iter().any(|p| p == path));
    let route = if object.is_some() {
        "object"
    } else if skin {
        "skin"
    } else if a.positions != b.positions {
        "followed"
    } else {
        "unchanged"
    };
    let rows = rows_by_id(a);
    let mut points = Vec::new();
    for id in ids {
        let selected = rows
            .get(&id)
            .ok_or_else(|| input(format!("no point ID {id} on {path} at joint_pose")))?;
        for &row in selected {
            let point = glam::Vec3::from_array(a.positions[row]);
            let influence = |joint: &str, weight: f32, mat: glam::Mat4| json!({"joint":joint, "weight":weight, "target_m":mat.transform_point3(point).to_array()});
            let mut influences = Vec::new();
            if let Some(name) = object {
                influences.push(influence(name, 1., record::matrix(&pose.stash["solution"], name)?));
            } else if skin {
                let (Some(sk), Some(joints), Some(weights)) = (&before.skeleton, &b.joints, &b.weights) else {
                    return Err(input(format!("cannot recover skin weights on {path}")));
                };
                for (&j, &weight) in joints[row].iter().zip(&weights[row]) {
                    if weight != 0. {
                        let name = &sk.names[usize::from(j)];
                        influences.push(influence(name, weight, record::skin_matrix(&pose.stash, name)?));
                    }
                }
            }
            points.push(json!({"point_id":id,"row":row,"before_m":a.positions[row],"after_m":b.positions[row],"influences":influences}));
        }
    }
    Ok(Out::json(
        &json!({"driver":driver,"step":pose.name(index),"route":route,"points":points}),
    ))
}
