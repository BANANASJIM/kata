//! A joint stage changes the rig once, after every member has read the
//! original skinning palette. Rewind restores the same input for a revision.
use crate::{Error, input, typed};
use glam::{DMat3, DQuat, DVec3, Mat4};
use kata_kernel::{
    field,
    joints::{Joint, Joints},
};
use kata_model::{PartTree, Skeleton, Step};
use serde_json::{Value, json};

pub fn frames(s: &Skeleton) -> Joints {
    s.names
        .iter()
        .cloned()
        .zip(kata_kernel::world_matrices(s).iter().enumerate().map(|(i, world)| {
            let m = kata_kernel::matrix(world).as_dmat4();
            let axes = field::polar_rotation(DMat3::from_mat4(m));
            Joint {
                pivot: m.w_axis.truncate().to_array(),
                x: Some(axes.x_axis.to_array()),
                y: Some(axes.y_axis.to_array()),
                parent: usize::try_from(s.parents[i]).ok().map(|parent| s.names[parent].clone()),
                inherit_scale: None,
                follow: None,
            }
        }))
        .collect()
}

// An existing live rig turn is still applied by evaluate. Express the
// new motion in its bind coordinates so that the turn is counted once.
pub fn palette(tree: &PartTree, step: &mut Step) -> Result<(), Error> {
    let Some(s) = &tree.skeleton else { return Ok(()) };
    let mut palette = json!({});
    for (name, skin) in s.names.iter().zip(kata_kernel::skinning(tree)) {
        let Some(raw) = step.stash["solution"]["matrices"].get(name) else {
            continue;
        };
        let motion = kata_kernel::matrix(&typed("matrix", raw)?);
        if motion == Mat4::IDENTITY || skin.abs_diff_eq(Mat4::IDENTITY, 4. * f32::EPSILON) {
            continue;
        }
        let local = skin.inverse() * motion * skin;
        if !local.is_finite() {
            return Err(input(format!("cannot pose {name} with a singular skin transform")));
        }
        palette[name] = json!(kata_kernel::rows(local));
    }
    step.stash["palette"] = palette;
    Ok(())
}

pub fn capture(s: &Skeleton) -> Value {
    json!({"names":s.names,"parents":s.parents,"translations":s.translations,"rotations":s.rotations,"scales":s.scales,"binds":s.inverse_binds,"reference":s.bind_reference})
}

pub fn read(template: &Skeleton, data: &Value) -> Result<Skeleton, Error> {
    let mut s = Skeleton {
        names: typed("joint names", &data["names"])?,
        parents: typed("joint parents", &data["parents"])?,
        ..Skeleton::default()
    };
    if !template.names.starts_with(&s.names) || !template.parents.starts_with(&s.parents) {
        return Err(input_error());
    }
    s.translations = typed("translations", &data["translations"])?;
    s.rotations = typed("rotations", &data["rotations"])?;
    s.scales = if let Some(scales) = data.get("scales") {
        typed("scales", scales)?
    } else {
        template.scales[..s.names.len()].into()
    };
    s.inverse_binds = typed("inverse binds", &data["binds"])?;
    s.bind_reference = typed("bind reference", &data["reference"])?;
    s.validate().map_err(input)?;
    Ok(s)
}

fn input_error() -> Error {
    input(
        "the joint pose needs its original skeleton hierarchy. Revise the character before changing the joint list, then reapply the hierarchy edit",
    )
}

pub fn advance(tree: &mut PartTree, step: &Step) -> Result<(), Error> {
    let Some(s) = &tree.skeleton else { return Ok(()) };
    let solution = &step.stash["solution"];
    let old = field::rest_worlds(s);
    let mut moved = s.clone();
    let turns: Vec<_> = s
        .names
        .iter()
        .map(|n| super::turn(solution, n))
        .collect::<Result<_, _>>()?;
    let mut rotations = s.rotations.to_vec();
    for (i, &turn) in turns.iter().enumerate() {
        let parent = usize::try_from(s.parents[i]).ok();
        let inherited = parent.map_or(DQuat::IDENTITY, |p| turns[p]);
        if inherited != turn {
            let frame = parent.map_or(DQuat::IDENTITY, |p| {
                DQuat::from_mat3(&field::polar_rotation(DMat3::from_mat4(old[p])))
            });
            let local = frame.inverse() * inherited.inverse() * turn * frame;
            rotations[i] = (local * DQuat::from_array(rotations[i].map(f64::from)))
                .normalize()
                .as_quat()
                .to_array();
        }
    }
    moved.rotations = rotations.into();
    let rotated = field::rest_worlds(&moved);
    let centers: Vec<_> = s
        .names
        .iter()
        .enumerate()
        .map(|(i, n)| {
            solution["positions_m"]
                .get(n)
                .map_or(Ok(old[i].w_axis.truncate()), |v| {
                    typed::<[f64; 3]>("position", v).map(DVec3::from)
                })
        })
        .collect::<Result<_, _>>()?;
    if moved.rotations == s.rotations
        && centers
            .iter()
            .zip(kata_kernel::joint_positions(s))
            .all(|(&a, b)| a.as_vec3() == b)
    {
        return Ok(());
    }
    moved.translations = centers
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            usize::try_from(s.parents[i])
                .map_or(p, |j| rotated[j].inverse().transform_vector3(p - centers[j]))
                .as_vec3()
                .to_array()
        })
        .collect();
    tree.skeleton = Some(field::rebind(moved, &old));
    Ok(())
}
