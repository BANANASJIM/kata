//! A joint stage changes the rig once, after every member has read the
//! original skinning palette. Rewind restores the same input for a revision.
use crate::{Error, input, typed};
use glam::{DVec3, Mat4};
use kata_kernel::field;
use kata_model::{PartTree, Skeleton, Step};
use serde_json::{Value, json};

pub use kata_rig::posing::frames;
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

    let turns: Vec<_> = s
        .names
        .iter()
        .map(|n| super::turn(solution, n))
        .collect::<Result<_, _>>()?;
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
    let moved = kata_rig::posing::apply(s, &turns, &centers);
    if moved.rotations == s.rotations
        && centers
            .iter()
            .zip(kata_kernel::joint_positions(s))
            .all(|(&a, b)| a.as_vec3() == b)
    {
        return Ok(());
    }
    tree.skeleton = Some(field::rebind(moved, &old));
    Ok(())
}
