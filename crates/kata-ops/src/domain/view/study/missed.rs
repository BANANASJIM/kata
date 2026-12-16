//! What a plan's views leave out although they show the whole reference.
use kata_model::{MM_PER_M, PartTree};

use super::plan::{Plan, Role};
use crate::Error;

/// How far selected points reach past the edge of a view, in meters, negative when all are inside.
fn past(points: &[[f32; 3]], plan: &Plan, view: usize) -> Result<f32, Error> {
    let camera = plan.camera(view)?.fill(plan.size);
    #[allow(clippy::cast_precision_loss)]
    let half = plan.size.map(|side| side as f32 * 0.5);
    #[allow(clippy::cast_possible_truncation)]
    let scale = |depth: f32| camera.pixel(plan.size, f64::from(depth)) as f32;
    let out = |at: f32, half: f32| (at - half).abs() - half;
    let seen = camera.project(plan.size, points).into_iter();
    let reach = seen.map(|[x, y, depth]| out(x, half[0]).max(out(y, half[1])) * scale(depth));
    Ok(reach.fold(f32::NEG_INFINITY, f32::max))
}

pub(super) fn warnings(plan: &Plan, inputs: &[(Role, PartTree)]) -> Result<Vec<String>, Error> {
    let clouds: Vec<(Role, Vec<[f32; 3]>)> = inputs
        .iter()
        .map(|(role, tree)| {
            let positions = plan.registration[role].positions(tree);
            let selected = positions.iter().filter(|(path, _)| plan.includes(path));
            let points = selected.flat_map(|(_, rows)| rows.iter().copied());
            (*role, points.collect())
        })
        .collect();
    let (reference, others) = clouds.split_first().expect("a study has a reference");
    let mut worst: Vec<Option<(usize, f32)>> = vec![None; others.len()];
    for view in 0..plan.views.len() {
        // A close-up leaves out part of the reference on purpose.
        if past(&reference.1, plan, view)? > 0. {
            continue;
        }
        for ((_, points), worst) in others.iter().zip(&mut worst) {
            let reach = past(points, plan, view)?;
            if reach > worst.map_or(0., |(_, most)| most) {
                *worst = Some((view, reach));
            }
        }
    }
    Ok(others
        .iter()
        .zip(worst)
        .filter_map(|((role, _), worst)| {
            let (view, reach) = worst?;
            Some(format!(
                "{} reaches up to {:.1} mm outside the frame, most in view {view}; pixels there are not compared. \
                 Frame every input with framing='union', or give cameras that hold them",
                role.name(),
                reach * MM_PER_M,
            ))
        })
        .collect())
}
