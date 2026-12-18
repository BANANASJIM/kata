//! What a plan's views leave out although they show the whole reference.
use kata_model::{MM_PER_M, PartTree};

use super::plan::{Plan, Role};
use crate::Error;

/// How far selected points reach past the edge of a view, in meters, negative when all are inside.
fn past(points: &[[f32; 3]], plan: &Plan, view: usize) -> Result<f64, Error> {
    let camera = plan.camera(view)?.fill(plan.size);
    let reach = points.iter().map(|&point| camera.past(point));
    Ok(reach.fold(f64::NEG_INFINITY, f64::max))
}

pub(super) fn warnings(plan: &Plan, inputs: &[(Role, PartTree)]) -> Result<Vec<String>, Error> {
    let clouds: Vec<(Role, Vec<[f32; 3]>)> = inputs
        .iter()
        .map(|(role, tree)| {
            let positions = plan.registration[role].positions(tree)?;
            let selected = positions.iter().filter(|(path, _)| plan.includes(path));
            let points = selected.flat_map(|(_, rows)| rows.iter().copied());
            Ok((*role, points.collect()))
        })
        .collect::<Result<_, Error>>()?;
    let (reference, others) = clouds.split_first().expect("a study has a reference");
    let mut worst: Vec<Option<(usize, f64)>> = vec![None; others.len()];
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
                "{} reaches up to {:.1} mm outside what a view shows, most in view {view}; that is not compared. \
                 Frame every input with framing='union', or give cameras that hold them",
                role.name(),
                reach * f64::from(MM_PER_M),
            ))
        })
        .collect())
}
