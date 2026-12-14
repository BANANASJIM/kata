//! Fit normal clearance without constraining travel along the support surface.
use glam::{Quat, Vec3};
use kata_kernel::{
    gpu::{self, Program},
    joint_positions,
};
use kata_model::{Skeleton, driver::Glide};
use std::sync::OnceLock;

pub fn apply(skeleton: &Skeleton, frames: &mut [(usize, Quat)], spec: &Glide) -> Result<(), String> {
    let [(root, first), (hinge, second), ..] = frames else {
        return Err("glide needs at least two links".into());
    };
    if spec.markers.is_empty() || spec.prior_m <= 0. || spec.iterations == 0 {
        return Err("glide needs markers, positive prior_m and iterations".into());
    }
    if spec.indices.is_empty()
        || spec
            .indices
            .iter()
            .flatten()
            .any(|&v| v as usize >= spec.positions.len())
    {
        return Err("glide needs support triangles with valid vertex indices".into());
    }
    let pivots = joint_positions(skeleton);
    let origin = pivots[*root];
    let arm = *first * (pivots[*hinge] - origin);
    let mut points = vec![origin.extend(spec.prior_m).to_array(), arm.extend(0.).to_array()];
    for &p in &spec.markers {
        let marker = Vec3::from(p);
        points.push(marker.extend(0.).to_array());
        points.push((*second * (marker - pivots[*hinge])).extend(0.).to_array());
    }
    let [a, b] = solve(spec, &points)?;
    *first = a * *first;
    *second = b * *second;
    Ok(())
}

fn solve(spec: &Glide, points: &[[f32; 4]]) -> Result<[Quat; 2], String> {
    static PROGRAM: OnceLock<Result<Program, String>> = OnceLock::new();
    let program = PROGRAM
        .get_or_init(|| {
            Program::new(
                &[kata_lib::project::TRIANGLE_WGSL, include_str!("glide.wgsl")],
                &["scan", "step_rotations", "bind_clearance"],
            )
        })
        .as_ref()
        .map_err(Clone::clone)?;
    let ctx = gpu::context()?;
    let triangles: Vec<_> = spec
        .indices
        .iter()
        .map(|t| t.map(|v| Vec3::from(spec.positions[v as usize]).extend(0.).to_array()))
        .collect();
    let surface = ctx.upload(&triangles)?;
    let input = ctx.upload(points)?;
    let state = ctx.upload(&[Quat::IDENTITY.to_array(), Quat::IDENTITY.to_array(), [0.; 4]])?;
    let distances = ctx.array::<[f32; 4]>(spec.markers.len())?;
    let gap = ctx.array::<f32>(spec.markers.len())?;
    let bindings = [(0, &input), (1, &state), (2, &distances), (3, &gap), (4, &surface)];
    let count = spec.markers.len() * gpu::LANES as usize;
    let rest = program.bind("bind_clearance", count, &[bindings[0], bindings[3], bindings[4]]);
    ctx.run(&[rest], 1);
    let scan = program.bind("scan", count, &bindings);
    let step = program.bind("step_rotations", 1, &bindings[..4]);
    ctx.run(&[scan, step], spec.iterations);
    let result = ctx.read::<[f32; 4]>(&state)?;
    if result[2][0] != 0. {
        return Err("glide marker lies on the support surface".into());
    }
    Ok([result[0], result[1]].map(Quat::from_array))
}
