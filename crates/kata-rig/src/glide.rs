//! Fit normal clearance without constraining travel along the support surface.
use glam::{Quat, Vec3};
use kata_gpu::compute::{self as gpu, Program};
use kata_kernel::joint_positions;
use kata_model::{Skeleton, driver::Glide};
use std::sync::OnceLock;

pub fn apply(skeleton: &Skeleton, frames: &mut [(usize, Quat)], spec: &Glide) -> Result<(), String> {
    let [(root, first), (hinge, second), ..] = frames else {
        return Err("glide needs at least two links".into());
    };
    if spec.markers.is_empty()
        || spec.iterations == 0
        || spec.prior_m.is_some_and(|r| !r.is_finite() || r <= 0.)
        || spec.minimum_gap_m.is_some_and(|g| !g.is_finite() || g < 0.)
        || (spec.prior_m.is_none() && spec.minimum_gap_m.is_none())
    {
        return Err(
            "glide needs markers, iterations and a finite positive prior_m or nonnegative minimum_gap_m".into(),
        );
    }
    if spec.markers.iter().flatten().any(|v| !v.is_finite()) || spec.positions.iter().flatten().any(|v| !v.is_finite())
    {
        return Err("glide markers and support positions must be finite".into());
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
    let mut points = vec![
        origin.extend(spec.prior_m.unwrap_or_default()).to_array(),
        arm.extend(spec.minimum_gap_m.unwrap_or(-1.)).to_array(),
    ];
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

fn source() -> String {
    gpu::wgsl(&[kata_lib::project::TRIANGLE_WGSL, include_str!("glide.wgsl")])
}

fn solve(spec: &Glide, points: &[[f32; 4]]) -> Result<[Quat; 2], String> {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    let program = Program::shared(
        &PROGRAM,
        source,
        &["scan", "step_rotations", "bind_clearance", "project"],
    )?;
    let ctx = gpu::context()?;
    let triangles: Vec<_> = spec
        .indices
        .iter()
        .map(|t| t.map(|v| Vec3::from(spec.positions[v as usize]).extend(0.).to_array()))
        .collect();
    if !triangles.iter().any(|&[a, b, c]| {
        let [a, b, c] = [a, b, c].map(|v| Vec3::from_slice(&v));
        (b - a).cross(c - a).length_squared() > 0.
    }) {
        return Err("glide needs a nondegenerate support triangle".into());
    }
    let surface = ctx.upload(&triangles)?;
    let input = ctx.upload(points)?;
    let state = ctx.upload(&[Quat::IDENTITY.to_array(), Quat::IDENTITY.to_array(), [0.; 4]])?;
    let distances = ctx.array::<[f32; 4]>(spec.markers.len())?;
    let gap = ctx.array::<f32>(spec.markers.len())?;
    let bindings = [(0, &input), (1, &state), (2, &distances), (3, &gap), (4, &surface)];
    let count = spec.markers.len() * gpu::LANES as usize;
    let rest = program.bind("bind_clearance", count, &[bindings[0], bindings[3], bindings[4]]);
    ctx.run(&[rest], 1);
    let mut passes = Vec::new();
    if spec.prior_m.is_some() {
        passes.push("step_rotations");
    }
    if spec.minimum_gap_m.is_some() {
        passes.push("project");
    }
    for pass in passes {
        let scan = program.bind("scan", count, &bindings);
        let step = program.bind(pass, 1, &bindings[..4]);
        ctx.run(&[scan, step], spec.iterations);
    }
    let result = ctx.read::<[f32; 4]>(&state)?;
    if result[2][0] != 0. {
        return Err("glide marker lies on the support surface".into());
    }
    if result[2][1] != 0. {
        return Err("glide needs outward winding and markers outside the support at bind".into());
    }
    if result[2][2] != 0. {
        return Err("glide contact cannot move along the normal by rotating either link".into());
    }
    Ok([result[0], result[1]].map(Quat::from_array))
}

#[cfg(test)]
mod tests {
    use glam::Quat;
    use kata_model::{Skeleton, driver::Glide};

    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }

    #[test]
    fn apply_rejects_nonfinite_glide_parameters_and_geometry() {
        let skeleton = Skeleton::default();
        let mut frames = [(0_usize, Quat::IDENTITY), (1, Quat::IDENTITY)];
        let mut bad = Glide {
            markers: vec![[0.0, 0.0, 1.0]],
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]],
            indices: vec![[0, 1, 2]],
            iterations: 4,
            prior_m: Some(f32::NAN),
            minimum_gap_m: None,
        };
        assert!(super::apply(&skeleton, &mut frames, &bad).is_err());

        bad.prior_m = Some(0.1);
        bad.minimum_gap_m = Some(f32::INFINITY);
        assert!(super::apply(&skeleton, &mut frames, &bad).is_err());

        bad.minimum_gap_m = Some(0.01);
        bad.markers = vec![[f32::NAN, 0.0, 1.0]];
        assert!(super::apply(&skeleton, &mut frames, &bad).is_err());

        bad.markers = vec![[0.0, 0.0, 1.0]];
        bad.positions[0][0] = f32::INFINITY;
        assert!(super::apply(&skeleton, &mut frames, &bad).is_err());
    }
}
