use crate::spec::{CHARACTER, PATH, POSITIONS, op, param};
use crate::{Args, Error, Out, input, part};
use glam::DVec3;
use kata_model::{JSON_TY, OpSpec, POINTS_TY, interpolated_percentile};
use serde_json::json;
use std::collections::BTreeSet;

pub const SPEC: OpSpec = op(
    "skin_report",
    "Compare post-skin positions to corresponding solved positions. Returns vertex rows, IDs and errors in meters, \
     face indices, principal stretch ratios (major, minor) against the solution and normal angles in degrees. \
     bends gives material edge_point_ids, adjacent faces, reference_deg, signed wrapped delta_deg and \
     p95_abs_deg on consistently wound interior edges. Undefined measurements are null.",
    &[
        CHARACTER,
        PATH,
        POSITIONS,
        param("reference", "Target positions in the same order and frame.")
            .of(POINTS_TY)
            .unit("m"),
        super::REGION,
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part"]);

fn normal(face: [u32; 3], points: &[[f32; 3]]) -> Option<DVec3> {
    let [a, b, c] = face.map(|i| DVec3::from(points[i as usize].map(f64::from)));
    (b - a).cross(c - a).try_normalize()
}

pub fn run_report(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let x = args.f32("positions")?.rows::<3>("positions")?;
    let y = args.f32("reference")?.rows::<3>("reference")?;
    if x.len() != mesh.positions.len() || x.len() != y.len() {
        return Err(input("provide two corresponding positions per vertex"));
    }
    let faces = super::faces(mesh, args.str_opt("region")?)?;
    let mut stretches = Vec::new();
    let mut angles = Vec::new();
    let mut vertices = BTreeSet::new();
    for &i in &faces {
        let face = mesh.indices[i];
        vertices.extend(face.map(|j| j as usize));
        stretches.push(kata_lib::mesh::principal_stretches(face, y, x));
        angles.push(
            normal(face, x)
                .zip(normal(face, y))
                .map(|(a, b)| a.angle_between(b).to_degrees()),
        );
    }
    let bends = super::bends::report(mesh, &faces, x, y);
    let keys = mesh.point_keys();
    let ids: Vec<_> = vertices.iter().map(|&i| keys[i]).collect();
    let errors: Vec<_> = vertices
        .iter()
        .map(|&i| DVec3::from(x[i].map(f64::from)).distance(DVec3::from(y[i].map(f64::from))))
        .collect();
    Ok(Out::json(
        &json!({"vertices":vertices, "point_ids":ids, "error_m":errors, "p95_m":interpolated_percentile(&errors,95.),
        "faces":faces,"stretch":stretches, "normal_deg":angles,"bends":bends}),
    ))
}
