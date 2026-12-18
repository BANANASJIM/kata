use crate::spec::{CHARACTER, PATH, POSITIONS, op, param};
use crate::{Args, Error, Out, input, part};
use kata_kernel::{
    gpu::{self, Program, index},
    hinge,
};
use kata_model::{JSON_TY, OpSpec, POINTS_TY, interpolated_percentile};
use serde_json::json;
use std::collections::BTreeSet;
use std::sync::OnceLock;

pub const SPEC: OpSpec = op(
    "skin_report",
    "Compare post-skin positions to corresponding solved positions. Returns vertex rows, IDs and errors in meters, \
     face indices, principal stretch ratios (major, minor) against the solution and normal angles in degrees. \
     gradient gives the per-face Frobenius norm of the surface error gradient used in skin_fit. \
     bends gives material edge_point_ids, adjacent faces, reference_deg, signed wrapped delta_deg and \
     p95_abs_deg on consistently wound interior edges. Undefined measurements are null. gpu names the adapter.",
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

fn source() -> String {
    gpu::wgsl(&[kata_kernel::fit::SURFACE_GRADIENT, include_str!("report.wgsl")])
}

pub(super) fn measure(x: &[[f32; 3]], y: &[[f32; 3]], rows: &[[u32; 4]]) -> Result<Vec<[f32; 4]>, String> {
    static PROGRAM: OnceLock<Result<Program, String>> = OnceLock::new();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let program = PROGRAM
        .get_or_init(|| Program::new(&source(), &["measure"]))
        .as_ref()
        .map_err(Clone::clone)?;
    let ctx = gpu::context()?;
    let positions: Vec<_> = x
        .iter()
        .zip(y)
        .map(|(&a, &b)| {
            [
                glam::Vec3::from(a).extend(0.).to_array(),
                glam::Vec3::from(b).extend(0.).to_array(),
            ]
        })
        .collect();
    let output = ctx.array::<[f32; 4]>(rows.len())?;
    ctx.run(
        &[program.bind(
            "measure",
            rows.len(),
            &[(0, &ctx.upload(&positions)?), (1, &ctx.upload(rows)?), (2, &output)],
        )],
        1,
    );
    ctx.read(&output)
}

pub fn run_report(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = part(args.character("character")?, args.str("path")?)?;
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let reference = args.f32("reference")?.rows::<3>("reference")?;
    if positions.len() != mesh.positions.len() || positions.len() != reference.len() {
        return Err(input("provide two corresponding positions per vertex"));
    }
    let faces = super::faces(mesh, args.str_opt("region")?)?;
    let keys = mesh.point_keys();
    let copies = crate::recipe::edit::rows_by_id(mesh);
    let pairs = hinge::pairs(
        faces
            .iter()
            .map(|&i| (i, mesh.indices[i].map(|v| copies[&keys[v as usize]][0]))),
    );
    let vertices: BTreeSet<_> = faces
        .iter()
        .flat_map(|&i| mesh.indices[i].map(|v| v as usize))
        .collect();
    let ids: Vec<_> = vertices.iter().map(|&i| keys[i]).collect();
    let mut rows: Vec<_> = vertices
        .iter()
        .map(|&i| [index(i), u32::MAX, u32::MAX, u32::MAX])
        .collect();
    rows.extend(faces.iter().map(|&i| {
        let [a, b, c] = mesh.indices[i];
        [a, b, c, u32::MAX]
    }));
    rows.extend(pairs.iter().map(|p| p.points.map(index)));
    let readings = measure(positions, reference, &rows).map_err(input)?;
    let (verts, other) = readings.split_at(vertices.len());
    let (triangles, edges) = other.split_at(faces.len());
    let errors: Vec<_> = verts.iter().map(|v| f64::from(v[0])).collect();
    let gradient: Vec<_> = triangles.iter().map(|v| (v[3] >= 0.).then_some(v[3])).collect();
    let stretches: Vec<_> = triangles.iter().map(|v| (v[3] >= 0.).then_some([v[0], v[1]])).collect();
    let angles: Vec<_> = triangles.iter().map(|v| (v[2] >= 0.).then_some(v[2])).collect();
    let bends = super::bends::report(&keys, &pairs, edges);
    let name = &gpu::context().map_err(input)?.name;
    Ok(Out::json(
        &json!({"vertices":vertices, "point_ids":ids, "error_m":errors, "p95_m":interpolated_percentile(&errors,95.),
        "faces":faces,"gradient":gradient,"stretch":stretches, "normal_deg":angles,"bends":bends,"gpu":name}),
    ))
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        kata_kernel::gpu::validate(&super::source()).expect("WGSL validates");
    }
}
