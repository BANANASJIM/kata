use crate::hinge;
use kata_gpu::compute::{self as gpu, Program, index};
use kata_model::{Mesh, interpolated_percentile};
use serde::Serialize;
use std::{collections::BTreeSet, sync::OnceLock};

fn source() -> String {
    gpu::wgsl(&[crate::fit::SURFACE_GRADIENT, include_str!("report.wgsl")])
}

fn measure(x: &[[f32; 3]], y: &[[f32; 3]], rows: &[[u32; 4]]) -> Result<Vec<[f32; 4]>, String> {
    static PROGRAM: OnceLock<Program> = OnceLock::new();
    if rows.is_empty() {
        return Ok(Vec::new());
    }
    let program = Program::shared(&PROGRAM, source, &["measure"])?;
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

#[derive(Serialize)]
pub struct Report {
    vertices: BTreeSet<usize>,
    point_ids: Vec<u64>,
    error_m: Vec<f64>,
    p95_m: f64,
    faces: Vec<usize>,
    gradient: Vec<Option<f32>>,
    stretch: Vec<Option<[f32; 2]>>,
    normal_deg: Vec<Option<f32>>,
    bends: Bends,
    gpu: &'static str,
}

pub fn measure_skin(
    mesh: &Mesh,
    positions: &[[f32; 3]],
    reference: &[[f32; 3]],
    faces: Vec<usize>,
) -> Result<Report, String> {
    if faces.is_empty() || faces.iter().any(|&i| i >= mesh.indices.len()) {
        return Err("select valid triangles".into());
    }
    if positions.len() != mesh.positions.len() || positions.len() != reference.len() {
        return Err("provide two corresponding positions per vertex".into());
    }

    let keys = mesh.point_keys();
    let copies = crate::fit::rows_by_id(mesh);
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
    let readings = measure(positions, reference, &rows)?;
    let (verts, other) = readings.split_at(vertices.len());
    let (triangles, edges) = other.split_at(faces.len());
    let errors: Vec<_> = verts.iter().map(|v| f64::from(v[0])).collect();
    let gradient: Vec<_> = triangles.iter().map(|v| (v[3] >= 0.).then_some(v[3])).collect();
    let stretches: Vec<_> = triangles.iter().map(|v| (v[3] >= 0.).then_some([v[0], v[1]])).collect();
    let angles: Vec<_> = triangles.iter().map(|v| (v[2] >= 0.).then_some(v[2])).collect();
    let bends = bends(&keys, &pairs, edges);
    Ok(Report {
        vertices,
        point_ids: ids,
        p95_m: interpolated_percentile(&errors, 95.),
        error_m: errors,
        faces,
        gradient,
        stretch: stretches,
        normal_deg: angles,
        bends,
        gpu: gpu::context()?.name,
    })
}

#[derive(Serialize, Default)]
struct Bends {
    edge_point_ids: Vec<[u64; 2]>,
    faces: Vec<[usize; 2]>,
    reference_deg: Vec<Option<f32>>,
    delta_deg: Vec<Option<f32>>,
    p95_abs_deg: Option<f64>,
}

fn bends(ids: &[u64], pairs: &[hinge::Hinge], values: &[[f32; 4]]) -> Bends {
    let mut bends = Bends::default();
    let mut errors = Vec::new();
    for (hinge, &[base, delta, valid, measured]) in pairs.iter().zip(values) {
        let [a, b, _, _] = hinge.points;
        bends.edge_point_ids.push([ids[a], ids[b]]);
        bends.faces.push(hinge.faces);
        bends.reference_deg.push((valid > 0.).then_some(base));
        bends.delta_deg.push((measured > 0.).then_some(delta));
        if measured > 0. {
            errors.push(f64::from(delta.abs()));
        }
    }
    bends.p95_abs_deg = (!errors.is_empty()).then(|| interpolated_percentile(&errors, 95.));
    bends
}

#[cfg(test)]
mod tests {
    #[test]
    fn wgsl_is_valid() {
        kata_gpu::validate_wgsl(&super::source()).expect("WGSL validates");
    }
}
