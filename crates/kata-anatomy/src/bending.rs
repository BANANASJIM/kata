//! Integrated squared Laplacian of displacements on a fixed triangle mesh.
use crate::cuda::triangles::{Triangles, index};
use crate::cuda::{ids, response, run, singles, write_singles};
use kata_model::Mesh;
use serde::Serialize;

#[derive(Serialize)]
pub struct Coverage {
    device: String,
    samples: usize,
    area_m2: f64,
}

pub fn gram(mesh: &Mesh, motions: &[f32], columns: usize) -> Result<(Vec<f32>, Coverage), String> {
    let n = mesh.positions.len();
    if mesh.indices.is_empty() || columns == 0 || motions.len() != n * 3 * columns {
        return Err("provide triangles and at least one motion field matching the mesh".into());
    }
    if !motions.iter().all(|v| v.is_finite()) {
        return Err("nonfinite surface motion".into());
    }
    let triangles = Triangles::new(mesh, None)?;
    let bytes = run("bending", |out| {
        ids(out, [n, triangles.count() * 3, columns])?;
        triangles.write(out)?;
        write_singles(out, motions)
    })?;
    let (device, data) = response(&bytes)?;
    let (header, matrix) = data.split_at_checked(16).ok_or("incomplete bending coverage")?;
    let (samples, area) = header.split_at(8);
    let coverage = Coverage {
        device,
        samples: index(samples.try_into().expect("sample count")),
        area_m2: f64::from_le_bytes(area.try_into().expect("area")),
    };
    Ok((singles(matrix, columns * columns)?, coverage))
}
