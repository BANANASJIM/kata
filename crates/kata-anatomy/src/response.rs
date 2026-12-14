//! Project point vector fields onto scalar surface measurements.
use crate::cuda::{floats, ids, response, run, singles};
use kata_model::{Anchor, Mesh};
use serde::Deserialize;
use std::io::Write;

#[derive(Deserialize)]
pub struct Sample {
    anchor: Anchor,
    gradient: [f64; 3],
}

pub fn project(mesh: &Mesh, samples: &[Sample], vectors: &[f32], columns: usize) -> Result<(String, Vec<f32>), String> {
    if samples.is_empty() || columns == 0 || vectors.len() != mesh.positions.len() * 3 * columns {
        return Err("provide surface samples and at least one vector field matching the mesh".into());
    }
    // A few contour hits can touch a small fraction of a dense skin.
    let mut active = Vec::new();
    let mut remap = vec![usize::MAX; mesh.positions.len()];
    let mut triangles = Vec::with_capacity(samples.len());
    for sample in samples {
        let triangle = mesh
            .indices
            .get(sample.anchor.face as usize)
            .ok_or("sample face outside mesh")?;
        sample.anchor.validate_weights()?;
        triangles.push(triangle.map(|i| {
            let index = &mut remap[i as usize];
            if *index == usize::MAX {
                *index = active.len();
                active.push(i as usize);
            }
            *index
        }));
    }
    let result = run("response", |out| {
        ids(out, [samples.len(), columns, active.len()])?;
        for (sample, vertices) in samples.iter().zip(triangles) {
            ids(out, vertices)?;
            floats(out, sample.anchor.barycentric.map(f64::from))?;
            floats(out, sample.gradient)?;
        }
        let stride = 3 * columns;
        for i in active {
            for x in &vectors[i * stride..(i + 1) * stride] {
                out.write_all(&x.to_le_bytes())?;
            }
        }
        out.flush()
    })?;
    let (device, data) = response(&result)?;
    Ok((device, singles(data, samples.len() * columns)?))
}
