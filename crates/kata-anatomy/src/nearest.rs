//! Closest points on nondegenerate triangles of a bind mesh.
use crate::cuda::triangles::{self, Hit, Triangles, Word, index};
use crate::cuda::{floats, ids, response, run};
use glam::DVec3;
use kata_model::Mesh;
use serde::Serialize;

#[derive(Serialize)]
pub struct Measurements {
    device: String,
    hits: Vec<Option<Hit>>,
}

fn decode(triangles: &Triangles<'_>, row: &[Word; 11]) -> Option<Hit> {
    let [hit @ .., x, y, z] = *row;
    (index(hit[0]) != triangles.count())
        .then(|| triangles::decode(triangles, &hit, |_| DVec3::from([x, y, z].map(f64::from_le_bytes))))
}

pub fn measure(
    mesh: &Mesh,
    points: &[[f32; 3]],
    region: Option<&str>,
    filter: Option<(&[[f32; 3]], f64)>,
) -> Result<Measurements, String> {
    let triangles = Triangles::new(mesh, region)?;
    if !points.iter().flatten().all(|v| v.is_finite()) {
        return Err("provide finite query points".into());
    }
    if let Some((normals, min_cos)) = filter {
        if normals.len() != points.len()
            || normals
                .iter()
                .any(|n| n.iter().all(|v| *v == 0.) || n.iter().any(|v| !v.is_finite()))
        {
            return Err("provide one finite nonzero normal per point".into());
        }
        if !(-1.0..=1.0).contains(&min_cos) {
            return Err("min_cos must be in [-1, 1]".into());
        }
    }
    let bytes = run("nearest", |out| {
        ids(
            out,
            [
                mesh.positions.len(),
                triangles.count(),
                points.len(),
                usize::from(filter.is_some()),
            ],
        )?;
        floats(out, points.iter().flatten().copied().map(f64::from))?;
        if let Some((normals, min_cos)) = filter {
            floats(out, [min_cos])?;
            floats(out, normals.iter().flatten().copied().map(f64::from))?;
        }
        triangles.write(out)
    })?;
    let (device, data) = response(&bytes)?;
    let (words, tail) = data.as_chunks::<8>();
    let (rows, rest) = words.as_chunks::<11>();
    let hits = if triangles.count() == 0 {
        (0..points.len()).map(|_| None).collect()
    } else {
        if !tail.is_empty() || !rest.is_empty() || rows.len() != points.len() {
            return Err("incomplete CUDA closest points".into());
        }
        rows.iter().map(|row| decode(&triangles, row)).collect()
    };
    Ok(Measurements { device, hits })
}
