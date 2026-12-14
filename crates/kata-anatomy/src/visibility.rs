//! Orthographic visibility of triangle anchors in a set of bind meshes.
use crate::cuda::triangles::Triangles;
use crate::cuda::{floats, ids, response, run};
use crate::rays::normalized;
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Views {
    pub directions: Vec<[f64; 3]>,
    #[serde(default)]
    pub occluders: Vec<String>,
    #[serde(default)]
    min_abs_cos: f64,
    #[serde(default)]
    offset_m: f64,
}

pub const GRAZING: u32 = u32::MAX;

impl Views {
    pub fn measure(&self, meshes: &[&Mesh], faces: &[u32], weights: &[[f32; 3]]) -> Result<(String, Vec<u32>), String> {
        if !(0.0..=1.).contains(&self.min_abs_cos) || self.offset_m < 0.0 {
            return Err("min_abs_cos must be in [0,1] and offset_m must be nonnegative".into());
        }
        let surface = meshes.first().ok_or("missing target mesh")?;
        if faces.len() != weights.len() {
            return Err("provide one barycentric row per face index".into());
        }
        for (&face, &barycentric) in faces.iter().zip(weights) {
            if face as usize >= surface.indices.len() {
                return Err("sample face outside target mesh".into());
            }
            Anchor { face, barycentric }.validate_weights()?;
        }
        let directions = normalized(&self.directions)?;
        let vertices = meshes.iter().map(|m| m.positions.len()).sum();
        let triangles = meshes
            .iter()
            .map(|m| Triangles::new(m, None))
            .collect::<Result<Vec<_>, _>>()?;
        let count = triangles.iter().map(Triangles::count).sum();
        if count >= GRAZING as usize {
            return Err("combined triangle addresses exceed the uint32 visibility format".into());
        }
        let result = run("visibility", |out| {
            ids(out, [vertices, count, faces.len(), directions.len()])?;
            floats(out, [self.min_abs_cos, self.offset_m])?;
            floats(out, directions.iter().flat_map(DVec3::to_array))?;
            ids(out, faces.iter().map(|&face| face as usize))?;
            floats(out, weights.iter().flatten().copied().map(f64::from))?;
            for part in &triangles {
                part.write_points(out)?;
            }
            let mut start = 0;
            for (part, mesh) in triangles.iter().zip(meshes) {
                part.write_indices(out, start)?;
                start += mesh.positions.len();
            }
            Ok(())
        })?;
        let (device, data) = response(&result)?;
        let (values, tail) = data.as_chunks::<4>();
        if !tail.is_empty() || values.len() != directions.len() * faces.len() {
            return Err("incomplete CUDA visibility output".into());
        }
        Ok((device, values.iter().copied().map(u32::from_le_bytes).collect()))
    }
}
