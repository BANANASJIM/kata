use glam::Vec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Profile {
    Constant(f32),
    Samples(Vec<f32>),
}

impl Default for Profile {
    fn default() -> Self {
        Self::Constant(0.0)
    }
}

impl Profile {
    pub fn values(&self, field: &str, len: usize) -> Result<Vec<f32>, String> {
        match self {
            Self::Constant(value) => Ok(vec![*value; len]),
            Self::Samples(samples) if samples.len() == len => Ok(samples.clone()),
            Self::Samples(samples) => Err(format!(
                "{field} has {} samples; give one number or {len} samples",
                samples.len()
            )),
        }
    }
}

#[derive(Default)]
pub struct Strip {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    seams: Vec<[usize; 2]>,
    pub indices: Vec<[u32; 3]>,
}

impl Strip {
    pub fn row(&mut self, points: &[[f32; 3]], v: f32, first: bool, closed: bool) -> Result<(), String> {
        if points.len() < 2 {
            return Err("a strip needs at least two columns".into());
        }
        if closed {
            self.seams
                .push([self.positions.len(), self.positions.len() + points.len() - 1]);
        }
        let start = u32::try_from(self.positions.len()).map_err(|e| e.to_string())?;
        let n = u16::try_from(points.len() - 1).map_err(|_| "too many columns in strip")?;
        for i in 0..=n {
            self.uvs.push([f32::from(i) / f32::from(n), v]);
            if !first && i < n {
                let b = start + u32::from(i);
                let a = b - u32::from(n) - 1;
                self.indices.extend([[a, b, a + 1], [a + 1, b, b + 1]]);
            }
        }
        self.positions.extend_from_slice(points);
        Ok(())
    }

    #[must_use]
    pub fn finish(self) -> Mesh {
        let mut normals = vec![Vec3::ZERO; self.positions.len()];
        for &face in &self.indices {
            let [a, b, c] = face.map(|i| Vec3::from(self.positions[i as usize]));
            let normal = (b - a).cross(c - a);
            for i in face {
                normals[i as usize] += normal;
            }
        }
        for [a, b] in self.seams {
            let normal = normals[a] + normals[b];
            normals[a] = normal;
            normals[b] = normal;
        }
        Mesh {
            positions: self.positions.into(),
            indices: self.indices.into(),
            normals: Some(normals.into_iter().map(|n| n.normalize_or_zero().to_array()).collect()),
            uvs: Some(self.uvs.into()),
            ..Mesh::default()
        }
    }
}
