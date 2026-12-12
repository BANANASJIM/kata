use crate::mesh::vertex_normals;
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
    fn checked(&self, field: &str, len: usize) -> Result<&Self, String> {
        if let Self::Samples(samples) = self
            && samples.len() != len
        {
            return Err(format!(
                "{field} has {} samples; give one number or {len} samples",
                samples.len()
            ));
        }
        Ok(self)
    }

    pub fn at(&self, field: &str, index: usize, len: usize) -> Result<f32, String> {
        match self.checked(field, len)? {
            Self::Constant(value) => Ok(*value),
            Self::Samples(samples) => samples
                .get(index)
                .copied()
                .ok_or_else(|| format!("no {field} sample {index}")),
        }
    }

    pub fn values(&self, field: &str, len: usize) -> Result<Vec<f32>, String> {
        match self.checked(field, len)? {
            Self::Constant(value) => Ok(vec![*value; len]),
            Self::Samples(samples) => Ok(samples.clone()),
        }
    }
}

#[derive(Default)]
pub struct Strip {
    pub positions: Vec<[f32; 3]>,
    pub uvs: Vec<[f32; 2]>,
    columns: usize,
    pub indices: Vec<[u32; 3]>,
}

impl Strip {
    pub fn row(&mut self, points: &[[f32; 3]], v: f32, first: bool) -> Result<(), String> {
        if points.len() < 2 {
            return Err("a strip needs at least two columns".into());
        }
        if !first && self.columns != points.len() {
            return Err(format!(
                "expected {} columns from previous row, got {}; use first to start a strip",
                self.columns,
                points.len()
            ));
        }
        let start = u32::try_from(self.positions.len()).map_err(|e| e.to_string())?;
        let n = u16::try_from(points.len() - 1).map_err(|_| "too many columns in strip")?;
        self.columns = points.len();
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
        let normals = vertex_normals(&self.positions, &self.indices);
        Mesh {
            positions: self.positions.into(),
            indices: self.indices.into(),
            normals: Some(normals),
            uvs: Some(self.uvs.into()),
            ..Mesh::default()
        }
    }
}
