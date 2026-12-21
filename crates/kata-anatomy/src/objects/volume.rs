use glam::{DMat3, DVec3};
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(untagged)]
pub enum Fiber {
    Uniform([f64; 3]),
    Field(Vec<[f64; 3]>),
}

/// Binary volumetric mesh payload passed per solid body from Python to the solver.
#[derive(Clone, Debug)]
pub struct BodyVolume {
    pub cells: Vec<[u32; 4]>,
    pub interior_rest: Vec<[f64; 3]>,
    pub interior_position: Vec<[f64; 3]>,
    pub fiber: Fiber,
    pub stretch: f64,
    pub cell_moduli_pa: Vec<[f64; 2]>,
}

pub(super) struct Cell {
    pub ids: [usize; 4],
    pub volume: f64,
    /// Rest edges inverted, then the inverse active stretch; the elastic deformation is edges(x) * shape.
    pub shape: DMat3,
}

fn edges([a, b, c, d]: [DVec3; 4]) -> DMat3 {
    DMat3::from_cols(b - a, c - a, d - a)
}

impl BodyVolume {
    pub(super) fn build(
        &self,
        rest: &[DVec3],
        fiber: &Fiber,
        stretch: f64,
        cell_moduli_pa: &[[f64; 2]],
    ) -> Result<Vec<Cell>, String> {
        if self.interior_rest.len() != self.interior_position.len() {
            return Err(format!(
                "volume interior_rest ({}) and interior_position ({}) must have the same length",
                self.interior_rest.len(),
                self.interior_position.len()
            ));
        }
        if let Some((i, _)) = self
            .interior_rest
            .iter()
            .enumerate()
            .find(|(_, pt)| pt.iter().any(|v| !v.is_finite()))
        {
            return Err(format!("volume.interior_rest[{i}] must be finite"));
        }
        if let Some((i, _)) = self
            .interior_position
            .iter()
            .enumerate()
            .find(|(_, pt)| pt.iter().any(|v| !v.is_finite()))
        {
            return Err(format!("volume.interior_position[{i}] must be finite"));
        }
        if let Fiber::Field(rows) = fiber
            && rows.len() != self.cells.len()
        {
            return Err("supply one fiber direction per cell".into());
        }
        if !cell_moduli_pa.is_empty() && cell_moduli_pa.len() != self.cells.len() {
            return Err(format!(
                "cell_moduli_pa has {} entries for {} cells",
                cell_moduli_pa.len(),
                self.cells.len()
            ));
        }
        for (i, pair) in cell_moduli_pa.iter().enumerate() {
            if pair.iter().any(|v| !v.is_finite() || *v <= 0.) {
                return Err(format!("cell_moduli_pa[{i}] must be positive and finite, got {pair:?}"));
            }
        }
        if !stretch.is_finite() || stretch <= 0. {
            return Err(format!("stretch must be positive and finite, got {stretch}"));
        }
        if self.cells.is_empty() {
            return Err("volume.cells cannot be empty".into());
        }
        self.cells
            .iter()
            .enumerate()
            .map(|(index, &raw_ids)| {
                let ids = raw_ids.map(|i| i as usize);
                let dir = match fiber {
                    Fiber::Uniform(v) => *v,
                    Fiber::Field(v) => v[index],
                };
                let axis = DVec3::from(dir).try_normalize().ok_or("supply a nonzero fiber")?;
                // Shortens by stretch along the fiber and widens across it, preserving volume.
                let active = DMat3::IDENTITY * stretch.sqrt()
                    + DMat3::from_cols(axis * axis.x, axis * axis.y, axis * axis.z)
                        * (stretch.recip() - stretch.sqrt());
                if ids.iter().any(|&i| i >= rest.len()) {
                    return Err(format!("invalid node in {ids:?}"));
                }
                let reference = edges(ids.map(|i| rest[i]));
                let volume = reference.determinant() / 6.;
                if !volume.is_finite() || volume <= 0. {
                    return Err(format!("cell {ids:?} needs positive reference volume, got {volume}"));
                }
                Ok(Cell {
                    ids,
                    volume,
                    shape: reference.inverse() * active,
                })
            })
            .collect()
    }
}

impl Cell {
    pub(super) fn elastic(&self, x: &[DVec3]) -> DMat3 {
        edges(self.ids.map(|i| x[i])) * self.shape
    }

    pub(super) fn row_major(&self) -> [f64; 9] {
        self.shape.transpose().to_cols_array()
    }
}
