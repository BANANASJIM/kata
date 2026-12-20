use super::Volume;
use glam::{DMat3, DVec3};
use serde::Deserialize;
use std::collections::BTreeMap;

#[derive(Deserialize)]
#[serde(untagged)]
pub(super) enum Fiber {
    Uniform([f64; 3]),
    Field(Vec<[f64; 3]>),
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

impl Volume {
    pub(super) fn build(&self, rest: &[DVec3]) -> Result<Vec<Cell>, String> {
        if let Fiber::Field(rows) = &self.fiber
            && rows.len() != self.cells.len()
        {
            return Err("supply one fiber direction per cell".into());
        }
        if !self.cell_moduli_pa.is_empty() && self.cell_moduli_pa.len() != self.cells.len() {
            return Err(format!(
                "volume.cell_moduli_pa has {} entries for {} cells",
                self.cell_moduli_pa.len(),
                self.cells.len()
            ));
        }
        for (i, pair) in self.cell_moduli_pa.iter().enumerate() {
            if pair.iter().any(|v| !v.is_finite() || *v <= 0.) {
                return Err(format!(
                    "volume.cell_moduli_pa[{i}] must be positive and finite, got {pair:?}"
                ));
            }
        }
        let s = self.stretch;
        if s.is_nan() || s <= 0. {
            return Err(format!("volume.stretch must be positive, got {s}"));
        }
        if self.cells.is_empty() {
            return Err("volume.cells cannot be empty".into());
        }
        self.cells
            .iter()
            .enumerate()
            .map(|(index, &ids)| {
                let dir = match &self.fiber {
                    Fiber::Uniform(v) => *v,
                    Fiber::Field(v) => v[index],
                };
                let fiber = DVec3::from(dir).try_normalize().ok_or("supply a nonzero fiber")?;
                // Shortens by s along the fibre and widens across it, keeping volume.
                let active = DMat3::IDENTITY * s.sqrt()
                    + DMat3::from_cols(fiber * fiber.x, fiber * fiber.y, fiber * fiber.z) * (s.recip() - s.sqrt());
                if ids.iter().any(|&i| i >= rest.len()) {
                    return Err(format!("invalid node in {ids:?}"));
                }
                let reference = edges(ids.map(|i| rest[i]));
                let volume = reference.determinant() / 6.;
                if volume <= 0. {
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

type Face = [usize; 3];

pub(super) fn boundary(cells: impl Iterator<Item = [usize; 4]>) -> Result<Vec<Face>, String> {
    let mut sides = BTreeMap::new();
    for cell in cells {
        let [a, b, c, d] = cell;
        for mut face in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
            let [first, second, third] = face;
            let winding = (first < second) ^ (second < third) ^ (third < first);
            face.sort_unstable();
            if let Some(previous) = sides.insert(face, Some(winding)) {
                if previous != Some(!winding) {
                    return Err(format!("multiple cells on the same side of face {face:?}"));
                }
                sides.insert(face, None);
            }
        }
    }
    Ok(sides
        .into_iter()
        .filter_map(|([first, second, third], side)| {
            side.map(|odd| {
                if odd {
                    [first, third, second]
                } else {
                    [first, second, third]
                }
            })
        })
        .collect())
}
