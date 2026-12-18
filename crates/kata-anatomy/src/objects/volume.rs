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

pub(super) struct Tet {
    pub ids: [usize; 4],
    pub volume: f64,
    inverse: DMat3,
    mu: f64,
    kappa: f64,
}

fn edges([a, b, c, d]: [DVec3; 4]) -> DMat3 {
    DMat3::from_cols(b - a, c - a, d - a)
}

impl Volume {
    pub(super) fn build(&self, nodes: &[DVec3], scale: &mut [f64], mu: f64, kappa: f64) -> Result<Vec<Tet>, String> {
        if let Fiber::Field(rows) = &self.fiber
            && rows.len() != self.cells.len()
        {
            return Err("supply one fiber direction per cell".into());
        }
        let s = self.stretch;
        if s <= 0. {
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
                let active = DMat3::IDENTITY * s.sqrt()
                    + DMat3::from_cols(fiber * fiber.x, fiber * fiber.y, fiber * fiber.z) * (s.recip() - s.sqrt());

                if ids.iter().any(|&i| i >= nodes.len()) {
                    return Err(format!("invalid node in {ids:?}"));
                }
                let rest = edges(ids.map(|i| nodes[i]));
                let volume = rest.determinant() / 6.;
                if volume <= 0. {
                    return Err(format!("cell {ids:?} needs positive reference volume, got {volume}"));
                }
                let inverse = rest.inverse() * active;
                let [u, v, w] = inverse.transpose().to_cols_array_2d().map(DVec3::from);
                for (i, grad) in ids.into_iter().zip([-(u + v + w), u, v, w]) {
                    scale[i] = (volume * (mu + kappa)).mul_add(grad.length_squared(), scale[i]);
                }
                Ok(Tet {
                    ids,
                    volume,
                    inverse,
                    mu,
                    kappa,
                })
            })
            .collect()
    }
}

impl Tet {
    pub(super) fn elastic(&self, x: &[DVec3]) -> DMat3 {
        edges(self.ids.map(|i| x[i])) * self.inverse
    }

    pub(super) fn energy(&self, positions: &[DVec3], gradient: &mut [DVec3], barrier: f64) -> f64 {
        let deformation = self.elastic(positions);
        let (axis_x, axis_y, axis_z) = (deformation.x_axis, deformation.y_axis, deformation.z_axis);
        let cofactor = DMat3::from_cols(axis_y.cross(axis_z), axis_z.cross(axis_x), axis_x.cross(axis_y));
        let det = axis_x.dot(cofactor.x_axis);
        if det <= 0. {
            return f64::INFINITY;
        }
        let dj = det - 1.;
        let mut pressure = self.kappa.mul_add(dj, -self.mu);
        let mut density = (self.kappa * 0.5 * dj).mul_add(
            dj,
            self.mu.mul_add(
                -dj,
                self.mu * 0.5 * (axis_x.length_squared() + axis_y.length_squared() + axis_z.length_squared() - 3.),
            ),
        );
        // A C2 continuation below the specified compression ratio keeps the elastic path orientation preserving.
        if det < barrier {
            let ratio = det / barrier;
            let t = ratio - 1.;
            let penalty = self.kappa * t.powi(3) / ratio.powi(2);
            density = (penalty * 0.5).mul_add(t, density);
            pressure += penalty * (1. + ratio.recip()) / barrier;
        }
        let force = (deformation * self.mu + cofactor * pressure) * self.inverse.transpose() * self.volume;
        let [a, b, c, d] = self.ids;
        gradient[b] += force.x_axis;
        gradient[c] += force.y_axis;
        gradient[d] += force.z_axis;
        gradient[a] -= force.x_axis + force.y_axis + force.z_axis;
        density * self.volume
    }
}

// The determinant along a linear step is cubic. Positive Bernstein coefficients
// certify the whole segment, including a possible dip between positive endpoints.
impl Tet {
    pub(super) fn positive_path(&self, from: &[DVec3], to: &[DVec3]) -> bool {
        let a = self.elastic(from);
        let b = self.elastic(to);
        let mixed = |p: DMat3, q: DMat3| {
            p.x_axis.cross(p.y_axis).dot(q.z_axis)
                + p.y_axis.cross(p.z_axis).dot(q.x_axis)
                + p.z_axis.cross(p.x_axis).dot(q.y_axis)
        };
        mixed(a, b) > 0. && mixed(b, a) > 0.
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
