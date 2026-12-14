use glam::{DMat3, DVec3};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Block {
    pub cells: Vec<[usize; 4]>,
    pub density: f64,
    pub mu: f64,
    pub kappa: f64,
    pub fiber: Fiber,
    pub stretch: f64,
}

#[derive(Deserialize)]
#[serde(untagged)]
pub enum Fiber {
    Uniform([f64; 3]),
    Field(Vec<[f64; 3]>),
}

pub struct Tet {
    pub ids: [usize; 4],
    pub volume: f64,
    pub(super) inverse: DMat3,
    pub(super) mu: f64,
    pub(super) kappa: f64,
    fiber: DVec3,
}

fn edges([a, b, c, d]: [DVec3; 4]) -> DMat3 {
    DMat3::from_cols(b - a, c - a, d - a)
}

impl Block {
    pub fn build(&self, nodes: &[DVec3], mass: &mut [f64], scale: &mut [f64]) -> Result<Vec<Tet>, String> {
        if let Fiber::Field(rows) = &self.fiber
            && rows.len() != self.cells.len()
        {
            return Err("supply one fiber direction per cell".into());
        }
        let s = self.stretch;
        if s <= 0. || self.mu <= 0. || self.kappa <= 0. || self.density < 0. || self.cells.is_empty() {
            return Err("expected cells, positive stretch and moduli, nonnegative density".into());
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
                    mass[i] += self.density * volume / 4.;
                    scale[i] = (volume * (self.mu + self.kappa)).mul_add(grad.length_squared(), scale[i]);
                }
                Ok(Tet {
                    ids,
                    volume,
                    inverse,
                    mu: self.mu,
                    kappa: self.kappa,
                    fiber: fiber * s,
                })
            })
            .collect()
    }
}

impl Tet {
    pub fn elastic(&self, x: &[DVec3]) -> DMat3 {
        edges(self.ids.map(|i| x[i])) * self.inverse
    }

    pub fn strain(&self, x: &[DVec3]) -> [f64; 3] {
        let f = self.elastic(x);
        [
            f.determinant(),
            (f * self.fiber).length(),
            (f.transpose() * f - DMat3::IDENTITY)
                .to_cols_array()
                .iter()
                .map(|a| a * a)
                .sum::<f64>()
                .sqrt(),
        ]
    }

    #[cfg(test)]
    pub fn energy(&self, x: &[DVec3], g: &mut [DVec3], barrier: f64) -> f64 {
        let f = self.elastic(x);
        let (u, v, w) = (f.x_axis, f.y_axis, f.z_axis);
        let cofactor = DMat3::from_cols(v.cross(w), w.cross(u), u.cross(v));
        let j = u.dot(cofactor.x_axis);
        if j <= 0. {
            return f64::INFINITY;
        }
        let dj = j - 1.;
        let mut pressure = self.kappa.mul_add(dj, -self.mu);
        let mut density = (self.kappa * 0.5 * dj).mul_add(
            dj,
            self.mu.mul_add(
                -dj,
                self.mu * 0.5 * (u.length_squared() + v.length_squared() + w.length_squared() - 3.),
            ),
        );
        // A C2 continuation below the specified compression ratio keeps the elastic path orientation preserving.
        if j < barrier {
            let ratio = j / barrier;
            let t = ratio - 1.;
            let penalty = self.kappa * t.powi(3) / ratio.powi(2);
            density = (penalty * 0.5).mul_add(t, density);
            pressure += penalty * (1. + ratio.recip()) / barrier;
        }
        let force = (f * self.mu + cofactor * pressure) * self.inverse.transpose() * self.volume;
        let [a, b, c, d] = self.ids;
        g[b] += force.x_axis;
        g[c] += force.y_axis;
        g[d] += force.z_axis;
        g[a] -= force.x_axis + force.y_axis + force.z_axis;
        density * self.volume
    }
}

// The determinant along a linear step is cubic. Positive Bernstein coefficients
// certify the whole segment, including a possible dip between positive endpoints.
impl Tet {
    #[cfg(test)]
    pub fn positive_path(&self, from: &[DVec3], to: &[DVec3]) -> bool {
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
