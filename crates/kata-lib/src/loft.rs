//! Sparse tensor-product interpolation between nonuniform cross sections.

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::subd::{self, patch::identify};

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub enum Axis {
    Open(Vec<f64>),
    Ring(usize),
}

pub fn check(axis: &[f64], name: &str) -> Result<(), String> {
    if axis.len() < 2 || axis.windows(2).any(|w| w[1] <= w[0]) {
        return Err(format!("{name} needs at least two strictly increasing stations"));
    }
    Ok(())
}

#[derive(Deserialize, Serialize)]
pub struct Grid {
    pub u: Axis,
    pub v: Vec<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub support: Option<[f64; 6]>,
}

#[must_use]
pub fn step(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * t.mul_add(-2., 3.)
}

impl Grid {
    #[must_use]
    pub const fn width(&self) -> usize {
        match &self.u {
            Axis::Open(axis) => axis.len(),
            Axis::Ring(n) => *n,
        }
    }

    pub fn validate(&self) -> Result<(), String> {
        check(&self.v, "v")?;
        match &self.u {
            Axis::Open(u) => check(u, "u")?,
            Axis::Ring(n) if *n >= 3 && u32::try_from(*n).is_ok() => {}
            Axis::Ring(_) => return Err("u needs at least three poles in a ring addressable by u32".into()),
        }
        if let Some([a, b, c, d, e, f]) = self.support
            && (matches!(self.u, Axis::Ring(_)) || a >= b || c >= d || d > e || e >= f)
        {
            return Err("support needs an open u axis, u_full < u_end and v_start < v_full <= v_fade < v_end".into());
        }
        Ok(())
    }

    pub fn names(&self, name: &str) -> impl Iterator<Item = String> {
        let width = self.width();
        (0..width * self.v.len()).map(move |i| format!("{name}.{}.{}", i / width, i % width))
    }

    #[must_use]
    pub fn row(&self, [x, y]: [f64; 2]) -> Vec<(usize, f64)> {
        let gain = self
            .support
            .map_or(1., |[a, b, c, d, e, f]| step(b, a, x) * step(c, d, y) * step(f, e, y));
        if gain == 0. {
            return Vec::new();
        }
        let rows = section(&self.v, y);
        let mut weights = match &self.u {
            Axis::Open(u) => product(&section(u, x), &rows, u.len()),
            Axis::Ring(n) => product(&periodic(x, *n), &rows, *n),
        };
        for (_, w) in &mut weights {
            *w *= gain;
        }
        weights
    }
}

/// Cubic Hermite segments with centered secants and stationary ends.
#[must_use]
pub fn section(knots: &[f64], x: f64) -> Vec<(usize, f64)> {
    hermite(knots, x, false)
}

pub(crate) fn hermite(knots: &[f64], x: f64, end_secants: bool) -> Vec<(usize, f64)> {
    let end = knots.len() - 1;
    let i = knots.partition_point(|&v| v < x).saturating_sub(1).min(end - 1);
    let width = knots[i + 1] - knots[i];
    let t = ((x - knots[i]) / width).clamp(0., 1.);
    let s = 1. - t;
    let mut weights = vec![(i, s * s * t.mul_add(2., 1.)), (i + 1, t * t * s.mul_add(2., 1.))];
    if i > 0 {
        let tangent = s * s * t * width / (knots[i + 1] - knots[i - 1]);
        weights.push((i - 1, -tangent));
        weights[1].1 += tangent;
    } else if end_secants {
        let tangent = s * s * t;
        weights[0].1 -= tangent;
        weights[1].1 += tangent;
    }
    if i + 1 < end {
        let tangent = t * t * s * width / (knots[i + 2] - knots[i]);
        weights.push((i + 2, -tangent));
        weights[0].1 += tangent;
    } else if end_secants {
        let tangent = t * t * s;
        weights[0].1 += tangent;
        weights[1].1 -= tangent;
    }
    weights.retain(|&(_, w)| w != 0.);
    weights
}

fn product(columns: &[(usize, f64)], rows: &[(usize, f64)], width: usize) -> Vec<(usize, f64)> {
    rows.iter()
        .flat_map(|&(j, b)| columns.iter().map(move |&(i, a)| (j * width + i, a * b)))
        .collect()
}

/// Uniform periodic cubic B-spline on a unit turn.
#[must_use]
#[allow(clippy::cast_precision_loss)]
pub fn periodic(t: f64, n: usize) -> [(usize, f64); 4] {
    let phase = t.rem_euclid(1.) * n as f64;
    let s = phase.fract();
    let a = 1. - s;
    let weights = [
        a.powi(3),
        3.0f64.mul_add(s.powi(3), (6. * s).mul_add(-s, 4.)),
        3.0f64.mul_add(a.powi(3), (6. * a).mul_add(-a, 4.)),
        s.powi(3),
    ];
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let start = phase as usize + n - 1;
    std::array::from_fn(|i| ((start + i) % n, weights[i] / 6.))
}

/// Control-pole grid evaluated on explicit `(columns, rows)` stations into a subdivision cage.
#[derive(Deserialize)]
pub struct GridPatch {
    pub grid: Grid,
    pub poles: Vec<Vec<[f64; 3]>>,
    pub columns: Vec<f64>,
    pub rows: Vec<f64>,
}

/// Evaluates `patch` on its `(columns, rows)` stations and returns an identified subdivision cage mesh.
pub fn loft_grid(patch: &GridPatch) -> Result<Mesh, String> {
    patch.grid.validate()?;
    let width = patch.grid.width();
    if patch.poles.len() != patch.grid.v.len() || patch.poles.iter().any(|r| r.len() != width) {
        return Err(format!("expected poles [{}, {width}, 3] in meters", patch.grid.v.len()));
    }
    check(&patch.columns, "columns")?;
    check(&patch.rows, "rows")?;
    let closed = matches!(patch.grid.u, Axis::Ring(_));
    if closed && patch.columns[patch.columns.len() - 1] - patch.columns[0] >= 1. {
        return Err("closed columns must span less than one turn".into());
    }
    let mut points = Vec::with_capacity(patch.rows.len() * patch.columns.len());
    for &v in &patch.rows {
        for &u in &patch.columns {
            let point: DVec3 = patch
                .grid
                .row([u, v])
                .into_iter()
                .map(|(k, w)| DVec3::from_array(patch.poles[k / width][k % width]) * w)
                .sum();
            points.push(point.as_vec3().to_array());
        }
    }
    let mut mesh = subd::cage(&points, patch.columns.len(), closed)?;
    identify(&mut mesh, &patch.columns, &patch.rows);
    Ok(mesh)
}
