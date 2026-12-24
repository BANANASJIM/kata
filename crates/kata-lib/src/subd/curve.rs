//! A directed curve has a material parameter independent of the sampling budget.
use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Row, apply, solve};
use crate::loft;

pub const ARC_TOLERANCE_M: &str = "1e-6";

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Curve {
    pub order: Vec<String>,
    pub controls: BTreeMap<String, [f64; 3]>,
    #[serde(default)]
    pub closed: bool,
    #[serde(default)]
    pub linear: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub tangents: Option<[[f64; 3]; 2]>,
}

pub struct Path<'a> {
    curve: &'a Curve,
    knots: Vec<f64>,
    pub(super) points: Vec<DVec3>,
}

pub fn chord(points: &[[f64; 3]], closed: bool) -> Result<Vec<f64>, String> {
    if points.len() < 2 + usize::from(closed) {
        return Err("too few curve points".into());
    }
    let mut distances = vec![0.];
    for (a, b) in points
        .iter()
        .zip(points.iter().cycle().skip(1))
        .take(points.len() - usize::from(!closed))
    {
        let d = DVec3::from(*a).distance((*b).into());
        if !d.is_finite() || d == 0. {
            return Err("give distinct adjacent points and omit the closing duplicate".into());
        }
        distances.push(distances.last().expect("start") + d);
    }
    let length = distances.pop().ok_or("empty curve")?;
    for s in &mut distances {
        *s /= length;
    }
    if !closed {
        distances.push(1.);
    }
    Ok(distances)
}

impl Curve {
    #[must_use]
    pub fn polyline(points: impl IntoIterator<Item = DVec3>, closed: bool) -> Self {
        let (mut order, mut controls) = (Vec::new(), BTreeMap::new());
        for (i, p) in points.into_iter().enumerate() {
            let name = i.to_string();
            controls.insert(name.clone(), p.to_array());
            order.push(name);
        }
        Self {
            order,
            controls,
            closed,
            linear: true,
            tangents: None,
        }
    }

    pub fn path(&self) -> Result<Path<'_>, String> {
        if self.tangents.is_some() && (self.closed || self.linear) {
            return Err("end tangents require an open cubic curve".into());
        }
        let count = self.order.len();
        if count < 2 + usize::from(self.closed) || self.controls.len() != count {
            return Err(
                "give matching distinct control names, at least two for an open curve or three for a loop".into(),
            );
        }
        let mut seen = std::collections::BTreeSet::new();
        let mut points = Vec::new();
        for name in &self.order {
            if name.is_empty() || !seen.insert(name) {
                return Err("curve control names must be nonempty and unique".into());
            }
            points.push(DVec3::from(
                *self
                    .controls
                    .get(name)
                    .ok_or_else(|| format!("missing control {name}"))?,
            ));
        }
        let spans = count - usize::from(!self.closed);
        Ok(Path {
            curve: self,
            knots: (0..=spans).map(|i| i as f64 / spans as f64).collect(),
            points,
        })
    }
}

pub(super) fn project_segment(relative: DVec3, edge: DVec3) -> DVec3 {
    edge * (relative.dot(edge) / edge.length_squared().max(f64::MIN_POSITIVE)).clamp(0., 1.)
}

pub(super) fn linear(knots: &[f64], t: f64, count: usize) -> Row {
    let i = span(knots, t);
    let f = (t - knots[i]) / (knots[i + 1] - knots[i]);
    vec![(i, 1. - f), ((i + 1) % count, f)]
}

fn span(knots: &[f64], t: f64) -> usize {
    knots
        .partition_point(|&k| k <= t)
        .saturating_sub(1)
        .min(knots.len() - 2)
}

impl Path<'_> {
    /// Number of steps between controls. Control `i` sits at `t = i / spans`.
    #[must_use]
    pub const fn spans(&self) -> usize {
        self.knots.len() - 1
    }

    #[must_use]
    pub fn row(&self, t: f64) -> Row {
        if self.curve.linear {
            linear(&self.knots, t, self.points.len())
        } else if self.curve.closed {
            super::blend([(1., &loft::periodic(t, self.points.len()).to_vec())])
        } else {
            loft::section(&self.knots, t)
        }
    }

    fn offset(&self, t: f64) -> DVec3 {
        let Some([a, b]) = self.curve.tangents else {
            return DVec3::ZERO;
        };
        let h = self.knots[1];
        let weight = |x: f64| x * (1. - x / h).max(0.).powi(2);
        DVec3::from(a) * weight(t) - DVec3::from(b) * weight(1. - t)
    }

    #[must_use]
    pub fn point(&self, t: f64) -> DVec3 {
        apply(&self.row(t), &self.points) + self.offset(t)
    }

    // Recover the cubic on this span from four exact evaluations of the shared loft basis.
    fn derivatives(&self, i: usize, t: f64) -> (DVec3, DVec3) {
        let a = self.knots[i];
        let b = self.knots[i + 1];
        if self.curve.linear {
            return ((self.point(b) - self.point(a)) / (b - a), DVec3::ZERO);
        }
        let h = (b - a) / 3.;
        let x = (t - a) / h;
        let [p, q, r, s] = [a, a + h, b - h, b].map(|u| self.point(u));
        let d = q - p;
        let e = (r - q) - d;
        let f = (s - r) - (r - q) - e;
        let first = d + e * (x - 0.5) + f * (x - 1.).powi(2).mul_add(0.5, -1. / 6.);
        (first / h, (e + f * (x - 1.)) / (h * h))
    }

    #[must_use]
    pub fn direction(&self, t: f64) -> DVec3 {
        let (d, dd) = self.derivatives(span(&self.knots, t), t);
        if self.curve.tangents.is_none() && !self.curve.closed && !self.curve.linear {
            if t <= 0. {
                return dd;
            }
            if t >= 1. {
                return -dd;
            }
        }
        d
    }

    pub fn arc(&self, tolerance: f64) -> Result<ArcTable, String> {
        if !tolerance.is_finite() || tolerance <= 0. {
            return Err("positive chord tolerance_m required".into());
        }
        let mut table = ArcTable {
            t: vec![0.],
            s: vec![0.],
        };
        let mut prev = self.point(0.);
        for (i, span) in self.knots.windows(2).enumerate() {
            let (a, b) = (span[0], span[1]);
            // The chord interpolation error is bounded by max |C''| times h²/8.
            let bend = self.derivatives(i, a).1.length().max(self.derivatives(i, b).1.length());
            let mut parts = 1_u32;
            loop {
                if bend * ((b - a) / f64::from(parts)).powi(2) <= 8. * tolerance {
                    break;
                }
                parts = parts.checked_mul(2).ok_or("chord tolerance too small")?;
            }
            for k in 1..=parts {
                let t = if k == parts {
                    b
                } else {
                    (b - a).mul_add(f64::from(k) / f64::from(parts), a)
                };
                let point = self.point(t);
                table.t.push(t);
                table.s.push(table.length() + point.distance(prev));
                prev = point;
            }
        }
        if table.length() == 0. || !table.length().is_finite() {
            return Err("curve needs finite nonzero length".into());
        }
        Ok(table)
    }

    pub fn sample(&self, t: f64, table: &ArcTable) -> Result<Value, String> {
        if !(0. ..=1.).contains(&t) {
            return Err("curve t outside [0,1]".into());
        }
        let u = if self.curve.closed && t >= 1. { 0. } else { t };
        let (d, dd) = self.derivatives(span(&self.knots, u), u);
        let speed = d.length();
        let regular = speed > f64::EPSILON.sqrt() * table.length();
        let weights: Vec<_> = self
            .row(u)
            .into_iter()
            .filter(|&(_, w)| w != 0.)
            .map(|(i, w)| (&self.curve.order[i], w))
            .collect();
        Ok(json!({"t":t,"s_m":table.distance(t),"point":self.point(u).to_array(),
            "d1":d.to_array(),"d2":dd.to_array(),"tangent":regular.then(||(d/speed).to_array()),
            "curvature_per_m":regular.then(||d.cross(dd).length()/speed.powi(3)),"weights":weights,"offset":self.offset(u).to_array()}))
    }
}

pub struct ArcTable {
    pub t: Vec<f64>,
    s: Vec<f64>,
}

fn interpolate(x: &[f64], y: &[f64], p: f64) -> f64 {
    if p <= 0. {
        return 0.;
    }
    let i = x.partition_point(|&v| v < p);
    let f = (p - x[i - 1]) / (x[i] - x[i - 1]);
    (y[i] - y[i - 1]).mul_add(f, y[i - 1])
}

impl ArcTable {
    #[must_use]
    pub fn length(&self) -> f64 {
        *self.s.last().expect("origin")
    }

    /// Distance from the start to parameter `t`.
    #[must_use]
    pub fn distance(&self, t: f64) -> f64 {
        interpolate(&self.t, &self.s, t)
    }

    pub fn parameter(&self, s: f64) -> Result<f64, String> {
        if !(0. ..=self.length()).contains(&s) {
            return Err("distance outside the curve".into());
        }
        Ok(interpolate(&self.s, &self.t, s))
    }
}

pub fn fit(
    points: &[[f64; 3]],
    names: Vec<String>,
    closed: bool,
    tangents: Option<[[f64; 3]; 2]>,
) -> Result<Value, String> {
    if points.len() < names.len() {
        return Err("give at least one observation per control".into());
    }
    let t = chord(points, closed)?;
    let slope = |i: usize| ((DVec3::from(points[i + 1]) - DVec3::from(points[i])) / (t[i + 1] - t[i])).to_array();
    let mut curve = Curve {
        tangents: tangents.or_else(|| (!closed).then(|| [slope(0), slope(points.len() - 2)])),
        controls: names.iter().map(|n| (n.clone(), points[0])).collect(),
        order: names,
        closed,
        linear: false,
    };
    let path = curve.path()?;
    let rows: Vec<_> = t.iter().map(|&u| path.row(u)).collect();
    let terms: Vec<_> = rows
        .iter()
        .zip(points)
        .zip(&t)
        .map(|((row, &point), &u)| solve::Term {
            row,
            metric: DMat3::IDENTITY,
            goal: DVec3::from(point) - path.offset(u),
        })
        .collect();
    let mut free = vec![DMat3::IDENTITY; curve.order.len()];
    let mut poles = path.points;
    if !closed {
        let end = poles.len() - 1;
        poles[0] = points[0].into();
        poles[end] = points[points.len() - 1].into();
        free[0] = DMat3::ZERO;
        free[end] = DMat3::ZERO;
    }
    let delta = solve::step(&terms, &free, &poles, super::Settings::default().cg_iterations);
    for ((name, point), dx) in curve.order.iter().zip(&mut poles).zip(delta) {
        *point += dx;
        curve.controls.insert(name.clone(), point.to_array());
    }
    let errors: Vec<_> = terms
        .iter()
        .map(|term| term.goal.distance(apply(term.row, &poles)))
        .collect();
    let rms = (errors.iter().map(|v| v * v).sum::<f64>() / errors.len() as f64).sqrt();
    let worst = errors
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("observations");
    Ok(json!({"curve":curve,"t":t,"rms_m":rms,"max_m":worst.1,"worst":worst.0}))
}
