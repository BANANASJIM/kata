//! A directed curve has a material parameter independent of the sampling budget.
use std::collections::BTreeMap;

use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::{Row, apply, solve};
use crate::loft;

pub const ARC_TOLERANCE_M: &str = "1e-6";
/// How near to its points or its surface a curve is drawn where nobody says.
pub const TOLERANCE_M: f64 = 1.5e-4;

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
    let minimum = 2 + usize::from(closed);
    if points.len() < minimum {
        return Err(format!(
            "too few curve points ({}): supply at least {minimum} distinct points",
            points.len()
        ));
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
    /// The curve on the other side of x = 0, with the same control names.
    #[must_use]
    pub fn mirrored(&self) -> Self {
        let flip = |[x, y, z]: [f64; 3]| [-x, y, z];
        Self {
            order: self.order.clone(),
            controls: self.controls.iter().map(|(name, &p)| (name.clone(), flip(p))).collect(),
            tangents: self.tangents.map(|t| t.map(flip)),
            closed: self.closed,
            linear: self.linear,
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
            // Only a three-control loop repeats a pole in a cubic row.
            let mut row = loft::periodic(t, self.points.len()).to_vec();
            if self.points.len() == 3 {
                return super::blend([(1., &row)]);
            }
            row.sort_unstable_by_key(|&(i, _)| i);
            row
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

    // All observations on a span share these four evaluations of the loft basis.
    fn derivatives(&self, i: usize) -> impl Fn(f64) -> (DVec3, DVec3) {
        let a = self.knots[i];
        let b = self.knots[i + 1];
        let h = (b - a) / 3.;
        let [p, s] = [a, b].map(|u| self.point(u));
        let [q, r] = if self.curve.linear {
            [p, s]
        } else {
            [a + h, b - h].map(|u| self.point(u))
        };
        let d = q - p;
        let e = (r - q) - d;
        let f = (s - r) - (r - q) - e;
        move |t| {
            if self.curve.linear {
                return ((s - p) / (b - a), DVec3::ZERO);
            }
            let x = (t - a) / h;
            let first = d + e * (x - 0.5) + f * (x - 1.).powi(2).mul_add(0.5, -1. / 6.);
            (first / h, (e + f * (x - 1.)) / (h * h))
        }
    }

    #[must_use]
    pub fn direction(&self, t: f64) -> DVec3 {
        let (d, dd) = self.derivatives(span(&self.knots, t))(t);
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
            let derivatives = self.derivatives(i);
            let bend = derivatives(a).1.length().max(derivatives(b).1.length());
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
        let (d, dd) = self.derivatives(span(&self.knots, u))(u);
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
            return Err(format!(
                "distance outside the curve: choose s_m between 0 and {} metres, got {s}",
                self.length()
            ));
        }
        Ok(interpolate(&self.s, &self.t, s))
    }
}

/// Curve parameters for `points` that bring the controls closer together where the points turn: half of the
/// parameter goes by length and half by turn, measured between chords half as long as one of `spans` steps so that
/// ripples smaller than that do not count.
fn gathered(points: &[[f64; 3]], chord: &[f64], spans: usize, closed: bool) -> Vec<f64> {
    let at = |s: f64| {
        let s = if closed { s.rem_euclid(1.) } else { s.clamp(0., 1.) };
        let i = chord.partition_point(|&c| c <= s) - 1;
        let start = DVec3::from(points[i]);
        let (next, end) = if i + 1 < points.len() {
            (points[i + 1], chord[i + 1])
        } else {
            (points[0], 1.)
        };
        if end > chord[i] {
            start.lerp(next.into(), (s - chord[i]) / (end - chord[i]))
        } else {
            start
        }
    };
    let reach = 0.5 / spans as f64;
    let turn = |s: f64| {
        let [before, after] = [at(s) - at(s - reach), at(s + reach) - at(s)];
        if before == DVec3::ZERO || after == DVec3::ZERO {
            0.
        } else {
            before.angle_between(after)
        }
    };
    let mut passed = vec![0.];
    for pair in chord.windows(2) {
        let share = turn(f64::midpoint(pair[0], pair[1])) * (pair[1] - pair[0]);
        passed.push(passed[passed.len() - 1] + share);
    }
    let last = chord[chord.len() - 1];
    let total = turn(f64::midpoint(last, 1.)).mul_add(1. - last, passed[passed.len() - 1]);
    if total <= f64::EPSILON.sqrt() {
        return chord.to_vec();
    }
    chord
        .iter()
        .zip(passed)
        .map(|(&s, p)| f64::midpoint(s, p / total))
        .collect()
}

/// Rounds of fitting and moving the parameters.
const SETTLING: usize = 4;
/// Steps a line is cut into at least, to see what a curve does between the points given.
const STEPS: u32 = 200;
/// Places a curve has to keep to for each control.
const HELD: u32 = 4;
/// Keep noisy, densely sampled paths editable and bound the number of solves.
const MOST_CONTROLS: usize = 100;

/// A curve fitted to points, with the parameter of each and the distances left between them.
#[derive(Serialize)]
pub struct Fitted {
    pub curve: Curve,
    pub t: Vec<f64>,
    pub rms_m: f64,
    pub max_m: f64,
    pub worst: usize,
    /// Given where the fit chose the controls.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub warnings: Option<Vec<String>>,
}

/// The points with more between them on a smooth line through them, and the row of each point given. Knots go by the
/// root of the distance, which keeps such a line from looping between uneven points (Yuksel et al., "On the
/// Parameterization of Catmull-Rom Curves", 2009).
fn filled(points: &[[f64; 3]], chord: &[f64], closed: bool, minimum: u32) -> (Vec<[f64; 3]>, Vec<usize>) {
    let count = points.len();
    let steps = count - usize::from(!closed);
    let lap = if closed { 2 } else { 0 };
    let row: Vec<_> = (0..count + 2 * lap)
        .map(|k| DVec3::from(points[(k + count * lap - lap) % count]))
        .collect();
    let mut knots = vec![0.];
    for pair in row.windows(2) {
        knots.push(knots[knots.len() - 1] + pair[0].distance(pair[1]).sqrt());
    }
    let (mut line, mut given) = (Vec::new(), Vec::new());
    for i in 0..steps {
        given.push(line.len());
        line.push(points[i]);
        let end = chord.get(i + 1).copied().unwrap_or(1.);
        let parts = (minimum..=STEPS)
            .find(|&k| (end - chord[i]) * f64::from(STEPS) <= f64::from(k))
            .unwrap_or(STEPS);
        let (a, b) = (knots[i + lap], knots[i + lap + 1]);
        line.extend((1..parts).map(|k| {
            let x = (b - a).mul_add(f64::from(k) / f64::from(parts), a);
            apply(&loft::hermite(&knots, x, true), &row).to_array()
        }));
    }
    if !closed {
        given.push(line.len());
        line.push(points[count - 1]);
    }
    (line, given)
}

/// A smooth line through `points`, with straight steps between many places on it.
///
/// A given point is called by its row and a place between two by how far on it is: "3.5" lies halfway from "3" to "4".
/// A line that ends where it starts closes.
pub fn through(points: &[[f64; 3]]) -> Result<Curve, String> {
    let closed = points.len() > 3 && points.first() == points.last();
    let points = &points[..points.len() - usize::from(closed)];
    let (line, given) = filled(points, &chord(points, closed)?, closed, 1);
    let mut order = Vec::with_capacity(line.len());
    for (i, &row) in given.iter().enumerate() {
        let end = given.get(i + 1).copied().unwrap_or(line.len());
        order.push(i.to_string());
        order.extend((row + 1..end).map(|k| {
            let place = i as f64 + (k - row) as f64 / (end - row) as f64;
            format!("{place:.3}").trim_end_matches('0').to_owned()
        }));
    }
    Ok(Curve {
        controls: order.iter().cloned().zip(line).collect(),
        order,
        closed,
        linear: true,
        tangents: None,
    })
}

/// End tangents with the length that suits a parameter from 0 to 1, from directions of any length.
fn paced(tangents: Option<[[f64; 3]; 2]>, points: &[[f64; 3]]) -> Result<Option<[[f64; 3]; 2]>, String> {
    let length: f64 = points.windows(2).map(|p| DVec3::from(p[0]).distance(p[1].into())).sum();
    let scale = |t| -> Result<_, String> {
        let way = DVec3::from(t).try_normalize().ok_or("a tangent needs a direction")?;
        Ok((way * length).to_array())
    };
    tangents.map(|[a, b]| Ok([scale(a)?, scale(b)?])).transpose()
}

/// Move each parameter to the place of the curve nearest to its point, one Gauss-Newton step at a time (Hoschek,
/// "Intrinsic Parametrization for Approximation", 1988), so that a fit pays only for the distance to the curve and not for
/// how fast it runs.
fn settled(path: &Path<'_>, t: &[f64], points: &[[f64; 3]]) -> Vec<f64> {
    let derivatives: Vec<_> = (0..path.spans()).map(|i| path.derivatives(i)).collect();
    let last = t.len() - 1;
    (0..t.len())
        .map(|i| {
            if i == 0 || i == last && !path.curve.closed {
                return t[i];
            }
            let along = derivatives[span(&path.knots, t[i])](t[i]).0;
            let step = (DVec3::from(points[i]) - path.point(t[i])).dot(along) / along.length_squared();
            // Halfway at most, so that the points keep their order.
            let after = if i == last { 1. } else { t[i + 1] };
            let step = if step.is_finite() { step } else { 0. };
            t[i] + step.clamp((t[i - 1] - t[i]) * 0.45, (after - t[i]) * 0.45)
        })
        .collect()
}

/// The largest distance from the curve to the way between two neighbouring points, half way between them.
fn between(path: &Path<'_>, t: &[f64], points: &[[f64; 3]]) -> (f64, usize) {
    let count = points.len();
    (0..count - usize::from(!path.curve.closed))
        .map(|i| {
            let [a, b] = [points[i], points[(i + 1) % count]].map(DVec3::from);
            let place = path.point(f64::midpoint(t[i], t.get(i + 1).copied().unwrap_or(1.)));
            ((place - a).distance(project_segment(place - a, b - a)), i)
        })
        .max_by(|a, b| a.0.total_cmp(&b.0))
        .expect("a step")
}

/// The fewest controls that keep the curve within `tolerance` of the points and of a smooth line through them, named
/// `name.0`, `name.1` and so on. Where that takes too many, the best fit and a warning.
pub fn fit_within(
    given: &[[f64; 3]],
    name: &str,
    closed: bool,
    tangents: Option<[[f64; 3]; 2]>,
    tolerance: f64,
) -> Result<Fitted, String> {
    if !(tolerance.is_finite() && tolerance > 0.) {
        return Err("tolerance_m must be positive".into());
    }
    let distances = chord(given, closed)?;
    let (line, rows) = filled(given, &distances, closed, 1);
    let mut best = fit_samples(&line, &rows, name, closed, tangents, tolerance)?;
    if best.max_m > tolerance {
        let (dense, indices) = filled(given, &distances, closed, HELD);
        if dense.len() > line.len() {
            let retry = fit_samples(&dense, &indices, name, closed, tangents, tolerance)?;
            if retry.max_m < best.max_m {
                best = retry;
            }
        }
    }
    best.warnings = Some(Vec::new());
    if best.max_m > tolerance {
        best.warnings = Some(vec![format!(
            "{} controls leave the curve {:.2} mm off near point {}, more than tolerance_m allows; cut the line there into two curves, or raise tolerance_m",
            best.curve.order.len(),
            best.max_m * 1e3,
            best.worst
        )]);
    }
    Ok(best)
}

fn fit_samples(
    points: &[[f64; 3]],
    rows: &[usize],
    name: &str,
    closed: bool,
    tangents: Option<[[f64; 3]; 2]>,
    tolerance: f64,
) -> Result<Fitted, String> {
    let tangents = paced(tangents, points)?;
    let chord = chord(points, closed)?;
    let least = 2 + usize::from(closed);
    let mut best: Option<Fitted> = None;
    // Index spacing keeps short, sharply turning spans at the ends of long pleats represented.
    let mut uniform = Vec::with_capacity(points.len());
    let spans = rows.len() - usize::from(!closed);
    for i in 0..spans {
        let steps = rows.get(i + 1).copied().unwrap_or(points.len()) - rows[i];
        uniform.extend((0..steps).map(|j| (i as f64 + j as f64 / steps as f64) / spans as f64));
    }
    if !closed {
        uniform.push(1.);
    }
    for count in least..=(points.len() / HELD as usize).clamp(least, MOST_CONTROLS) {
        let names: Vec<_> = (0..count).map(|i| format!("{name}.{i}")).collect();
        for mut t in [
            chord.clone(),
            gathered(points, &chord, count - usize::from(!closed), closed),
            uniform.clone(),
        ] {
            for round in 0..SETTLING {
                // Given for the parameter that goes by length.
                let paced = tangents.map(|[a, b]| {
                    let pace = |i: usize| (chord[i + 1] - chord[i]) / (t[i + 1] - t[i]);
                    [a.map(|v| v * pace(0)), b.map(|v| v * pace(points.len() - 2))]
                });
                let mut fit = fit_at(points, t, names.clone(), closed, paced)?;
                let path = fit.curve.path()?;
                t = if round + 1 < SETTLING {
                    settled(&path, &fit.t, points)
                } else {
                    Vec::new()
                };
                let (off, i) = between(&path, &fit.t, points);
                if off > fit.max_m {
                    (fit.max_m, fit.worst) = (off, i);
                }
                if best.as_ref().is_none_or(|b| fit.max_m < b.max_m) {
                    best = Some(fit);
                }
            }
        }
        if best.as_ref().is_some_and(|b| b.max_m <= tolerance) {
            break;
        }
    }
    let mut best = best.ok_or("too few curve points")?;
    best.t = rows.iter().map(|&row| best.t[row]).collect();
    best.worst = rows.partition_point(|&row| row <= best.worst) - 1;
    Ok(best)
}

pub fn fit(
    points: &[[f64; 3]],
    names: Vec<String>,
    closed: bool,
    tangents: Option<[[f64; 3]; 2]>,
) -> Result<Fitted, String> {
    if points.len() < names.len() {
        return Err("give at least one observation per control".into());
    }
    let t = chord(points, closed)?;
    fit_at(points, t, names, closed, paced(tangents, points)?)
}

fn fit_at(
    points: &[[f64; 3]],
    t: Vec<f64>,
    names: Vec<String>,
    closed: bool,
    tangents: Option<[[f64; 3]; 2]>,
) -> Result<Fitted, String> {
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
    let delta = solve::step(&terms, &free, &poles)?;
    for ((name, point), dx) in curve.order.iter().zip(&mut poles).zip(delta) {
        *point += dx;
        curve.controls.insert(name.clone(), point.to_array());
    }
    let errors: Vec<_> = terms
        .iter()
        .map(|term| term.goal.distance(apply(term.row, &poles)))
        .collect();
    let rms_m = (errors.iter().map(|v| v * v).sum::<f64>() / errors.len() as f64).sqrt();
    let worst = errors
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .expect("observations");
    let (worst, &max_m) = worst;
    Ok(Fitted {
        curve,
        t,
        rms_m,
        max_m,
        worst,
        warnings: None,
    })
}
