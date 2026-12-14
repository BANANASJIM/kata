//! Fit the evaluated patch while suppressing changes in curvature along cage strips.
use super::super::{
    Cage, Row, Settings, Surface, apply, double, fit, float,
    solve::{self, Term},
};
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Request {
    pub strength: f64,
    pub max_error_m: f64,
    #[serde(default)]
    keep: Vec<Border>,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "lowercase")]
enum Border {
    Bottom,
    Top,
    Left,
    Right,
}

impl Request {
    pub(super) fn validate(&self, closed: [bool; 2]) -> Result<(), String> {
        if self.strength <= 0. || self.max_error_m <= 0. {
            return Err("fairness requires positive strength and max_error_m".into());
        }
        if self
            .keep
            .iter()
            .any(|b| closed[usize::from(matches!(b, Border::Bottom | Border::Top))])
        {
            return Err("cannot lock a periodic seam as a border".into());
        }
        Ok(())
    }
}

pub(super) struct Grid<'a> {
    pub cage: &'a Cage,
    pub surface: &'a Surface,
    pub layout: &'a [usize],
    pub width: usize,
    pub sweep: bool,
    pub target: &'a [DVec3],
}

impl Grid<'_> {
    fn locked(&self, index: usize, keep: &[Border]) -> bool {
        keep.iter().any(|b| match b {
            Border::Bottom => index < self.width,
            Border::Top => index >= self.layout.len() - self.width,
            Border::Left => index.is_multiple_of(self.width),
            Border::Right => (index + 1).is_multiple_of(self.width),
        })
    }

    // A sweep must retain each authored profile. Solve for one translation per row.
    fn update(&self, terms: &[Term], free: &[DMat3]) -> Vec<DVec3> {
        let x = &self.cage.positions;
        let iterations = Settings::default().cg_iterations;
        if !self.sweep {
            return solve::step(terms, free, x, iterations);
        }
        let width = self.width.div_ceil(2);
        let mask = free.iter().step_by(width).copied().collect::<Vec<_>>();
        let projected: Vec<Row> = terms
            .iter()
            .map(|term| {
                let mut weights = std::collections::BTreeMap::new();
                for &(id, w) in term.row {
                    *weights.entry(id / width).or_default() += w;
                }
                weights.into_iter().collect()
            })
            .collect();
        let system = terms
            .iter()
            .zip(&projected)
            .map(|(term, row)| Term {
                row,
                metric: term.metric,
                goal: term.goal - apply(term.row, x),
            })
            .collect::<Vec<_>>();
        let delta = solve::step(&system, &mask, &vec![DVec3::ZERO; mask.len()], iterations);
        (0..x.len()).map(|i| delta[i / width]).collect()
    }

    pub fn solve(&self, request: &Request, enforce: bool) -> Result<(Vec<DVec3>, Value), String> {
        let x = &self.cage.positions;
        let mut free = vec![DMat3::IDENTITY; x.len()];
        let mut terms = Vec::new();
        for (j, (&i, &goal)) in self.layout.iter().zip(self.target).enumerate() {
            let row = &self.surface.rows[i];
            if self.locked(j, &request.keep) {
                for &(v, w) in row {
                    if w != 0. {
                        free[v] = DMat3::ZERO;
                    }
                }
            }
            terms.push(Term {
                row,
                goal,
                metric: DMat3::IDENTITY,
            });
        }
        let strips = fit::fair_strips(self.cage, &[]);
        terms.extend(strips.iter().map(|row| Term {
            row,
            goal: DVec3::ZERO,
            metric: DMat3::IDENTITY * request.strength,
        }));
        if self.sweep {
            for row in free.chunks_exact_mut(self.width.div_ceil(2)) {
                if row.contains(&DMat3::ZERO) {
                    row.fill(DMat3::ZERO);
                }
            }
        }
        let dx = self.update(&terms, &free);
        let before = self.surface.positions(x);
        let (mut lower, mut scale) = (0.0_f64, 1.0_f64);
        // The coarse preview reports budget violations without constraining its larger cells.
        if enforce {
            // Intersect the feasible intervals of the sample balls along the proposed update.
            for (&i, &goal) in self.layout.iter().zip(self.target) {
                let r = before[i] - goal;
                let d = apply(&self.surface.rows[i], &dx);
                let a = d.length_squared();
                let b = d.dot(r);
                let c = request.max_error_m.mul_add(-request.max_error_m, r.length_squared());
                if a > 0. {
                    let root = a.mul_add(-c, b * b).max(0.).sqrt();
                    lower = lower.max((-b - root) / a);
                    scale = scale.min((root - b) / a);
                }
            }
        }
        let mut trial = scale;
        let mut best = None;
        loop {
            if trial < lower {
                break;
            }
            let out: Vec<_> = x.iter().zip(&dx).map(|(&p, &d)| double(float(p + trial * d))).collect();
            let after = self.surface.positions(&out);
            let ok = !enforce
                || self
                    .layout
                    .iter()
                    .zip(self.target)
                    .all(|(&i, &q)| after[i].distance(q) <= request.max_error_m);
            if ok
                && fit::preserves_faces(&self.cage.faces, x, &out)
                && fit::preserves_faces(&self.surface.faces, &before, &after)
            {
                best = Some((trial, out));
                lower = trial;
            } else {
                scale = trial;
            }
            let mid = lower.midpoint(scale);
            if scale - lower <= f64::from(f32::EPSILON) {
                break;
            }
            trial = mid;
        }
        let (step, out) = best.ok_or("no fold-free fairing step within max_error_m on this grid")?;
        let energy = |p: &[DVec3]| strips.iter().map(|r| apply(r, p).length_squared()).sum::<f64>();
        let info = json!({"strength":request.strength, "step_fraction":step,"strip_energy_m2":[energy(x),energy(&out)],
                    "preserve_profile":self.sweep,"locked_controls":free.iter().filter(|&&p|p==DMat3::ZERO).count()});
        Ok((out, info))
    }
}
