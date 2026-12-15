//! Settle bones under a skin: refit a rigid segment by one similarity and solve a chain of long bones joint by
//! joint. Placed targets are soft; bone vertices keep a least distance to the skin.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3, Vec3};
use kata_kernel::least_squares;
use kata_lib::project::Projector;
use serde::{Deserialize, Serialize};

use super::align::Transform;
use crate::Error;

/// Finite-difference step of every parameter.
const STEP: f64 = 1e-6;

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Fit {
    /// Rigid segments refit to the skin by one similarity.
    pub rigid: Vec<String>,
    /// Chains of long segments, each starting at the previous one's end. The first start stays; the other
    /// joints move.
    pub chains: Vec<Vec<String>>,
    /// Least distance from each fitted segment's bones to the skin.
    pub clearance_m: BTreeMap<String, f64>,
    /// Each costs one: a target missed by `target_m`, a rigid turn of `turn_deg` and a bone vertex `hinge_m`
    /// short of its clearance.
    pub target_m: f64,
    pub turn_deg: f64,
    pub hinge_m: f64,
    /// Every stride-th bone vertex is fitted; vertices still short of their clearance join for another round.
    pub stride: usize,
    pub rounds: usize,
    pub iterations: usize,
}

/// A closed, outward-wound skin.
pub struct Skin<'a>(&'a Projector);

impl<'a> Skin<'a> {
    pub fn new(surface: &'a Projector) -> Result<Self, Error> {
        if surface.is_closed() {
            Ok(Self(surface))
        } else {
            Err(Error("the skin is not closed, so its inside is undefined".into()))
        }
    }

    /// Signed distance (positive outside) and its gradient.
    #[must_use]
    pub fn depth(&self, p: DVec3) -> (f64, DVec3) {
        let (hit, normal) = self.0.oriented(p.as_vec3().to_array());
        let signed = f64::from(hit.signed_distance.expect("a closed skin is signed"));
        let away = p - Vec3::from(hit.point).as_dvec3();
        let gradient = if signed == 0.0 {
            normal.unwrap_or(Vec3::ZERO).as_dvec3()
        } else {
            away / signed
        };
        (signed, gradient)
    }
}

/// Source bone vertices, the transform each follows and its clearance.
#[derive(Default)]
pub struct Samples {
    pub points: Vec<DVec3>,
    pub pose: Vec<usize>,
    pub clearance: Vec<f64>,
}

impl Samples {
    pub fn add(&mut self, points: &[DVec3], pose: usize, clearance: f64) {
        self.points.extend_from_slice(points);
        self.pose.resize(self.points.len(), pose);
        self.clearance.resize(self.points.len(), clearance);
    }

    fn placed(&self, i: usize, transforms: &[Transform]) -> DVec3 {
        transforms[self.pose[i]].apply(self.points[i])
    }
}

/// Soft-target residuals, already divided by their scales, and one transform per sample pose.
type Posed = (Vec<f64>, Vec<Transform>);

struct Problem<'a, F> {
    samples: &'a Samples,
    skin: &'a Skin<'a>,
    fit: &'a Fit,
    pose: F,
}

struct State {
    priors: Vec<f64>,
    points: Vec<DVec3>,
    /// Distance short of the clearance (positive when too close) and its gradient.
    short: Vec<(f64, DVec3)>,
}

impl State {
    fn residuals(&self, hinge: f64) -> Vec<f64> {
        let mut out = self.priors.clone();
        out.extend(self.short.iter().map(|(d, _)| d.max(0.0) / hinge));
        out
    }
}

impl<F: Fn(&[f64]) -> Result<Posed, Error>> Problem<'_, F> {
    fn state(&self, x: &[f64], keep: &[usize]) -> Result<State, Error> {
        let (priors, transforms) = (self.pose)(x)?;
        let points: Vec<DVec3> = keep.iter().map(|&i| self.samples.placed(i, &transforms)).collect();
        let short = points
            .iter()
            .zip(keep)
            .map(|(p, &i)| {
                let (d, g) = self.skin.depth(*p);
                (d + self.samples.clearance[i], g)
            })
            .collect();
        Ok(State { priors, points, short })
    }

    fn cost(&self, state: &State) -> f64 {
        state.residuals(self.fit.hinge_m).iter().map(|r| r * r).sum()
    }

    fn columns(&self, x: &[f64], keep: &[usize], at: &State) -> Result<Vec<Vec<f64>>, Error> {
        (0..x.len())
            .map(|k| {
                let mut moved = x.to_vec();
                moved[k] += STEP;
                let (priors, transforms) = (self.pose)(&moved)?;
                let mut column: Vec<f64> = priors.iter().zip(&at.priors).map(|(a, b)| (a - b) / STEP).collect();
                column.extend(keep.iter().zip(&at.points).zip(&at.short).map(|((&i, p), (d, g))| {
                    if *d > 0.0 {
                        g.dot(self.samples.placed(i, &transforms) - *p) / STEP / self.fit.hinge_m
                    } else {
                        0.0
                    }
                }));
                Ok(column)
            })
            .collect()
    }

    /// Damped Gauss-Newton over the kept samples.
    fn minimize(&self, mut x: Vec<f64>, keep: &[usize]) -> Result<Vec<f64>, Error> {
        let mut here = self.state(&x, keep)?;
        let mut damping = 1e-3;
        for _ in 0..self.fit.iterations {
            let columns = self.columns(&x, keep, &here)?;
            let negated: Vec<f64> = here.residuals(self.fit.hinge_m).iter().map(|r| -r).collect();
            let current = self.cost(&here);
            loop {
                let penalty: Vec<f64> = columns
                    .iter()
                    .map(|c| (damping * c.iter().map(|v| v * v).sum::<f64>()).sqrt())
                    .collect();
                let step = least_squares::solve(&columns, &negated, &penalty).map_err(Error)?;
                let trial: Vec<f64> = x.iter().zip(&step).map(|(a, b)| a + b).collect();
                // A trial that leaves a long bone no shaft is rejected like one that costs more.
                let better = self.state(&trial, keep).ok().filter(|s| self.cost(s) < current);
                if let Some(there) = better {
                    (x, here) = (trial, there);
                    damping *= 0.3;
                    break;
                }
                damping *= 10.0;
                // No damped step lowers the cost any more: converged.
                if damping > 1e8 {
                    return Ok(x);
                }
            }
        }
        Ok(x)
    }

    /// Minimize on every stride-th sample, then again with the samples still short of their clearance.
    fn settle(&self, x: Vec<f64>) -> Result<Vec<f64>, Error> {
        let all: Vec<usize> = (0..self.samples.points.len()).collect();
        let mut keep: Vec<usize> = all.iter().copied().step_by(self.fit.stride).collect();
        let mut x = x;
        for round in 0..self.fit.rounds {
            x = self.minimize(x, &keep)?;
            if round + 1 == self.fit.rounds {
                break;
            }
            let state = self.state(&x, &all)?;
            let short: Vec<usize> = all
                .iter()
                .filter(|&&i| state.short[i].0 > 0.0 && keep.binary_search(&i).is_err())
                .copied()
                .collect();
            if short.is_empty() {
                break;
            }
            keep.extend(short);
            keep.sort_unstable();
        }
        Ok(x)
    }
}

/// Refit a placed rigid segment by one similarity about its bones' centre; `targets` pairs source landmarks
/// with their soft targets.
pub fn rigid(
    placed: &Transform,
    targets: &[(DVec3, DVec3)],
    samples: &Samples,
    skin: &Skin<'_>,
    fit: &Fit,
) -> Result<Transform, Error> {
    #[allow(clippy::cast_precision_loss)]
    let centre = (0..samples.points.len())
        .map(|i| samples.placed(i, std::slice::from_ref(placed)))
        .sum::<DVec3>()
        / samples.points.len() as f64;
    let turn = fit.turn_deg.to_radians();
    let similar = |x: &[f64]| {
        placed.similar(
            centre,
            x[3].exp(),
            DQuat::from_scaled_axis(DVec3::new(x[0], x[1], x[2])),
            DVec3::new(x[4], x[5], x[6]),
        )
    };
    let pose = |x: &[f64]| -> Result<Posed, Error> {
        let t = similar(x);
        let mut priors: Vec<f64> = targets
            .iter()
            .flat_map(|(source, target)| ((t.apply(*source) - *target) / fit.target_m).to_array())
            .collect();
        priors.extend(x[..3].iter().map(|w| w / turn));
        Ok((priors, vec![t]))
    };
    let problem = Problem {
        samples,
        skin,
        fit,
        pose,
    };
    Ok(similar(&problem.settle(vec![0.0; 7])?))
}

/// Solve the moving joints of a chain from their targets; `place` maps joint positions to the chain's
/// transforms.
pub fn chain(
    targets: &[DVec3],
    place: impl Fn(&[DVec3]) -> Result<Vec<Transform>, Error>,
    samples: &Samples,
    skin: &Skin<'_>,
    fit: &Fit,
) -> Result<Vec<DVec3>, Error> {
    let joints = |x: &[f64]| -> Vec<DVec3> { x.as_chunks::<3>().0.iter().map(|c| DVec3::from_array(*c)).collect() };
    let pose = |x: &[f64]| -> Result<Posed, Error> {
        let priors = joints(x)
            .iter()
            .zip(targets)
            .flat_map(|(j, t)| ((*j - *t) / fit.target_m).to_array())
            .collect();
        Ok((priors, place(&joints(x))?))
    };
    let problem = Problem {
        samples,
        skin,
        fit,
        pose,
    };
    let start = targets.iter().flat_map(DVec3::to_array).collect();
    Ok(joints(&problem.settle(start)?))
}
