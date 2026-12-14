use super::{Shell, Tet};
use glam::DVec3;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::collections::VecDeque;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Settings {
    pub iterations: usize,
    pub history: usize,
    pub tolerance_n: f64,
    pub barrier: f64,
    pub armijo: f64,
}

#[derive(Serialize)]
pub struct Progress {
    pub iterations: usize,
    pub converged: bool,
    pub residual_n: f64,
    pub increment_m: f64,
    pub energy_j: f64,
    pub decrease_j: f64,
}

pub(super) struct Problem<'a> {
    pub settings: &'a Settings,
    pub rest: &'a [DVec3],
    pub fixed: &'a [bool],
    pub mass: &'a [f64],
    pub gravity: DVec3,
    pub scale: &'a [f64],
    pub cells: &'a [Tet],
    pub shell: &'a Shell<'a>,
}

impl Problem<'_> {
    pub fn minimize(
        &self,
        x: &mut [DVec3],
        bonded: bool,
        potential: impl Fn(&[DVec3], &mut [DVec3]) -> f64,
    ) -> Result<(Progress, Value), String> {
        if bonded
            && self.shell.skin.contacts.is_empty()
            && let Some(path) = std::env::var_os("KATA_TISSUE_CUDA")
        {
            return self.solve(&path, x);
        }
        let evaluate = |state: &[DVec3], g: &mut [DVec3]| {
            let energy = potential(state, g);
            for (v, &pin) in g.iter_mut().zip(self.fixed) {
                if pin {
                    *v = DVec3::ZERO;
                }
            }
            energy
        };
        let progress = minimize(self.settings, x, self.scale, evaluate, |a, b| {
            self.cells.iter().all(|t| t.positive_path(a, b))
        })?;
        Ok((progress, Value::Null))
    }
}

fn dot(a: &[DVec3], b: &[DVec3]) -> f64 {
    a.iter().zip(b).map(|(u, &v)| u.dot(v)).sum()
}

fn peak(a: &[DVec3]) -> f64 {
    a.iter().map(|v| v.length_squared()).fold(0., f64::max).sqrt()
}

struct Pair {
    step: Vec<DVec3>,
    change: Vec<DVec3>,
    curvature: f64,
    alpha: f64,
}

fn add(x: &mut [DVec3], y: &[DVec3], scale: f64) {
    for (a, &b) in x.iter_mut().zip(y) {
        *a += b * scale;
    }
}

fn direction(pairs: &mut VecDeque<Pair>, g: &[DVec3], scale: &[f64]) -> Vec<DVec3> {
    let mut d = g.to_vec();
    for pair in pairs.iter_mut().rev() {
        pair.alpha = dot(&pair.step, &d) / pair.curvature;
        add(&mut d, &pair.change, -pair.alpha);
    }
    let gamma = pairs.back().map_or(1., |pair| {
        pair.curvature
            / pair
                .change
                .iter()
                .zip(scale)
                .map(|(v, k)| v.length_squared() / k)
                .sum::<f64>()
    });
    for (v, k) in d.iter_mut().zip(scale) {
        *v *= gamma / k;
    }
    for pair in pairs {
        let beta = dot(&pair.change, &d) / pair.curvature;
        add(&mut d, &pair.step, pair.alpha - beta);
    }
    d
}

pub fn minimize(
    settings: &Settings,
    x: &mut [DVec3],
    scale: &[f64],
    evaluate: impl Fn(&[DVec3], &mut [DVec3]) -> f64,
    valid: impl Fn(&[DVec3], &[DVec3]) -> bool,
) -> Result<Progress, String> {
    let mut g = vec![DVec3::ZERO; x.len()];
    let energy_j = evaluate(x, &mut g);
    if !energy_j.is_finite() || g.iter().any(|v| !v.is_finite()) {
        return Err("invalid initial state, check compressed elements and coincident samples".into());
    }
    let mut progress = Progress {
        iterations: 0,
        converged: false,
        residual_n: peak(&g),
        increment_m: 0.,
        energy_j,
        decrease_j: 0.,
    };
    let mut pairs = VecDeque::new();
    for _ in 0..settings.iterations {
        if progress.residual_n <= settings.tolerance_n {
            break;
        }
        let d = direction(&mut pairs, &g, scale);
        let descent = dot(&g, &d);
        let mut length = 1.;
        let mut trial = x.to_vec();
        let mut next = g.clone();
        let value = loop {
            trial.copy_from_slice(x);
            add(&mut trial, &d, -length);
            next.fill(DVec3::ZERO);
            let value = evaluate(&trial, &mut next);
            if value <= (length * settings.armijo).mul_add(-descent, progress.energy_j)
                && valid(x, &trial)
                && next.iter().all(|v| v.is_finite())
            {
                break value;
            }
            length *= 0.5;
            if length < f64::EPSILON {
                return Ok(progress);
            }
        };
        let mut step = d;
        for v in &mut step {
            *v *= -length;
        }
        progress.increment_m = peak(&step);
        let mut change = next.clone();
        add(&mut change, &g, -1.);
        let curvature = dot(&step, &change);
        if curvature > 0. {
            if pairs.len() == settings.history {
                pairs.pop_front();
            }
            pairs.push_back(Pair {
                step,
                change,
                curvature,
                alpha: 0.,
            });
        }
        x.copy_from_slice(&trial);
        g = next;
        progress.residual_n = peak(&g);
        progress.decrease_j = progress.energy_j - value;
        progress.energy_j = value;
        progress.iterations += 1;
    }
    progress.converged = progress.residual_n <= settings.tolerance_n;
    Ok(progress)
}

pub fn validate(settings: &Settings) -> Result<(), String> {
    if settings.tolerance_n <= 0.
        || settings.history == 0
        || !(0.0..1.).contains(&settings.armijo)
        || !(0.0..=1.).contains(&settings.barrier)
    {
        return Err("use positive force tolerance and history, Armijo in [0,1) and barrier in [0,1]".into());
    }
    Ok(())
}
