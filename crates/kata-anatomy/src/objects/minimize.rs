use super::{Scene, Settings};
use glam::DVec3;
use lbfgs::Lbfgs;
use serde_json::{Value, json};

pub(super) fn run(scene: &Scene, mut x: Vec<DVec3>, settings: &Settings) -> Result<(Vec<DVec3>, Value), String> {
    let mut history = Lbfgs::new(3 * x.len(), settings.history);
    let mut current = scene.evaluate(&x, settings.barrier)?;
    let initial = current.energy;
    let mut steps = 0;
    let mut stalled = false;
    while current.residual > settings.tolerance_n && steps < settings.iterations {
        let scaled = scene.scale(&x, false);
        let gradient = scene.scale(&current.gradient, true);
        history.update_hessian(&gradient, &scaled);
        let mut direction = gradient.clone();
        history.apply_hessian(&mut direction);
        let slope: f64 = gradient.iter().zip(&direction).map(|(a, b)| a * b).sum();
        let mut alpha = 1.;
        loop {
            let trial: Vec<_> = x
                .iter()
                .zip(direction.as_chunks::<3>().0.iter())
                .zip(&scene.scale)
                .map(|((&p, d), &s)| p - DVec3::from_slice(d) * (alpha / s))
                .collect();
            if scene.safe(&x, &trial) {
                let next = scene.evaluate(&trial, settings.barrier)?;
                if next.energy < (settings.armijo * alpha).mul_add(-slope, current.energy) {
                    x = trial;
                    current = next;
                    break;
                }
            }
            alpha *= 0.5;
            if alpha < f64::EPSILON {
                stalled = true;
                break;
            }
        }
        if stalled {
            break;
        }
        steps += 1;
    }
    let report = json!({"iterations":steps,"converged":current.residual<=settings.tolerance_n,
        "stalled":stalled,"residual_n":current.residual,"energy_j":current.energy,
        "initial_j":initial,"contacts":current.contacts});
    Ok((x, report))
}
