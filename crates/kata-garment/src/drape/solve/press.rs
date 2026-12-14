//! Press the signed opening angle of each pre-folded crease. Freeze the
//! angular Jacobian once per implicit step, in the current cloth frame.
use super::{Assembly, Draft, Limit, Vec3};
use kata_kernel::hinge::measure;

pub(super) struct Hinge {
    pub(super) ids: [usize; 4],
    pub(super) rest: f32,
    pub(super) weight: f32,
    pub(super) release: f32,
}

pub(super) fn build(a: &Assembly, draft: &Draft) -> Vec<Hinge> {
    let mut hinges = Vec::new();
    let mut press = |line: &[usize], stride: usize, stiffness: f32, memory: f32, release: Option<[f32; 2]>| {
        if stiffness == 0. {
            return;
        }
        let mut distance = 0.;
        for pair in line.windows(2) {
            // The strip diagonal runs from top right to bottom left.
            let (i, j) = (pair[0].min(pair[1]), pair[0].max(pair[1]));
            let vertices = [i, j, i + stride, j - stride];
            let length = a.rest[i].distance(a.rest[j]);
            if let Some((angle, _)) = measure(vertices.map(|v| a.strip.positions[v].into())) {
                let aspect = length / a.rest[i - stride].distance(a.rest[i + stride]);
                let fraction = release.map_or(0., |[lo, hi]| {
                    ((length.mul_add(0.5, distance) - lo) / (hi - lo)).clamp(0., 1.)
                });
                let rest = angle * memory;
                hinges.push(Hinge {
                    ids: vertices.map(|v| a.leader[v]),
                    rest: rest * (1. - fraction),
                    release: rest * fraction,
                    weight: (stiffness * 2. * aspect).sqrt(),
                });
            }
            distance += length;
        }
    };
    for (id, folds) in &a.construction {
        let pleat = draft.panels[id].pleat.as_ref().expect("formed pleat");
        for line in &folds.creases {
            press(line, 1, pleat.press, pleat.memory, pleat.release);
        }
    }
    for hem in &a.hems {
        press(&hem.line, hem.stride.unsigned_abs(), hem.press, 1., None);
    }
    hinges
}

impl Hinge {
    pub(super) fn linearize(&self, x: &[Vec3], limits: &mut [Limit], free: &[bool], remaining: f32) {
        let Some((theta, gradients)) = measure(self.ids.map(|i| x[i])) else {
            return;
        };
        let delta = self.release.mul_add(remaining, self.rest) - theta;
        let error = delta.sin().atan2(delta.cos());
        // Distribute the angular correction over free degrees of freedom
        // in proportion to the squared derivative of the hinge angle.
        let sum: f32 = self
            .ids
            .into_iter()
            .zip(gradients)
            .filter(|(i, _)| free[*i])
            .map(|(_, g)| g.length_squared())
            .sum();
        if sum > 0. {
            for (i, g) in self.ids.into_iter().zip(gradients) {
                if free[i] {
                    limits[i]
                        .presses
                        .push((g * self.weight, self.weight * error * (g.length_squared() / sum)));
                }
            }
        }
    }
}
