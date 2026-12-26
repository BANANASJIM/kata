//! Continuation budgets for prescribed boundary motion.
use glam::DVec3;
use kata_physics::Body;
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Limits {
    displacement_m: f64,
    rotation_deg: f64,
    max_steps: u32,
    pub max_bisections: u32,
}

impl Limits {
    pub fn steps(&self, bodies: &[Body]) -> Option<u32> {
        let mut ratio = 0_f64;
        for body in bodies {
            for group in &body.pin_groups {
                let points = group.points.iter().enumerate().map(|(i, &p)| {
                    let target = group.targets.get(i).unwrap_or(&body.target[p as usize]);
                    (DVec3::from(body.start[p as usize]), DVec3::from(*target))
                });
                ratio = ratio.max(self.motion(points));
            }
        }
        if ratio == 0. {
            return None;
        }
        Some(
            (1..self.max_steps)
                .find(|&n| f64::from(n) >= ratio)
                .unwrap_or(self.max_steps),
        )
    }

    fn motion(&self, points: impl ExactSizeIterator<Item = (DVec3, DVec3)> + Clone) -> f64 {
        let mut distance = 0_f64;
        let (mut a, mut b) = (DVec3::ZERO, DVec3::ZERO);
        for (x, y) in points.clone() {
            distance = distance.max(x.distance(y));
            a += x;
            b += y;
        }
        if distance == 0. {
            return 0.;
        }
        // Compare directions about each group's own centre so a translation never counts as a turn.
        let count = f64::from(u32::try_from(points.len()).expect("point count fits u32"));
        let mut ratio = distance / self.displacement_m;
        for (x, y) in points {
            let (u, v) = (x - a / count, y - b / count);
            let angle = u.cross(v).length().atan2(u.dot(v));
            ratio = ratio.max(angle.to_degrees() / self.rotation_deg);
        }
        ratio
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Body, prepare};
    use kata_model::Mesh;

    #[test]
    fn stationary_translation_rotation_and_cap() {
        let mesh = Mesh {
            positions: [[0., 0., 0.], [0.01, 0., 0.], [0., 0.01, 0.]].into(),
            indices: [[0, 1, 2]].into(),
            ..Mesh::default()
        };
        let (_, mut plate, _) =
            prepare::body(&mesh, &Body::default(), None, false, true, None, (1e6, 1e-6)).expect("plate");
        let limits = Limits {
            displacement_m: 0.02,
            rotation_deg: 20.,
            max_steps: 10,
            max_bisections: 4,
        };
        let steps = |body: &kata_physics::Body| limits.steps(std::slice::from_ref(body));
        assert_eq!(steps(&plate), None);
        plate.target = plate.start.iter().map(|&[x, y, z]| [x + 0.045, y, z]).collect();
        assert_eq!(steps(&plate), Some(3));
        plate.pin_groups[0].targets = plate.start.iter().map(|&[x, y, z]| [-y, x, z]).collect();
        assert_eq!(steps(&plate), Some(5));
        plate.pin_groups[0].targets = vec![[10.; 3]; 3];
        assert_eq!(steps(&plate), Some(limits.max_steps));
    }
}
