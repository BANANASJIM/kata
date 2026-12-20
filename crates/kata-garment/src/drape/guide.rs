use super::{Assembly, Id, Vec2, Vec3};
use kata_lib::topology::average_by_leader;
use serde::{Deserialize, Serialize};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fold {
    pub panel: Id,
    pub line: Vec<[f32; 2]>,
    pub width: f32,
    #[serde(default)]
    pub depth: f32,
    #[serde(default)]
    pub post: f32,
    #[serde(default)]
    pub skew: f32,
    #[serde(default)]
    pub taper: f32,
}

impl Fold {
    pub(super) fn validate(&self, name: &Id) -> Result<(), String> {
        if self.line.len() < 2
            || self.width <= 0.0
            || !(0.0..=0.5).contains(&self.taper)
            || self.skew.abs() >= 1.0
            || self.line.windows(2).any(|p| Vec2::from(p[0]) == Vec2::from(p[1]))
        {
            return Err(format!(
                "fold {name}: give distinct consecutive UV points, positive width, taper 0..0.5, |skew| < 1"
            ));
        }
        Ok(())
    }

    #[must_use]
    pub(super) fn weight(&self, uv: [f32; 2]) -> f32 {
        let uv = Vec2::from(uv);
        let mut best = f32::INFINITY;
        let mut side = 0.0;
        let mut along = 0.;
        let mut total = 0.;
        for pair in self.line.windows(2) {
            let start = Vec2::from(pair[0]);
            let d = Vec2::from(pair[1]) - start;
            let from = uv - start;
            let t = (from.dot(d) / d.length_squared()).clamp(0.0, 1.0);
            let dist = (from - t * d).length();
            if dist < best {
                best = dist;
                side = d.normalize().perp_dot(from);
                along = t.mul_add(d.length(), total);
            }
            total += d.length();
        }
        let radius = self.width * self.skew.mul_add(side.signum(), 1.0);
        let r = (best / radius).min(1.0);
        let falloff = |s: f32| (1.0 - s).powi(2) * s.mul_add(2.0, 1.0);
        let end = if self.taper > 0. {
            let t = (along.min(total - along) / (self.taper * total)).clamp(0., 1.);
            falloff(1. - t)
        } else {
            1.
        };
        falloff(r) * end
    }
}

impl Assembly {
    pub(super) fn weld(&self, xyz: &mut [Vec3]) {
        let mut fixed = vec![false; xyz.len()];
        for (i, &r) in self.leader.iter().enumerate() {
            fixed[r] |= self.pinned[i];
        }
        average_by_leader(xyz, &self.leader, |i| self.pinned[i] || !fixed[self.leader[i]]);
    }
}
