//! Rest-shape adjustments along the same station coordinate as the original taper.
use super::unit_scale;
use glam::{DVec2, DVec3};
use kata_lib::loft;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Section {
    at: f64,
    #[serde(default = "unit_scale")]
    width_scale: f64,
    #[serde(default = "unit_scale")]
    depth_scale: f64,
    #[serde(default)]
    guide_m: [f64; 3],
    #[serde(default)]
    roll_deg: f64,
}

impl Section {
    const fn end(at: f64) -> Self {
        Self {
            at,
            width_scale: unit_scale(),
            depth_scale: unit_scale(),
            guide_m: [0.; 3],
            roll_deg: 0.,
        }
    }
}

#[derive(Default, Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct Sections(Vec<Section>);

impl Sections {
    pub const fn is_empty(&self) -> bool {
        self.0.is_empty()
    }

    pub fn check(&self) -> Result<(), String> {
        let mut last = 0.;
        for s in &self.0 {
            if !(s.at > last && s.at < 1.) {
                return Err(
                    "sections need strictly increasing at fractions between 0 and 1, excluding the fixed ends".into(),
                );
            }
            if !(s.width_scale > 0. && s.depth_scale > 0.) {
                return Err("give positive width_scale and depth_scale in sections".into());
            }
            last = s.at;
        }
        Ok(())
    }

    pub fn shift(&self, t: f64, [width, depth]: [DVec3; 2], radial: DVec2) -> DVec3 {
        if self.is_empty() || t <= 0. || t >= 1. {
            return DVec3::ZERO;
        }
        let i = self.0.partition_point(|s| s.at < t);
        let a = if i == 0 { Section::end(0.) } else { self.0[i - 1] };
        let b = self.0.get(i).copied().unwrap_or_else(|| Section::end(1.));
        let weight = loft::step(a.at, b.at, t);
        let blend = |x: f64, y: f64| (1. - weight).mul_add(x, weight * y);
        let scale = DVec2::new(blend(a.width_scale, b.width_scale), blend(a.depth_scale, b.depth_scale));
        let angle = blend(a.roll_deg, b.roll_deg).to_radians();
        let delta = DVec2::from_angle(angle).rotate(scale * radial) - radial;
        let guide = DVec3::from(a.guide_m).lerp(b.guide_m.into(), weight);
        guide + width * delta.x + depth * delta.y
    }
}
