//! Artist-tunable spring coefficients, separate from the render material.
use super::{Cut, Draft, Vec2};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, sync::LazyLock};

#[derive(Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fabric {
    pub warp: f32,
    pub weft: f32,
    pub shear: f32,
    pub bend: [f32; 2],
    pub density: f32,
    pub friction: f32,
    pub thickness: f32,
}

static FABRICS: LazyLock<BTreeMap<String, Fabric>> = LazyLock::new(|| {
    serde_json::from_str(include_str!("../../../../assets/fabrics.json")).expect("bundled fabric presets")
});

pub(super) fn presets() -> BTreeMap<String, Fabric> {
    FABRICS.clone()
}

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub(super) enum Material {
    Preset(String),
    Custom(Fabric),
}

impl Cut {
    pub(super) fn material(&self, draft: &Draft) -> Result<Fabric, String> {
        let s = &draft.solve;
        let mut f = match &self.fabric {
            Some(Material::Preset(name)) => *draft
                .fabrics
                .get(name)
                .ok_or_else(|| format!("unknown fabric {name}, see garment_drape defaults"))?,
            Some(Material::Custom(f)) => *f,
            None => Fabric {
                warp: s.stretch,
                weft: s.stretch,
                shear: s.shear,
                bend: [s.bend; 2],
                density: s.density,
                friction: 0.,
                thickness: 0.,
            },
        };
        let scale = self.bend_scale.unwrap_or(1.);
        if scale < 0. || f.bend.into_iter().any(|k| k < 0.) {
            return Err("bend and bend_scale must be nonnegative".into());
        }
        f.bend = f.bend.map(|k| k * scale);
        if !f.bend.into_iter().all(f32::is_finite) {
            return Err("bend_scale must be nonnegative and give finite bending stiffness".into());
        }
        if f.density <= 0.
            || [f.warp, f.weft, f.shear, f.friction, f.thickness]
                .iter()
                .any(|&k| k < 0.)
        {
            return Err("fabric needs positive density and nonnegative stiffness, friction and thickness".into());
        }
        Ok(f)
    }

    // Warp is along material +Y at zero grain. Squared direction cosines
    // interpolate between the two principal stiffnesses on a bias cut.
    pub(super) fn stiffness(&self, edge: Vec2, [warp, weft]: [f32; 2]) -> f32 {
        let axis = Vec2::from_angle(self.grain.to_radians()).perp();
        (warp - weft).mul_add(axis.dot(edge.normalize_or_zero()).powi(2), weft)
    }
}
