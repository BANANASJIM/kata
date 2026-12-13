//! Draw the stroke in one projection and set its depth from another.
//! Expand once so a retouch can move either edge off the original stroke.
use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use kata_lib::strip::Profile;
use serde::{Deserialize, Serialize};

use super::{Id, Lock, Point, Scalp, bulge, island};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mass {
    stroke: Vec<[f32; 4]>,
    tip: Point,
    #[serde(default)]
    tip_span: Point,
    #[serde(default)]
    thickness: f32,
    #[serde(default)]
    roll: Profile,
    #[serde(default = "bulge")]
    bulge: f32,
    #[serde(default = "island")]
    uv: [f32; 4],
}

impl Mass {
    fn lock(&self, scalp: &Scalp) -> Result<Lock, String> {
        let mut centers: Vec<_> = self.stroke.iter().map(|&[x, y, z, _]| Vec3::new(x, y, z)).collect();
        centers.push(self.tip.into());
        let mut left = Vec::new();
        let mut right = Vec::new();
        for (i, row) in self.stroke.iter().enumerate() {
            let tangent = (centers[i + 1] - centers[i.saturating_sub(1)])
                .try_normalize()
                .or_else(|| (centers[i + 1] - centers[i]).try_normalize())
                .ok_or_else(|| format!("stroke {i} has no direction, move the next center or tip"))?;
            let across = Vec3::Z.cross(tangent).try_normalize().unwrap_or(Vec3::X);
            let angle = self.roll.at("roll", i, self.stroke.len())?;
            let span = (Quat::from_axis_angle(tangent, angle.to_radians()) * across) * (row[3] * 0.5);
            let control = |p: Vec3| {
                if i == 0 {
                    p.to_array()
                } else {
                    scalp.local(p.to_array()).to_array()
                }
            };
            left.push(control(centers[i] - span));
            right.push(control(centers[i] + span));
        }
        Ok(Lock {
            left,
            right,
            tip: scalp.local(self.tip).to_array(),
            tip_span: (Vec3::from(self.tip_span) * Vec3::from(scalp.radii)).to_array(),
            thickness: self.thickness,
            ridge: None,
            bulge: self.bulge,
            tilt: 0.,
            uv: self.uv,
            frozen: false,
        })
    }

    pub(super) fn expand(
        masses: &BTreeMap<Id, Self>,
        scalp: &Scalp,
        locks: &mut BTreeMap<Id, Lock>,
    ) -> Result<(), String> {
        for (id, mass) in masses {
            if let std::collections::btree_map::Entry::Vacant(entry) = locks.entry(id.clone()) {
                entry.insert(mass.lock(scalp).map_err(|e| format!("{id}: {e}"))?);
            }
        }
        Ok(())
    }
}
