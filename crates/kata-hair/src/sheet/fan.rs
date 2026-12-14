use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_lib::strip::Profile;
use serde::{Deserialize, Serialize};

use super::{Id, Lock, Mass, Point, Scalp, Style, bulge, island};

#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Fan {
    count: u16,
    #[serde(default = "arc")]
    arc: [f32; 2],
    #[serde(default = "crown")]
    crown: Point,
    #[serde(default)]
    sweep: f32,
    split: Profile,
    hem: Profile,
    #[serde(default)]
    flare: Profile,
    #[serde(default = "bulge")]
    bulge: f32,
    #[serde(default = "island")]
    uv: [f32; 4],
}

/// Replacements use the same controls and IDs as the initial layout.
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relayout {
    pub fan: Option<Fan>,
    #[serde(default)]
    pub masses: BTreeMap<Id, Mass>,
    #[serde(default)]
    pub locks: BTreeMap<Id, Lock>,
}

const fn arc() -> [f32; 2] {
    [-180., 180.]
}
const fn crown() -> Point {
    [0., 1., 0.]
}

impl Fan {
    fn name(i: u16) -> Id {
        format!("fan.{i}").parse().expect("valid path")
    }

    fn lock(&self, scalp: &Scalp, i: u16) -> Result<Lock, String> {
        let [start, end] = self.arc;
        let stride = (end - start) / f32::from(self.count);
        let angle = stride.mul_add(f32::from(i), start);
        let sample = |key, profile: &Profile| profile.at(key, usize::from(i), usize::from(self.count));
        let hem = sample("hem", &self.hem)?;
        let flare = sample("flare", &self.flare)?;
        let mid = stride.mul_add(0.5, angle);
        let point = |theta: f32, y: f32, radius: f32| {
            let (sin, cos) = theta.to_radians().sin_cos();
            Vec3::new(radius * sin, y, radius * cos)
        };
        let edge = |theta: f32, slot: u16| -> Result<Vec<Point>, String> {
            let split = self.split.at("split", usize::from(slot), usize::from(self.count) + 1)?;
            let mut controls = vec![self.crown];
            // Move the parting toward the requested pole and fade the offset at the equator.
            let turn = split.clamp(0., 1.).acos();
            for k in 1..=4_u16 {
                let t = f32::from(k) / 4.;
                let (radius, y) = (t * turn).sin_cos();
                let y = split.min(0.).mul_add(t.powi(4), y);
                let p = point(self.sweep.mul_add(t, theta), y, radius)
                    + (Vec3::from(self.crown) - Vec3::Y) * y.max(0.).powi(2);
                controls.push(scalp.local(p.to_array()).to_array());
            }
            let y = split.midpoint(hem);
            let h = y.max(0.);
            let radius = flare.mul_add(0.25, h.mul_add(-h, 1.).max(0.).sqrt());
            let p = point((mid - theta).mul_add(0.25, theta) + self.sweep, y, radius);
            controls.push(scalp.local(p.to_array()).to_array());
            Ok(controls)
        };
        let tip = point(mid + self.sweep, hem, 1. + flare);
        Ok(Lock {
            left: edge(angle, i)?,
            right: edge(angle + stride, i + 1)?,
            tip: scalp.local(tip.to_array()).to_array(),
            bulge: self.bulge,
            tip_span: [0.; 3],
            thickness: 0.,
            tilt: 0.,
            ridge: None,
            uv: self.uv,
            frozen: false,
        })
    }
}

impl Style {
    pub fn resolve(&mut self) -> Result<(), String> {
        Mass::expand(&self.masses, &self.scalp, &mut self.locks)?;
        self.masses.clear();
        if let Some(fan) = self.fan.take() {
            for i in 0..fan.count {
                let name = Fan::name(i);
                let lock = fan.lock(&self.scalp, i)?;
                if i + 1 < fan.count || (fan.arc[1] - fan.arc[0]).abs() >= 360. {
                    self.forks
                        .push((name.clone(), Fan::name((i + 1) % fan.count), lock.left.len() - 2));
                }
                self.locks.entry(name).or_insert(lock);
            }
        }
        self.validate()?;
        self.share(None, None);
        Ok(())
    }

    pub(super) fn relayout(&mut self, layout: &Relayout, requested: &mut BTreeSet<Id>) -> Result<(), String> {
        let mut proposed = layout.locks.clone();
        Mass::expand(&layout.masses, &self.scalp, &mut proposed)?;
        if let Some(fan) = &layout.fan {
            for i in 0..fan.count {
                proposed.entry(Fan::name(i)).or_insert(fan.lock(&self.scalp, i)?);
            }
        }
        requested.extend(proposed.keys().cloned());
        proposed.retain(|id, _| self.locks.get(id).is_none_or(|lock| !lock.frozen));
        for (name, candidate) in &proposed {
            let old = self
                .locks
                .get_mut(name)
                .ok_or_else(|| format!("no {name}, use hair_layout to add locks"))?;
            old.clone_from(candidate);
        }
        self.validate()?;
        // An untouched neighbour, like a frozen one, keeps its boundary.
        self.share(None, Some(&proposed));
        Ok(())
    }
}
