//! Joint weights from names and per-vertex amounts.
use std::collections::BTreeMap;

use crate::strip::Profile;
use kata_model::PartTree;
use serde::{Deserialize, Serialize};

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Blend {
    pub target: Driver,
    pub amount: Field,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Driver {
    Joint(String),
    Mix {
        from: Box<Self>,
        to: Box<Self>,
        amount: Field,
    },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(untagged, deny_unknown_fields)]
pub enum Field {
    Profile(Profile),
    Product { ramps: Vec<Ramp> },
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Ramp {
    pub axis: Axis,
    pub start: f32,
    pub end: f32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Axis {
    X,
    Y,
    Z,
}

/// A character's joints, found by standard name through the mapping, then by their own name.
#[derive(Clone, Copy)]
pub struct Joints<'a> {
    names: &'a [String],
    bones: &'a BTreeMap<String, String>,
}

impl<'a> Joints<'a> {
    #[must_use]
    pub fn of(tree: &'a PartTree) -> Self {
        Self {
            names: tree.skeleton.as_ref().map_or(&[], |skeleton| &skeleton.names),
            bones: &tree.mapping.bones,
        }
    }

    fn find(&self, name: &str) -> Result<u16, String> {
        let own = self.bones.get(name).map_or(name, String::as_str);
        let index = self
            .names
            .iter()
            .position(|known| known == own)
            .ok_or_else(|| format!("no joint {name}; joints: {}", self.names.join(", ")))?;
        u16::try_from(index).map_err(|e| e.to_string())
    }
}

pub struct Sample<'a> {
    pub joints: Joints<'a>,
    pub position: [f32; 3],
    pub index: usize,
    pub count: usize,
}

impl Field {
    fn value(&self, sample: &Sample<'_>) -> Result<f32, String> {
        let value = match self {
            Self::Profile(profile) => profile.at("amount", sample.index, sample.count)?,
            Self::Product { ramps } => {
                let mut product = 1.0;
                for ramp in ramps {
                    let [x, y, z] = sample.position;
                    let v = match ramp.axis {
                        Axis::X => x,
                        Axis::Y => y,
                        Axis::Z => z,
                    };
                    let interval = ramp.end - ramp.start;
                    if interval == 0.0 {
                        return Err("blend ramp needs distinct start and end coordinates".into());
                    }
                    product *= ((v - ramp.start) / interval).clamp(0.0, 1.0);
                }
                product
            }
        };
        Ok(value.clamp(0.0, 1.0))
    }
}

impl Driver {
    pub fn add(&self, sample: &Sample<'_>, factor: f32, influences: &mut Vec<(u16, f32)>) -> Result<(), String> {
        match self {
            Self::Joint(name) => influences.push((sample.joints.find(name)?, factor)),
            Self::Mix { from, to, amount } => {
                let t = amount.value(sample)?;
                from.add(sample, (1.0 - t) * factor, influences)?;
                to.add(sample, t * factor, influences)?;
            }
        }
        Ok(())
    }
}

impl Blend {
    pub fn apply(&self, sample: &Sample<'_>, influences: &mut Vec<(u16, f32)>) -> Result<(), String> {
        let t = self.amount.value(sample)?;
        for (_, weight) in &mut *influences {
            *weight *= 1.0 - t;
        }
        self.target.add(sample, t, influences)
    }
}
