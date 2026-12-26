use crate::SemanticPath;
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Axis {
    X,
    Y,
    Z,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum AimAxis {
    PositiveX,
    NegativeX,
    PositiveY,
    NegativeY,
    PositiveZ,
    NegativeZ,
}

impl AimAxis {
    #[must_use]
    pub const fn unit(self) -> [f32; 3] {
        match self {
            Self::PositiveX => [1.0, 0.0, 0.0],
            Self::NegativeX => [-1.0, 0.0, 0.0],
            Self::PositiveY => [0.0, 1.0, 0.0],
            Self::NegativeY => [0.0, -1.0, 0.0],
            Self::PositiveZ => [0.0, 0.0, 1.0],
            Self::NegativeZ => [0.0, 0.0, -1.0],
        }
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Driver {
    pub source: String,
    pub weight: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub roll: Option<Axis>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub aim: Option<AimAxis>,
}

impl Driver {
    #[must_use]
    pub fn extrapolates(&self) -> bool {
        !(0.0..=1.0).contains(&self.weight)
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Coupling {
    pub bind: [f32; 2],
    pub grid: [Vec<f32>; 2],
    pub chain: Vec<Link>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub glide: Option<Glide>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub shapes: Vec<ShapeGrid>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Link {
    pub joint: String,
    pub axes: [[f32; 3]; 3],
    /// Unwrapped Euler samples in degrees, first grid coordinate varying fastest.
    pub angles: Vec<[f32; 3]>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ShapeGrid {
    pub part: SemanticPath,
    pub grid: [Vec<f32>; 2],
    pub keys: Vec<Option<String>>,
}

/// Bind-space support surface and landmarks carried by the second link.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Glide {
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub markers: Vec<[f32; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub prior_m: Option<f32>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub minimum_gap_m: Option<f32>,
    pub iterations: usize,
}
