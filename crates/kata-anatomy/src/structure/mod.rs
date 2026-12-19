//! Layered body structure: settle an atlas skeleton under a skin (L0) and carry its muscles (L1).
//!
//! The target's joints are hints. Long bones stretch only their shafts; rigid parts scale uniformly. Metres.

pub mod align;
pub mod attach;
mod bones;
mod placement;
pub mod settle;

use std::collections::BTreeMap;

use glam::DVec3;
use serde::{Deserialize, Serialize};

pub use align::{Alignment, Body, Kind, Landmarks, Rule, Segment, Side, Transform, Under, align, landmark};
pub use attach::{Bone, Ends, Move, Muscle, carry, find_ends, move_ends, shape_belly, weights};
pub use placement::place;
pub use settle::{Fit, Skin};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Layout {
    /// Source-frame landmarks of the atlas.
    pub landmarks: Landmarks,
    /// How each landmark's target is found.
    pub rules: BTreeMap<String, Rule>,
    /// Placed in order.
    pub segments: Vec<Segment>,
    pub body: Body,
    /// Fraction of a long bone's joint-to-joint length kept unstretched at each end.
    pub ends: f64,
    /// Muscle part path to the segments it spans and any attachment moves.
    pub muscles: BTreeMap<String, Muscle>,
    /// Segment weights fall by e over this distance beyond the nearest bone.
    pub falloff_m: f64,
    /// Source vertices this close to a bone attach to it.
    pub touch_m: f64,
    /// Largest attachment slide.
    pub limit_m: f64,
    /// Which segments settle under the skin, and how.
    pub fit: Fit,
    /// Bones of different segments this close in the source meet at a joint.
    pub joint_m: f64,
}

#[derive(Clone, Copy, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Thresholds {
    /// Deeper than this inside a bone counts as penetration.
    pub depth_m: f64,
    /// Muscle groups nearer than this in the source are adjacent.
    pub adjacent_m: f64,
}

/// Enclosed volume of a closed triangle mesh.
#[must_use]
pub fn volume(points: &[DVec3], faces: &[[u32; 3]]) -> f64 {
    faces
        .iter()
        .map(|f| {
            let [a, b, c] = f.map(|i| points[i as usize]);
            a.dot(b.cross(c))
        })
        .sum::<f64>()
        / 6.0
}

pub use kata_kernel::field::spread;
