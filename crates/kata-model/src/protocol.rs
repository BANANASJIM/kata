use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::within;

const PROTOCOL: &str = include_str!("../../../assets/protocol.json");

static BUNDLED: LazyLock<Protocol> =
    LazyLock::new(|| serde_json::from_str(PROTOCOL).expect("the bundled delivery protocol parses"));

/// The names and rest pose a delivered character follows, from `assets/protocol.json`.
#[must_use]
pub fn protocol() -> &'static Protocol {
    &BUNDLED
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Protocol {
    pub name: String,
    pub version: u32,
    pub skeleton: Skeleton,
    pub rest: Rest,
    pub regions: BTreeMap<String, Vec<String>>,
    pub part_path: String,
    pub parts: BTreeMap<String, PartType>,
    pub expressions: Expressions,
    pub internal_morphs: InternalMorphs,
    pub outline_width: f32,
    /// The mirror symmetry a shadow threshold map needs of its UV chart.
    pub shadow_threshold_uv: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skeleton {
    /// Within this angle of straight, the frame can disambiguate a hinge's bend direction.
    pub straight_tolerance_deg: f64,
    pub joints: Vec<Joint>,
    pub clavicle_pivot: ClaviclePivot,
    pub deform: Vec<String>,
    pub sides: BTreeMap<String, f32>,
    pub namespaces: Vec<Namespace>,
    pub unmapped: String,
    pub facing: Facing,
    /// Where the joint in the middle of a limb points at rest as it begins to bend: an elbow back, a knee forward.
    pub limb_bends: BTreeMap<String, [f32; 3]>,
}

/// Placement for a newly authored shoulder. Imported rest transforms remain authoritative.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ClaviclePivot {
    /// From the midline to the upper arm socket on the same side.
    pub lateral_fraction: f32,
    /// From neck height down to socket height.
    pub drop_fraction: f32,
    /// Contribution of the front skin to the point between the two chest surfaces.
    pub front_weight: f32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joint {
    pub name: String,
    pub parent: Option<String>,
    pub class: String,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Namespace {
    pub prefix: String,
    pub class: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Facing {
    pub pairs: Vec<[String; 2]>,
    pub turn: Turn,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Turn {
    pub axis: [f32; 3],
    pub degrees: f32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rest {
    pub name: String,
    pub tolerance: f32,
    pub aims: Vec<Aim>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Aim {
    pub joint: String,
    pub toward: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub down: Option<f32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub out: Option<f32>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartType {
    #[serde(default)]
    pub sided: bool,
    #[serde(default)]
    pub slots: Vec<String>,
    pub classes: Vec<String>,
    pub accepts: Vec<String>,
    #[serde(default)]
    pub regions: bool,
    #[serde(default)]
    pub landmarks: Landmarks,
    /// How a slot's front faces lie in its image, for agents to read.
    #[serde(default)]
    pub front_uv: BTreeMap<String, serde_json::Value>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Landmarks {
    #[serde(default)]
    pub joints: BTreeMap<String, String>,
    #[serde(default)]
    pub top: BTreeMap<String, String>,
    #[serde(default)]
    pub face: bool,
    #[serde(default)]
    pub centers: Option<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Overlay {
    pub prefixes: Vec<String>,
    pub exclude: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Expressions {
    pub overlays: Vec<Overlay>,
    pub blink_blend: Vec<String>,
    pub controls: BTreeMap<String, Vec<String>>,
    pub compounds: BTreeMap<String, BTreeMap<String, f32>>,
}

/// Morphs a rig drives for itself. They are not expressions, so a character's controls never list them.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct InternalMorphs {
    pub names: Vec<String>,
    /// First segments kept for morphs named by the caller, as in `expression.lift`.
    pub prefixes: Vec<String>,
}

impl Protocol {
    #[must_use]
    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.skeleton.joints.iter().find(|joint| joint.name == name)
    }

    /// The role of a part whose path is one the protocol gives: role, then side, slot and number where it has them.
    #[must_use]
    pub fn part_role(&self, path: &str) -> Option<&str> {
        self.parts
            .iter()
            .filter(|(role, kind)| {
                let Some(rest) = path.strip_prefix(role.as_str()) else {
                    return false;
                };
                let mut segments = rest.split('.').skip(1).peekable();
                if kind.sided {
                    segments.next_if(|segment| self.skeleton.sides.contains_key(*segment));
                }
                segments.next_if(|segment| kind.slots.iter().any(|slot| slot == segment));
                segments.next_if(|segment| segment.chars().all(|c| c.is_ascii_digit()));
                within(path, role) && segments.next().is_none()
            })
            .max_by_key(|(role, _)| role.len())
            .map(|(role, _)| role.as_str())
    }

    #[must_use]
    pub fn is_expression(&self, name: &str) -> bool {
        self.expressions.compounds.contains_key(name)
            || self
                .expressions
                .controls
                .values()
                .any(|names| names.iter().any(|known| known == name))
    }

    #[must_use]
    pub fn namespace(&self, name: &str) -> Option<&Namespace> {
        self.skeleton
            .namespaces
            .iter()
            .find(|space| within(name, &space.prefix))
    }

    #[must_use]
    pub fn side_named(&self, sign: f32) -> Option<&str> {
        self.skeleton
            .sides
            .iter()
            .find(|(_, side)| side.signum() == sign.signum())
            .map(|(name, _)| name.as_str())
    }

    #[must_use]
    pub fn side_segment<'a>(&self, name: &'a str) -> Option<&'a str> {
        name.split('.')
            .find(|segment| self.skeleton.sides.contains_key(*segment))
    }

    #[must_use]
    pub fn side(&self, name: &str) -> Option<f32> {
        self.skeleton.sides.get(self.side_segment(name)?).copied()
    }
}
