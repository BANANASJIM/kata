use std::collections::BTreeMap;
use std::sync::LazyLock;

use indexmap::IndexMap;
use serde::{Deserialize, Serialize};

use crate::within;

pub const STANDARD: &str = include_str!("../../../assets/standard.json");

static BUNDLED: LazyLock<Standard> =
    LazyLock::new(|| serde_json::from_str(STANDARD).expect("the bundled standard parses"));

#[must_use]
pub fn standard() -> &'static Standard {
    &BUNDLED
}

#[derive(Debug, Serialize, Deserialize)]
pub struct Standard {
    pub name: String,
    pub version: u32,
    pub skeleton: Skeleton,
    pub rest: Rest,
    pub regions: BTreeMap<String, Vec<String>>,
    pub part_path: String,
    pub parts: BTreeMap<String, PartType>,
    pub expressions: Expressions,
    pub inference: Inference,
    pub geometry: Geometry,
    /// How each built-in column of a part carries through topology changes.
    pub attributes: BTreeMap<String, crate::Spec>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skeleton {
    pub joints: Vec<Joint>,
    pub clavicle_pivot: ClaviclePivot,
    pub deform: Vec<String>,
    pub sides: BTreeMap<String, f32>,
    pub namespaces: Vec<Namespace>,
    pub unmapped: String,
    pub facing: Facing,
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
pub struct Expressions {
    pub controls: BTreeMap<String, Vec<String>>,
    pub compounds: BTreeMap<String, BTreeMap<String, f32>>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Inference {
    pub name_rejected_below: f32,
    pub skin_role_min: f32,
    pub region_min_faces: f32,
    pub one_side: f32,
    pub joint_landmark_radius: f32,
    pub face: FaceRules,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FaceRules {
    pub frame: [String; 2],
    pub eye: EyeRule,
    pub mouth: MouthRule,
    pub nose: NoseRule,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct EyeRule {
    pub name: String,
    pub rise: f32,
    pub apart: [f32; 2],
    pub width: [f32; 2],
    pub height: [f32; 2],
    pub corners: [String; 2],
    pub edges: [String; 2],
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MouthRule {
    pub name: String,
    pub below: [f32; 2],
    pub apart: f32,
    pub width: [f32; 2],
    pub corners: [String; 2],
    pub edges: [String; 2],
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct NoseRule {
    pub name: String,
    pub below: [f32; 2],
    pub apart: f32,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub status: String,
    pub paths: Vec<String>,
    pub parts: Vec<PartRule>,
    pub method: Method,
    pub metrics: IndexMap<String, Metric>,
    pub profiles: BTreeMap<String, Profile>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartRule {
    pub kind: String,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub regions: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
    pub frame: FrameRule,
    pub chin: Chin,
    pub crown: Crown,
    pub secondary: Vec<String>,
    pub ground: Vec<String>,
    pub segments: BTreeMap<String, Vec<String>>,
    pub widths: Widths,
    pub jaw: Jaw,
    pub loops: Loops,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameRule {
    pub front: Vec<[String; 2]>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chin {
    pub kind: String,
    pub midline: f64,
    pub front_percentile: f64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Crown {
    pub joint: String,
    pub hair: String,
    pub scalp: String,
    pub face: String,
    pub column_width: f64,
    pub column_depth: f64,
    pub front_percentile: f64,
    pub skull_fraction: f64,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Widths {
    pub band: f64,
    pub percentile: f64,
    pub min_points: usize,
    pub min_vertices: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Jaw {
    pub level: f64,
    pub band: f64,
    pub min_points: usize,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loops {
    pub ring_depth: usize,
    pub ring_tolerance: usize,
    pub interior_regions: Vec<String>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub family: String,
    pub unit: Unit,
    pub definition: String,
    #[serde(default)]
    pub joints: Vec<String>,
    #[serde(default)]
    pub kind: Option<String>,
    #[serde(default)]
    pub segment: Option<String>,
    #[serde(default)]
    pub rows: Option<Rows>,
    #[serde(default)]
    pub landmarks: Vec<String>,
}

/// Search rows between `from` and `to` as fractions of the thigh-to-shoulder reach above the thigh joints; `above`
/// and `below` keep only the rows beyond those fractions.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rows {
    pub count: usize,
    pub from: f64,
    pub to: f64,
    #[serde(default)]
    pub above: Option<f64>,
    #[serde(default)]
    pub below: Option<f64>,
    #[serde(default)]
    pub narrowest: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub enum Unit {
    #[serde(rename = "m")]
    Meters,
    #[serde(rename = "H")]
    Head,
    #[serde(rename = "S")]
    Stature,
    #[serde(rename = "ratio")]
    Ratio,
    #[serde(rename = "count")]
    Count,
    #[serde(rename = "deg")]
    Degrees,
    #[serde(rename = "fraction")]
    Fraction,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub inherits: Option<String>,
    pub source: String,
    pub items: BTreeMap<String, Option<Band>>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub target: f64,
    pub band: [Option<f64>; 2],
    pub source: String,
}

impl Standard {
    #[must_use]
    pub fn joint(&self, name: &str) -> Option<&Joint> {
        self.skeleton.joints.iter().find(|joint| joint.name == name)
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
