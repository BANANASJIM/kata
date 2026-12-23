use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::{Carry, Level, Spec, VectorTransform, bare_name, within};

pub const STANDARD: &str = include_str!("../../../assets/standard.json");
pub const CORE_STANDARD: &str = include_str!("../../../python/kata/core/standard.json");

static BUNDLED: LazyLock<Standard> =
    LazyLock::new(|| serde_json::from_str(STANDARD).expect("the bundled standard parses"));

static CORE: LazyLock<CoreStandard> =
    LazyLock::new(|| serde_json::from_str(CORE_STANDARD).expect("the canonical core standard parses"));

#[must_use]
pub fn standard() -> &'static Standard {
    &BUNDLED
}

#[must_use]
pub fn core_standard() -> &'static CoreStandard {
    &CORE
}

/// Single canonical geometry attribute table embedded directly from `python/kata/core/standard.json`.
#[derive(Debug, Serialize, Deserialize)]
pub struct CoreStandard {
    pub version: u32,
    pub geometry: GeometryStandard,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct GeometryStandard {
    pub point: BTreeMap<String, ColumnSpec>,
    pub corner: BTreeMap<String, ColumnSpec>,
    pub face: BTreeMap<String, ColumnSpec>,
    pub edge: BTreeMap<String, ColumnSpec>,
    pub whole: BTreeMap<String, ColumnSpec>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum UnitSpec {
    #[default]
    None,
    Flag(bool),
    Mode(String),
}

impl UnitSpec {
    #[must_use]
    pub const fn is_unit(&self) -> bool {
        matches!(self, Self::Flag(true) | Self::Mode(_))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct ColumnSpec {
    #[serde(rename = "type")]
    pub dtype: String,
    #[serde(default)]
    pub width: Option<serde_json::Value>,
    pub transfer: String,
    #[serde(default)]
    pub unit: UnitSpec,
    #[serde(default)]
    pub transform: Option<VectorTransform>,
}

impl ColumnSpec {
    #[must_use]
    pub fn carry(&self) -> Option<Carry> {
        match self.transfer.as_str() {
            "linear" => Some(Carry::Linear),
            "linear_in_island" => Some(Carry::LinearInIsland),
            "weights" => Some(Carry::Weights),
            "majority" => Some(Carry::Majority),
            "edge_split" => Some(Carry::EdgeSplit),
            "derive" => Some(Carry::Derive),
            "recompute" => Some(Carry::Recompute),
            _ => None,
        }
    }
}

impl CoreStandard {
    #[must_use]
    pub const fn table(&self, level: Level) -> &BTreeMap<String, ColumnSpec> {
        match level {
            Level::Point => &self.geometry.point,
            Level::Corner => &self.geometry.corner,
            Level::Face => &self.geometry.face,
            Level::Edge => &self.geometry.edge,
            Level::Part => &self.geometry.whole,
        }
    }

    #[must_use]
    pub fn attribute(&self, level: Level, name: &str) -> Option<&ColumnSpec> {
        let name = bare_name(name, level);
        let table = self.table(level);
        if let Some(spec) = table.get(name) {
            return Some(spec);
        }
        if let Some(suffix) = name.strip_prefix("uv")
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
            && let Some(spec) = table.get("uv")
        {
            return Some(spec);
        }
        if let Some((prefix, _)) = name.split_once('/') {
            let wildcard = format!("{prefix}/*");
            if let Some(spec) = table.get(&wildcard) {
                return Some(spec);
            }
        }
        None
    }

    #[must_use]
    pub fn carry_spec(&self, level: Level, name: &str) -> Option<Spec> {
        let col = self.attribute(level, name)?;
        Some(Spec {
            level,
            carry: col.carry()?,
            unit: col.unit.is_unit(),
        })
    }

    #[must_use]
    pub fn vector_transform(&self, level: Level, name: &str) -> Option<VectorTransform> {
        self.attribute(level, name).and_then(|spec| spec.transform)
    }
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
