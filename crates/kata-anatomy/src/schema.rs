use std::collections::BTreeMap;

use kata_model::{Column, SemanticPath};
use serde::{Deserialize, Serialize};

pub type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(pub(crate) String);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standard {
    pub schema: u32,
    pub scale: String,
    pub targets: BTreeMap<String, Target>,
    pub overlay: serde_json::Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub parts: Vec<SemanticPath>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub openings: Option<Openings>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub chin: Option<Chin>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub facing: Option<Facing>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub body: Option<BodySpec>,
    #[serde(default)]
    pub structures: BTreeMap<String, Structure>,
    #[serde(default)]
    pub landmarks: BTreeMap<String, LandmarkDef>,
    #[serde(default)]
    pub curves: BTreeMap<String, CurveDef>,
    #[serde(default)]
    pub sections: BTreeMap<String, SectionDef>,
    #[serde(default)]
    pub volumes: BTreeMap<String, VolumeDef>,
    #[serde(default)]
    pub metrics: BTreeMap<String, MetricDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bands: Option<Bands>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct BodySpec {
    pub scale_name: String,
    #[serde(default)]
    pub joints: BTreeMap<String, String>,
    #[serde(default)]
    pub torso_sections: BTreeMap<String, TorsoSectionSpec>,
    #[serde(default)]
    pub limb_sections: BTreeMap<String, LimbSectionSpec>,
    #[serde(default)]
    pub cuffs: BTreeMap<String, CuffRoleSpec>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TorsoSectionMode {
    #[default]
    Fixed,
    MinWidth,
    MaxWidth,
    MaxFront,
    MinDepth,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TorsoSectionSpec {
    pub level: f64,
    #[serde(default)]
    pub window: Option<[f64; 2]>,
    #[serde(default)]
    pub step: Option<f64>,
    #[serde(default)]
    pub mode: TorsoSectionMode,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LimbSectionSpec {
    pub from: String,
    pub to: String,
    pub fraction: f64,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CuffSide {
    Midline,
    Left,
    Right,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CuffRoleSpec {
    pub joint: String,
    pub side: CuffSide,
    pub max_radius_n: f64,
    pub min_t: f64,
    pub max_t: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Openings {
    pub eyes: [String; 2],
    pub mouth: String,
    pub closing_expressions: Vec<String>,
    pub opening_expressions: Vec<String>,
    pub width_fraction: [f64; 2],
    pub aspect: [f64; 2],
    pub min_vertices: usize,
    pub mirror: f64,
    pub level: f64,
    pub apart: f64,
    pub closure: f64,
    pub opens: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Facing {
    pub nose: String,
    pub min_wrap: f64,
    pub min_projection: f64,
    pub min_down_slope: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chin {
    pub ahead: f64,
    pub min_drop: f64,
    pub lateral: f64,
    pub behind: f64,
    pub reach: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub help: String,
    #[serde(default)]
    pub landmarks: Vec<String>,
    #[serde(default)]
    pub curves: Vec<String>,
    #[serde(default)]
    pub sections: Vec<String>,
    #[serde(default)]
    pub volumes: Vec<String>,
    #[serde(default)]
    pub metrics: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandmarkDef {
    pub help: String,
    pub structure: String,
    pub find: Find,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Find {
    Chin,
    Opening { of: String, end: End },
    Front([f64; 2]),
    FrontAt(f64),
    Section { of: String, end: Side },
    Support { of: String, at: f64 },
    BodyJoint(String),
    BodySection { of: String, end: BodyEnd },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BodyEnd {
    Left,
    Right,
    Front,
    Back,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Inner,
    Outer,
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

impl Side {
    pub(crate) const fn sign(self) -> f64 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveDef {
    pub help: String,
    pub structure: String,
    pub kind: CurveKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveKind {
    Opening(String),
    Profile(Levels),
    Support(SupportDef),
    Contour(ContourDef),
    BodyCuff(String),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    pub from: f64,
    pub to: f64,
    pub step: f64,
}

impl Levels {
    pub(crate) fn values(self) -> Result<Vec<f64>, String> {
        let span = self.to - self.from;
        if !span.is_finite() || span <= 0.0 || !self.step.is_finite() || self.step <= 0.0 {
            return Err("sampling needs increasing finite levels and a positive step".into());
        }
        let steps = (span / self.step).round().max(1.0);
        if steps > 10_000.0 {
            return Err("too many curve levels; increase the sampling step".into());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok((0..=steps as u32)
            .map(|i| span.mul_add(f64::from(i) / steps, self.from))
            .collect())
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SupportDef {
    pub side: Side,
    pub degrees: f64,
    pub from: f64,
    pub to: f64,
    pub step: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContourDef {
    pub side: Side,
    pub from: f64,
    pub to: f64,
    pub step: f64,
    pub front: Front,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Front {
    pub behind: String,
    pub depth: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionDef {
    pub help: String,
    pub structure: String,
    pub level: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub front: Option<Front>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub degrees: Option<f64>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeDef {
    pub help: String,
    pub structure: String,
    pub above: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDef {
    pub help: String,
    pub unit: String,
    pub of: Measure,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    Opening {
        curves: Vec<String>,
        measure: Shape,
    },
    BelowEyes(String),
    Depth {
        of: String,
        from: String,
    },
    Width(String),
    Ratio {
        of: String,
        to: String,
    },
    Bow {
        curves: Vec<String>,
        at: f64,
    },
    Peak {
        curves: Vec<String>,
    },
    BodyHeightN,
    BodyTotalHeight,
    BodyLegRatio,
    BodyJointSpan {
        a: String,
        b: String,
    },
    BodySectionWidth(String),
    BodySectionCircumference {
        sections: Vec<String>,
    },
    BodySectionRatio {
        of: String,
        to: String,
        circumference: bool,
    },
    BodyBustProjection {
        bust: String,
        reference: String,
    },
    BodyArmAngle {
        upper_l: String,
        lower_l: String,
        upper_r: String,
        lower_r: String,
    },
    BodyCuffVertices(String),
    BodyCuffSymmetryError,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Width,
    Aspect,
    CornerDepth,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bands {
    pub source: String,
    pub pooled: Distribution,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    pub n: u32,
    pub metrics: BTreeMap<String, [f64; 3]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hints {
    #[serde(default)]
    pub turn: bool,
    #[serde(default)]
    pub pitch: f64,
    #[serde(default)]
    pub chin: Option<String>,
    #[serde(default)]
    pub eyes: Option<Eyes>,
    #[serde(default)]
    pub mouth: Option<Outline>,
    #[serde(default)]
    pub blink: Option<String>,
    #[serde(default)]
    pub open: Option<String>,
    #[serde(default)]
    pub joints: BTreeMap<String, [f64; 3]>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eyes {
    #[serde(rename = "L")]
    pub left: Outline,
    #[serde(rename = "R")]
    pub right: Outline,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Outline {
    Prefix(String),
    Ordered(Vec<String>),
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unknown {
    pub unknown: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Found<T> {
    Known(T),
    Unknown(Unknown),
}

impl<T> Found<T> {
    pub(crate) fn missing(reason: impl Into<String>) -> Self {
        Self::Unknown(Unknown { unknown: reason.into() })
    }

    pub const fn known(&self) -> Option<&T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Geometric,
    Confirmed,
    Given,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfacePoint {
    pub part: SemanticPath,
    pub face: u32,
    pub barycentric: [f64; 3],
    pub position: [f64; 3],
    pub at: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scale {
    pub e: f64,
    pub origin: [f64; 3],
    pub axes: [[f64; 3]; 3],
    pub eye_confidence: Confidence,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Landmark {
    #[serde(flatten)]
    pub point: SurfacePoint,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub closed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette_view: Option<[f64; 3]>,
    pub points: Vec<SurfacePoint>,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Section {
    pub level: f64,
    pub width: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub depth: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub circumference_m: Option<f64>,
    pub left: SurfacePoint,
    pub right: SurfacePoint,
    pub support: [f64; 2],
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Position {
    Below,
    Within,
    Above,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Band {
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
    pub n: u32,
    pub position: Position,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    pub value: f64,
    pub unit: String,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
    pub band: Option<Band>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub target: String,
    pub parts: Vec<SemanticPath>,
    pub scale: Found<Scale>,
    pub landmarks: BTreeMap<String, Found<Landmark>>,
    pub curves: BTreeMap<String, Found<Curve>>,
    pub sections: BTreeMap<String, Found<Section>>,
    pub volumes: BTreeMap<String, Unknown>,
    pub metrics: BTreeMap<String, Found<Metric>>,
}
