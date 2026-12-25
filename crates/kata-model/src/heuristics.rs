use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

const HEURISTICS: &str = include_str!("../../../assets/reference_heuristics.json");

static BUNDLED: LazyLock<Heuristics> =
    LazyLock::new(|| serde_json::from_str(HEURISTICS).expect("the bundled reference heuristics parse"));

/// Thresholds for describing imported parts, from `assets/reference_heuristics.json`.
#[must_use]
pub fn inference() -> &'static Inference {
    &BUNDLED.inference
}

/// The names of the landmarks read on a delivered character, by the part of the body they are on.
pub fn landmarks() -> impl Iterator<Item = (&'static str, Vec<&'static str>)> {
    BUNDLED
        .anatomy
        .targets
        .iter()
        .map(|(target, held)| (target.as_str(), held.landmarks.keys().map(String::as_str).collect()))
}

#[derive(Deserialize)]
struct Heuristics {
    inference: Inference,
    anatomy: Anatomy,
}

#[derive(Deserialize)]
struct Anatomy {
    targets: BTreeMap<String, Target>,
}

#[derive(Deserialize)]
struct Target {
    landmarks: serde_json::Map<String, serde_json::Value>,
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
