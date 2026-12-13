mod measure;
mod subject;

use std::collections::BTreeMap;

use kata_model::{Mapping, PartTree};
use serde::{Deserialize, Serialize};

pub const REPORT_SCHEMA: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no profile {0}; the standard has {1}")]
    Profile(String, String),
    #[error("the standard is inconsistent: {0}")]
    Standard(String),
}

#[derive(Debug, Deserialize)]
pub struct Standard {
    pub version: u32,
    pub geometry: Geometry,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Geometry {
    pub status: String,
    pub joints: Joints,
    pub parts: Vec<PartRule>,
    pub method: Method,
    pub metrics: BTreeMap<String, Metric>,
    pub profiles: BTreeMap<String, Profile>,
    #[serde(skip)]
    pub order: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Joints {
    pub humanoid: Vec<String>,
    pub fingers: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PartRule {
    pub kind: String,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default)]
    pub roles: Vec<String>,
    #[serde(default)]
    pub names: Option<String>,
    #[serde(default)]
    pub regions: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Method {
    pub frame: FrameRule,
    pub chin: Chin,
    pub crown: Crown,
    pub segments: Segments,
    pub widths: Widths,
    pub jaw: Jaw,
    pub loops: Loops,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FrameRule {
    pub left: [String; 2],
    pub front: Vec<[String; 2]>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chin {
    pub midline: f64,
    pub front_percentile: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Crown {
    pub joint: String,
    pub column_width: f64,
    pub column_depth: f64,
    pub front_percentile: f64,
    pub skull_fraction: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Segments {
    pub ground: Vec<String>,
    pub foot: Vec<String>,
    pub hand: Vec<String>,
    pub torso: Vec<String>,
    pub hips: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Widths {
    pub rows: usize,
    pub from: f64,
    pub to: f64,
    pub band: f64,
    pub percentile: f64,
    pub min_points: usize,
    pub min_vertices: usize,
    pub chest_above: f64,
    pub waist_between: [f64; 2],
    pub hip_rows: usize,
    pub hip_reach: f64,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Jaw {
    pub level: f64,
    pub band: f64,
    pub min_points: usize,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Loops {
    pub eye: Vec<String>,
    pub mouth: Vec<String>,
    pub ring_depth: usize,
    pub ring_tolerance: usize,
    pub interior_regions: Vec<String>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Metric {
    pub family: String,
    pub unit: Unit,
    pub definition: String,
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

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Profile {
    #[serde(default)]
    pub inherits: Option<String>,
    pub source: String,
    pub items: BTreeMap<String, Option<Band>>,
}

#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Band {
    pub target: f64,
    pub band: [Option<f64>; 2],
    pub source: String,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Aliases {
    pub joints: Alias<BTreeMap<String, String>>,
    pub parts: Alias<BTreeMap<String, Vec<String>>>,
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Alias<T> {
    pub source: String,
    pub names: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Status {
    Pass,
    Fail,
    Unknown,
}

#[derive(Debug, Default, Serialize)]
pub struct Counts {
    pub pass: usize,
    pub fail: usize,
    pub unknown: usize,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub schema: u32,
    pub profile: String,
    pub status: String,
    pub counts: Counts,
    pub frame: Frame,
    pub items: Vec<Item>,
}

#[derive(Debug, Default, Serialize)]
pub struct Frame {
    pub chin: Option<f64>,
    pub crown: Option<f64>,
    pub ground: Option<f64>,
    pub head: Option<f64>,
    pub stature: Option<f64>,
    pub evidence: Evidence,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Evidence {
    #[serde(skip_serializing_if = "BTreeMap::is_empty")]
    pub joints: BTreeMap<String, String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub parts: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub landmarks: Vec<String>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub notes: Vec<String>,
}

impl Evidence {
    fn merge(&mut self, other: Self) {
        self.joints.extend(other.joints);
        for part in other.parts {
            if !self.parts.contains(&part) {
                self.parts.push(part);
            }
        }
        self.landmarks.extend(other.landmarks);
        self.notes.extend(other.notes);
    }
}

#[derive(Debug, Serialize)]
pub struct Item {
    pub id: String,
    pub family: String,
    pub unit: Unit,
    pub value: Option<f64>,
    pub band: [Option<f64>; 2],
    pub target: f64,
    pub status: Status,
    pub evidence: Evidence,
    pub location: Option<[f64; 3]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub missing: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Row {
    pub id: String,
    pub family: String,
    pub unit: Unit,
    pub value: Option<f64>,
    pub band_min: Option<f64>,
    pub band_max: Option<f64>,
    pub target: f64,
    pub status: Status,
    pub parts: String,
    pub missing: String,
    pub at_x: Option<f64>,
    pub at_y: Option<f64>,
    pub at_z: Option<f64>,
}

impl Item {
    #[must_use]
    pub fn row(&self) -> Row {
        Row {
            id: self.id.clone(),
            family: self.family.clone(),
            unit: self.unit,
            value: self.value,
            band_min: self.band[0],
            band_max: self.band[1],
            target: self.target,
            status: self.status,
            parts: self.evidence.parts.join(" "),
            missing: self.missing.join("; "),
            at_x: self.location.map(|at| at[0]),
            at_y: self.location.map(|at| at[1]),
            at_z: self.location.map(|at| at[2]),
        }
    }
}

impl Standard {
    pub fn parse(text: &str) -> Result<Self, serde_json::Error> {
        let mut standard: Self = serde_json::from_str(text)?;
        let raw: serde_json::Value = serde_json::from_str(text)?;
        standard.geometry.order = raw["geometry"]["metrics"]
            .as_object()
            .map_or_default(|metrics| metrics.keys().cloned().collect());
        Ok(standard)
    }

    pub fn items(&self, profile: &str) -> Result<BTreeMap<String, Band>, Error> {
        let profiles = &self.geometry.profiles;
        let Some(chosen) = profiles.get(profile) else {
            let names: Vec<_> = profiles.keys().map(String::as_str).collect();
            return Err(Error::Profile(profile.into(), names.join(", ")));
        };
        let mut items = match &chosen.inherits {
            Some(parent) if parent == profile => {
                return Err(Error::Standard(format!("profile {profile} inherits itself")));
            }
            Some(parent) => self.items(parent)?,
            None => BTreeMap::new(),
        };
        for (id, band) in &chosen.items {
            if !self.geometry.metrics.contains_key(id) {
                return Err(Error::Standard(format!(
                    "profile {profile} bands {id}, which metrics does not define"
                )));
            }
            match band {
                Some(band) => items.insert(id.clone(), band.clone()),
                None => items.remove(id),
            };
        }
        Ok(items)
    }
}

pub fn conform(
    tree: &PartTree,
    standard: &Standard,
    aliases: &Aliases,
    profile: &str,
    mapping: Option<&Mapping>,
) -> Result<Report, Error> {
    let bands = standard.items(profile)?;
    let geometry = &standard.geometry;
    let subject = subject::Subject::new(tree, geometry, aliases, mapping);
    let frame = measure::frame(&subject);
    let mut counts = Counts::default();
    let mut items = Vec::new();
    for id in geometry.order.iter().filter(|id| bands.contains_key(*id)) {
        let (metric, band) = (&geometry.metrics[id], &bands[id]);
        let measured = measure::metric(&subject, &frame, id)
            .ok_or_else(|| Error::Standard(format!("metric {id} has no measurement in this Kata")))?;
        let item = measure::judge(id, metric, band, measured, &frame, &subject)?;
        match item.status {
            Status::Pass => counts.pass += 1,
            Status::Fail => counts.fail += 1,
            Status::Unknown => counts.unknown += 1,
        }
        items.push(item);
    }
    Ok(Report {
        schema: REPORT_SCHEMA,
        profile: profile.into(),
        status: geometry.status.clone(),
        counts,
        frame: frame.report(&subject),
        items,
    })
}
