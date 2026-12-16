mod measure;
mod subject;

use std::collections::BTreeMap;

use kata_model::standard::{Band, Geometry, Standard, Unit};
use kata_model::{Mapping, PartTree, SemanticPath};
use serde::Serialize;

pub const REPORT_SCHEMA: u32 = 1;

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error("no profile {0}; the standard has {1}")]
    Profile(String, String),
    #[error("the standard is inconsistent: {0}")]
    Standard(String),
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
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub pending: Vec<SemanticPath>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub profile: String,
    pub standard_status: String,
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

pub fn items(geometry: &Geometry, profile: &str) -> Result<BTreeMap<String, Band>, Error> {
    let profiles = &geometry.profiles;
    let Some(chosen) = profiles.get(profile) else {
        let names: Vec<_> = profiles.keys().map(String::as_str).collect();
        return Err(Error::Profile(profile.into(), names.join(", ")));
    };
    let mut items = chosen
        .inherits
        .as_ref()
        .map_or_else(|| Ok(BTreeMap::new()), |parent| items(geometry, parent))?;
    for (id, band) in &chosen.items {
        match band {
            Some(band) => items.insert(id.clone(), band.clone()),
            None => items.remove(id),
        };
    }
    Ok(items)
}

pub fn conform(
    tree: &PartTree,
    standard: &Standard,
    profile: &str,
    mapping: Option<&Mapping>,
) -> Result<Report, Error> {
    let geometry = &standard.geometry;
    let bands = items(geometry, profile)?;
    let subject = subject::Subject::new(tree, standard, mapping);
    let frame = measure::frame(&subject);
    let mut counts = Counts::default();
    let mut items = Vec::new();
    for (id, metric) in &geometry.metrics {
        let Some(band) = bands.get(id) else { continue };
        let measured = measure::metric(&subject, &frame, id, metric)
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
        pending: Vec::new(),
        warnings: Vec::new(),
        profile: profile.into(),
        standard_status: geometry.status.clone(),
        counts,
        frame: frame.report(&subject),
        items,
    })
}
