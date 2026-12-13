use std::collections::BTreeMap;

use serde::Serialize;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Status {
    Authored,
    Inferred,
    Composed,
    Missing,
}

#[derive(Debug, Serialize)]
pub struct Item {
    pub name: String,
    pub status: Status,
    pub confidence: f32,
    pub evidence: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub value: Option<String>,
}

impl Item {
    pub fn new(name: impl Into<String>, status: Status, confidence: f32, evidence: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            status,
            confidence,
            evidence: evidence.into(),
            value: None,
        }
    }

    #[must_use]
    pub fn value(self, value: impl Into<String>) -> Self {
        Self {
            value: Some(value.into()),
            ..self
        }
    }
}

#[derive(Debug, Serialize)]
pub struct Part {
    pub path: String,
    pub from: String,
    pub status: Status,
    pub role: Option<String>,
    pub confidence: f32,
    pub evidence: Vec<String>,
    pub regions: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Source {
    pub name: String,
    pub given: bool,
    pub scores: BTreeMap<String, usize>,
}

#[derive(Debug, Default, Serialize)]
pub struct Facing {
    pub turned: bool,
    pub evidence: String,
    pub unskinned: Vec<String>,
}

#[derive(Debug, Default, Serialize)]
pub struct Rest {
    pub name: String,
    pub done: bool,
    pub turned: BTreeMap<String, f32>,
    pub within: Vec<String>,
    pub missing: Vec<String>,
    pub carried: Vec<String>,
    pub left: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Annotation {
    pub standard: u32,
    pub source: Source,
    pub summary: BTreeMap<String, BTreeMap<Status, usize>>,
    pub joints: Vec<Item>,
    pub secondary: BTreeMap<String, usize>,
    pub parts: Vec<Part>,
    pub landmarks: Vec<Item>,
    pub expressions: Vec<Item>,
    pub facing: Facing,
    pub rest: Rest,
    pub normalized: Vec<String>,
    pub losses: Vec<String>,
}

pub fn tally<'a>(statuses: impl Iterator<Item = &'a Status>) -> BTreeMap<Status, usize> {
    let mut counts = BTreeMap::new();
    for status in statuses {
        *counts.entry(*status).or_default() += 1;
    }
    counts
}
