use std::collections::BTreeMap;
use std::sync::LazyLock;

use serde::{Deserialize, Serialize};

use crate::{Carry, Level, Spec, VectorTransform, bare_name};

const ATTRIBUTES: &str = include_str!("../../../python/kata/core/attributes.json");

static CORE: LazyLock<CoreStandard> =
    LazyLock::new(|| serde_json::from_str(ATTRIBUTES).expect("the canonical attribute table parses"));

#[must_use]
pub fn core_standard() -> &'static CoreStandard {
    &CORE
}

/// Single canonical geometry attribute table embedded directly from `python/kata/core/attributes.json`.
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
    pub transfer: Carry,
    pub seam: Option<String>,
    pub default: Option<f32>,
    #[serde(default)]
    pub finite: bool,
    pub minimum: Option<f32>,
    pub maximum: Option<f32>,
    #[serde(default)]
    pub unit: UnitSpec,
    #[serde(default)]
    pub transform: Option<VectorTransform>,
    pub space: Option<String>,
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
        if let Some(suffix) = name.strip_prefix("color")
            && !suffix.is_empty()
            && suffix.bytes().all(|b| b.is_ascii_digit())
            && let Some(spec) = table.get("color")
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
            carry: col.transfer,
            unit: col.unit.is_unit(),
        })
    }

    #[must_use]
    pub fn vector_transform(&self, level: Level, name: &str) -> Option<VectorTransform> {
        let name = bare_name(name, level);
        // A direction means the same on points and on their corners, so either can hold it.
        let twin = match level {
            Level::Point => Level::Corner,
            Level::Corner => Level::Point,
            other => other,
        };
        let spec = self.attribute(level, name).or_else(|| self.attribute(twin, name))?;
        let offset = spec.space.as_deref() == Some("vector");
        spec.transform.or_else(|| offset.then_some(VectorTransform::Offset))
    }
}
