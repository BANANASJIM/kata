use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

use super::grid::Grid;
use crate::{Error, review, typed};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Bands {
    pub fine: usize,
    pub broad: usize,
    pub ripple_step: usize,
    pub turn_step: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Hotspots {
    pub radius: usize,
    pub min_samples: f64,
    pub per_sign: usize,
    pub suppress: f64,
    pub min_delta: f64,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Window {
    pub t: [f64; 2],
    pub x: [f64; 2],
}

#[derive(Clone, Copy, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Trace {
    Z,
    AbsX,
    Diagonal,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Settings {
    pub grid: Grid,
    pub min_depth: f64,
    pub min_facing: f64,
    pub bands: Bands,
    pub hotspots: Hotspots,
    pub windows: BTreeMap<String, Window>,
    /// Windows that also get an `.L` and `.R` half.
    pub sided: Vec<String>,
    /// Rim curves, each cut at the given x or, if null, at its mid-width.
    pub openings: BTreeMap<String, Option<f64>>,
    pub curves: BTreeMap<String, Trace>,
    pub slope_stations: usize,
}

impl Settings {
    pub fn load() -> Result<Self, Error> {
        let bundle = crate::bundled::<review::Bundle>("bundled review", review::REVIEW)?;
        typed("bundled face_gap", &bundle.study["face_gap"])
    }
}
