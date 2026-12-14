use std::collections::BTreeMap;

use kata_view::RampStop;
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
    pub sheet: Sheet,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Text {
    pub title: usize,
    pub body: usize,
    pub small: usize,
    /// Pitch of a table row.
    pub row: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Colors {
    pub background: [u8; 3],
    pub ink: [u8; 3],
    pub dim: [u8; 3],
    pub rule: [u8; 3],
    pub reference: [u8; 3],
    pub candidate: [u8; 3],
    pub baseline: [u8; 3],
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Plot {
    pub width: usize,
    pub height: usize,
    /// Room left of the plot for its value labels.
    pub axis: usize,
    pub pitch: usize,
}

/// The review sheets: page, palette, scales and what each panel shows.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Sheet {
    pub width: usize,
    /// The tallest page; the PNG is cropped to what is drawn.
    pub height: usize,
    pub margin: usize,
    /// Width of one picture.
    pub panel: usize,
    pub gap: usize,
    pub text: Text,
    pub colors: Colors,
    pub heat: Vec<RampStop>,
    pub signed: Vec<RampStop>,
    /// Width and height of a colour key.
    pub key: [usize; 2],
    pub plot: Plot,
    /// Per sheet, the field value that spans the palette.
    pub limits: BTreeMap<String, BTreeMap<String, f64>>,
    /// Views of the clay sheet.
    pub yaws: Vec<f32>,
    pub side_yaw: f32,
    /// Windows of the summary tables, in reading order.
    pub table: Vec<String>,
    /// Brightness of the front clay under the outlines.
    pub dim_front: f32,
    /// Stroke widths of the first line and of the others.
    pub line: [f32; 2],
}

impl Settings {
    pub fn load(bundle: &review::Bundle) -> Result<Self, Error> {
        typed("bundled face_gap", &bundle.study["face_gap"])
    }
}
