//! Static review sheets of a face gap: PNG pages of the fields, patches, section lines and clay views.
// Pixel positions and colour scales are small whole numbers and fractions.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]

mod change;
mod clay;
mod lines;
mod locate;
mod overview;
mod page;

use image::{Rgba, RgbaImage};
use kata_anatomy::Found;
use kata_view::{RampStop, ramp};
use serde_json::Value;

use super::compare::Gap;
use super::grid::float;
use super::shell::Shell;
use crate::review::Bundle;
use crate::{Error, input};
use page::{Color, Page};

pub(super) const PANELS: [&str; 5] = ["overview", "locate", "lines", "clay", "change"];

pub(super) struct Ctx<'a> {
    pub gap: &'a Gap<'a>,
    pub report: &'a Value,
    pub bundle: &'a Bundle,
    pub title: &'a str,
}

pub(super) fn draw(ctx: &Ctx, panel: &str) -> Result<Vec<u8>, Error> {
    match panel {
        "overview" => overview::draw(ctx),
        "locate" => locate::draw(ctx),
        "lines" => lines::draw(ctx),
        "clay" => clay::draw(ctx),
        "change" => change::draw(ctx),
        _ => Err(input(format!("no panel {panel}; choose one of {}", PANELS.join(", ")))),
    }
}

impl Ctx<'_> {
    pub fn limit(&self, sheet: &str, key: &str) -> f64 {
        self.gap.settings.sheet.limits[sheet][key]
    }

    /// A field as a picture: `color` maps each finite value, and missing ones show the panel colour.
    pub fn picture(&self, values: &[f64], color: impl Fn(f64) -> Color) -> RgbaImage {
        let grid = self.gap.settings.grid;
        let panel = self.bundle.settings.panel;
        RgbaImage::from_fn(
            u32::try_from(grid.width).expect("a grid fits"),
            u32::try_from(grid.height).expect("a grid fits"),
            |x, y| {
                let value = values[y as usize * grid.width + x as usize];
                let [r, g, b] = if value.is_finite() { color(value) } else { panel };
                Rgba([r, g, b, u8::MAX])
            },
        )
    }

    /// Values in `0..=limit` on the heat scale.
    pub fn heat(&self, values: &[f64], limit: f64) -> RgbaImage {
        self.picture(values, |v| ramp(&self.gap.settings.sheet.heat, (v / limit) as f32))
    }

    /// Values in `-limit..=limit` on the signed scale, orange where positive.
    pub fn signed(&self, values: &[f64], limit: f64) -> RgbaImage {
        self.picture(values, |v| ramp(&self.gap.settings.sheet.signed, (v / limit) as f32))
    }

    /// Candidate minus reference, or the pixelwise function of the fields of the shells.
    pub fn each(&self, f: impl Fn(usize) -> f64) -> Vec<f64> {
        (0..self.gap.settings.grid.len()).map(f).collect()
    }
}

/// One picture of a row, with a label above and a colour key or a note below.
struct Panel<'a> {
    pub label: String,
    pub image: RgbaImage,
    pub key: Option<(String, &'a [RampStop], [f32; 2])>,
    pub note: Option<String>,
}

impl<'a> Panel<'a> {
    pub fn new(label: impl Into<String>, image: RgbaImage) -> Self {
        Self {
            label: label.into(),
            image,
            key: None,
            note: None,
        }
    }

    pub fn keyed(mut self, label: String, stops: &'a [RampStop], span: [f32; 2]) -> Self {
        self.key = Some((label, stops, span));
        self
    }

    pub fn noted(mut self, note: String) -> Self {
        self.note = Some(note);
        self
    }
}

/// Pictures side by side from the first column, the cursor moving below the tallest.
fn row(page: &mut Page, panels: &[Panel]) {
    let (top, width) = (page.y, page.style.panel);
    let label = below_label(page) - top;
    let mut bottom = top;
    for (i, panel) in panels.iter().enumerate() {
        let x = page.column(i);
        page.text([x, top], &panel.label, page.style.colors.ink);
        let height = page.image([x, top + label], width, &panel.image);
        let below = top + label + height + page.style.gap / 2;
        if let Some((text, stops, span)) = &panel.key {
            page.key([x, below], text, stops, *span);
        }
        if let Some(note) = &panel.note {
            page.small([x, below], note, page.style.colors.dim);
        }
        bottom = bottom.max(below + page.style.key[1]);
    }
    page.y = bottom + page.style.gap;
}

/// Columns of equal width under a rule, for the numbers of a sheet.
fn table(page: &mut Page, headers: &[&str], rows: &[Vec<(String, Color)>]) {
    let pitch = (page.style.width - 2 * page.style.margin) / headers.len();
    let height = page.style.text.row;
    page.rule();
    for (i, header) in headers.iter().enumerate() {
        page.text([page.style.margin + i * pitch, page.y], header, page.style.colors.dim);
    }
    page.y += height;
    page.rule();
    for cells in rows {
        for (i, (text, color)) in cells.iter().enumerate() {
            page.text([page.style.margin + i * pitch, page.y], text, *color);
        }
        page.y += height;
    }
    page.y += page.style.gap;
}

/// A statistic as text, `-` where it was not observed.
fn number(stats: &Value, key: &str, signed: bool) -> String {
    stats[key].as_f64().map_or_else(
        || "-".to_owned(),
        |v| if signed { format!("{v:+.2}") } else { format!("{v:.2}") },
    )
}

/// The cheek, jaw and other windows of the summary tables.
fn windows<'a>(ctx: &'a Ctx) -> impl Iterator<Item = (&'a str, &'a Value)> {
    ctx.gap
        .settings
        .sheet
        .table
        .iter()
        .map(|name| (name.as_str(), &ctx.report["regions"][name]))
}

fn heading(name: &str) -> String {
    name.replace('_', " ")
}

/// How many pixels a distance in E spans in a panel of the sheet.
fn scale(ctx: &Ctx) -> f64 {
    float(ctx.gap.settings.sheet.panel) / float(ctx.gap.settings.grid.width)
}

/// The points `[x, t, z]` in E of a sampled curve of a shell, none where it was not found.
fn outline(shell: &Shell, key: &str) -> Vec<[f64; 3]> {
    match shell.report.curves.get(key) {
        Some(Found::Known(curve)) => curve.points.iter().map(|p| p.at).collect(),
        _ => Vec::new(),
    }
}

/// Where the picture of a row begins, below its label.
const fn below_label(page: &Page) -> usize {
    page.y + page.line_height() + page.style.gap / 2
}
