//! Signed differences with numbered patch centres, rim and outline overlays, landmark and rim displacements.
use super::super::grid::float;
use super::super::settings::Trace;
use super::page::{Color, Page};
use super::{Ctx, Panel, below_label, clay, number, outline, row, scale, table};
use crate::Error;
use image::Rgba;

const FIELDS: [(&str, usize, &str, &str); 3] = [
    ("z", 0, "Depth / + ahead", "%E"),
    ("ripple", 2, "Ripple / + bend", "deg"),
    ("turn", 3, "Turn / + structure", "deg"),
];
/// Patches listed per field: this many of each sign.
const SHOWN: usize = 2;

fn dimmed(mut image: image::RgbaImage, by: f32) -> image::RgbaImage {
    for pixel in image.pixels_mut() {
        let Rgba([r, g, b, a]) = *pixel;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let dim = |c: u8| (f32::from(c) * by).round() as u8;
        *pixel = Rgba([dim(r), dim(g), dim(b), a]);
    }
    image
}

pub(super) fn draw(ctx: &Ctx) -> Result<Vec<u8>, Error> {
    let gap = ctx.gap;
    let style = &gap.settings.sheet;
    let colors = &style.colors;
    let mut page = Page::new(
        style,
        &format!("{} / Locate", ctx.title),
        &[
            "Signed differences, candidate minus reference. Orange means more, blue means less.",
            "Patches show the strongest examples of both signs.",
        ],
    );
    let mut panels = Vec::new();
    for (key, index, label, unit) in FIELDS {
        let limit = ctx.limit("locate", key);
        let delta = ctx.each(|i| gap.fields[1][index][i] - gap.fields[0][index][i]);
        panels.push(Panel::new(label, ctx.signed(&delta, limit)).keyed(
            format!("-{limit} to +{limit} {unit}"),
            &style.signed,
            [-1.0, 1.0],
        ));
    }
    let front = dimmed(clay::front(ctx, &gap.shells[1], 0.0, false)?, style.dim_front);
    panels.push(Panel::new("Front / outlines", front).noted("Reference (cyan) and candidate (orange)".to_owned()));
    let top = below_label(&page);
    row(&mut page, &panels);
    let frame = Frame {
        lefts: (0..=FIELDS.len()).map(|col| page.column(col)).collect(),
        top,
        to_panel: scale(ctx),
    };
    outlines(ctx, &mut page, &frame);
    let table_top = page.y;
    patches(ctx, &mut page, &frame, table_top);
    page.y = table_top + page.style.text.row / 2 * (2 * SHOWN + 2);
    page.note(
        "x and t in E. Each patch covers a few hundredths of E per side. Triangle IDs name the",
        colors.dim,
    );
    page.note(
        "centre on the candidate source. See the report for part and weights.",
        colors.dim,
    );
    landmarks(ctx, &mut page);
    openings(ctx, &mut page);
    page.png()
}

/// Where the pictures of the first row sit on the page.
struct Frame {
    lefts: Vec<usize>,
    top: usize,
    to_panel: f64,
}

impl Frame {
    /// A point in pixels of the grid, in a picture of column `col`.
    #[allow(clippy::cast_precision_loss)]
    fn pixel(&self, col: usize, [u, v]: [f64; 2]) -> [f64; 2] {
        [
            self.lefts[col] as f64 + u * self.to_panel,
            self.top as f64 + v * self.to_panel,
        ]
    }
}

/// The openings and contours of both heads over the front view.
fn outlines(ctx: &Ctx, page: &mut Page, frame: &Frame) {
    let gap = ctx.gap;
    let grid = gap.settings.grid;
    let project = |[x, t]: [f64; 2]| {
        frame.pixel(
            3,
            [
                (x + float(grid.width) / (2.0 * grid.pixels_per_e)) * grid.pixels_per_e,
                (grid.top - t) * grid.pixels_per_e,
            ],
        )
    };
    let colors = &gap.settings.sheet.colors;
    let strokes = [(&gap.shells[1], colors.candidate), (&gap.shells[0], colors.reference)];
    let contours = gap
        .settings
        .curves
        .iter()
        .filter(|(_, kind)| matches!(kind, Trace::AbsX))
        .map(|(key, _)| key);
    for (shell, color) in strokes {
        for key in gap.settings.openings.keys().chain(contours.clone()) {
            let mut points: Vec<[f64; 2]> = outline(shell, key).iter().map(|p| project([p[0], p[1]])).collect();
            if gap.settings.openings.contains_key(key) && !points.is_empty() {
                points.push(points[0]);
            }
            page.polyline(&points, color, gap.settings.sheet.line[1]);
        }
    }
}

/// Numbered patch centres, the strongest of each sign, and a table to read them back.
fn patches(ctx: &Ctx, page: &mut Page, frame: &Frame, table_top: usize) {
    let colors = &ctx.gap.settings.sheet.colors;
    for (col, (key, ..)) in FIELDS.iter().enumerate() {
        let sites = ctx.report["hotspots"][key].as_array().map_or(&[][..], Vec::as_slice);
        let x = frame.lefts[col];
        let offsets = [0, 24, 80, 130, 215];
        for (offset, name) in offsets.iter().zip(["ID", "x", "t", "patch", "triangle"]) {
            page.small([x + offset, table_top], name, colors.dim);
        }
        let mut listed = 0;
        for slot in 0..2 * SHOWN {
            let positive = slot % 2 == 0;
            let Some(site) = sites
                .iter()
                .filter(|s| (s["patch_delta"].as_f64().unwrap_or(0.0) > 0.0) == positive)
                .nth(slot / 2)
            else {
                continue;
            };
            listed += 1;
            let id = (slot + 1).to_string();
            let pixel = |axis: usize| site["pixel"][axis].as_f64().unwrap_or(0.0) + 0.5;
            let centre = frame.pixel(col, [pixel(0), pixel(1)]);
            page.circle(centre, 9.0, colors.background, colors.ink);
            page.small(
                [centre[0].round() as usize - 4, centre[1].round() as usize - 4],
                &id,
                colors.ink,
            );
            let face = site["candidate"]["anchor"]["anchor"]["face"]
                .as_u64()
                .map_or_else(|| "-".to_owned(), |f| f.to_string());
            let cells = [
                id,
                format!("{:+.3}", site["x"].as_f64().unwrap_or(f64::NAN)),
                format!("{:.3}", site["t"].as_f64().unwrap_or(f64::NAN)),
                format!("{:+.2}", site["patch_delta"].as_f64().unwrap_or(f64::NAN)),
                face,
            ];
            for (offset, text) in offsets.iter().zip(&cells) {
                page.small(
                    [x + offset, table_top + page.style.text.row / 2 * listed],
                    text,
                    colors.ink,
                );
            }
        }
    }
}

fn landmarks(ctx: &Ctx, page: &mut Page) {
    let ink = page.style.colors.ink;
    let rows: Vec<Vec<(String, Color)>> = ctx.report["landmarks"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, item)| {
            let mut cells = vec![(name.clone(), ink)];
            match item["delta"].as_array() {
                Some(delta) => cells.extend(
                    delta
                        .iter()
                        .map(|v| (format!("{:+.2}", v.as_f64().unwrap_or(f64::NAN)), ink)),
                ),
                None => cells.extend(["unknown", "", ""].map(|t| (t.to_owned(), page.style.colors.dim))),
            }
            cells
        })
        .collect();
    page.note("Landmark displacement %E. +X screen right, +Y up, +Z forward.", ink);
    table(page, &["Landmark", "X", "Y", "Z"], &rows);
    page.note(
        "Rim extrema can slide along the boundary. Check the whole loop before moving a corner.",
        page.style.colors.dim,
    );
}

fn openings(ctx: &Ctx, page: &mut Page) {
    let ink = page.style.colors.ink;
    let rows: Vec<Vec<(String, Color)>> = ctx.report["openings"]
        .as_object()
        .into_iter()
        .flatten()
        .map(|(name, rim)| {
            let mut cells = vec![(name.clone(), ink)];
            for field in ["width", "height", "centre_y", "centre_z"] {
                cells.push((number(&rim["delta"], field, true), ink));
            }
            cells
        })
        .collect();
    page.note(
        "Rim displacement %E. Height uses the full outline. The centre averages both edges at the cut.",
        ink,
    );
    table(page, &["Opening", "Width", "Height", "Centre Y", "Centre Z"], &rows);
}
