//! Review against a 2D design turnaround: render the character through the sheet's own orthographic cameras,
//! lay its silhouette over the drawing's and say where, in millimetres, the two part.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::cast_possible_wrap,
    clippy::suboptimal_flops,
    clippy::while_float,
    clippy::similar_names,
    clippy::struct_field_names
)]

mod parts;
mod shape;

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};

use glam::Vec3;
use image::RgbaImage;
use kata_model::{JSON_TY, OpSpec, Param, PartTree, Ty};
use kata_view::{Backend, Camera, Render, Tile};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::spec::{CAMERA_TY, CHARACTER, op, param};
use crate::{Error, Overrides, Recipe, View, bundled, render};
use shape::{Signed, boundary, pieces, quantile, silhouette};

pub const TURNAROUND: &str = include_str!("../../../../../assets/turnaround.json");

const SHEET: Param = param(
    "turnaround",
    "the design turnaround: its registration.json, or the directory holding it (or a refs/ directory with it); the \
     views are the unlabelled orthographic PNGs it names",
)
.of(Ty::File);
const VIEWS: Param = param(
    "views",
    "which of the sheet's views to review, like front, side, back; None is every view the sheet has a camera for",
)
.of(Ty::List(&Ty::Str))
.keyword()
.optional();
const BACKEND: Param = param("backend", "auto or cpu, as for render; None keeps the bundled one")
    .of(Ty::Choice(&["auto", "cpu"]))
    .keyword()
    .optional();
const TOP: Param = param(
    "top",
    "which registered row the character's highest point meets: visible (the top of the drawing's ink, ahoge and \
     headwear included, the default) or crown (the hair crown without headwear or ahoge). The sole row is the \
     character's lowest point either way",
)
.of(Ty::Choice(&["visible", "crown"]))
.keyword()
.optional();
const BACKGROUND: Param = param(
    "background",
    "a drawing pixel is background when every channel is at least this and it connects to the border; None is the \
     bundled 240",
)
.of(Ty::Int)
.unit("0 to 255 brightness")
.keyword()
.optional();

const CAMERAS: Param = param(
    "cameras",
    "{view: camera as for render}, to look at a drawing's side through your own camera instead of the registered one. \
     Heights and lateral positions still read from the registration",
)
.of(Ty::Map(&CAMERA_TY))
.unit("degrees")
.keyword()
.optional();
const PART_MAP: Param = param(
    "part_map",
    "sheet part name to the glob patterns of the character part paths it covers, like {\"hair\": [\"hair.*\"]}; \
     over the registration's body.part_map; a sheet part with neither is the part path of that name and what lies \
     under it",
)
.of(Ty::Map(&Ty::List(&Ty::Str)))
.keyword()
.optional();
const PART: Param = param(
    "part",
    "show only this sheet part in the overlay tile (its mask against the character's matching parts); None shows \
     the whole silhouettes",
)
.of(Ty::Str)
.keyword()
.optional();

pub const TURNAROUND_OP: OpSpec = op(
    "review_turnaround",
    "Compare a character with a 2D design turnaround. Each view is rendered orthographically at the drawing's \
     pixel size, scaled and placed from the sheet's registration (the character's height between the sole row and \
     the top row; front and back centred on the axis, the side on the ink extent) so one pixel is the same \
     millimetres in every view. Returns one sheet image (per view: the drawing, the character's render, and the \
     overlay in review's feature colours, drawing only cyan, character only magenta, both grey, with the largest \
     differences marked and the registered height lines drawn) and data. The data has, per view, the silhouette \
     IoU, the signed boundary offset in mm (positive is the character sticking out past the drawing, negative \
     falling short) summarised per band between the registered height lines and as the largest hotspots with \
     height above the sole, lateral position, the parts under them, and per part the mean colour of the render \
     against the drawing; and where the sheet's own views disagree (heights, registered rows) or a view was \
     skipped. When the sheet gives part masks per view (body.views.<view>.part_masks: part name to a mask PNG, \
     white or opaque where the part is; or part_labels: {file, legend: part name to [r,g,b], tolerance}, a \
     flat-colour image, the drawing itself when no file is named), each part is also reviewed on its own: per view \
     the IoU, areas, the farthest the character sticks out and falls short in mm with height above the sole and \
     lateral position, and mean colour against the drawing, and across views the parts ranked worst first. Sheet \
     parts map to character parts by glob patterns (part_map). Differences are reported, never refused",
    &[
        CHARACTER, SHEET, VIEWS, CAMERAS, BACKEND, TOP, BACKGROUND, PART_MAP, PART,
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "io", "render"]);

#[derive(Clone, Copy, Debug, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Top {
    Visible,
    Crown,
}

pub struct Request<'a> {
    pub turnaround: &'a Path,
    pub views: Option<&'a [String]>,
    pub cameras: Option<&'a BTreeMap<String, View>>,
    pub backend: Option<Backend>,
    pub top: Option<Top>,
    pub background: Option<u8>,
    pub part_map: Option<&'a parts::Mapping>,
    pub part: Option<&'a str>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Bundle {
    background_min: u8,
    alpha_min: u8,
    noise_px: f32,
    interior_px: f32,
    hotspots: Hotspots,
    colors: Colors,
    parts: PartSettings,
    agreement_fraction: f32,
    marker: u32,
    marks: Marks,
    guide_color: [u8; 4],
    /// The order views are reviewed in; others follow by name.
    order: Vec<String>,
    cameras: BTreeMap<String, CameraSpec>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Hotspots {
    per_view: usize,
    min_area_px: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Colors {
    min_pixels: usize,
    worst: usize,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct PartSettings {
    /// A part mask without transparency is on where its brightest channel is at least this.
    mask_level: u8,
    /// How far, in RGB distance, a drawing pixel may lie from a part's key colour and still be that part.
    tolerance: f32,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Marks {
    sticks_out: [u8; 4],
    falls_short: [u8; 4],
}

/// An axis-aligned orthographic camera of the sheet; `anchor` says what fixes the horizontal position.
#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CameraSpec {
    direction: [f32; 3],
    up: [f32; 3],
    anchor: Anchor,
}

#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Anchor {
    /// The registered body axis on the drawing meets x = 0 of the character.
    Axis,
    /// The x of a registered mark of the view (the mean of its points) meets x = 0 of the character; where the
    /// view lacks it, the middle of the drawing's ink meets the middle of the character's bounds.
    Mark(String),
}

#[derive(Deserialize)]
struct Registration {
    name: Option<String>,
    body: Body,
}

#[derive(Deserialize)]
struct Body {
    axis_x: Option<f32>,
    #[serde(default)]
    part_map: parts::Mapping,
    visible_top_y: Option<f32>,
    #[serde(default)]
    y: BTreeMap<String, f32>,
    views: BTreeMap<String, ViewEntry>,
}

#[derive(Deserialize)]
struct ViewEntry {
    file: String,
    /// Sheet part name to a mask PNG of that part in this view.
    #[serde(default)]
    part_masks: BTreeMap<String, String>,
    /// A flat-colour label image (the drawing itself when it names no file) and the colour of each part.
    part_labels: Option<parts::Labels>,
    #[serde(flatten)]
    marks: BTreeMap<String, Value>,
}

/// The ink of a drawing: where it is, in pixel rows and columns (edges, so the sole row is one past the last ink).
#[derive(Clone, Copy)]
struct Extent {
    top: f32,
    bottom: f32,
    left: f32,
    right: f32,
}

impl Extent {
    fn of(mask: &[bool], width: usize) -> Option<Self> {
        let mut found: Option<Self> = None;
        for pixel in (0..mask.len()).filter(|&pixel| mask[pixel]) {
            let (x, y) = ((pixel % width) as f32, (pixel / width) as f32);
            let at = found.get_or_insert(Self {
                top: y,
                bottom: y + 1.0,
                left: x,
                right: x + 1.0,
            });
            at.top = at.top.min(y);
            at.bottom = at.bottom.max(y + 1.0);
            at.left = at.left.min(x);
            at.right = at.right.max(x + 1.0);
        }
        found
    }

    fn json(self) -> Value {
        json!({"top": self.top, "bottom": self.bottom, "left": self.left, "right": self.right})
    }
}

struct Drawing {
    name: String,
    file: PathBuf,
    image: RgbaImage,
    mask: Vec<bool>,
    extent: Extent,
    /// The x of each registered mark of this view, by name.
    marks: BTreeMap<String, f32>,
    /// The sheet's masks of this view's parts, by sheet part name; empty when it gives none.
    parts: BTreeMap<String, Vec<bool>>,
}

fn rounded(value: f32) -> f64 {
    (f64::from(value) * 100.0).round() / 100.0
}

fn registration_file(given: &Path) -> Result<PathBuf, Error> {
    let candidates = if given.is_dir() {
        vec![
            given.join("registration.json"),
            given.join("refs").join("registration.json"),
        ]
    } else {
        vec![given.to_owned()]
    };
    candidates.iter().find(|file| file.is_file()).cloned().ok_or_else(|| {
        Error::Input(format!(
            "no registration.json at {}; give the file, or the directory that holds it",
            given.display()
        ))
    })
}

fn read(file: &Path) -> Result<String, Error> {
    std::fs::read_to_string(file).map_err(|source| Error::Io {
        file: file.display().to_string(),
        source,
    })
}

fn open_image(file: &Path) -> Result<RgbaImage, Error> {
    let image = image::open(file).map_err(|error| match error {
        image::ImageError::IoError(source) => Error::Io {
            file: file.display().to_string(),
            source,
        },
        other => Error::Input(format!("{}: {other}", file.display())),
    })?;
    Ok(image.to_rgba8())
}

fn draw(name: &str, file: &Path, entry: &ViewEntry, bundle: &Bundle, background: u8) -> Result<Drawing, Error> {
    let image = open_image(file)?;
    let mask = silhouette(&image, background, bundle.alpha_min);
    let extent = Extent::of(&mask, image.width() as usize).ok_or_else(|| {
        Error::Input(format!(
            "{}: the drawing has no figure; is it all background?",
            file.display()
        ))
    })?;
    Ok(Drawing {
        name: name.to_owned(),
        file: file.to_owned(),
        image,
        mask,
        extent,
        marks: mark_x(entry),
        parts: BTreeMap::new(),
    })
}

/// The x of every registered point (or the mean x of a list of points) of a view.
fn mark_x(entry: &ViewEntry) -> BTreeMap<String, f32> {
    let point = |value: &Value| value.as_array().and_then(|xy| xy.first()).and_then(Value::as_f64);
    entry
        .marks
        .iter()
        .filter_map(|(name, value)| {
            let xs: Vec<f64> = point(value).map_or_else(
                || value.as_array().into_iter().flatten().filter_map(point).collect(),
                |x| vec![x],
            );
            (!xs.is_empty()).then(|| (name.clone(), (xs.iter().sum::<f64>() / xs.len() as f64) as f32))
        })
        .collect()
}

/// Where the sheet's own views disagree with each other or with what it registers.
fn disagreements(drawings: &[Drawing], body: &Body, sole: Option<f32>, fraction: f32) -> Vec<Value> {
    let mut found = Vec::new();
    let tolerance = |drawing: &Drawing| fraction * drawing.image.height() as f32;
    let reference = drawings.iter().map(tolerance).fold(0.0, f32::max);
    for (what, value) in [
        ("ink top row", (|d: &Drawing| d.extent.top) as fn(&Drawing) -> f32),
        ("ink bottom row", |d| d.extent.bottom),
    ] {
        let values: BTreeMap<&str, f32> = drawings.iter().map(|d| (d.name.as_str(), value(d))).collect();
        let (low, high) = values
            .values()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        if high - low > reference {
            found.push(
                json!({"kind": what, "spread_px": rounded(high - low), "tolerance_px": rounded(reference),
                "values": values}),
            );
        }
    }
    if let Some(sole) = sole {
        for drawing in drawings {
            let off = drawing.extent.bottom - sole;
            if off.abs() > tolerance(drawing) {
                found.push(
                    json!({"kind": "ink bottom against registered sole", "view": drawing.name,
                    "ink_bottom": drawing.extent.bottom, "sole": sole, "tolerance_px": rounded(tolerance(drawing))}),
                );
            }
        }
    }
    let mut keys: BTreeMap<&str, BTreeMap<&str, f32>> = BTreeMap::new();
    for (view, entry) in &body.views {
        if !drawings.iter().any(|d| d.name == *view) {
            continue;
        }
        for (key, value) in &entry.marks {
            if let (true, Some(value)) = (key.ends_with("_y"), value.as_f64()) {
                keys.entry(key).or_default().insert(view, value as f32);
            }
        }
    }
    for (key, values) in keys.iter().filter(|(_, values)| values.len() > 1) {
        let (low, high) = values
            .values()
            .fold((f32::MAX, f32::MIN), |(l, h), &v| (l.min(v), h.max(v)));
        if high - low > reference {
            found.push(
                json!({"kind": format!("registered {key}"), "spread_px": rounded(high - low),
                "tolerance_px": rounded(reference), "values": values}),
            );
        }
    }
    let sizes: BTreeMap<&str, [u32; 2]> = drawings
        .iter()
        .map(|d| (d.name.as_str(), [d.image.width(), d.image.height()]))
        .collect();
    if sizes
        .values()
        .any(|size| *size != *sizes.values().next().unwrap_or(&[0, 0]))
    {
        found.push(json!({"kind": "canvas size", "values": sizes}));
    }
    found
}

/// The frame of one view: pixel scale and where the registration pins the character on the canvas.
#[derive(Clone, Copy)]
struct Frame {
    mm_per_px: f32,
    axis_px: f32,
    sole_px: f32,
}

fn camera(spec: &CameraSpec, bounds: [Vec3; 2], drawing: &Drawing, frame: &Frame) -> Result<(Camera, f32), Error> {
    let forward = -Vec3::from(spec.direction).normalize_or_zero();
    let right = forward.cross(Vec3::from(spec.up)).normalize_or_zero();
    let up = right.cross(forward);
    let corners = || {
        (0..8).map(|corner| {
            Vec3::new(
                bounds[corner & 1].x,
                bounds[(corner >> 1) & 1].y,
                bounds[(corner >> 2) & 1].z,
            )
        })
    };
    let span = |axis: Vec3| {
        corners()
            .map(|point| point.dot(axis))
            .fold((f32::MAX, f32::MIN), |(l, h), v| (l.min(v), h.max(v)))
    };
    let (metre, [width, height]) = (
        frame.mm_per_px / 1000.0,
        [drawing.image.width() as f32, drawing.image.height() as f32],
    );
    let (lateral, vertical, depth) = (span(right), span(up), span(forward));
    let (axis_px, along) = match &spec.anchor {
        Anchor::Axis => (frame.axis_px, 0.0),
        Anchor::Mark(name) => drawing.marks.get(name).map_or_else(
            || {
                (
                    f32::midpoint(drawing.extent.left, drawing.extent.right),
                    f32::midpoint(lateral.0, lateral.1),
                )
            },
            |&x| (x, 0.0),
        ),
    };
    let centre = right * (along - (axis_px - width * 0.5) * metre)
        + up * (vertical.0 + (frame.sole_px - height * 0.5) * metre)
        + forward * f32::midpoint(depth.0, depth.1);
    let eye = centre - forward * (bounds[1] - bounds[0]).length();
    let camera = Camera::looking(
        eye.as_dvec3(),
        centre.as_dvec3(),
        up.as_dvec3(),
        kata_view::Lens::Height(f64::from(height * metre)),
        f64::from(width) / f64::from(height),
    )?;
    Ok((camera, axis_px))
}

/// The registered height lines, sorted by row.
fn guides(body: &Body) -> Vec<(String, f32)> {
    let mut lines: Vec<(String, f32)> = body.y.iter().map(|(name, &y)| (name.clone(), y)).collect();
    lines.sort_by(|a, b| a.1.total_cmp(&b.1));
    lines
}

struct Context<'a> {
    bundle: &'a Bundle,
    settings: &'a kata_view::ReviewSettings,
    guides: &'a [(String, f32)],
    frame: &'a Frame,
    /// The mapping the registration gives, the one the request gives over it, and the one part to show.
    registered: &'a parts::Mapping,
    given: Option<&'a parts::Mapping>,
    only: Option<&'a str>,
}

fn between(guides: &[(String, f32)], y: f32) -> [Option<&str>; 2] {
    let above = guides
        .iter()
        .rev()
        .find(|(_, at)| *at <= y)
        .map(|(name, _)| name.as_str());
    let below = guides.iter().find(|(_, at)| *at > y).map(|(name, _)| name.as_str());
    [above, below]
}

fn hotspots(
    render: &Render,
    drawing: &Drawing,
    (character, signed): (&[bool], [&Signed; 2]),
    context: &Context,
) -> Vec<(f32, Value, [f32; 2], bool)> {
    let size = [drawing.image.width() as usize, drawing.image.height() as usize];
    let [drawn, built] = signed;
    let noise = context.bundle.noise_px;
    let sticks: Vec<bool> = (0..character.len())
        .map(|p| character[p] && !drawing.mask[p] && drawn.outside[p] >= noise)
        .collect();
    let short: Vec<bool> = (0..character.len())
        .map(|p| drawing.mask[p] && !character[p] && built.outside[p] >= noise)
        .collect();
    let frame = context.frame;
    let mut found = Vec::new();
    for (kind, flags, depth) in [
        ("sticks_out", &sticks, &drawn.outside),
        ("falls_short", &short, &built.outside),
    ] {
        for piece in pieces(flags, size)
            .into_iter()
            .filter(|piece| piece.len() >= context.bundle.hotspots.min_area_px)
        {
            let reach = piece.iter().map(|&p| depth[p]).fold(0.0, f32::max);
            let n = piece.len() as f32;
            let centre = piece.iter().fold([0.0, 0.0], |sum, &p| {
                [sum[0] + (p % size[0]) as f32 + 0.5, sum[1] + (p / size[0]) as f32 + 0.5]
            });
            let centre = [centre[0] / n, centre[1] / n];
            let mut parts: BTreeMap<String, usize> = BTreeMap::new();
            let owners: Vec<usize> = if kind == "sticks_out" {
                piece
            } else {
                let (mut low, mut high) = ([usize::MAX; 2], [0usize; 2]);
                for &p in &piece {
                    let at = [p % size[0], p / size[0]];
                    for axis in 0..2 {
                        low[axis] = low[axis].min(at[axis]);
                        high[axis] = high[axis].max(at[axis]);
                    }
                }
                let margin = reach.ceil() as usize + 1;
                (low[1].saturating_sub(margin)..=(high[1] + margin).min(size[1] - 1))
                    .flat_map(|y| {
                        (low[0].saturating_sub(margin)..=(high[0] + margin).min(size[0] - 1))
                            .map(move |x| y * size[0] + x)
                    })
                    .filter(|&p| character[p])
                    .collect()
            };
            for owner in owners {
                *parts
                    .entry(render.parts[render.id[owner][0] as usize].to_string())
                    .or_default() += 1;
            }
            let total: usize = parts.values().sum();
            let mut parts: Vec<_> = parts.into_iter().collect();
            parts.sort_by_key(|(_, count)| std::cmp::Reverse(*count));
            let [above, below] = between(context.guides, centre[1]);
            let mm = frame.mm_per_px;
            let sign = if kind == "sticks_out" { 1.0 } else { -1.0 };
            let record = json!({
                "kind": kind,
                "offset_mm": rounded(sign * reach * mm),
                "area_mm2": rounded(n * mm * mm),
                "center_px": [rounded(centre[0]), rounded(centre[1])],
                "height_above_sole_mm": rounded((frame.sole_px - centre[1]) * mm),
                "lateral_mm": rounded((centre[0] - frame.axis_px) * mm),
                "between_guides": [above, below],
                "parts": parts.iter().take(3).map(|(part, count)| json!({
                    "part": part, "share": rounded(*count as f32 / total.max(1) as f32)
                })).collect::<Vec<_>>(),
                "parts_are": if kind == "sticks_out" { "the character's parts under the excess" }
                    else { "the character's parts within the gap's reach" },
            });
            found.push((reach, record, centre, kind == "sticks_out"));
        }
    }
    found.sort_by(|a, b| b.0.total_cmp(&a.0));
    found.truncate(context.bundle.hotspots.per_view);
    found
}

/// Signed offsets sampled along both outlines, summarised between the registered height lines.
fn bands(
    (character, drawing): (&[bool], &Drawing),
    signed: [&Signed; 2],
    size: [usize; 2],
    context: &Context,
) -> (Vec<Value>, Vec<f32>) {
    let [drawn, built] = signed;
    let mm = context.frame.mm_per_px;
    let mut samples: Vec<(f32, f32, f32)> = Vec::new();
    for pixel in boundary(character, size) {
        samples.push((
            (pixel % size[0]) as f32,
            (pixel / size[0]) as f32,
            drawn.at(&drawing.mask, pixel) * mm,
        ));
    }
    for pixel in boundary(&drawing.mask, size) {
        samples.push((
            (pixel % size[0]) as f32,
            (pixel / size[0]) as f32,
            -built.at(character, pixel) * mm,
        ));
    }
    let mut edges: Vec<(String, f32)> = vec![("top".into(), 0.0)];
    edges.extend(context.guides.iter().cloned());
    let rows = size[1] as f32;
    let spans = edges.iter().enumerate().map(|(index, (name, y))| {
        let next = edges.get(index + 1);
        (
            name.clone(),
            next.map_or_else(|| "bottom".to_owned(), |next| next.0.clone()),
            *y,
            next.map_or(rows, |next| next.1),
        )
    });
    let mean = |values: &[f32]| (!values.is_empty()).then(|| rounded(values.iter().sum::<f32>() / values.len() as f32));
    let out = spans
        .filter_map(|(from, to, y0, y1)| {
            let inside: Vec<&(f32, f32, f32)> = samples.iter().filter(|s| s.1 >= y0 && s.1 < y1).collect();
            if inside.is_empty() {
                return None;
            }
            let all: Vec<f32> = inside.iter().map(|s| s.2).collect();
            let side = |left: bool| -> Vec<f32> {
                inside.iter().filter(|s| (s.0 < context.frame.axis_px) == left).map(|s| s.2).collect()
            };
            let mut magnitudes: Vec<f32> = all.iter().map(|v| v.abs()).collect();
            Some(json!({
                "from_guide": from, "to_guide": to,
                "rows_px": [y0, y1],
                "height_above_sole_mm": [rounded((context.frame.sole_px - y1) * mm), rounded((context.frame.sole_px - y0) * mm)],
                "sticks_out_max_mm": rounded(all.iter().copied().fold(0.0, f32::max)),
                "falls_short_max_mm": rounded(-all.iter().copied().fold(0.0, f32::min)),
                "mean_mm": mean(&all),
                "left_mean_mm": mean(&side(true)),
                "right_mean_mm": mean(&side(false)),
                "p95_abs_mm": quantile(&mut magnitudes, 0.95).map(rounded),
            }))
        })
        .collect();
    (out, samples.iter().map(|s| s.2).collect())
}

/// Mean colour of the render against the drawing inside both silhouettes, per part, worst first.
fn colors(render: &Render, drawing: &Drawing, signed: [&Signed; 2], context: &Context) -> Vec<Value> {
    let [drawn, built] = signed;
    let mut sums: BTreeMap<usize, ([f64; 3], [f64; 3], usize)> = BTreeMap::new();
    for pixel in 0..drawing.mask.len() {
        let part = render.id[pixel][0];
        if part < 0
            || drawn.inside[pixel] <= context.bundle.interior_px
            || built.inside[pixel] <= context.bundle.interior_px
        {
            continue;
        }
        let entry = sums.entry(part as usize).or_default();
        let (seen, made) = (drawing.image.as_raw()[pixel * 4..][..3].to_vec(), render.color[pixel]);
        for channel in 0..3 {
            entry.0[channel] += f64::from(seen[channel]);
            entry.1[channel] += f64::from(made[channel]);
        }
        entry.2 += 1;
    }
    let mut rows: Vec<(f64, Value)> = sums
        .into_iter()
        .filter(|(_, (_, _, count))| *count >= context.bundle.colors.min_pixels)
        .map(|(part, (seen, made, count))| {
            let mean = |sum: [f64; 3]| sum.map(|total| (total / count as f64).round());
            let (seen, made) = (mean(seen), mean(made));
            let delta = (0..3).map(|c| (seen[c] - made[c]).powi(2)).sum::<f64>().sqrt();
            (
                delta,
                json!({"part": render.parts[part].to_string(), "pixels": count, "drawing_rgb": seen,
                    "render_rgb": made, "distance": delta.round()}),
            )
        })
        .collect();
    rows.sort_by(|a, b| b.0.total_cmp(&a.0));
    rows.into_iter()
        .take(context.bundle.colors.worst)
        .map(|(_, row)| row)
        .collect()
}

struct Reviewed {
    rows: Vec<parts::Row>,
    data: Value,
    tiles: [Tile; 3],
}

fn review_view(render: &Render, drawing: &Drawing, context: &Context) -> Reviewed {
    let size = [drawing.image.width() as usize, drawing.image.height() as usize];
    let mm = context.frame.mm_per_px;
    let character: Vec<bool> = render.id.iter().map(|id| id[0] >= 0).collect();
    let (drawn, built) = (Signed::new(&drawing.mask, size), Signed::new(&character, size));
    let count = |mask: &[bool]| mask.iter().filter(|&&on| on).count();
    let shared = (0..character.len())
        .filter(|&p| character[p] && drawing.mask[p])
        .count();
    let (area_drawing, area_character) = (count(&drawing.mask), count(&character));
    let union = area_drawing + area_character - shared;
    let found = hotspots(render, drawing, (&character, [&drawn, &built]), context);
    let (profile, mut offsets) = bands((&character, drawing), [&drawn, &built], size, context);
    let mut magnitudes: Vec<f32> = offsets.iter().map(|v| v.abs()).collect();
    let rows = parts::review_view(
        render,
        drawing,
        &drawing.parts,
        &|name| parts::patterns(name, context.given, context.registered),
        context,
    );
    let mut data = json!({
        "view": drawing.name,
        "file": drawing.file.display().to_string(),
        "canvas": [drawing.image.width(), drawing.image.height()],
        "axis_px": context.frame.axis_px,
        "iou": rounded(shared as f32 / union.max(1) as f32),
        "drawing_area_mm2": rounded(area_drawing as f32 * mm * mm),
        "character_area_mm2": rounded(area_character as f32 * mm * mm),
        "sticks_out_mm2": rounded((area_character - shared) as f32 * mm * mm),
        "falls_short_mm2": rounded((area_drawing - shared) as f32 * mm * mm),
        "offset_mm": {
            "median_abs": quantile(&mut magnitudes, 0.5).map(rounded),
            "p95_abs": quantile(&mut magnitudes, 0.95).map(rounded),
            "median_signed": quantile(&mut offsets, 0.5).map(rounded),
        },
        "drawing_extent_px": drawing.extent.json(),
        "character_extent_px": Extent::of(&character, size[0]).map(Extent::json),
        "hotspots": found.iter().map(|h| &h.1).collect::<Vec<_>>(),
        "bands": profile,
        "colors": colors(render, drawing, [&drawn, &built], context),
    });
    if !rows.is_empty() {
        data["parts"] = rows.iter().map(|row| row.value.clone()).collect();
    }
    let frame = [drawing.image.width(), drawing.image.height()];
    let shown = context
        .only
        .and_then(|name| drawing.parts.get(name).map(|mask| (name, mask)))
        .map(|(name, mask)| {
            let patterns = parts::patterns(name, context.given, context.registered);
            (mask.as_slice(), parts::character_mask(render, &patterns).0)
        });
    let picture = kata_view::overlay(
        shown.as_ref().map_or(drawing.mask.as_slice(), |s| s.0),
        shown.as_ref().map_or(character.as_slice(), |s| s.1.as_slice()),
        frame,
        context.settings.expand,
        context.settings,
    );
    let mut overlay = picture;
    overlay.marks = found
        .iter()
        .filter(|_| shown.is_none())
        .map(|(_, _, at, sticks)| {
            (
                *at,
                if *sticks {
                    context.bundle.marks.sticks_out
                } else {
                    context.bundle.marks.falls_short
                },
            )
        })
        .collect();
    overlay.lines = context
        .guides
        .iter()
        .map(|(_, y)| (vec![[0.0, *y], [frame[0] as f32, *y]], context.bundle.guide_color))
        .collect();
    let seen: Vec<[u8; 4]> = drawing.image.pixels().map(|pixel| pixel.0).collect();
    Reviewed {
        rows,
        data,
        tiles: [Tile::new(frame, &seen), Tile::new(frame, &render.color), overlay],
    }
}

/// Review a character against a design turnaround; see [`TURNAROUND_OP`].
#[allow(clippy::too_many_lines)]
pub fn review(tree: &PartTree, request: &Request) -> Result<(Vec<u8>, Value), Error> {
    let bundle: Bundle = bundled("bundled turnaround", TURNAROUND)?;
    let settings = crate::review::settings()?;
    let file = registration_file(request.turnaround)?;
    let text = read(&file)?;
    let registration: Registration =
        serde_json::from_str(&text).map_err(|error| Error::Input(format!("{}: {error}", file.display())))?;
    let root = file.parent().unwrap_or_else(|| Path::new("."));
    let body = &registration.body;
    let known: Vec<&str> = body.views.keys().map(String::as_str).collect();
    let mut wanted: Vec<&str> = match request.views {
        Some(views) => {
            if let Some(unknown) = views.iter().find(|view| !body.views.contains_key(view.as_str())) {
                return Err(Error::unknown(
                    "unknown_name",
                    unknown,
                    known.clone(),
                    format!("the sheet has no view {unknown}; it has {}", known.join(", ")),
                ));
            }
            views.iter().map(String::as_str).collect()
        }
        None => known.clone(),
    };
    wanted.sort_by_key(|name| {
        bundle
            .order
            .iter()
            .position(|first| first == name)
            .unwrap_or(usize::MAX)
    });
    let background = request.background.unwrap_or(bundle.background_min);
    let (mut drawings, mut skipped) = (Vec::new(), Vec::new());
    for name in wanted {
        if bundle.cameras.contains_key(name) {
            let entry = &body.views[name];
            let mut drawing = draw(name, &root.join(&entry.file), entry, &bundle, background)?;
            let sources = parts::Sources {
                masks: &entry.part_masks,
                labels: entry.part_labels.as_ref(),
            };
            drawing.parts = parts::load(root, &sources, &drawing, &bundle)?;
            drawings.push(drawing);
        } else {
            skipped.push(
                json!({"view": name, "reason": "no bundled camera for this view; front, side and back are known"}),
            );
        }
    }
    if drawings.is_empty() {
        return Err(Error::Input("the sheet has no view with a known camera".into()));
    }
    if let Some(only) = request.part {
        let named: Vec<&str> = drawings
            .iter()
            .flat_map(|drawing| drawing.parts.keys().map(String::as_str))
            .collect();
        if !named.contains(&only) {
            let mut known = named;
            known.sort_unstable();
            known.dedup();
            return Err(Error::unknown(
                "unknown_name",
                only,
                known.clone(),
                format!(
                    "the sheet's views have no part mask {only}; they have {}",
                    known.join(", ")
                ),
            ));
        }
    }
    let points: Vec<[f32; 3]> = kata_kernel::evaluate(tree)
        .values()
        .flat_map(|column| column.iter().copied())
        .collect();
    if points.is_empty() {
        return Err(Error::Input("the character has no geometry to compare".into()));
    }
    let [low, high] = kata_model::bounds(points);
    let (low, high) = (Vec3::from(low), Vec3::from(high));
    let height_mm = (high.y - low.y) * 1000.0;
    let top_choice = request.top.unwrap_or(Top::Visible);
    let first = &drawings[0].extent;
    let registered_top = match top_choice {
        Top::Visible => body.visible_top_y,
        Top::Crown => body.y.get("crown").copied(),
    };
    let (sole_px, top_px) = (body.y.get("sole").copied(), registered_top);
    let source = |given: Option<f32>| if given.is_some() { "registration" } else { "drawing ink" };
    let (sole, top) = (sole_px.unwrap_or(first.bottom), top_px.unwrap_or(first.top));
    if sole <= top {
        return Err(Error::Input(format!(
            "the registered top row {top} is not above the sole row {sole}"
        )));
    }
    let frame = Frame {
        mm_per_px: height_mm / (sole - top),
        axis_px: body.axis_x.unwrap_or_else(|| drawings[0].image.width() as f32 * 0.5),
        sole_px: sole,
    };
    let guides = guides(body);
    let (mut tiles, mut views, mut rows) = (Vec::new(), Vec::new(), Vec::new());
    let mut warnings = Vec::new();
    for drawing in &drawings {
        let (registered, axis_px) = camera(&bundle.cameras[&drawing.name], [low, high], drawing, &frame)?;
        let frame = Frame { axis_px, ..frame };
        let context = Context {
            bundle: &bundle,
            settings: &settings,
            guides: &guides,
            frame: &frame,
            registered: &body.part_map,
            given: request.part_map,
            only: request.part,
        };
        let overrides = Overrides {
            size: Some([drawing.image.width(), drawing.image.height()]),
            backend: request.backend,
            ..Overrides::default()
        };
        let given = request.cameras.and_then(|cameras| cameras.get(&drawing.name));
        let view = given.map_or_else(|| registered.into(), |view| *view);
        let render = render(tree, &view, Recipe::default(), &overrides, None)?;
        warnings.extend(crate::review::unseen([(drawing.name.clone(), &render)]));
        let reviewed = review_view(&render, drawing, &context);
        views.push(reviewed.data);
        rows.push(reviewed.rows);
        tiles.extend(reviewed.tiles);
    }
    let mut data = json!({
        "turnaround": {"registration": file.display().to_string(), "name": registration.name},
        "scale": {
            "mm_per_px": (f64::from(frame.mm_per_px) * 1e4).round() / 1e4,
            "character_height_mm": rounded(height_mm),
            "sole_row_px": sole, "sole_row_from": source(sole_px),
            "top_row_px": top, "top_row_from": source(top_px), "top": format!("{top_choice:?}").to_lowercase(),
        },
        "sign": "offsets are millimetres: positive is the character sticking out past the drawing, negative is it falling short",
        "views": views,
        "disagreements": disagreements(&drawings, body, sole_px, bundle.agreement_fraction),
        "skipped": skipped,
        "warnings": warnings,
    });
    if rows.iter().any(|view| !view.is_empty()) {
        let views: Vec<&[parts::Row]> = rows.iter().map(Vec::as_slice).collect();
        data["parts"] = json!({
            "ranked": parts::summary(&views),
            "ranked_by": "the lowest IoU of the part over the views, worst first",
        });
    }
    Ok((kata_view::sheet(&tiles, 3, bundle.marker)?, data))
}

fn run_review_turnaround(args: &crate::Args<'_>) -> Result<crate::Out, crate::Error> {
    let views: Option<Vec<String>> = args.json_opt("views")?;
    let part_map = args.json_opt("part_map")?;
    let cameras: Option<BTreeMap<String, Value>> = args.json_opt("cameras")?;
    let read = |(name, camera): (String, Value)| Ok((name, View::read(&camera)?));
    let cameras = cameras
        .map(|all| all.into_iter().map(read).collect::<Result<_, Error>>())
        .transpose()?;
    let request = Request {
        turnaround: args.file("turnaround")?,
        views: views.as_deref(),
        cameras: cameras.as_ref(),
        backend: crate::args::backend(args)?,
        top: args
            .str_opt("top")?
            .map(|name| crate::from_name("top", name))
            .transpose()?,
        background: args.json_opt("background")?,
        part_map: part_map.as_ref(),
        part: args.str_opt("part")?,
    };
    review(args.character("character")?, &request).map(crate::Out::picture)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "turnaround",
    summary: "review a character against a 2D design turnaround",
    replays: &[],
    ops: &[crate::Op::new(TURNAROUND_OP, run_review_turnaround)],
};
