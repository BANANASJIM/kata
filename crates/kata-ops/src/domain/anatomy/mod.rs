use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3};

use kata_anatomy::{Found, Report};
use kata_model::{JSON_TY, PartTree, SemanticPath, Ty};
use kata_view::{Recipe, Target, Tile};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, param};
use crate::{Error, OpSpec, Overrides, Param, input, parse, view};

pub use kata_anatomy::{Hints, Standard};

#[derive(serde::Deserialize)]
struct Bundle {
    anatomy: Value,
}

pub fn bundled() -> Result<Value, Error> {
    Ok(crate::bundled::<Bundle>("bundled standard", crate::STANDARD)?.anatomy)
}

const STANDARD_PARAM: Param = param(
    "standard",
    "the Kata standard or its anatomy section, with structures, landmarks, curves, sections, volumes and metrics, \
     rules, windows and bands. Supply a JSON file in the CLI. None uses anatomy_standard",
)
.optional()
.of(Ty::Object("AnatomyStandard"));

pub const DEFINITIONS: OpSpec = crate::spec::op(
    "anatomy_standard",
    "The anatomy section of default_standard. Per target: structures (cranium, brow, orbit, cheek, jaw, chin, nose, \
     muzzle, mouth, ear...) listing their landmarks, curves, sections, volumes and metrics; how each landmark is \
     found; metric definitions in E (chin bottom to the eye line); pooled P10/P50/P90 bands from 57 game characters, \
     which metrics are common structure, and per-game distributions",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const EXTRACT: OpSpec = crate::spec::op(
    "anatomy",
    "Read a character's anatomy using complete eye loops mirrored about the face centre and checked for closure on \
     each side using the character's expression mapping, or ordered landmarks. The chin bottom and eyes set E. \
     Return surface anchors (part, face, barycentric) with world position and position in E, curves (openings, \
     midline profile, 45 degree cheek lines, front contours), horizontal sections, and metrics in E with confidence, \
     evidence and where each sits in the pooled band. Anything without evidence is {unknown: reason}. Uses unskinned \
     positions and reports axes in world space",
    &[
        CHARACTER,
        param("target", "a target of the standard").of(Ty::Str).or("'head'"),
        param(
            "parts",
            "the part paths to read, like the face of the head; inline JSON in the CLI; None uses each target path \
             or its descendants if the exact part is absent",
        )
        .of(Ty::List(&Ty::Str))
        .optional(),
        param(
            "hints",
            "Optional hints include eyes {L, R} and mouth, each outline a list of landmark names in loop order or a \
             prefix for sorted landmarks (upper and lower run from the same corner). Use chin for a chin-bottom \
             landmark, turn=true for -Z faces, pitch for degrees about +X, blink and open for Kata expressions or \
             source morph names. Supply a JSON file in the CLI",
        )
        .of(Ty::Object("AnatomyHints"))
        .optional(),
        STANDARD_PARAM,
    ],
    &[],
)
.returns(Ty::Object("AnatomyReport"))
.errors(&["invalid_input", "unknown_part", "bundled_data"]);

pub const OVERLAY: OpSpec = crate::spec::op(
    "anatomy_overlay",
    "Draw an anatomy report over renders: one image per view in a row, every view framing the report's points, \
     curves as lines and landmarks as crosses in the standard's overlay colors. Also returns the views and what was \
     drawn or skipped as unknown",
    &[
        CHARACTER,
        param("report", "what anatomy returned; a JSON file in the CLI").of(Ty::Object("AnatomyReport")),
        param(
            "views",
            "recipe names or values; inline JSON in the CLI; None is the standard's overlay views",
        )
        .of(Ty::List(&Ty::Union(&[Ty::Str, Ty::Object("Recipe")])))
        .optional(),
        param(
            "size",
            "[width, height] of one view, inline JSON in the CLI; None is the standard's overlay size",
        )
        .of(Ty::Tuple(&[Ty::Int, Ty::Int]))
        .unit("px")
        .optional(),
        param("backend", "auto or cpu, as for render; None keeps the bundled one")
            .of(Ty::Choice(&["auto", "cpu"]))
            .optional(),
        STANDARD_PARAM,
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_name", "bundled_data", "render"]);

#[allow(clippy::cast_possible_truncation)]
fn single(p: [f64; 3]) -> [f32; 3] {
    p.map(|c| c as f32)
}

pub fn standard(standard: Option<Value>) -> Result<Standard, Error> {
    let mut value = standard.map_or_else(bundled, Ok)?;
    if let Some(section) = value.get_mut("anatomy") {
        value = section.take();
    }
    serde_json::from_value(value).map_err(|error| Error::Input(format!("anatomy standard: {error}")))
}

pub fn extract(
    tree: &PartTree,
    target: &str,
    parts: Option<Vec<String>>,
    hints: &Hints,
    standard: &Standard,
) -> Result<Report, Error> {
    let parts = parts
        .map(|parts| {
            parts
                .iter()
                .map(|path| parse(path))
                .collect::<Result<Vec<SemanticPath>, _>>()
        })
        .transpose()?;
    let parts = kata_anatomy::parts(tree, standard, target, parts.as_deref()).map_err(input)?;
    let positions = tree
        .parts
        .iter()
        .map(|(path, mesh)| (path.clone(), mesh.positions.clone()))
        .collect();
    kata_anatomy::extract(tree, &positions, standard, target, &parts, hints).map_err(input)
}

#[derive(serde::Deserialize)]
#[serde(untagged)]
enum View {
    Name(String),
    Recipe(Recipe),
}

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct Settings {
    views: Vec<View>,
    size: [u32; 2],
    marker: u32,
    colors: BTreeMap<String, [u8; 4]>,
}

struct Line<'a> {
    name: &'a str,
    points: Vec<[f32; 3]>,
    color: [u8; 4],
    silhouette: Option<[f64; 3]>,
}

impl Line<'_> {
    fn visible(&self, recipe: &Recipe) -> bool {
        // Support contacts can jump between facets. Only their projection
        // from the matching orthographic direction is a silhouette.
        self.silhouette.is_none_or(|direction| {
            matches!(recipe.projection, kata_view::Projection::Orthographic)
                && DVec3::from(recipe.direction.map(f64::from))
                    .normalize()
                    .dot(direction.into())
                    > 1.0 - 1e-6
        })
    }
}

fn lines<'a>(report: &'a Report, settings: &Settings) -> Result<Vec<Line<'a>>, Error> {
    report
        .curves
        .iter()
        .filter_map(|(name, curve)| curve.known().map(|c| (name, c)))
        .map(|(name, curve)| {
            let mut points: Vec<_> = curve.points.iter().map(|p| single(p.position)).collect();
            if curve.closed
                && let Some(&start) = points.first()
            {
                points.push(start);
            }
            Ok(Line {
                name,
                points,
                color: color(settings, name.split('.').next().unwrap_or(name))?,
                silhouette: curve.silhouette_view,
            })
        })
        .collect()
}

pub struct Overlay<'a> {
    pub views: Option<&'a [Recipe]>,
    pub size: Option<[u32; 2]>,
    pub backend: Option<kata_view::Backend>,
}

fn color(settings: &Settings, key: &str) -> Result<[u8; 4], Error> {
    settings.colors.get(key).copied().ok_or_else(|| {
        let known: Vec<_> = settings.colors.keys().map(String::as_str).collect();
        Error::Input(format!(
            "the overlay colors have no {key}; colors: {}",
            known.join(", ")
        ))
    })
}

pub fn overlay(
    tree: &PartTree,
    report: &Report,
    request: &Overlay,
    standard: &Standard,
) -> Result<(Vec<u8>, Value), Error> {
    let settings: Settings = serde_json::from_value(standard.overlay.clone())
        .map_err(|error| Error::Input(format!("the standard's overlay: {error}")))?;
    let bundled = settings
        .views
        .iter()
        .map(|view| match view {
            View::Name(name) => crate::recipe(name),
            View::Recipe(recipe) => Ok(recipe.clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let views = request.views.unwrap_or(&bundled);
    if views.is_empty() {
        return Err(Error::Input("give at least one overlay view".into()));
    }
    let curves = lines(report, &settings)?;
    let marks: Vec<[f32; 3]> = report
        .landmarks
        .values()
        .filter_map(Found::known)
        .map(|landmark| single(landmark.point.position))
        .collect();
    let points: Vec<[f32; 3]> = curves
        .iter()
        .flat_map(|line| line.points.iter().copied())
        .chain(marks.iter().copied())
        .collect();
    if points.is_empty() {
        return Err(Error::Input("the report has no known landmark or curve to draw".into()));
    }
    let min = points
        .iter()
        .fold([f32::INFINITY; 3], |a, p| [0, 1, 2].map(|i| a[i].min(p[i])));
    let max = points
        .iter()
        .fold([f32::NEG_INFINITY; 3], |a, p| [0, 1, 2].map(|i| a[i].max(p[i])));
    let overrides = Overrides {
        size: Some(request.size.unwrap_or(settings.size)),
        backend: request.backend,
        ..Overrides::default()
    };
    let landmark = color(&settings, "landmark")?;
    let mut tiles = Vec::new();
    let mut used = Vec::new();
    let mut drawn = BTreeSet::new();
    let mut rest = tree.clone();
    rest.skeleton = None;
    for mesh in rest.parts.values_mut() {
        mesh.joints = None;
        mesh.weights = None;
    }
    let axes = report
        .scale
        .known()
        .map_or(DMat3::IDENTITY, |scale| DMat3::from_cols_array_2d(&scale.axes));
    for local in views {
        let mut recipe = local.clone();
        let orient = |v: [f32; 3]| single((axes * DVec3::from(v.map(f64::from))).to_array());
        recipe.direction = orient(local.direction);
        recipe.up = orient(local.up);
        recipe.target = Target::Bounds { min, max };
        let render = view(&rest, recipe.clone(), &overrides, None)?;
        let mut tile = Tile::new(render.size, &render.color);
        tile.lines = curves
            .iter()
            .filter(|line| line.visible(local))
            .map(|line| {
                drawn.insert(line.name);
                (
                    render.project(&line.points).iter().map(|p| [p[0], p[1]]).collect(),
                    line.color,
                )
            })
            .collect();
        tile.marks = render
            .project(&marks)
            .iter()
            .map(|p| ([p[0], p[1]], landmark))
            .collect();
        tiles.push(tile);
        used.push(recipe);
    }
    let png = kata_view::sheet(&tiles, tiles.len(), settings.marker)?;
    let unknown: Vec<&String> = report
        .curves
        .iter()
        .filter(|(_, curve)| curve.known().is_none())
        .map(|(name, _)| name)
        .chain(
            report
                .landmarks
                .iter()
                .filter(|(_, l)| l.known().is_none())
                .map(|(name, _)| name),
        )
        .collect();
    Ok((
        png,
        json!({"views": used, "curves": drawn, "landmarks": marks.len(), "unknown": unknown}),
    ))
}

fn run_standard(_: &crate::Args<'_>) -> Result<crate::Out, Error> {
    Ok(crate::Out::json(&bundled()?))
}

fn run_extract(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let hints: Hints = args.json_opt("hints")?.unwrap_or_default();
    let standard = standard(args.json_opt("standard")?)?;
    let parts = args.json_opt("parts")?;
    extract(
        args.character("character")?,
        args.str("target")?,
        parts,
        &hints,
        &standard,
    )
    .map(|report| crate::Out::json(&report))
}

fn run_overlay(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let report = args.json("report")?;
    let views = crate::core::run::recipes(args, "views")?;
    let request = Overlay {
        views: views.as_deref(),
        size: args.json_opt("size")?,
        backend: crate::core::run::backend(args)?,
    };
    let standard = standard(args.json_opt("standard")?)?;
    overlay(args.character("character")?, &report, &request, &standard).map(crate::Out::picture)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "anatomy",
    summary: "read a character's anatomy and draw it over renders",
    ops: &[
        crate::Op::new(DEFINITIONS, run_standard),
        crate::Op::new(EXTRACT, run_extract),
        crate::Op::new(OVERLAY, run_overlay),
    ],
};
