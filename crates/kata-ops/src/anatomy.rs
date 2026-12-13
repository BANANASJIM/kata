use std::collections::BTreeMap;

use kata_anatomy::{Found, Report};
use kata_model::{PartTree, SemanticPath};
use kata_view::{Recipe, Target, Tile};
use serde_json::{Value, json};

use super::{CHARACTER, Error, OpSpec, Overrides, Param, from_json, param, parse, view};

pub use kata_anatomy::{Hints, Standard};

pub const STANDARD: &str = include_str!("../../../assets/anatomy.json");

const STANDARD_PARAM: Param = Param {
    default: Some("None"),
    ..param(
        "standard",
        "the anatomy standard: per target the structures, landmarks, curves, sections, volumes and metrics with \
         their rules and windows, and the bands; a JSON file in the CLI; None is anatomy_standard",
    )
};

pub const DEFINITIONS: OpSpec = super::op(
    "anatomy_standard",
    "The bundled anatomy standard. Per target: structures (cranium, brow, orbit, cheek, jaw, chin, nose, muzzle, \
     mouth, ear...) listing their landmarks, curves, sections, volumes and metrics; how each landmark is found; \
     metric definitions in E (chin bottom to the eye line); pooled P10/P50/P90 bands from 57 game characters, which \
     metrics are common structure, and per-game distributions",
    &[],
    &[],
);

pub const EXTRACT: OpSpec = super::op(
    "anatomy",
    "Read a character's anatomy: eye openings (boundary loops mirrored about x = 0, confirmed by a morph that closes \
     both, or hint landmarks), the chin bottom and with them E; then landmarks as surface anchors (part, face, \
     barycentric) with world position and position in E, curves (openings, midline profile, 45 degree cheek lines, \
     front contours), horizontal sections, and metrics in E with confidence, evidence and where each sits in the \
     pooled band. Anything without evidence is {unknown: reason}. Rest pose, world space; reads only",
    &[
        CHARACTER,
        Param {
            default: Some("'head'"),
            ..param("target", "a target of the standard")
        },
        Param {
            default: Some("None"),
            ..param(
                "parts",
                "the part paths to read, like the face of the head; inline JSON in the CLI; None is every part at \
                 or under the target's parts",
            )
        },
        Param {
            default: Some("None"),
            ..param(
                "hints",
                "{eyes: {L: prefix, R: prefix}, mouth: prefix, blink: morph, open: morph}, each optional; a prefix \
                 names landmarks on the opening (eye.L takes eye.L.*); blink and open limit the morphs that confirm \
                 the eyes and mouth; a JSON file in the CLI",
            )
        },
        STANDARD_PARAM,
    ],
    &[],
);

pub const OVERLAY: OpSpec = super::op(
    "anatomy_overlay",
    "Draw an anatomy report over renders: one image per view in a row, every view framing the report's points, \
     curves as lines and landmarks as crosses in the standard's overlay colors. Also returns the views and what \
     was drawn or skipped as unknown",
    &[
        CHARACTER,
        param("report", "what anatomy returned; a JSON file in the CLI"),
        Param {
            default: Some("None"),
            ..param(
                "views",
                "recipe names or values; inline JSON in the CLI; None is the standard's overlay views",
            )
        },
        Param {
            default: Some("None"),
            ..param(
                "size",
                "[width, height] of one view, inline JSON in the CLI; None is the standard's overlay size",
            )
        },
        Param {
            default: Some("None"),
            ..param("backend", "auto or cpu, as for render; None keeps the bundled one")
        },
        STANDARD_PARAM,
    ],
    &[],
);

#[allow(clippy::cast_possible_truncation)]
fn single(p: [f64; 3]) -> [f32; 3] {
    p.map(|c| c as f32)
}

pub fn standard(standard: Option<Standard>) -> Result<Standard, Error> {
    standard.map_or_else(|| from_json("bundled anatomy standard", STANDARD), Ok)
}

fn anatomy<T>(result: Result<T, kata_anatomy::Error>) -> Result<T, Error> {
    result.map_err(|error| Error::Input(error.to_string()))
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
    let parts = anatomy(kata_anatomy::parts(tree, standard, target, parts.as_deref()))?;
    let positions = kata_kernel::evaluate(tree);
    anatomy(kata_anatomy::extract(tree, &positions, standard, target, &parts, hints))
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

type Line<'a> = (&'a String, Vec<[f32; 3]>, [u8; 4]);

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
            View::Name(name) => super::recipe(name),
            View::Recipe(recipe) => Ok(recipe.clone()),
        })
        .collect::<Result<Vec<_>, _>>()?;
    let views = request.views.unwrap_or(&bundled);
    let curves: Vec<Line> = report
        .curves
        .iter()
        .filter_map(|(name, curve)| curve.known().map(|curve| (name, curve)))
        .map(|(name, curve)| {
            let key = name.split('.').next().unwrap_or(name);
            Ok((
                name,
                curve.points.iter().map(|p| single(p.position)).collect(),
                color(&settings, key)?,
            ))
        })
        .collect::<Result<_, Error>>()?;
    let marks: Vec<[f32; 3]> = report
        .landmarks
        .values()
        .filter_map(Found::known)
        .map(|landmark| single(landmark.point.position))
        .collect();
    let points: Vec<[f32; 3]> = curves
        .iter()
        .flat_map(|(_, p, _)| p.iter().copied())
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
    for recipe in views {
        let mut recipe = recipe.clone();
        recipe.target = Target::Bounds { min, max };
        let render = view(tree, recipe.clone(), &overrides, None)?;
        let mut tile = Tile::new(render.size, &render.color);
        tile.lines = curves
            .iter()
            .map(|(_, points, color)| (render.project(points).iter().map(|p| [p[0], p[1]]).collect(), *color))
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
        json!({"views": used, "curves": curves.iter().map(|(name, _, _)| name).collect::<Vec<_>>(), "landmarks": marks.len(), "unknown": unknown}),
    ))
}
