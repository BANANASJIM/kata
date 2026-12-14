//! Static face review in chin-to-eye units: registered frontal depth, normal, ripple and turn fields,
//! section lines, rims, landmarks and the hotspots to edit, all measured on rays and sections shared by every shell.
#![allow(clippy::suboptimal_flops)]

mod bands;
mod compare;
mod field;
mod grid;
mod hotspot;
mod island;
mod section;
mod settings;
mod sheet;
mod shell;

use kata_anatomy::{CurveKind, Hints, Standard};
use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Ty};

use crate::review::{Bundle, REFERENCE, REVIEW as BUNDLED};
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out, input};
use compare::Gap;
use settings::Settings;
use shell::Shell;

pub(super) const FACE_GAP: OpSpec = op(
    "face_gap",
    "Compare a head with a reference, and optionally the previous round, in each head's own chin-to-eye units E \
     (registered by anatomy, so scale, offset and rotation drop out). The frontal skin is sampled on a fixed grid of \
     rays; signed depth z (percent of E, positive is ahead of the reference), broad normal error, ripple and turn \
     (degrees, from two perpendicular sections per pixel) are scored in fixed windows over rays and sections valid \
     on every head. Also the landmark, rim (eyes, mouth) and section-line (profile, contour, cheek45) displacements, \
     and the hotspots, the coherent patches of excess and deficit, each with the source triangle as an address for \
     explain(sample=...) and surface edits. Baseline deltas are candidate minus reference, so a falling mae is progress. \
     Anything unobserved is null or {unknown: reason}. Returns (a review sheet PNG, that report): overview (clay, \
     depth, normal, ripple and turn maps with the window table), locate (signed patches numbered with their source \
     triangles, rim overlays, landmark and rim displacements), lines (section lines, inclination and rim loops), \
     clay (raking light from several yaws, rebuilt and stored normals) or change (needs baseline: change in error \
     per ray and window, and lost or gained coverage)",
    &[
        CHARACTER,
        REFERENCE,
        param("baseline", "the previous round of the candidate, to audit it on identical support")
            .of(CHARACTER_TY)
            .keyword()
            .optional(),
        param("parts", "skin part paths of every head, as for anatomy; None uses the head's face parts")
            .of(Ty::List(&Ty::Str))
            .keyword()
            .optional(),
        param("hints", "anatomy hints for every head, as for anatomy")
            .of(Ty::Object("AnatomyHints"))
            .keyword()
            .optional(),
        param(
            "largest",
            "keep only the largest island of each selected part, connected by vertex index, on every head; for an \
             imported skin holding detached lashes, teeth or other overlays. Leave it off for split halves",
        )
        .of(Ty::Bool)
        .keyword()
        .optional(),
        param(
            "panel",
            "the sheet to draw: overview, locate, lines, clay or change; None is overview",
        )
        .of(Ty::Choice(&sheet::PANELS))
        .keyword()
        .optional(),
        param("title", "the heading of the sheet; None is Face gap")
            .of(Ty::Str)
            .keyword()
            .optional(),
        param(
            "probes",
            "[x, t] points in E (+x character left, t=1 the eye line) to read back with their anchors",
        )
        .of(Ty::List(&Ty::Tuple(&[Ty::Float, Ty::Float])))
        .unit("E")
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Bytes, JSON_TY]))
.errors(&["invalid_input", "unknown_part", "bundled_data", "render"])
.examples(&["sheet, gap = kata.face_gap(candidate, reference, baseline=previous)\nworst = gap['hotspots']['z'][0]['candidate']['anchor']"]);

/// The anatomy standard, with every sampled curve stepping one grid pixel.
fn grid_standard(settings: &Settings) -> Result<Standard, Error> {
    let mut standard = crate::measure::anatomy_standard(None)?;
    let head = standard
        .targets
        .get_mut("head")
        .ok_or_else(|| input("the anatomy standard has no head target"))?;
    let step = 1.0 / settings.grid.pixels_per_e;
    for curve in head.curves.values_mut() {
        match &mut curve.kind {
            CurveKind::Profile(levels) => levels.step = step,
            CurveKind::Support(def) => def.step = step,
            CurveKind::Contour(def) => def.step = step,
            CurveKind::Opening(_) => {}
        }
    }
    Ok(standard)
}

pub(super) fn run_face_gap(args: &Args<'_>) -> Result<Out, Error> {
    let bundle: Bundle = crate::bundled("bundled review", BUNDLED)?;
    let settings = Settings::load(&bundle)?;
    let mut trees = vec![args.character("reference")?, args.character("character")?];
    trees.extend(args.character_opt("baseline")?);
    let parts: Option<Vec<String>> = args.json_opt("parts")?;
    let hints: Hints = args.json_opt("hints")?.unwrap_or_default();
    let largest = args.json_opt("largest")?.unwrap_or(false);
    let standard = grid_standard(&settings)?;
    let shells = trees
        .iter()
        .map(|tree| Shell::sample(tree, parts.as_deref(), &hints, largest, &standard, &settings))
        .collect::<Result<Vec<_>, _>>()?;
    let probes: Vec<[f64; 2]> = args.json_opt("probes")?.unwrap_or_default();
    let gap = Gap::new(&settings, trees, shells)?;
    let report = gap.report(&standard, &probes)?;
    let panel: String = args.json_opt("panel")?.unwrap_or_else(|| "overview".to_owned());
    let title: String = args.json_opt("title")?.unwrap_or_else(|| "Face gap".to_owned());
    let ctx = sheet::Ctx {
        gap: &gap,
        report: &report,
        bundle: &bundle,
        title: &title,
    };
    Ok(Out::picture((sheet::draw(&ctx, &panel)?, report)))
}
