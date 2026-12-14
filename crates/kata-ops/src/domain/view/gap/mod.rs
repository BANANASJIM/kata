//! Static face review in chin-to-eye units: registered frontal depth, normal, ripple and turn fields,
//! section lines, rims, landmarks and the hotspots to edit, all measured on rays and sections shared by every shell.
#![allow(clippy::suboptimal_flops)]

mod bands;
mod compare;
mod field;
mod grid;
mod hotspot;
mod section;
mod settings;
mod shell;

use kata_anatomy::{CurveKind, Hints, Standard};
use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Ty};

use crate::review::REFERENCE;
use crate::spec::{CHARACTER, op, param};
use crate::{Args, Error, Out, input};
use compare::Gap;
use settings::Settings;
use shell::Shell;

pub(super) const FACE_GAP: OpSpec = op(
    "face_gap_report",
    "Compare a head with a reference, and optionally the previous round, in each head's own chin-to-eye units E \
     (registered by anatomy, so scale, offset and rotation drop out). The frontal skin is sampled on a fixed grid of \
     rays; signed depth z (percent of E, positive is ahead of the reference), broad normal error, ripple and turn \
     (degrees, from two perpendicular sections per pixel) are scored in fixed windows over rays and sections valid \
     on every head. Also the landmark, rim (eyes, mouth) and section-line (profile, contour, cheek45) displacements, \
     and the hotspots, the coherent patches of excess and deficit, each with the source triangle as an address for \
     explain(sample=...) and surface edits. Baseline deltas are candidate minus reference, so a falling mae is progress. \
     Anything unobserved is null or {unknown: reason}",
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
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["gap = kata.face_gap_report(candidate, reference, baseline=previous)\nworst = gap['hotspots']['z'][0]['candidate']['anchor']"]);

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
    let settings = Settings::load()?;
    let mut trees = vec![args.character("reference")?, args.character("character")?];
    trees.extend(args.character_opt("baseline")?);
    let parts: Option<Vec<String>> = args.json_opt("parts")?;
    let hints: Hints = args.json_opt("hints")?.unwrap_or_default();
    let standard = grid_standard(&settings)?;
    let shells = trees
        .iter()
        .map(|tree| Shell::sample(tree, parts.as_deref(), &hints, &standard, &settings))
        .collect::<Result<Vec<_>, _>>()?;
    let probes: Vec<[f64; 2]> = args.json_opt("probes")?.unwrap_or_default();
    let gap = Gap::new(&settings, trees, shells)?;
    Ok(Out::json(&gap.report(&standard, &probes)?))
}
