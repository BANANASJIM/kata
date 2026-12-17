use kata_anatomy::Hints;
use kata_model::{JSON_TY, Ty};

use crate::spec::{CHARACTER, param};
use crate::{Error, OpSpec, Param};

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

fn run_standard(_: &crate::Args<'_>) -> Result<crate::Out, Error> {
    Ok(crate::Out::json(&crate::measure::bundled_anatomy()?))
}

fn run_extract(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let hints: Hints = args.json_opt("hints")?.unwrap_or_default();
    let standard = crate::measure::anatomy_standard(args.json_opt("standard")?)?;
    let parts = args.json_opt("parts")?;
    crate::measure::extract(
        args.character("character")?,
        args.str("target")?,
        parts,
        &hints,
        &standard,
    )
    .map(|report| crate::Out::json(&report))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "anatomy",
    summary: "read a character's anatomy",
    replays: &[],
    ops: &[
        crate::Op::new(DEFINITIONS, run_standard),
        crate::Op::new(EXTRACT, run_extract),
    ],
};
