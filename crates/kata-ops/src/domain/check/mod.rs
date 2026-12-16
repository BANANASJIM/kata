pub mod conform;
mod sweep;
pub mod triage;

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Ty};

use kata_model::{Mapping, PartTree, Relations};

use crate::assets::Thresholds;
use crate::spec::{MAPPING, TOUCH, op, param};
use crate::{CheckReport, Error, OWN_MAPPING, PoseSet, bundled, fingerprint, input, thresholds};

pub const CHECK: OpSpec = op(
    "check",
    "Pose the character through each pose and report issues: the findings of one kind between one part pair \
     (and region) over every pose, worst first (problems before the rest, then by the bundled rank: visible, \
     size, poses, count), each with its poses and counts, worst pose, extent, point, regions, joints and its \
     count in the pose with no turns (rest). Findings are part pairs, and faces within one part, whose \
     triangles cross (intersection, or contact where allowed by relations, or within a part whose source op is \
     in the bundled self_contact), located by faces, regions, joints and a point; crossings no deeper than \
     touch apart, as touch; rigid attachments that drift past their tolerance (detached). totals count \
     findings and issues per kind. The first top issues are listed and omitted counts the rest; findings holds \
     every finding with its faces only with detail. Also coverage, including joints no pose turned; the \
     defaults it used; its inputs; and, given a baseline (the earlier character, or its report of the same schema listing all its \
     issues, top 0), per issue what rose or fell. Expression poses fold morphs in like any pose. problems counts \
     intersection and detached findings. triage ranks issues by what shows",
    &[
        param("character", "the character, as loaded").of(CHARACTER_TY),
        param(
            "poses",
            "pose set {poses: [POSE], schema: 2 (optional)}, a JSON file in the CLI; POSE as in pose; None is \
             default_poses",
        )
        .of(Ty::Object("PoseSet"))
        .optional(),
        MAPPING.optional(),
        param(
            "relations",
            "same shape as with_relations takes, a JSON file in the CLI; None uses the character's own",
        )
        .of(Ty::Object("Relations"))
        .optional(),
        TOUCH,
        param(
            "baseline",
            "the earlier character to compare against (checked here with the same poses, mapping, relations and touch), \
             or an earlier check report that lists all its issues; in the CLI a model file, or a report as a .json \
             file or inline JSON",
        )
        .of(Ty::Union(&[CHARACTER_TY, Ty::Object("CheckReport")]))
        .optional(),
        param(
            "top",
            "issues to list, all for 0; None is the bundled number (default_thresholds)",
        )
        .of(Ty::Int)
        .unit("issues")
        .optional()
        .keyword(),
        param("detail", "also return every finding with its faces, which can be megabytes")
            .of(Ty::Bool)
            .or("False")
            .keyword(),
    ],
    &[],
)
.returns(Ty::Object("CheckReport"))
.errors(&["invalid_input", "bundled_data"])
.examples(&[
    "report = kata.check(character)\nprint(report[\"problems\"], report[\"coverage\"][\"skipped_poses\"])",
]);

pub const DEFAULT_THRESHOLDS: OpSpec = op(
    "default_thresholds",
    "The bundled thresholds check and intersecting_faces use where relations or arguments give none: touch, in \
     meters, absorbs the rounding of posed positions where two surfaces meet",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const DEFAULT_POSES: OpSpec = op(
    "default_poses",
    "The bundled pose set check uses when given none; it names Kata standard joints and expressions",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

fn run_triage(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let report: crate::CheckReport = args.json("report")?;
    let poses: Option<crate::PoseSet> = args.json_opt("poses")?;
    let mapping: Option<kata_model::Mapping> = args.json_opt("mapping")?;
    let views: Option<Vec<String>> = args.json_opt("views")?;
    let request = triage::Request {
        poses: poses.as_ref(),
        mapping: mapping.as_ref(),
        views: views.as_deref(),
        top: args.json_opt("top")?,
        backend: crate::args::backend(args)?,
    };
    triage::triage(args.character("character")?, &report, &request).map(|triaged| crate::Out::json(&triaged))
}

fn run_conform(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let mapping: Option<kata_model::Mapping> = args.json_opt("mapping")?;
    crate::measure::conform(args.character("character")?, args.str("profile")?, mapping.as_ref())
        .map(|report| crate::Out::json(&report))
}

fn run_check(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let poses: Option<crate::PoseSet> = args.json_opt("poses")?;
    let mapping: Option<kata_model::Mapping> = args.json_opt("mapping")?;
    let relations: Option<kata_model::Relations> = args.json_opt("relations")?;
    let report: Option<crate::CheckReport> = match args.get("baseline") {
        crate::Arg::Character(_) => None,
        _ => args.json_opt("baseline")?,
    };
    let baseline = args
        .character_opt("baseline")
        .ok()
        .flatten()
        .map(Baseline::Character)
        .or_else(|| report.as_ref().map(Baseline::Report));
    let show = Show {
        top: args.json_opt("top")?,
        detail: args.json("detail")?,
    };
    check(
        args.character("character")?,
        poses.as_ref(),
        mapping.as_ref(),
        relations.as_ref(),
        args.json_opt("touch")?,
        baseline,
        show,
    )
    .map(|report| crate::Out::json(&report))
}

fn limits(touch: Option<f32>, bundle: &Thresholds) -> kata_check::Limits {
    kata_check::Limits {
        touch: touch.unwrap_or(bundle.touch),
        self_contact: bundle.self_contact.clone(),
        rank: bundle.rank.clone(),
    }
}

/// What a check compares against: an earlier report that lists all its issues, or the earlier character itself,
/// which is checked here with the same poses, mapping, relations and touch.
#[derive(Clone, Copy, Debug)]
pub enum Baseline<'a> {
    Report(&'a CheckReport),
    Character(&'a PartTree),
}

pub fn check(
    tree: &PartTree,
    poses: Option<&PoseSet>,
    mapping: Option<&Mapping>,
    relations: Option<&Relations>,
    touch: Option<f32>,
    baseline: Option<Baseline>,
    show: Show,
) -> Result<CheckReport, Error> {
    let bundled: PoseSet = bundled("bundled poses", crate::DEFAULT_POSES)?;
    let bundle = thresholds()?;
    let limits = limits(touch, &bundle);
    let run = |tree: &PartTree, baseline: Option<&CheckReport>| {
        let mut report = kata_check::check(
            tree,
            poses.unwrap_or(&bundled),
            Some(mapping.unwrap_or(&tree.mapping)),
            relations.unwrap_or(&tree.relations),
            &limits,
            baseline,
        )
        .map_err(input)?;
        report.inputs.character = Some(fingerprint(tree));
        Ok::<_, Error>(report)
    };
    let earlier = match baseline {
        Some(Baseline::Character(earlier)) => Some(run(earlier, None)?),
        _ => None,
    };
    let given = match baseline {
        Some(Baseline::Report(report)) => Some(report),
        _ => earlier.as_ref(),
    };
    let mut report = run(tree, given)?;
    (report.pending, report.warnings) = crate::recipe::pending::status(tree);
    if touch.is_none() {
        report
            .defaults
            .push(format!("touch: {} m, bundled (default_thresholds)", limits.touch));
    }
    if poses.is_none() {
        report.defaults.push("poses: the bundled set (default_poses)".into());
    }
    if relations.is_none() {
        report.defaults.push("relations: the character's own".into());
    }
    if mapping.is_none() {
        report.defaults.push(OWN_MAPPING.into());
    }
    if show.top.is_none() {
        report
            .defaults
            .push(format!("top: {} issues, bundled (default_thresholds)", bundle.top));
    }
    if !show.detail {
        report.findings.clear();
    }
    Ok(shorten(report, show.top.unwrap_or(bundle.top)))
}

/// How much of a check report to keep.
#[derive(Clone, Copy, Debug, Default)]
pub struct Show {
    /// How many issues to list, all for 0; None is the bundled number.
    pub top: Option<usize>,
    /// Keep every finding, with its faces.
    pub detail: bool,
}

/// The first `top` issues, all of them for 0, with the rest counted in `omitted`.
#[must_use]
pub fn shorten(mut report: CheckReport, top: usize) -> CheckReport {
    if top > 0 && report.issues.len() > top {
        report.omitted = report.issues.len() - top;
        report.issues.truncate(top);
    }
    report
}
pub const DOMAIN: crate::Domain = crate::Domain {
    name: "check",
    summary: "pose a character through pose sets and report what crosses, drifts or departs from the standard",
    replays: &[],
    ops: &[
        crate::Op::new(triage::TRIAGE, run_triage),
        crate::Op::new(conform::CONFORM, run_conform),
        crate::Op::new(conform::DEFAULT_STANDARD, |_| {
            Ok(crate::Out::Json(crate::STANDARD.to_owned()))
        }),
        crate::Op::new(CHECK, run_check),
        crate::Op::new(sweep::POSE_SWEEP, sweep::run_sweep),
        crate::Op::new(sweep::POSE_SWEEP_AT, sweep::run_at),
        crate::Op::new(DEFAULT_THRESHOLDS, |_| {
            Ok(crate::Out::Json(crate::THRESHOLDS.to_owned()))
        }),
        crate::Op::new(DEFAULT_POSES, |_| Ok(crate::Out::Json(crate::DEFAULT_POSES.to_owned()))),
    ],
};
