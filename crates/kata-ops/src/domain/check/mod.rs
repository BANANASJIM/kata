pub mod conform;
pub mod triage;

use kata_model::{CHARACTER_TY, JSON_TY, OpSpec, Ty};

use crate::spec::{MAPPING, TOUCH, op, param};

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

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "check",
    summary: "pose a character through pose sets and report what crosses, drifts or departs from the standard",
    ops: &[
        crate::Op::contract(triage::TRIAGE),
        crate::Op::contract(conform::CONFORM),
        crate::Op::contract(conform::DEFAULT_STANDARD),
        crate::Op::contract(CHECK),
        crate::Op::contract(DEFAULT_THRESHOLDS),
        crate::Op::contract(DEFAULT_POSES),
    ],
};
