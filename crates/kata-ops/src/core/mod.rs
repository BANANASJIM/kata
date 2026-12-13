pub mod character;
pub mod diff;
pub mod edits;
pub mod modeling;
pub mod op;
pub mod primitives;
pub mod ranges;
pub mod receipt;
pub mod resources;
pub mod review;
pub mod run;
pub mod spec;
pub mod turnaround;
pub mod validate;
pub mod verify;

use character::{
    ANNOTATE, BAKE_REST_POSE, DIFF, EVALUATE, EXPORT, LOAD, MAPPING_OP, PART, PART_PATH, PARTS, POSE_OP, SAVE,
    SKELETON, SOURCES, WITH_IMAGE, WITH_MAPPING, WITH_MATERIAL, WITH_PART, WITH_RELATIONS, WITH_SKELETON,
    WITHOUT_IMAGE, WITHOUT_MATERIAL, WITHOUT_PART, WORLD_MATRICES,
};
use op::{Domain, Op, Out};

pub const CORE: Domain = Domain {
    name: "core",
    summary: "characters and their parts, files, discovery, poses, diffs, verification and review",
    ops: &[
        Op::contract(spec::SPEC),
        Op::new(resources::RESOURCES, run::resources),
        Op::new(ranges::RANGES, run::range_guide),
        Op::new(review::DEPTH_OP, run::review_depth),
        Op::new(review::OVERLAY_OP, run::review_overlay),
        Op::new(review::METRICS_OP, run::review_metrics),
        Op::new(review::RELIEF_OP, run::review_relief),
        Op::new(review::REVIEW_OP, run::review),
        Op::new(review::expose::SPEC, run::review_exposure),
        Op::new(turnaround::TURNAROUND_OP, run::review_turnaround),
        Op::new(verify::VERIFY, run::verify),
        Op::new(LOAD, run::load),
        Op::contract(SAVE),
        Op::contract(PARTS),
        Op::contract(PART),
        Op::contract(WITH_PART),
        Op::contract(WITHOUT_PART),
        Op::contract(MAPPING_OP),
        Op::contract(WITH_MAPPING),
        Op::new(ANNOTATE, run::annotate),
        Op::new(SOURCES, |_| Ok(Out::json(&crate::sources()))),
        Op::contract(WITH_SKELETON),
        Op::contract(SKELETON),
        Op::new(PART_PATH, run::part_path),
        Op::contract(WITH_MATERIAL),
        Op::contract(WITHOUT_MATERIAL),
        Op::contract(WITH_IMAGE),
        Op::contract(WITHOUT_IMAGE),
        Op::new(EXPORT, run::export),
        Op::contract(WITH_RELATIONS),
        Op::new(POSE_OP, run::pose),
        Op::new(BAKE_REST_POSE, run::bake_rest_pose),
        Op::new(EVALUATE, run::evaluate),
        Op::new(WORLD_MATRICES, run::world_matrices),
        Op::new(DIFF, run::diff),
    ],
};
