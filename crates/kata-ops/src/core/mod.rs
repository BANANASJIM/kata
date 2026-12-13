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
pub mod spec;
pub mod turnaround;
pub mod validate;
pub mod verify;

use character::{
    ANNOTATE, BAKE_REST_POSE, DIFF, EVALUATE, EXPORT, LOAD, MAPPING_OP, PART, PART_PATH, PARTS, POSE_OP, SAVE,
    SKELETON, SOURCES, WITH_IMAGE, WITH_MAPPING, WITH_MATERIAL, WITH_PART, WITH_RELATIONS, WITH_SKELETON,
    WITHOUT_IMAGE, WITHOUT_MATERIAL, WITHOUT_PART, WORLD_MATRICES,
};
use op::{Domain, Op};

pub const CORE: Domain = Domain {
    name: "core",
    summary: "characters and their parts, files, discovery, poses, diffs, verification and review",
    ops: &[
        Op::contract(spec::SPEC),
        Op::contract(resources::RESOURCES),
        Op::contract(ranges::RANGES),
        Op::contract(review::DEPTH_OP),
        Op::contract(review::OVERLAY_OP),
        Op::contract(review::METRICS_OP),
        Op::contract(review::RELIEF_OP),
        Op::contract(review::REVIEW_OP),
        Op::contract(review::expose::SPEC),
        Op::contract(turnaround::TURNAROUND_OP),
        Op::contract(verify::VERIFY),
        Op::contract(LOAD),
        Op::contract(SAVE),
        Op::contract(PARTS),
        Op::contract(PART),
        Op::contract(WITH_PART),
        Op::contract(WITHOUT_PART),
        Op::contract(MAPPING_OP),
        Op::contract(WITH_MAPPING),
        Op::contract(ANNOTATE),
        Op::contract(SOURCES),
        Op::contract(WITH_SKELETON),
        Op::contract(SKELETON),
        Op::contract(PART_PATH),
        Op::contract(WITH_MATERIAL),
        Op::contract(WITHOUT_MATERIAL),
        Op::contract(WITH_IMAGE),
        Op::contract(WITHOUT_IMAGE),
        Op::contract(EXPORT),
        Op::contract(WITH_RELATIONS),
        Op::contract(POSE_OP),
        Op::contract(BAKE_REST_POSE),
        Op::contract(EVALUATE),
        Op::contract(WORLD_MATRICES),
        Op::contract(DIFF),
    ],
};
