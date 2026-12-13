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
use op::Domain;

pub const CORE: Domain = Domain {
    name: "core",
    summary: "characters and their parts, files, discovery, poses, diffs, verification and review",
    ops: &[
        spec::SPEC,
        resources::RESOURCES,
        ranges::RANGES,
        review::DEPTH_OP,
        review::OVERLAY_OP,
        review::METRICS_OP,
        review::RELIEF_OP,
        review::REVIEW_OP,
        review::expose::SPEC,
        turnaround::TURNAROUND_OP,
        verify::VERIFY,
        LOAD,
        SAVE,
        PARTS,
        PART,
        WITH_PART,
        WITHOUT_PART,
        MAPPING_OP,
        WITH_MAPPING,
        ANNOTATE,
        SOURCES,
        WITH_SKELETON,
        SKELETON,
        PART_PATH,
        WITH_MATERIAL,
        WITHOUT_MATERIAL,
        WITH_IMAGE,
        WITHOUT_IMAGE,
        EXPORT,
        WITH_RELATIONS,
        POSE_OP,
        BAKE_REST_POSE,
        EVALUATE,
        WORLD_MATRICES,
        DIFF,
    ],
};
