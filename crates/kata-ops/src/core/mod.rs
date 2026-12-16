pub mod annotate;
pub mod args;
pub mod assets;
pub mod board;
pub mod character;
pub mod connections;
pub mod contact;
pub mod diff;
pub mod error;
pub mod export;
pub mod geometry;
pub mod measure;
mod note;
pub mod op;
pub mod patch;
pub mod pose;
pub mod ranges;
pub mod receipt;
pub mod recipe;
pub mod render;
pub mod reshape;
pub mod resources;
pub mod review;
pub mod spec;
pub mod structure;
pub mod subdivision;
pub mod validate;
pub mod view;

use character::{
    LOAD, MAPPING_OP, PART, PART_PATH, PARTS, SAVE, SKELETON, SOURCES, WITH_IMAGE, WITH_MAPPING, WITH_MATERIAL,
    WITH_PART, WITH_RELATIONS, WITH_SKELETON, WITHOUT_IMAGE, WITHOUT_MATERIAL, WITHOUT_PART,
};
use op::{Domain, Op, Out};
use pose::{BAKE_REST_POSE, DEFAULT_POSES, EVALUATE, POSE_OP, WORLD_MATRICES};

pub const CORE: Domain = Domain {
    name: "core",
    summary: "characters and their parts, files, discovery, poses, diffs and review",
    replays: &[connections::REPLAY],
    ops: &[
        Op::contract(spec::SPEC),
        Op::new(resources::RESOURCES, resources::run_resources),
        Op::new(ranges::RANGES, ranges::run_range_guide),
        Op::new(review::DEPTH_OP, review::run_review_depth),
        Op::new(review::OVERLAY_OP, review::run_review_overlay),
        Op::new(review::METRICS_OP, review::run_review_metrics),
        Op::new(review::RELIEF_OP, review::run_review_relief),
        Op::new(LOAD, character::run_load),
        Op::contract(SAVE),
        Op::new(board::SNAPSHOT, board::run_snapshot),
        Op::contract(note::NOTE),
        Op::contract(PARTS),
        Op::contract(PART),
        Op::new(connections::QUERY, connections::run_query),
        Op::new(connections::EDIT, connections::run_edit),
        Op::contract(WITH_PART),
        Op::contract(WITHOUT_PART),
        Op::contract(MAPPING_OP),
        Op::contract(WITH_MAPPING),
        Op::new(annotate::DEFAULT_STANDARD, |_| {
            Ok(Out::Json(crate::STANDARD.to_owned()))
        }),
        Op::new(annotate::ANNOTATE, annotate::run_annotate),
        Op::new(SOURCES, |_| Ok(Out::json(&character::sources()))),
        Op::contract(WITH_SKELETON),
        Op::contract(SKELETON),
        Op::new(PART_PATH, character::run_part_path),
        Op::contract(WITH_MATERIAL),
        Op::contract(WITHOUT_MATERIAL),
        Op::contract(WITH_IMAGE),
        Op::contract(WITHOUT_IMAGE),
        Op::new(export::EXPORT, export::run_export),
        Op::contract(WITH_RELATIONS),
        Op::new(DEFAULT_POSES, |_| Ok(Out::Json(crate::DEFAULT_POSES.to_owned()))),
        Op::new(POSE_OP, pose::run_pose),
        Op::new(BAKE_REST_POSE, pose::run_bake_rest_pose),
        Op::new(EVALUATE, pose::run_evaluate),
        Op::new(WORLD_MATRICES, pose::run_world_matrices),
        Op::new(diff::DIFF, diff::run_diff),
    ],
};
