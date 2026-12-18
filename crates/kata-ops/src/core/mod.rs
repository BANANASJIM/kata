pub mod annotate;
pub mod args;
pub mod assets;
pub mod character;
pub mod connections;
pub mod contact;
pub mod data;
pub mod diff;
pub mod error;
pub mod export;
pub mod geometry;
pub mod measure;
mod note;
pub mod op;
pub mod patch;
pub mod pose;
pub mod receipt;
pub mod recipe;
pub mod recipe_file;
pub mod render;
pub mod reshape;
pub mod resources;
pub mod rest;
pub mod review;
pub mod spec;
pub mod structure;
pub mod subdivision;
pub mod validate;
pub mod view;

use character::{
    LOAD, MAPPING_OP, PART, PARTS, SAVE, SKELETON, WITH_IMAGE, WITH_MAPPING, WITH_MATERIAL, WITH_PART, WITH_RELATIONS,
    WITH_SKELETON, WITHOUT_IMAGE, WITHOUT_MATERIAL, WITHOUT_PART,
};
use op::{Domain, Op};
use pose::{BAKE_REST_POSE, EVALUATE, POSE_OP, WORLD_MATRICES};
use recipe::replay::articulation::motion;

pub const CORE: Domain = Domain {
    name: "core",
    summary: "characters and their parts, files, discovery, poses, diffs and review",
    replays: &[
        connections::REPLAY,
        connections::follow::REPLAY,
        resources::asset::REPLAY,
        motion::replay(motion::LIVE),
        motion::replay(motion::REPLACE),
        motion::replay(motion::BAKE),
    ],
    ops: &[
        Op::contract(spec::SPEC),
        Op::new(resources::RESOURCES, resources::run_resources),
        Op::new(resources::asset::SPEC, resources::asset::run_asset),
        Op::new(data::DATA, data::run),
        Op::new(LOAD, character::run_load),
        Op::contract(SAVE),
        Op::contract(note::NOTE),
        Op::contract(crate::recipe::algorithms::SPEC),
        Op::contract(PARTS),
        Op::contract(PART),
        Op::new(connections::follow::SPEC, connections::follow::run),
        Op::new(connections::QUERY, connections::run_query),
        Op::new(connections::EDIT, connections::run_edit),
        Op::contract(WITH_PART),
        Op::contract(WITHOUT_PART),
        Op::contract(MAPPING_OP),
        Op::contract(WITH_MAPPING),
        Op::new(annotate::ANNOTATE, annotate::run_annotate),
        Op::contract(WITH_SKELETON),
        Op::contract(SKELETON),
        Op::contract(WITH_MATERIAL),
        Op::contract(WITHOUT_MATERIAL),
        Op::contract(WITH_IMAGE),
        Op::contract(WITHOUT_IMAGE),
        Op::new(export::EXPORT, export::run_export),
        Op::contract(WITH_RELATIONS),
        Op::new(POSE_OP, pose::run_pose),
        Op::new(BAKE_REST_POSE, pose::run_bake_rest_pose),
        Op::new(EVALUATE, pose::run_evaluate),
        Op::new(WORLD_MATRICES, pose::run_world_matrices),
        Op::new(diff::DIFF, diff::run_diff),
    ],
    data: data::CORE,
};
