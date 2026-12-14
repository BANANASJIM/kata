mod core;
mod domain;

pub use crate::core::annotate::annotate;
use crate::core::args;
pub use crate::core::args::{from_json, from_name, typed};
pub(crate) use crate::core::assets::thresholds;
pub use crate::core::assets::{DEFAULT_POSES, RECIPES, THRESHOLDS, bundled};
pub use crate::core::character::{
    glb, load, load_with, part, part_path, parts, save, sources, with_image, with_mapping, with_material, with_part,
    with_relations, with_skeleton, without_image, without_material, without_part,
};
pub(crate) use crate::core::character::{insert_part, parse};
pub use crate::core::diff::{diff, fingerprint};
pub use crate::core::error::{ERRORS, Error, Problem, input};
pub use crate::core::export::export_receipt;
pub use crate::core::op::{Arg, Args, Array, Domain, Frame, Op, Out};
pub use crate::core::pose::{bake_rest_pose, bake_rest_pose_edit, evaluate, pose, pose_edit, world_matrices};
pub use crate::core::receipt::{Edit, OWN_MAPPING, Receipt};
pub use crate::core::render::{Overrides, recipe, recipe_arg, recipe_value, view, view_through};
pub use crate::core::resources::{INDEX_ENV, resources};
pub use crate::core::source::{generation_receipt, invalidate, mark_edited};
pub use crate::core::spec::{lookup, ops, spec};
pub use crate::core::verify::{Expect, ProblemCount, Surprise, Verdict, verify};
use crate::core::{assets, export, receipt, render, source, spec, validate};
pub use crate::core::{ranges, review};
pub use crate::domain::DOMAINS;
use crate::domain::check::conform;
pub use crate::domain::check::conform::{STANDARD, conform};
use crate::domain::check::shorten;
pub use crate::domain::check::triage::{Request as TriageRequest, triage};
pub use crate::domain::check::{Baseline, Show, check};
pub use crate::domain::face::features;
pub use crate::domain::garment::{expose, garment_shell};
pub use crate::domain::hair::hair_cards;
pub use crate::domain::mesh::{Triangles, boundary_loops, intersecting_faces, vertex_normals, weld};
pub use crate::domain::rig::{
    append_chains, append_chains_edit, prune_joints, prune_joints_edit, rename_joints, rename_joints_edit, retarget,
    retarget_edit, rig_refit,
};
pub use crate::domain::skin::{
    blend_weights, closest_points, limit_weights, merge_weights, pack_weights, project_points, transfer_weights,
};
pub use crate::domain::surface::{profile, strip};
pub use crate::domain::view::{pick, video};
pub use crate::domain::{
    anatomy, deform, expression, face, garment, hair, layer, param, sculpt, shading, surface, turnaround,
};

use kata_model::{Footprint, Mapping, Mesh, OpSpec, Param, PartTree};

pub use kata_annotate::Annotation;
pub use kata_check::{Finding as CheckFinding, Issue as CheckIssue, PoseSet, Report as CheckReport};
pub use kata_conform::{Item as ConformItem, Report as ConformReport};
pub use kata_kernel::Pose;
pub use kata_kernel::resample::Welded;
pub use kata_kernel::weights::{INFLUENCES, Skin, Weights};
pub use kata_lib::import::{MMD_UNIT_METERS, Options as ImportOptions};
pub use kata_lib::intersect::Hits;
pub use kata_rig::Moves;
pub use kata_view::{Backend, Channel, Program, Recipe, Render, ShadingChoice};
