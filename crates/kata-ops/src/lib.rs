mod core;
pub mod domain;

pub use crate::core::annotate::annotate;
use crate::core::args;
pub use crate::core::args::{from_json, from_name, typed};
pub(crate) use crate::core::assets::thresholds;
pub use crate::core::assets::{DEFAULT_POSES, RECIPES, THRESHOLDS, bundled};
pub use crate::core::character::{
    glb, load, load_with, part, part_path, parts, save, sources, with_image, with_mapping, with_material, with_part,
    with_relations, with_skeleton, without_image, without_material, without_part,
};
pub(crate) use crate::core::character::{insert_part, parse, relink_step};
pub(crate) use crate::core::contact::colliders;
pub use crate::core::diff::{diff, fingerprint};
pub use crate::core::error::{ERRORS, Error, Problem, input};
pub use crate::core::export::export_receipt;
pub use crate::core::geometry::{closest_points, project_points, strip};
pub(crate) use crate::core::op::proceed;
pub use crate::core::op::{Arg, Args, Array, Domain, Frame, Op, Out, stop_when};
pub use crate::core::pose::{bake_rest_pose, bake_rest_pose_edit, evaluate, pose, pose_edit, world_matrices};
pub(crate) use crate::core::pose::{expression_pose, posed};
pub use crate::core::receipt::{Edit, Mode, OWN_MAPPING, Receipt};
pub use crate::core::recipe::{generation_receipt, invalidate, mark_edited};
pub use crate::core::render::{Overrides, render_recipe, render_through};
pub use crate::core::resources::{INDEX_ENV, resources};
pub use crate::core::spec::{lookup, ops, spec};
pub use crate::core::verify::{Expect, ProblemCount, Surprise, Verdict, verify};
pub use crate::core::view::{framed, recipe, recipe_arg};
use crate::core::{assets, export, geometry, receipt, render, spec, validate};
pub use crate::core::{board, measure, ranges, recipe, reshape, review};
pub use crate::domain::DOMAINS;
pub use kata_model::standard::STANDARD;

use kata_model::{OpSpec, Param, PartTree};

pub use kata_annotate::Annotation;
pub use kata_check::{Finding as CheckFinding, Issue as CheckIssue, PoseSet, Report as CheckReport};
pub use kata_conform::{Item as ConformItem, Report as ConformReport};
pub use kata_kernel::Pose;
pub use kata_kernel::resample::Welded;
pub use kata_kernel::weights::{INFLUENCES, Skin, Weights};
pub use kata_lib::import::{MMD_UNIT_METERS, Options as ImportOptions};
pub use kata_lib::intersect::Hits;
pub use kata_rig::Moves;
pub use kata_view::{Backend, CAMERA_FIELDS, Camera, Channel, Program, Recipe, Render, ShadingChoice};
