#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::many_single_char_names,
    clippy::suboptimal_flops
)]
//! Mouth lip-seal, VRM 1.0 viseme authoring, and quad-topology oral cavity/teeth/tongue generation.

pub mod build;
pub mod clearance;
pub mod data;
pub mod frame;
pub mod layers;
pub mod lips;
pub mod opening;
pub mod visemes;

use crate::{Error, input};
use kata_model::PartTree;

pub(super) fn joint(tree: &PartTree, name: &str) -> Result<u16, Error> {
    let target = tree.mapping.bones.get(name).map_or(name, String::as_str);
    tree.skeleton
        .as_ref()
        .and_then(|skeleton| skeleton.names.iter().position(|n| n == target))
        .and_then(|at| u16::try_from(at).ok())
        .ok_or_else(|| input(format!("expected a mapped {name} joint")))
}
