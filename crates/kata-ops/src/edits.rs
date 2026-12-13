//! The ops that return a modified character, each as an `Edit` with its receipt.

use std::collections::BTreeMap;

use kata_export::Kind;
use kata_kernel::Pose;
use kata_model::{Mapping, PartTree, Skeleton};
use serde_json::{Value, json};

use super::receipt::{Edit, Receipt};
use super::{Error, Moves, OWN_MAPPING};

fn mapped(op: &'static str, before: &PartTree, after: PartTree, mapping: Option<&Mapping>) -> Edit {
    let mut receipt = Receipt::new(op, before, &after);
    if mapping.is_none() {
        receipt.defaults.push(OWN_MAPPING.to_owned());
    }
    receipt.into_edit(after)
}

pub fn pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<Edit, Error> {
    Ok(mapped("pose", tree, super::pose(tree, pose, mapping)?, mapping))
}

pub fn bake_rest_pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<Edit, Error> {
    Ok(mapped(
        "bake_rest_pose",
        tree,
        super::bake_rest_pose(tree, pose, mapping)?,
        mapping,
    ))
}

pub fn annotate(tree: &PartTree, source: Option<&str>, rest: bool) -> Result<Edit, Error> {
    let (annotated, annotation) = super::annotate(tree, source, rest)?;
    let mut receipt = Receipt::new("annotate", tree, &annotated);
    let Value::Object(mut report) = json!(annotation) else {
        unreachable!("an annotation serializes to an object")
    };
    if let Some(Value::Array(losses)) = report.remove("losses") {
        receipt.losses = losses
            .iter()
            .filter_map(|loss| loss.as_str().map(str::to_owned))
            .collect();
    }
    if source.is_none() {
        receipt
            .defaults
            .push("source: the map whose joint names match best (see source)".to_owned());
    }
    for (kind, counts) in report.get("summary").and_then(Value::as_object).into_iter().flatten() {
        if let Some(missing) = counts.get("missing").and_then(Value::as_u64).filter(|&n| n > 0) {
            receipt.warnings.push(format!("{missing} {kind} missing (see {kind})"));
        }
    }
    receipt.extras = report;
    Ok(receipt.into_edit(annotated))
}

fn moved(op: &'static str, tree: &PartTree, (edited, moves): (PartTree, Moves), lost: &str) -> Edit {
    let mut receipt = Receipt::new(op, tree, &edited);
    receipt.warnings.extend(
        moves
            .iter()
            .filter(|(_, to)| to.is_none())
            .map(|(joint, _)| format!("joint {joint} {lost}")),
    );
    receipt.with("moves", moves).into_edit(edited)
}

pub fn rig_refit(tree: &PartTree, anchors: &BTreeMap<String, kata_kernel::spec::Point>) -> Result<Edit, Error> {
    let mut value = tree.clone();
    kata_rig::refit(&mut value, anchors).map_err(super::input)?;
    Ok(Receipt::new("rig_refit", tree, &value)
        .with("joints", super::deform::joints(tree, &value, 0.0))
        .into_edit(value))
}

pub fn prune_joints(tree: &PartTree, keep: &[String]) -> Result<Edit, Error> {
    Ok(moved(
        "prune_joints",
        tree,
        super::prune_joints(tree, keep)?,
        "carried no weight and was dropped",
    ))
}

pub fn retarget(
    tree: &PartTree,
    skeleton: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<Edit, Error> {
    let mut edit = moved(
        "retarget",
        tree,
        super::retarget(tree, skeleton, joints)?,
        "maps to no target joint",
    );
    if joints.is_none() {
        edit.receipt.defaults.push("joints: joints with equal names".to_owned());
    }
    Ok(edit)
}

pub fn rename_joints(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<Edit, Error> {
    let renamed = super::rename_joints(tree, names)?;
    Ok(Receipt::new("rename_joints", tree, &renamed).into_edit(renamed))
}

pub fn append_chains(tree: &PartTree, parent: &str, chains: &[Vec<(String, [f32; 3])>]) -> Result<Edit, Error> {
    let appended = super::append_chains(tree, parent, chains)?;
    Ok(Receipt::new("append_chains", tree, &appended).into_edit(appended))
}

/// The exported bytes and a receipt: what the copy lost, converted or defaulted; the character is unchanged.
pub fn export(
    tree: &PartTree,
    profile: &str,
    mapping: Option<&str>,
    meta: Option<&str>,
) -> Result<(Vec<u8>, Receipt), Error> {
    let (bytes, manifest) = super::export(tree, profile, mapping, meta)?;
    let mut receipt = Receipt::new("export", tree, tree);
    for entry in &manifest {
        let line = format!("{}: {}", entry.subject, entry.note);
        match entry.kind {
            Kind::Dropped => receipt.losses.push(line),
            Kind::Converted => receipt.warnings.push(format!("converted {line}")),
            Kind::Defaulted => receipt.defaults.push(line),
            Kind::Suspect => receipt.warnings.push(line),
        }
    }
    if mapping.is_none() {
        receipt.defaults.push(OWN_MAPPING.to_owned());
    }
    Ok((bytes, receipt.with("manifest", manifest)))
}
