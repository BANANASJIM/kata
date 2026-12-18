mod joints;
use crate::recipe::replay::articulation::motion;
mod pose;
use std::collections::BTreeMap;

use kata_model::{EDIT_TY, Footprint, OpSpec, PartTree, Skeleton, Ty, standard::standard};

use crate::spec::{CHARACTER, op, param};
use crate::{Edit, Error, Moves, Receipt, input};

pub const RIG_REFIT: OpSpec = op(
    "rig_refit",
    "Resolve pivot positions together on the input rest surface. Keep joint orientations and the world positions of \
     unlisted joints. The receipt gives actual world shifts in meters by joint name under joints",
    &[
        CHARACTER,
        param(
            "anchors",
            "bone or joint to Point, with mapping taking precedence. Use {landmark: [part, name]}, \
            {region: [part, name]}, {joint: name}, {point: [x, y, z]} or {mix: [[Point, weight], ...]} summing to 1. \
            JSON file in the CLI. On replay, literal points follow the input joint frame",
        )
        .of(Ty::Map(&Ty::Object("Point")))
        .unit("m"),
    ],
    &[],
)
.footprint(Footprint {
    changes: &[
        "skeleton/translations",
        "skeleton/inverse_binds",
        "skeleton/bind_reference",
        "<part>/recipe",
    ],
    knock_on: &["inverse binds compensate for pivot shifts so the input skin stays put"],
    side_effects: &["subsequent poses rotate around the new pivots with the existing weights"],
})
.returns(EDIT_TY)
.errors(&["invalid_input"])
.examples(&["edit = kata.rig_refit(character, {'upper_arm.L': {'region': ['body.skin', 'socket.L']}})"]);

pub const PRUNE_JOINTS: OpSpec = op(
    "prune_joints",
    "Return a new character with only these joints. Each removed joint's weights go to its nearest kept \
     ancestor; kept joints are reparented to their nearest kept ancestor; rigid attachments follow their joint's \
     weights (one whose joint has no destination keeps its name). Pruning every joint leaves \
     no skeleton. The receipt's moves maps each removed joint to the joint that took its weights, or None",
    &[
        CHARACTER,
        param("keep", "joint names to keep; in the CLI, a JSON file holding the list").of(Ty::List(&Ty::Str)),
    ],
    &[],
)
.footprint(Footprint {
    changes: &[
        "skeleton/*",
        "<part>/joints",
        "<part>/weights",
        "relations/rigid_attachments",
        "mapping/bones",
    ],
    knock_on: &[
        "kept joints keep their world transforms and inverse binds; skinned positions stay put where the \
         skeleton sits in its bind pose (world times inverse bind is identity)",
        "mapping entries of \
                                                                                          removed joints go",
    ],
    side_effects: &[
        "bends between a removed joint and its kept ancestor are lost; its vertices follow the ancestor",
        "a removed joint's non-uniform scale under a rotated kept child leaves a shear that translation, \
         rotation and scale cannot hold, so that child's world transform changes",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input"]);

pub const RENAME_JOINTS: OpSpec = op(
    "rename_joints",
    "Return a new character with joints renamed; joints left out keep their names; rigid attachments follow",
    &[
        CHARACTER,
        param("names", "{old name: new name}, a JSON file in the CLI").of(Ty::Map(&Ty::Str)),
    ],
    &[],
)
.footprint(Footprint {
    changes: &["skeleton/names", "relations/rigid_attachments", "mapping/bones"],
    knock_on: &["the mapping follows the new names"],
    side_effects: &[],
})
.returns(EDIT_TY)
.errors(&["invalid_input"]);

pub const RETARGET: OpSpec = op(
    "retarget",
    "Return a new character bound to the target skeleton. Each source joint's weights go to the target joint it \
     maps to, or else to the mapping of its nearest mapped ancestor; rigid attachments follow the same way (one \
     whose joint has no destination keeps its name). The receipt's moves maps each source joint to its target \
     joint, or None",
    &[
        CHARACTER,
        param(
            "skeleton",
            "the target skeleton; in the CLI, a GLB whose skeleton it is",
        )
        .of(Ty::Value("Skeleton")),
        param(
            "joints",
            "{source joint: target joint}, a JSON file in the CLI; None maps joints with equal names",
        )
        .of(Ty::Map(&Ty::Str))
        .optional(),
    ],
    &[],
)
.footprint(Footprint {
    changes: &[
        "skeleton/*",
        "<part>/joints",
        "<part>/weights",
        "relations/rigid_attachments",
        "mapping/bones",
    ],
    knock_on: &[
        "skinned positions stay put where the target sits in its bind pose; elsewhere they follow the target's \
         world times inverse bind",
        "mapping entries follow joints that joints maps; the rest go",
    ],
    side_effects: &[],
})
.returns(EDIT_TY)
.errors(&["invalid_input"]);

fn run_append(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let chains: Vec<Vec<(String, [f32; 3])>> = args.json("chains")?;
    append_chains_edit(args.character("character")?, args.str_opt("parent")?, &chains).map(crate::Out::edit)
}

fn run_refit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    rig_refit(args.character("character")?, &args.json("anchors")?).map(crate::Out::edit)
}

fn run_prune(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let keep: Vec<String> = args.json("keep")?;
    prune_joints_edit(args.character("character")?, &keep).map(crate::Out::edit)
}

fn run_rename(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    rename_joints_edit(args.character("character")?, &args.json("names")?).map(crate::Out::edit)
}

fn run_retarget(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints: Option<std::collections::BTreeMap<String, String>> = args.json_opt("joints")?;
    retarget_edit(
        args.character("character")?,
        args.skeleton("skeleton")?,
        joints.as_ref(),
    )
    .map(crate::Out::edit)
}

pub const APPEND: OpSpec = op(
    "append_chains",
    "Return a character with chains under a shared parent. Joint axes inherit the parent bind frame. Without a \
     parent each chain starts a new root on the model axes, also on a character with no skeleton yet. A joint \
     with a standard name is mapped to that name unless another joint already is.",
    &[
        CHARACTER,
        param("parent", "joint name, or None for new roots").of(Ty::Union(&[Ty::Str, Ty::Nothing])),
        param(
            "chains",
            "list of chains of [name, [x,y,z]] in bind space, a JSON file in the CLI. On replay, points follow the parent bind frame",
        )
        .of(Ty::List(&Ty::List(&Ty::Tuple(&[
            Ty::Str,
            Ty::Array("float32", &["3"]),
        ]))))
        .unit("m"),
    ],
    &["skeleton/*", "mapping/bones", "<part>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"]);

pub fn append_chains(
    tree: &PartTree,
    parent: Option<&str>,
    chains: &[Vec<(String, [f32; 3])>],
) -> Result<PartTree, Error> {
    let mut tree = tree.clone();
    let rig = tree.skeleton.get_or_insert_default();
    motion::append(rig, parent, chains)?;
    for (name, _) in chains
        .iter()
        .flatten()
        .filter(|(name, _)| standard().joint(name).is_some())
    {
        tree.mapping.bones.entry(name.clone()).or_insert_with(|| name.clone());
    }
    Ok(tree)
}

// Keep aliases that still resolve to the intended joint. A pruned alias may now refer to an ancestor.
fn remap_rigid<'a>(old: &PartTree, tree: &mut PartTree, target: impl Fn(&str) -> Option<&'a String>) {
    for mesh in tree.parts.values_mut() {
        if let Some(step) = mesh.recipe.first_mut().filter(|s| s.op == crate::recipe::FREEFORM)
            && let Some(name) = step.params["joint"].as_str()
        {
            let joint = old.mapping.bones.get(name).map_or(name, String::as_str);
            if let Some(to) = target(joint)
                && tree.mapping.bones.get(name).map_or(name, String::as_str) != to
            {
                std::sync::Arc::make_mut(step).params["joint"] = serde_json::json!(to);
            }
        }
    }
}

pub fn prune_joints(tree: &PartTree, keep: &[String]) -> Result<(PartTree, Moves), Error> {
    let (mut pruned, moves) = kata_rig::prune(tree, keep).map_err(input)?;
    remap_rigid(tree, &mut pruned, |name| moves.get(name)?.as_ref());
    Ok((pruned, moves))
}

pub fn rename_joints(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<PartTree, Error> {
    let mut renamed = kata_rig::rename(tree, names).map_err(input)?;
    remap_rigid(tree, &mut renamed, |name| names.get(name));
    renamed
        .skeleton
        .as_ref()
        .map(Skeleton::validate)
        .transpose()
        .map_err(input)?;
    Ok(renamed)
}

pub fn retarget(
    tree: &PartTree,
    skeleton: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<(PartTree, Moves), Error> {
    skeleton.validate().map_err(input)?;
    let (mut retargeted, moves) = kata_rig::retarget(tree, skeleton, joints).map_err(input)?;
    remap_rigid(tree, &mut retargeted, |name| moves.get(name)?.as_ref());
    Ok((retargeted, moves))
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
    kata_rig::refit(&mut value, anchors).map_err(crate::input)?;
    motion::install(
        tree,
        &mut value,
        motion::REFIT,
        serde_json::json!({"anchors":anchors}),
        None,
    )?;
    Ok(Receipt::new("rig_refit", tree, &value)
        .with("joints", crate::reshape::joints(tree, &value, 0.0))
        .into_edit(value))
}

pub fn prune_joints_edit(tree: &PartTree, keep: &[String]) -> Result<Edit, Error> {
    Ok(moved(
        "prune_joints",
        tree,
        prune_joints(tree, keep)?,
        "carried no weight and was dropped",
    ))
}

pub fn retarget_edit(
    tree: &PartTree,
    skeleton: &Skeleton,
    joints: Option<&BTreeMap<String, String>>,
) -> Result<Edit, Error> {
    let mut edit = moved(
        "retarget",
        tree,
        retarget(tree, skeleton, joints)?,
        "maps to no target joint",
    );
    if joints.is_none() {
        edit.receipt.defaults.push("joints: joints with equal names".to_owned());
    }
    Ok(edit)
}

pub fn rename_joints_edit(tree: &PartTree, names: &BTreeMap<String, String>) -> Result<Edit, Error> {
    let renamed = rename_joints(tree, names)?;
    Ok(Receipt::new("rename_joints", tree, &renamed).into_edit(renamed))
}

pub fn append_chains_edit(
    tree: &PartTree,
    parent: Option<&str>,
    chains: &[Vec<(String, [f32; 3])>],
) -> Result<Edit, Error> {
    let mut appended = append_chains(tree, parent, chains)?;
    if tree.skeleton.is_some() {
        motion::install(
            tree,
            &mut appended,
            motion::APPEND,
            serde_json::json!({"parent":parent,"chains":chains}),
            None,
        )?;
    }
    Ok(Receipt::new("append_chains", tree, &appended).into_edit(appended))
}
pub const DOMAIN: crate::Domain = crate::Domain {
    name: "rig",
    summary: "pose connected objects and edit skeletons",
    replays: &[
        joints::REPLAY,
        motion::replay(motion::REFIT),
        motion::replay(motion::APPEND),
    ],
    ops: &[
        crate::Op::new(joints::FRAMES, joints::frames),
        crate::Op::new(joints::POSE, joints::pose),
        crate::Op::new(joints::trace::SPEC, joints::trace::run),
        crate::Op::new(pose::SPEC, pose::run_pose),
        crate::Op::new(APPEND, run_append),
        crate::Op::new(RIG_REFIT, run_refit),
        crate::Op::new(PRUNE_JOINTS, run_prune),
        crate::Op::new(RENAME_JOINTS, run_rename),
        crate::Op::new(RETARGET, run_retarget),
    ],
};
