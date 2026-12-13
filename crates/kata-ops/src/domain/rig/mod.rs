use kata_model::{EDIT_TY, Footprint, OpSpec, Ty};

use crate::Error;
use crate::spec::{CHARACTER, op, param};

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
            JSON file in the CLI",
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
     weights (one whose joint has no destination keeps its name, and check skips it). Pruning every joint leaves \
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
    crate::edits::append_chains(args.character("character")?, args.str("parent")?, &chains).map(crate::Out::edit)
}

fn run_refit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    crate::edits::rig_refit(args.character("character")?, &args.json("anchors")?).map(crate::Out::edit)
}

fn run_prune(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let keep: Vec<String> = args.json("keep")?;
    crate::edits::prune_joints(args.character("character")?, &keep).map(crate::Out::edit)
}

fn run_rename(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    crate::edits::rename_joints(args.character("character")?, &args.json("names")?).map(crate::Out::edit)
}

fn run_retarget(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints: Option<std::collections::BTreeMap<String, String>> = args.json_opt("joints")?;
    crate::edits::retarget(
        args.character("character")?,
        args.skeleton("skeleton")?,
        joints.as_ref(),
    )
    .map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "rig",
    summary: "skeleton edits: append, refit, prune, rename and retarget",
    ops: &[
        crate::Op::new(crate::core::primitives::APPEND, run_append),
        crate::Op::new(RIG_REFIT, run_refit),
        crate::Op::new(PRUNE_JOINTS, run_prune),
        crate::Op::new(RENAME_JOINTS, run_rename),
        crate::Op::new(RETARGET, run_retarget),
    ],
};
