use std::collections::BTreeMap;

use crate::recipe::replay::articulation::motion;
use kata_kernel::Pose;
use kata_model::{Column, EDIT_TY, Footprint, JSON_TY, Mapping, OpSpec, POINTS_TY, Param, PartTree, SemanticPath, Ty};
use serde::{Deserialize, Serialize};

use crate::spec::{CHARACTER, MAPPING, op, param};
use crate::{Args, Edit, Error, OWN_MAPPING, Out, Receipt, input};

const POSE: Param = param(
    "pose",
    "Only name is required (a string). {name, bones: {Kata joint: TURN}, joints: {joint: TURN}, \
     expressions: {name: weight}, morphs: [{part, morph, weight}]}. Use a JSON file in the CLI. Bundled poses work \
     as they are. Standard bones and expressions resolve through mapping. TURN is {axis: [x, y, z], degrees} \
     about a model axis through the joint on top of the rest pose. Ancestor turns carry the axis from its rest frame",
)
.of(Ty::Object("Pose"));

/// The pose set layout this Kata reads.
pub const POSES_SCHEMA: u32 = 2;

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct PoseSet {
    #[serde(default = "poses_schema")]
    pub schema: u32,
    pub poses: Vec<Pose>,
}

const fn poses_schema() -> u32 {
    POSES_SCHEMA
}

pub const DEFAULT_POSES: OpSpec = op(
    "default_poses",
    "The bundled pose set {schema, poses: [POSE as in pose]}; it names Kata standard joints and expressions",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const POSE_OP: OpSpec = op(
    "pose",
    "Turn the live skeleton and apply morphs to positions. Use joint_pose for editable body transforms and connections.",
    &[CHARACTER, POSE, MAPPING.optional()],
    &["skeleton/rotations", "skeleton/bind_reference", "<part>/positions", "<part>/normals", "<part>/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"])
.examples(&[
    "nod = kata.pose(character, {'name': 'nod', 'joints': {'spine': {'axis': [1, 0, 0], 'degrees': 30}}})",
    "raised = kata.pose(character, kata.default_poses()[\"poses\"][2]).value",
]);

pub const BAKE_REST_POSE: OpSpec = op(
    "bake_rest_pose",
    "Return a new character whose rest is this pose: joints keep the posed rotations, inverse binds become the \
     inverse of their posed world matrices, skinned parts take the posed positions and normals, and morph deltas \
     turn with them; the pose's morphs stay applied, the only change to unskinned parts",
    &[CHARACTER, POSE, MAPPING.optional()],
    &[],
)
.footprint(Footprint {
    changes: &[
        "skeleton/rotations",
        "skeleton/inverse_binds",
        "<part>/positions",
        "<part>/normals",
        "<part>/morphs.*",
        "<part>/recipe",
    ],
    knock_on: &[
        "the baked character at rest looks as the posed one did; skinning is identity there",
        "posing it again starts from the baked rest: TURN axes are read in the new rest frame",
    ],
    side_effects: &[
        "morph deltas are turned by the bake pose's skinning, so they match exactly at that pose and \
         approximately (as linear blend skinning does) elsewhere",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input"]);

pub const EVALUATE: OpSpec = op(
    "evaluate",
    "World positions of every part after skinning (linear blend) with the current skeleton",
    &[CHARACTER],
    &[],
)
.returns(Ty::Map(&POINTS_TY))
.errors(&[]);

pub const WORLD_MATRICES: OpSpec = op(
    "world_matrices",
    "World matrix of every joint, in skeleton order (row-major, m @ v)",
    &[CHARACTER],
    &[],
)
.returns(Ty::Array("float32", &["J", "4", "4"]))
.errors(&[]);

pub fn pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    kata_kernel::pose(tree, pose, Some(mapping.unwrap_or(&tree.mapping))).map_err(input)
}

pub fn bake_rest_pose(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<PartTree, Error> {
    Ok(kata_kernel::bake(&self::pose(tree, pose, mapping)?))
}

#[must_use]
pub fn evaluate(tree: &PartTree) -> BTreeMap<SemanticPath, Column<[f32; 3]>> {
    kata_kernel::evaluate(tree)
}

#[must_use]
pub fn world_matrices(tree: &PartTree) -> Column<[[f32; 4]; 4]> {
    tree.skeleton.as_ref().map_or_default(kata_kernel::world_matrices)
}
fn mapped(op: &'static str, before: &PartTree, after: PartTree, mapping: Option<&Mapping>) -> Edit {
    let mut receipt = Receipt::new(op, before, &after);
    if mapping.is_none() {
        receipt.defaults.push(OWN_MAPPING.to_owned());
    }
    let extrapolated: BTreeMap<_, _> = before
        .relations
        .drivers
        .iter()
        .filter(|(_, d)| d.extrapolates())
        .collect();
    if !extrapolated.is_empty() {
        receipt = receipt.with("extrapolated_drivers", extrapolated);
    }
    receipt.into_edit(after)
}

pub fn pose_edit(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<Edit, Error> {
    recorded(tree, pose, mapping, motion::LIVE)
}

pub fn bake_rest_pose_edit(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>) -> Result<Edit, Error> {
    recorded(tree, pose, mapping, motion::BAKE)
}

fn recorded(tree: &PartTree, pose: &Pose, mapping: Option<&Mapping>, op: &'static str) -> Result<Edit, Error> {
    let resolved = kata_kernel::resolve(pose, Some(mapping.unwrap_or(&tree.mapping))).map_err(input)?;
    let turned = kata_kernel::pose(tree, &resolved, None).map_err(input)?;
    let params = serde_json::json!({"pose":resolved});
    let after = if op == motion::BAKE {
        let mut baked = kata_kernel::bake(&turned);
        motion::install(tree, &mut baked, op, params, Some(&turned))?;
        baked
    } else {
        let mut live = turned;
        motion::install(tree, &mut live, op, params, None)?;
        live
    };
    Ok(mapped(op, tree, after, mapping))
}

pub(super) fn run_pose(args: &Args<'_>) -> Result<Out, Error> {
    let mapping: Option<Mapping> = args.json_opt("mapping")?;
    pose_edit(
        args.character("character")?,
        &args
            .json("pose")
            .map_err(|e| e.suggest("kata.default_poses()['poses']"))?,
        mapping.as_ref(),
    )
    .map(Out::edit)
}

pub(super) fn run_bake_rest_pose(args: &Args<'_>) -> Result<Out, Error> {
    let mapping: Option<Mapping> = args.json_opt("mapping")?;
    bake_rest_pose_edit(args.character("character")?, &args.json("pose")?, mapping.as_ref()).map(Out::edit)
}

pub(super) fn run_evaluate(args: &Args<'_>) -> Result<Out, Error> {
    let positions = evaluate(args.character("character")?);
    Ok(Out::Map(
        positions
            .iter()
            .map(|(path, rows)| (path.to_string(), Out::rows(rows)))
            .collect(),
    ))
}

pub(super) fn run_world_matrices(args: &Args<'_>) -> Result<Out, Error> {
    let matrices = world_matrices(args.character("character")?);
    Ok(Out::F32(crate::Array {
        values: matrices.as_flattened().as_flattened().to_vec(),
        shape: vec![matrices.len(), 4, 4],
    }))
}

pub fn expression_pose(tree: &PartTree, name: &str, weights: &kata_face::Expression) -> Result<Pose, Error> {
    let mut expressions = BTreeMap::new();
    let mut morphs = Vec::new();
    for (morph, &weight) in weights {
        if tree.mapping.expressions.contains_key(morph) {
            expressions.insert(morph.clone(), weight);
            continue;
        }
        let before = morphs.len();
        morphs.extend(
            tree.parts
                .iter()
                .filter(|(_, mesh)| mesh.morphs.iter().any(|(known, _)| known == morph))
                .map(|(path, _)| kata_model::MorphBind {
                    part: path.clone(),
                    morph: morph.clone(),
                    weight,
                }),
        );
        if morphs.len() == before {
            return Err(Error::Input(format!("expression {name}: no part has morph {morph}")));
        }
    }
    Ok(Pose {
        name: name.to_owned(),
        expressions,
        morphs,
        ..Pose::default()
    })
}

pub fn posed(tree: &PartTree, pose: Option<&Pose>) -> Result<PartTree, Error> {
    let Some(pose) = pose else { return Ok(tree.clone()) };
    let mut posed = self::pose(tree, pose, None)?;
    for (key, positions) in evaluate(&posed) {
        posed.parts.get_mut(&key).expect("evaluated part").positions = positions;
    }
    Ok(posed)
}
