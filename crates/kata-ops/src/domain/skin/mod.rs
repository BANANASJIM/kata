mod bends;
mod compress;
mod fit;
mod paint;
mod report;
mod samples;
use crate::recipe::replay::{Replay, call};
use kata_kernel::weights::{self, Weights, transfer};
use kata_model::{CHARACTER_TY, FACES_TY, OpSpec, POINTS_TY, Param, PartTree, Ty};

use crate::spec::{CHARACTER, LIMIT, PATH, op, param};
use crate::{Error, Skin, input, part};

fn faces(mesh: &kata_model::Mesh, region: Option<&str>) -> Result<Vec<usize>, Error> {
    let Some(name) = region else {
        return Ok((0..mesh.indices.len()).collect());
    };
    let ids = mesh
        .regions
        .get(name)
        .ok_or_else(|| input(format!("unknown region {name}")))?;
    Ok(ids.iter().map(|&i| i as usize).collect())
}

pub const LIMIT_WEIGHTS: OpSpec = op(
    "limit_weights",
    "Per vertex: sum the weights of repeated joints, keep the largest limit influences, rescale them to sum 1 (a \
     vertex whose kept weights sum to 0 stays as it is) and pad unused slots with joint 0, weight 0",
    &[
        param("joints", "joints of a part, (N, 4)")
            .of(Ty::Array("uint16", &["N", "4"]))
            .unit("joint index"),
        param("weights", "weights of a part, (N, 4)")
            .of(Ty::Array("float32", &["N", "4"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

pub const PACK_WEIGHTS: OpSpec = op(
    "pack_weights",
    "Dense weights (N, joints) to (N, 4) runtime joints and weights, the way limit_weights does",
    &[
        param("dense", "one column per joint, (N, J)")
            .of(Ty::Array("float32", &["N", "J"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

fn run_merge(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints = args.u16("joints")?.rows::<4>("joints")?;
    let weights = args.f32("weights")?.rows::<4>("weights")?;
    merge_weights(joints, weights).map(|skin| crate::args::skin(&skin))
}

fn run_blend(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints: Vec<Vec<u16>> = args.json("joints")?;
    let weights: Vec<Vec<f32>> = args.json("weights")?;
    blend_weights(&joints, &weights, args.json("limit")?).map(|rows| crate::args::weight_columns(&rows))
}

fn run_closest(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let points = args.f32("points")?.rows::<3>("points")?;
    let region = args.str_opt("region")?;
    let hits = if let crate::Arg::Character(tree) = args.get("character") {
        crate::geometry::closest_points(tree, args.str("path")?, points, region)?
    } else {
        let surface = kata_model::Mesh {
            positions: args.f32("character")?.rows::<3>("positions")?.into(),
            indices: args.u32("path")?.rows::<3>("faces")?.into(),
            ..kata_model::Mesh::default()
        };
        crate::geometry::project_points(&surface, "surface", points, region)?
    };
    let point: Vec<[f32; 3]> = hits.iter().map(|row| row.point).collect();
    let barycentric: Vec<[f32; 3]> = hits.iter().map(|row| row.anchor.barycentric).collect();
    Ok(crate::Out::Map(vec![
        ("point".to_owned(), crate::Out::rows(&point)),
        (
            "face".to_owned(),
            crate::args::u32_vector(hits.iter().map(|row| row.anchor.face).collect()),
        ),
        ("barycentric".to_owned(), crate::Out::rows(&barycentric)),
        (
            "distance".to_owned(),
            crate::Out::vector(hits.iter().map(|row| row.distance).collect()),
        ),
        (
            "signed_distance".to_owned(),
            crate::Out::vector(hits.iter().map(|row| row.signed_distance.unwrap_or(f32::NAN)).collect()),
        ),
    ]))
}

fn run_transfer(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let points = args.f32("points")?.rows::<3>("points")?;
    transfer_weights(
        args.character("character")?,
        args.str("path")?,
        points,
        args.str_opt("region")?,
    )
    .map(|rows| crate::args::weight_columns(&rows))
}

fn run_limit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints = args.u16("joints")?.rows::<4>("joints")?;
    let weights = args.f32("weights")?.rows::<4>("weights")?;
    limit_weights(joints, weights, args.json("limit")?).map(|skin| crate::args::skin(&skin))
}

fn run_pack(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let dense = args.f32("dense")?;
    let width = match dense.shape.as_slice() {
        [_, width] if *width > 0 => *width,
        _ => {
            return Err(Error::Input(
                "dense needs shape (N, J) with J >= 1, one column per joint".to_owned(),
            ));
        }
    };
    pack_weights(&dense.values, width, args.json("limit")?).map(|skin| crate::args::skin(&skin))
}

const POINTS: Param = param("points", "query points (N, 3), a JSON file in the CLI")
    .of(POINTS_TY)
    .unit("m");
const REGION: Param = param("region", "optional named face region in path; None uses all triangles")
    .of(Ty::Str)
    .optional();
const SKIN: Ty = Ty::Map(&Ty::Union(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
    Ty::Array("float32", &["N"]),
]));

pub const CLOSEST: OpSpec = op(
    "closest_points",
    "Closest point, original face, barycentric coordinates, distance and signed_distance for each query. Negative \
     inside a closed outward-wound surface, NaN (JSON null) for open or invalid topology. Python also accepts \
     (positions, faces, points) arrays.",
    &[
        CHARACTER
            .of(Ty::Union(&[CHARACTER_TY, POINTS_TY]))
            .unit("m, when positions are given"),
        PATH.of(Ty::Union(&[Ty::Str, FACES_TY]))
            .unit("vertex index, when faces are given"),
        POINTS,
        REGION,
    ],
    &[],
)
.returns(Ty::Map(&Ty::Array("any", &["N"])))
.errors(&["invalid_input", "unknown_part"]);

pub const TRANSFER: OpSpec = op(
    "transfer_weights",
    "Closest-face barycentric skin per query: joints, normalized weights and dropped mass before normalization. Zero \
     rows stay zero with dropped=1. Duplicate joints sum before retaining the four strongest (ties by joint index).",
    &[CHARACTER, PATH, POINTS, REGION],
    &[],
)
.returns(SKIN)
.errors(&["invalid_input", "unknown_part"]);

pub const MERGE: OpSpec = op(
    "merge_weights",
    "Sum repeated joints in encounter order, preserving total weight and padding to four slots.",
    &[
        param("joints", "joint indices (N, 4)")
            .of(Ty::Array("uint16", &["N", "4"]))
            .unit("joint index"),
        param("weights", "weights (N, 4)")
            .of(Ty::Array("float32", &["N", "4"]))
            .unit("weight"),
    ],
    &[],
)
.returns(Ty::Tuple(&[
    Ty::Array("uint16", &["N", "4"]),
    Ty::Array("float32", &["N", "4"]),
]))
.errors(&["invalid_input"]);

pub const BLEND: OpSpec = op(
    "blend_weights",
    "Merge, limit and normalize arbitrary-length rows. Return joints and weights (N, 4) and dropped mass (N,). \
     Unweighted rows report 1.",
    &[
        param("joints", "joint indices per vertex")
            .of(Ty::Array("uint16", &["N", "K"]))
            .unit("joint index"),
        param("weights", "weights in matching rows")
            .of(Ty::Array("float32", &["N", "K"]))
            .unit("weight"),
        LIMIT,
    ],
    &[],
)
.returns(SKIN)
.errors(&["invalid_input"]);
pub fn transfer_weights(
    tree: &PartTree,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Weights>, Error> {
    let mesh = part(tree, path)?;
    let surface = crate::geometry::projector(mesh, path, region)?;
    points
        .iter()
        .enumerate()
        .map(|(i, &point)| {
            transfer(mesh, surface.closest(point).anchor).map_err(|e| Error::Input(format!("{path} query {i}: {e}")))
        })
        .collect()
}
pub fn merge_weights(joints: &[[u16; 4]], weights: &[[f32; 4]]) -> Result<Skin, Error> {
    matching_rows(joints.len(), weights.len())?;
    let (joints, weights): (Vec<_>, Vec<_>) = joints.iter().zip(weights).map(|(&j, &w)| weights::merged(j, w)).unzip();
    Ok((joints.into(), weights.into()))
}

pub fn blend_weights(joints: &[Vec<u16>], weights: &[Vec<f32>], limit: usize) -> Result<Vec<Weights>, Error> {
    matching_rows(joints.len(), weights.len())?;
    joints
        .iter()
        .zip(weights)
        .enumerate()
        .map(|(i, (j, w))| {
            if j.len() != w.len() {
                return Err(Error::Input(format!(
                    "row {i}: {} joints but {} weights",
                    j.len(),
                    w.len()
                )));
            }
            weights::pack_row(j.iter().copied().zip(w.iter().copied()), limit).map_err(input)
        })
        .collect()
}

pub fn matching_rows(joints: usize, weights: usize) -> Result<(), Error> {
    if joints != weights {
        return Err(Error::Input(format!(
            "joints has {joints} rows and weights {weights}; they need the same"
        )));
    }
    Ok(())
}
pub fn limit_weights(joints: &[[u16; 4]], weights: &[[f32; 4]], limit: usize) -> Result<Skin, Error> {
    matching_rows(joints.len(), weights.len())?;
    weights::limit(joints, weights, limit).map_err(input)
}

pub fn pack_weights(dense: &[f32], joints: usize, limit: usize) -> Result<Skin, Error> {
    weights::pack(dense, joints, limit).map_err(input)
}
pub const DOMAIN: crate::Domain = crate::Domain {
    name: "skin",
    summary: "skin weights, sampled fitting, pose correctives and deformation checks",
    replays: &[
        Replay::new(paint::SPEC.name, call),
        Replay::new(compress::SPEC.name, call),
        Replay::new(samples::FIT.name, samples::replay),
        Replay::new(samples::CORRECT.name, samples::replay),
    ],
    ops: &[
        crate::Op::new(report::SPEC, report::run_report),
        crate::Op::new(compress::SPEC, compress::run_compress),
        crate::Op::new(paint::SPEC, paint::run_paint),
        crate::Op::new(samples::FIT, samples::run_fit),
        crate::Op::new(samples::CORRECT, samples::run_correctives),
        crate::Op::new(MERGE, run_merge),
        crate::Op::new(BLEND, run_blend),
        crate::Op::new(CLOSEST, run_closest),
        crate::Op::new(TRANSFER, run_transfer),
        crate::Op::new(LIMIT_WEIGHTS, run_limit),
        crate::Op::new(PACK_WEIGHTS, run_pack),
    ],
};
