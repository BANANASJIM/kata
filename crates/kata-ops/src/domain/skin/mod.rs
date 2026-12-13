use kata_model::{OpSpec, Ty};

use crate::Error;
use crate::spec::{LIMIT, op, param};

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
    "Dense weights (N, joints) to the (N, 4) joints and weights a part holds, the way limit_weights does",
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
    crate::merge_weights(joints, weights).map(|skin| crate::core::run::skin(&skin))
}

fn run_blend(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints: Vec<Vec<u16>> = args.json("joints")?;
    let weights: Vec<Vec<f32>> = args.json("weights")?;
    crate::blend_weights(&joints, &weights, args.json("limit")?).map(|rows| crate::core::run::weight_columns(&rows))
}

fn run_closest(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let points = args.f32("points")?.rows::<3>("points")?;
    let region = args.str_opt("region")?;
    let hits = if let crate::Arg::Character(tree) = args.get("character") {
        crate::closest_points(tree, args.str("path")?, points, region)?
    } else {
        let surface = kata_model::Mesh {
            positions: args.f32("character")?.rows::<3>("positions")?.into(),
            indices: args.u32("path")?.rows::<3>("faces")?.into(),
            ..kata_model::Mesh::default()
        };
        crate::project_points(&surface, "surface", points, region)?
    };
    let point: Vec<[f32; 3]> = hits.iter().map(|row| row.point).collect();
    let barycentric: Vec<[f32; 3]> = hits.iter().map(|row| row.anchor.barycentric).collect();
    Ok(crate::Out::Map(vec![
        ("point".to_owned(), crate::Out::rows(&point)),
        (
            "face".to_owned(),
            crate::core::run::u32_vector(hits.iter().map(|row| row.anchor.face).collect()),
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
    crate::transfer_weights(
        args.character("character")?,
        args.str("path")?,
        points,
        args.str_opt("region")?,
    )
    .map(|rows| crate::core::run::weight_columns(&rows))
}

fn run_limit(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let joints = args.u16("joints")?.rows::<4>("joints")?;
    let weights = args.f32("weights")?.rows::<4>("weights")?;
    crate::limit_weights(joints, weights, args.json("limit")?).map(|skin| crate::core::run::skin(&skin))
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
    crate::pack_weights(&dense.values, width, args.json("limit")?).map(|skin| crate::core::run::skin(&skin))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "skin",
    summary: "skin weights: merge, blend, limit, pack and transfer",
    ops: &[
        crate::Op::new(crate::core::primitives::MERGE, run_merge),
        crate::Op::new(crate::core::primitives::BLEND, run_blend),
        crate::Op::new(crate::core::modeling::CLOSEST, run_closest),
        crate::Op::new(crate::core::modeling::TRANSFER, run_transfer),
        crate::Op::new(LIMIT_WEIGHTS, run_limit),
        crate::Op::new(PACK_WEIGHTS, run_pack),
    ],
};
