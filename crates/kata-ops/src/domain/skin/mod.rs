mod bends;
mod compress;
mod fit;
mod paint;
mod report;
mod samples;
use crate::recipe::replay::{Replay, call};
use kata_kernel::weights::{Weights, transfer};
use kata_model::{CHARACTER_TY, FACES_TY, OpSpec, POINTS_TY, Param, PartTree, Ty};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Error, input, part};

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

const POINTS: Param = param("points", "query points (N, 3)").of(POINTS_TY).unit("m");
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
        crate::Op::new(CLOSEST, run_closest),
        crate::Op::new(TRANSFER, run_transfer),
    ],
    data: &[],
};
