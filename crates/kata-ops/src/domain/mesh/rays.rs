//! Where rays meet a surface, on the CPU.
use kata_lib::rays::{Hit, Rays};
use kata_model::{CHARACTER_TY, FACES_TY, Mesh, OpSpec, POINTS_TY, Ty};

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Arg, Args, Error, Out, input, part};

pub const SPEC: OpSpec = op(
    "ray_hits",
    "Where each ray (origin, direction) meets the triangles of a part, from either side, at distances >= 0. One row \
     per hit: ray (index into origins), original face, barycentric, point, distance along the unit direction, and the \
     face's unit normal by winding. Rows go by ray, then nearest first; equal distances follow the region list (face order without a region). A ray \
     through a shared edge or vertex hits every face there. A ray that misses has no row. Faces in the ray's line \
     and faces without area are never hit. By default each ray keeps only its nearest hit. Python also accepts \
     (positions, faces, origins, directions) arrays, e.g. posed positions from evaluate.",
    &[
        CHARACTER
            .of(Ty::Union(&[CHARACTER_TY, POINTS_TY]))
            .unit("m, when positions are given"),
        PATH.of(Ty::Union(&[Ty::Str, FACES_TY]))
            .unit("vertex index, when faces are given"),
        param("origins", "ray starts (N, 3)").of(POINTS_TY).unit("m"),
        param(
            "directions",
            "one nonzero direction per origin (N, 3); length does not matter",
        )
        .of(POINTS_TY)
        .unit("direction"),
        param("region", "optional named face region in path; None uses all triangles")
            .of(Ty::Str)
            .optional(),
        param("all_hits", "keep every hit of each ray, not just the nearest")
            .of(Ty::Bool)
            .keyword()
            .or("False"),
    ],
    &[],
)
.returns(Ty::Map(&Ty::Array("any", &["H"])))
.errors(&["invalid_input", "unknown_part"])
.examples(&["hits = kata.ray_hits(character, 'head.face', origins, np.tile([0, 0, -1], (len(origins), 1)))"]);

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let origins = args.f32("origins")?.rows::<3>("origins")?;
    let directions = args.f32("directions")?.rows::<3>("directions")?;
    let region = args.str_opt("region")?;
    let all: bool = args.json("all_hits")?;
    let arrays;
    let (mesh, path) = if let Arg::Character(tree) = args.get("character") {
        let path = args.str("path")?;
        (part(tree, path)?, path)
    } else {
        arrays = Mesh {
            positions: args.f32("character")?.rows::<3>("positions")?.into(),
            indices: args.u32("path")?.rows::<3>("faces")?.into(),
            ..Mesh::default()
        };
        (&arrays, "surface")
    };
    let hits = Rays::new(mesh, region)
        .and_then(|rays| rays.cast(origins, directions, all))
        .map_err(|e| input(format!("{path}: {e}")))?;
    Ok(columns(&hits))
}

fn columns(hits: &[Hit]) -> Out {
    let rows = |f: fn(&Hit) -> [f32; 3]| Out::rows(&hits.iter().map(f).collect::<Vec<_>>());
    let ids = |f: fn(&Hit) -> u32| crate::args::u32_vector(hits.iter().map(f).collect());
    Out::Map(vec![
        ("ray".to_owned(), ids(|h| h.ray)),
        ("face".to_owned(), ids(|h| h.face)),
        ("barycentric".to_owned(), rows(|h| h.barycentric)),
        ("point".to_owned(), rows(|h| h.point)),
        (
            "distance".to_owned(),
            Out::vector(hits.iter().map(|h| h.distance).collect()),
        ),
        ("normal".to_owned(), rows(|h| h.normal)),
    ])
}
