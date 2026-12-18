mod caps;
mod rays;
mod sheets;
use kata_model::{FACES_TY, JSON_TY, OpSpec, POINTS_TY, Ty};

use kata_kernel::resample::Welded;
use kata_lib::intersect::{self, Hits};
use kata_lib::mesh;
use kata_model::{Column, Mesh};

use crate::spec::{FACES, POSITIONS, TOUCH, op, param};
use crate::validate::check_faces;
use crate::{Error, thresholds};

pub const VERTEX_NORMALS: OpSpec = op(
    "vertex_normals",
    "Smooth vertex normals (meshoptimizer: faces weighted by corner angle and edge lengths), averaged over the \
     faces around each position that are joined by edges, so UV seams stay smooth; where faces only touch at a \
     point, a vertex takes one fan's normal; a vertex on no face gets [0, 0, 0]",
    &[POSITIONS, FACES],
    &[],
)
.returns(POINTS_TY)
.errors(&["invalid_input"]);

pub const WELD: OpSpec = op(
    "weld",
    "Merge vertices with equal positions into the first of them. Returns the part, remap (old vertex -> new \
     vertex), and a report: vertices [before, after], differing {field: vertices whose value differed from the \
     one kept}, degenerate_faces. Faces, regions and landmarks keep their numbers",
    &[param("part", "a part").of(Ty::Value("Part"))],
    &["<part>/*"],
)
.returns(Ty::Tuple(&[Ty::Value("Part"), Ty::Array("uint32", &["N"]), JSON_TY]))
.errors(&[]);

pub const BOUNDARY_LOOPS: OpSpec = op(
    "boundary_loops",
    "Closed loops of single-face edges, following consistent winding and skipping open or branched components; \
     vertices with equal positions count as one (the first of them), so UV seams are not boundaries",
    &[POSITIONS, FACES],
    &[],
)
.returns(Ty::List(&Ty::Array("uint32", &["L"])))
.errors(&["invalid_input"]);

pub const INTERSECTING_FACES: OpSpec = op(
    "intersecting_faces",
    "Pairs [face of a, face of b] whose triangles cross, by exact predicates (faces that meet without passing \
     through, and coplanar overlap, do not cross), as {crossing, touching}; touching holds the pairs no deeper \
     than touch. Without b, faces of a against each other; faces that share a vertex are tested on their other \
     edges, so a seam of shared or duplicated vertices gives the same result",
    &[
        param("a_positions", "vertex positions of mesh a, (N, 3)")
            .of(POINTS_TY)
            .unit("m"),
        param("a_faces", "triangles of mesh a, (F, 3)")
            .of(FACES_TY)
            .unit("vertex index"),
        param("b_positions", "vertex positions of mesh b, (N, 3)")
            .of(POINTS_TY)
            .unit("m")
            .optional(),
        param("b_faces", "triangles of mesh b, (F, 3)")
            .of(FACES_TY)
            .unit("vertex index")
            .optional(),
        TOUCH.keyword(),
    ],
    &[],
)
.returns(Ty::Map(&Ty::Array("uint32", &["P", "2"])))
.errors(&["invalid_input", "bundled_data"]);

fn run_vertex_normals(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    vertex_normals(positions, faces).map(|normals| crate::Out::rows(&normals))
}

fn run_weld(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let (mesh, remap, report) = weld(args.part("part")?);
    Ok(crate::Out::Tuple(vec![
        crate::Out::Part(Box::new(mesh)),
        crate::args::u32_vector(remap.to_vec()),
        crate::Out::json(&report),
    ]))
}

fn run_boundary_loops(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    let loops = boundary_loops(positions, faces)?;
    Ok(crate::Out::List(
        loops.into_iter().map(crate::args::u32_vector).collect(),
    ))
}

fn run_intersecting_faces(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let a = (
        args.f32("a_positions")?.rows::<3>("a_positions")?,
        args.u32("a_faces")?.rows::<3>("a_faces")?,
    );
    let b = match (args.get("b_positions"), args.get("b_faces")) {
        (crate::Arg::None, crate::Arg::None) => None,
        (crate::Arg::None, _) | (_, crate::Arg::None) => {
            return Err(Error::Input(
                "give b_positions and b_faces together, or neither".to_owned(),
            ));
        }
        _ => Some((
            args.f32("b_positions")?.rows::<3>("b_positions")?,
            args.u32("b_faces")?.rows::<3>("b_faces")?,
        )),
    };
    let hits = intersecting_faces(a, b, args.json_opt("touch")?)?;
    Ok(crate::Out::Map(vec![
        ("crossing".to_owned(), crate::args::u32_rows(&hits.crossing)),
        ("touching".to_owned(), crate::args::u32_rows(&hits.touching)),
    ]))
}

pub fn vertex_normals(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Column<[f32; 3]>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::vertex_normals(positions, faces))
}

#[must_use]
pub fn weld(part: &Mesh) -> (Mesh, Column<u32>, Welded) {
    kata_kernel::resample::weld(part, &mesh::position_remap(&part.positions))
}

pub fn boundary_loops(positions: &[[f32; 3]], faces: &[[u32; 3]]) -> Result<Vec<Vec<u32>>, Error> {
    check_faces("faces", positions, faces)?;
    Ok(mesh::boundary_loops(positions, faces))
}

pub type Triangles<'a> = (&'a [[f32; 3]], &'a [[u32; 3]]);

pub fn intersecting_faces(a: Triangles<'_>, b: Option<Triangles<'_>>, touch: Option<f32>) -> Result<Hits, Error> {
    let touch = touch.map_or_else(|| thresholds().map(|bundle| bundle.touch), Ok)?;
    check_faces("a_faces", a.0, a.1)?;
    let Some(a) = intersect::surface(a.0, a.1) else {
        return Ok(Hits::default());
    };
    let Some(b) = b else {
        return Ok(intersect::self_intersecting_faces(&a, touch));
    };
    check_faces("b_faces", b.0, b.1)?;
    Ok(intersect::surface(b.0, b.1).map_or_else(Hits::default, |b| intersect::intersecting_faces(&a, &b, touch)))
}
pub const DOMAIN: crate::Domain = crate::Domain {
    name: "mesh",
    summary: "geometry on raw arrays: normals, welds, cap flips, boundaries, crossings and ray hits",
    replays: &[],
    ops: &[
        crate::Op::new(sheets::SPEC, sheets::run),
        crate::Op::new(VERTEX_NORMALS, run_vertex_normals),
        crate::Op::new(WELD, run_weld),
        crate::Op::new(caps::SPEC, caps::run),
        crate::Op::new(BOUNDARY_LOOPS, run_boundary_loops),
        crate::Op::new(INTERSECTING_FACES, run_intersecting_faces),
        crate::Op::new(rays::SPEC, rays::run),
    ],
    data: &[],
};
