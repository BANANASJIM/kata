use kata_model::{FACES_TY, JSON_TY, OpSpec, POINTS_TY, Param, Ty};

use crate::Error;
use crate::spec::{TOUCH, op, param};

const POSITIONS: Param = param("positions", "vertex positions, (N, 3)").of(POINTS_TY).unit("m");
const FACES: Param = param("faces", "triangles, (F, 3)").of(FACES_TY).unit("vertex index");

pub const CLOTH_MOTION: OpSpec = op(
    "cloth_motion",
    "Bake a welded cloth triangle mesh against a linearly moving body. Returns (positions including frame zero, \
     report with backend, steps, sample_every, body_lower_bound_m and self_lower_bound_m). Concatenate layers \
     into one mesh. Start separated. An unresolved swept substep fails the bake.",
    &[
        POSITIONS,
        FACES,
        param(
            "body_positions",
            "Animated obstacle vertices, including the initial pose (T, B, 3)",
        )
        .of(Ty::Array("float32", &["T", "B", "3"]))
        .unit("m"),
        param("body_faces", "Fixed body triangle indices")
            .of(FACES_TY)
            .unit("vertex index"),
        param(
            "settings",
            "{backend: auto, gpu or cpu, pins: fixed cloth vertex IDs, fps, substeps per frame, cache_substeps \
             (include all substeps), iterations per substep, projection_passes, clearance, self_gap (null disables \
             self and inter-layer contact), friction, gravity, damping (retained velocity per substep), density, \
             stretch, bend, guide}. Gaps are projection targets. Half is the acceptance floor for nonincident pairs.",
        )
        .of(Ty::Object("ClothMotion"))
        .unit("m, s, kg/m², N/m, guide N/m³")
        .defaults(kata_garment::drape::MotionSettings::defaults),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["S", "N", "3"]), JSON_TY]))
.errors(&["invalid_input"]);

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

fn run_cloth_motion(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    let track = args.f32("body_positions")?;
    let &[_, vertices, 3] = track.shape.as_slice() else {
        return Err(Error::Input("body_positions needs shape (T, B, 3)".to_owned()));
    };
    let body = args.u32("body_faces")?.rows::<3>("body_faces")?;
    let settings = args.json("settings")?;
    let (cache, report) = crate::garment::cloth_motion(
        (positions, faces),
        (track.values.as_chunks().0, body),
        vertices,
        &settings,
    )?;
    Ok(crate::Out::Tuple(vec![
        crate::Out::F32(crate::Array {
            values: cache.as_flattened().to_vec(),
            shape: vec![cache.len() / positions.len(), positions.len(), 3],
        }),
        crate::Out::json(&report),
    ]))
}

fn run_vertex_normals(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    crate::vertex_normals(positions, faces).map(|normals| crate::Out::rows(&normals))
}

fn run_weld(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let (mesh, remap, report) = crate::weld(args.part("part")?);
    Ok(crate::Out::Tuple(vec![
        crate::Out::Part(Box::new(mesh)),
        crate::core::run::u32_vector(remap.to_vec()),
        crate::Out::json(&report),
    ]))
}

fn run_boundary_loops(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    let loops = crate::boundary_loops(positions, faces)?;
    Ok(crate::Out::List(
        loops.into_iter().map(crate::core::run::u32_vector).collect(),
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
    let hits = crate::intersecting_faces(a, b, args.json_opt("touch")?)?;
    Ok(crate::Out::Map(vec![
        ("crossing".to_owned(), crate::core::run::u32_rows(&hits.crossing)),
        ("touching".to_owned(), crate::core::run::u32_rows(&hits.touching)),
    ]))
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "mesh",
    summary: "geometry on raw arrays: normals, welds, boundaries, crossings and cloth motion",
    ops: &[
        crate::Op::new(CLOTH_MOTION, run_cloth_motion),
        crate::Op::new(VERTEX_NORMALS, run_vertex_normals),
        crate::Op::new(WELD, run_weld),
        crate::Op::new(BOUNDARY_LOOPS, run_boundary_loops),
        crate::Op::new(INTERSECTING_FACES, run_intersecting_faces),
    ],
};
