//! Bake cloth against a moving body on raw arrays.
use kata_model::{FACES_TY, JSON_TY, OpSpec, Ty};

use crate::Error;
use crate::spec::{FACES, POSITIONS, op, param};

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

pub(super) fn run_cloth_motion(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let positions = args.f32("positions")?.rows::<3>("positions")?;
    let faces = args.u32("faces")?.rows::<3>("faces")?;
    let track = args.f32("body_positions")?;
    let &[_, vertices, 3] = track.shape.as_slice() else {
        return Err(Error::Input("body_positions needs shape (T, B, 3)".to_owned()));
    };
    let body = args.u32("body_faces")?.rows::<3>("body_faces")?;
    let settings = args.json("settings")?;
    let (cache, report) =
        kata_garment::drape::cloth_motion(positions, faces, track.values.as_chunks().0, body, vertices, &settings)
            .map_err(crate::input)?;
    Ok(crate::Out::Tuple(vec![
        crate::Out::F32(crate::Array {
            values: cache.as_flattened().to_vec(),
            shape: vec![cache.len() / positions.len(), positions.len(), 3],
        }),
        crate::Out::json(&report),
    ]))
}
