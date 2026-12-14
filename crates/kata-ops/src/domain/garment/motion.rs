//! Bake raw cloth or an attached garment against a moving surface.
use kata_model::{FACES_TY, JSON_TY, OpSpec, Ty};

use crate::Error;
use crate::spec::{FACES, POSITIONS, op, param};

const CACHE: Ty = Ty::Tuple(&[Ty::Array("float32", &["S", "N", "3"]), JSON_TY]);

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
.returns(CACHE)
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
    Ok(output(&cache, positions.len(), &report))
}

fn output(cache: &[[f32; 3]], n: usize, report: &impl serde::Serialize) -> crate::Out {
    crate::Out::Tuple(vec![
        crate::Out::F32(crate::Array {
            values: cache.as_flattened().to_vec(),
            shape: vec![cache.len() / n, n, 3],
        }),
        crate::Out::json(report),
    ])
}

pub(super) const GARMENT_MOTION: OpSpec = op(
    "garment_motion",
    "Bake thin garments together on a posed body. Return bind and simulated render rows plus swept contact bounds \
     and half-open row ranges by part. Saved panels keep their cut, grain, material, seam threads, pressed hinges \
     and pins. Fitted and imported meshes use equal-position welding and the current rest mesh. Start separated.",
    &[
        crate::spec::CHARACTER,
        crate::spec::PATH,
        param("body", "Public collision surface path").of(Ty::Str),
        param("poses", "Body poses after bind, one per frame").of(Ty::List(&Ty::Object("Pose"))),
        param(
            "settings",
            "As cloth_motion. Pins follow evaluated garment skin. Extra pins are rows of the first part. \
            For patterns guide replaces placement guidance and pulls are removed. Material overrides apply to imports.",
        )
        .of(Ty::Object("ClothMotion"))
        .unit("m, s, kg/m², N/m")
        .defaults(kata_garment::drape::MotionSettings::defaults),
        param(
            "layers",
            "Other thin garment paths appended in order. Set self_gap for contact within and across garments.",
        )
        .of(Ty::List(&Ty::Str))
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(CACHE)
.errors(&["invalid_input", "unknown_part"]);

fn layer(mesh: &kata_model::Mesh) -> Result<kata_garment::drape::Layer<'_>, Error> {
    let (draft, pins) = if let Some(params) = mesh.params(super::fit::SPEC.name) {
        let fit: kata_garment::drape::Fit = crate::typed("fit", &params["fit"])?;
        (None, fit.pins)
    } else {
        let pattern = mesh
            .params(super::DRAPE.name)
            .map(|params| crate::typed("pattern", &params["pattern"]))
            .transpose()?;
        (pattern, vec![])
    };
    Ok(kata_garment::drape::Layer {
        mesh,
        draft,
        pins,
        frames: vec![],
    })
}

pub(super) fn run_garment_motion(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let tree = args.character("character")?;
    let body = args.str("body")?;
    let surface = crate::part(tree, body)?;
    let mut paths = vec![args.str("path")?.to_owned()];
    paths.extend(args.json_opt::<Vec<String>>("layers")?.unwrap_or_default());
    let poses: Vec<kata_kernel::Pose> = args.json("poses")?;
    let settings = args.json("settings")?;
    let mut ranges = serde_json::Map::new();
    let mut layers = Vec::new();
    let mut count = 0;
    for path in &paths {
        if path == body || ranges.contains_key(path) {
            return Err(crate::input("use distinct garment and body paths"));
        }
        let mesh = crate::part(tree, path)?;
        let end = count + mesh.positions.len();
        ranges.insert(path.clone(), serde_json::json!([count, end]));
        count = end;
        layers.push(layer(mesh)?);
    }
    let mut frames = Vec::new();
    for pose in &poses {
        let frame = crate::posed(tree, Some(pose))?;
        frames.push(crate::part(&frame, body)?.positions.clone());
        for (path, layer) in paths.iter().zip(&mut layers) {
            layer.frames.push(crate::part(&frame, path)?.positions.clone());
        }
    }
    let (cache, report) =
        kata_garment::drape::garment_motion(layers, surface, &frames, &settings).map_err(crate::input)?;
    let mut report = serde_json::json!(report);
    report["rows"] = ranges.into();
    Ok(output(&cache, count, &report))
}
