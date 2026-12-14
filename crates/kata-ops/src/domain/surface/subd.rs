use kata_kernel::resample::{Stencil, resample};
use kata_lib::subd;
use kata_model::{JSON_TY, Mesh, OpSpec, Param, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

use crate::recipe::{append, edit::checkpoint, replay::Ran, stamp};
use crate::spec::{op, param};
use crate::typed;
use crate::{Args, Error, Out, input};

const PART: Ty = Ty::Value("Part");
const CAGE: Param = param(
    "cage",
    "Polygon Part. Shared point_ids identify one control. Constraints use vertex indices.",
)
.of(PART);
const TARGET: Param = param("target", "Registered evaluation-only triangle Part in the cage frame.")
    .of(PART)
    .unit("m");
const LEVEL: Param = param(
    "level",
    "Positive dyadic sampling level. Defaults to the fitted cage level, otherwise 2.",
)
.of(Ty::Int)
.optional()
.unit("subdivisions");
const SETTINGS: Param = param(
    "settings",
    "Optional {backend: auto|cpu|gpu for fitting correspondences, \
     fixed: vertex indices, slides: [{vertices, direction (line) or normal (plane)}], regions: \
     {cage_region: {target: target region, weight, feature, tolerance_m}}, curves: {name: {vertices: edge chain, \
     points: 3D polyline, paired: false (slide) or true (one point per vertex), weight: 8, tolerance_m: feature_m}}, \
     stages: [{level, iterations, bend, fair, hinge, stretch, tangent, step_m, huber_m}], \
     separate: {region, clearance_m, passes} to project a detached cage layer away from the oriented base after fitting, \
     cg_iterations, tolerance_m, feature_m, maps, coverage: {samples, optional target region as region}}. \
     Repeat endpoints for loops. Pins override slides. Eye, lid, nose, lip, mouth, brow and ear regions default to \
     4x weight and tighter feature_m. Mark any triangle to include its polygon. Overlaps prefer smaller tolerance \
     then higher weight then first name. Reports give control triples [vertex, influence, allowed correction XYZ] \
     at the worst sample. maps adds [regions|curves, name, sample, distance, oriented normal offset (0 on curves)].",
)
.of(Ty::Object("SubdFit"))
.unit("m, dimensionless weights")
.optional()
.defaults(defaults);

fn defaults() -> Value {
    json!(subd::Settings::default())
}

pub(super) const CAGE_ROWS: OpSpec = op(
    "subd_cage",
    "Join corresponding controls of adjacent rows into an editable quad Part. \
     Column tangent cross row tangent faces out. Row r starts at vertex r*C. \
     Give inner and outer support rows to turn a rim into a continuous wall.",
    &[
        param("rows", "Registered rails [R,C,3] in row-major order.")
            .of(Ty::Array("float32", &["R", "C", "3"]))
            .unit("m"),
        param(
            "closed",
            "Connect the last column to the first. Omit duplicated endpoints.",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
    ],
    &[],
)
.returns(PART)
.errors(&["invalid_input"])
.examples(&["cage = kata.subd_cage(rings, closed=True)"]);

pub(super) fn run_cage(args: &Args<'_>) -> Result<Out, Error> {
    let rows = args.f32("rows")?;
    let &[_, cols, 3] = rows.shape.as_slice() else {
        return Err(input("rows needs shape (R,C,3)"));
    };
    let closed = args.json("closed")?;
    let mut mesh = subd::cage(rows.values.as_chunks().0, cols, closed).map_err(input)?;
    stamp(&mut mesh, CAGE_ROWS.name, json!({"columns":cols,"closed":closed}));
    Ok(Out::Part(Box::new(mesh)))
}

pub(super) const EVALUATE: OpSpec = op(
    "subd_evaluate",
    "Sample a smooth Catmull-Clark limit surface. Returns a temporary geometry Part (positions, quads, \
     normals, regions and morph displacements) and {level, parents: cage polygon per quad, controls: first \
     vertex per control, columns: control per vertex, samples: geometric sample per view row, omitted_attributes, optional jacobian}. Edit and save the cage.",
    &[
        CAGE,
        LEVEL,
        param(
            "derivatives",
            "Include CSR jacobian {offsets, indices, weights}, one row per sample \
             against controls, shared by X, Y and Z.",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
    ],
    &[],
)
.returns(Ty::Tuple(&[PART, JSON_TY]))
.errors(&["invalid_input"])
.examples(&["surface, info = kata.subd_evaluate(cage, 2, derivatives=True)"]);

pub(super) const FIT: OpSpec = op(
    "subd_fit",
    "Fit a registered polygon cage to a target surface and structure curves by robust nonrigid ICP. \
     Returns an editable cage and {level, before, history, after, crossings}. Only the cage and level persist. \
     Stages relax penalties on displacement Laplacians and edge changes. tangent blends plane to point distance. \
     fair penalizes changes in curvature along cage strips, stopping across structure curves.",
    &[CAGE, TARGET, SETTINGS],
    &[
        "<cage>/positions",
        "<cage>/normals",
        "<cage>/attributes.subd_level",
        "<cage>/recipe",
    ],
)
.returns(Ty::Tuple(&[PART, JSON_TY]))
.errors(&["invalid_input"])
.examples(&["fitted, report = kata.subd_fit(cage, target, {'fixed': [0, 3]})"]);

pub(super) const MEASURE: OpSpec = op(
    "subd_measure",
    "Measure limit samples against target triangles and named polylines without fitting. \
     With coverage, add area samples from target to tessellated surface. Forward, \
     unweighted sample statistics by region and curve. Use a finer level for independent checks.",
    &[CAGE, TARGET, SETTINGS, LEVEL.keyword()],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"])
.examples(&["gaps = kata.subd_measure(fitted, target, {'maps': True}, level=3)"]);

fn level(args: &Args<'_>, mesh: &Mesh) -> Result<u32, Error> {
    let saved = subd::saved_level(mesh).map_err(input)?;
    Ok(args.json_opt("level")?.or(saved).unwrap_or(2))
}

fn settings(args: &Args<'_>) -> Result<subd::Settings, Error> {
    args.json_opt::<Value>("settings")?
        .map_or_else(|| Ok(subd::Settings::default()), |v| typed("settings", &v))
}

pub(super) fn run_evaluate(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = args.part("cage")?;
    let eval = subd::evaluate(mesh, level(args, mesh)?, args.json("derivatives")?).map_err(input)?;
    let mut info = eval.info;
    let stencil = Stencil {
        placement: None,
        step: u64::from_le_bytes(*b"subdview"),
        origins: Some(
            eval.corners
                .iter()
                .map(|row| row.iter().map(|&(i, _)| i).collect())
                .collect(),
        ),
        rows: eval.rows,
        corners: Some(eval.corners),
        polygon_sizes: Some(vec![4; eval.indices.len() / 2].into()),
        indices: eval.indices,
        parents: eval.parents,
    };
    let sampled = resample(mesh, &stencil).map_err(input)?;
    info["omitted_attributes"] = json!(sampled.dropped);
    let mut view = sampled.mesh;
    // Round the f64 limit evaluation only once, exactly as in the fit audit.
    view.positions = eval.positions;
    view.regions = eval.regions;
    for name in [subd::LEVEL_KEY, subd::crease::EDGE_KEY, subd::crease::CORNER_KEY] {
        view.attributes.remove(name);
    }
    view.recipe.clear();
    view.normals = Some(kata_lib::mesh::vertex_normals(&view.positions, &view.indices));
    Ok(Out::Tuple(vec![Out::Part(Box::new(view)), Out::json(&info)]))
}

pub(super) fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = args.part("cage")?;
    let (mut result, report) = subd::fit(mesh, args.part("target")?, &settings(args)?).map_err(input)?;
    result.recipe.clone_from(&mesh.recipe);
    append(&mut result, FIT.name, json!({"level":report["level"]}));
    Ok(Out::Tuple(vec![Out::Part(Box::new(result)), Out::json(&report)]))
}

pub(super) fn run_measure(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = args.part("cage")?;
    let report = subd::measure(mesh, args.part("target")?, &settings(args)?, level(args, mesh)?).map_err(input)?;
    Ok(Out::json(&report))
}

pub(super) const FAIR: OpSpec = op(
    "subd_fair",
    "Smooth selected controls with curvature differences and area-weighted triangle slope jumps. Hold all limit samples on protected chains fixed. Reports cage turns, strip energy, structure drift and crossings.",
    &[
        CAGE,
        param(
            "settings",
            "{vertices: movable indices, keep: optional list of edge chains, fair: strip weight, hinge: slope weight, \
             max_move_m: positive control displacement limit}. Weights are relative to unit position fidelity.",
        )
        .of(Ty::Object("SubdFair")),
        LEVEL.keyword(),
    ],
    &["<cage>/positions", "<cage>/normals", "<cage>/recipe"],
)
.returns(Ty::Tuple(&[PART, JSON_TY]))
.errors(&["invalid_input"]);

pub(super) fn run_fair(args: &Args<'_>) -> Result<Out, Error> {
    let mesh = args.part("cage")?;
    let level = level(args, mesh)?;
    let raw: Value = args.json("settings")?;
    let (mut result, report) = subd::fair(mesh, &typed("settings", &raw)?, level).map_err(input)?;
    checkpoint(&mut result.recipe, mesh);
    append(&mut result, FAIR.name, json!({"settings":raw,"level":level}));
    Ok(Out::Tuple(vec![Out::Part(Box::new(result)), Out::json(&report)]))
}

pub(super) fn replay_fair(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let settings = typed("settings", &step.params["settings"])?;
    let level = typed("level", &step.params["level"])?;
    let (mesh, notes) = subd::fair(&tree.parts[path], &settings, level).map_err(input)?;
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}
