use crate::recipe::{append, edit::checkpoint, replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Array, Error, Out, Receipt, input, parse, part, typed};
use kata_anatomy::tissue::drape::Drape;
use kata_model::{EDIT_TY, JSON_TY, OpSpec, Param, PartTree, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

const SETTINGS: Param = param(
    "settings",
    "{length_m: nonnegative tension smoothing length, iterations: positive limit, \
     relative_tolerance: residual ratio in (0,1), bands: {name: {path_m: [site,...], \
     fade_m: [inner,outer], radius_m: nonnegative support radius, lift_m: signed normal offset}}}. \
     A site is a fixed XYZ or {point_weights: [[point_id, weight], ...]} on the input skin. \
     Signed weights are divided by their nonzero sum. Replays resolve these sites before the \
     solve. See paths_m in the report for the resolved band paths. \
     By default tension relaxes the surface itself. Set preserve_rest: true to treat the input \
     as equilibrated and smooth only the support displacement. The report records this choice. \
     Optional fiber_m: XYZ vector adds tension along its projection onto each face. Its length \
     in metres combines in quadrature with length_m along that direction. Without it the \
     membrane is isotropic. Optional driver: {path, step} names an anatomy_register or anatomy_warp declaration on another part. With a \
     driver, a path_m can also be the name of a traced muscle path. Revising the driver moves \
     those paths. Literal XYZ stay in world space. Influence falls smoothly from one to zero \
     between the two distances to the path. Use the strongest influence for mobility, add the \
     weighted lifts and take the largest weighted positive radius deficit as extra lift. \
     Optional lift_weights gives a signed multiplier per path site on a support. Interpolate \
     along the closest segment, preferring the earliest on ties. Omit for uniform lift. \
     Optional profiles on a non-anchor band maps each named control to one signed gain per site. \
     Share a name across bands to drive them together. Names must differ from band names. \
     Set values_m at the top level to control these profiles (omitted values are zero). \
     A site's lift is lift_m times its lift weight plus the sum of gain times value across profiles. \
     Neither kind of weight affects mobility or radius. The report includes resolved values_m. \
     Set anchor: true on a zero-radius, zero-lift band to attenuate both mobility and offset \
     by the strongest anchor influence. Its inner zone stays fixed.",
)
.of(Ty::Object("Drape"))
.unit("m");

pub const SPEC: OpSpec = op(
    "tissue_drape",
    "Solve a locally supported membrane on a rest mesh on CUDA. Uses the input triangles and welds \
     seam copies by point ID. The skin relaxes under tension and signed lift along rest normals. \
     Outside all bands it stays fixed. The drape receipt gives moved_points, peak_m, convergence, \
     degenerate_input_face_ids (ignored zero-area triangles) and reversed_face_ids (triangles turning at least 90 \
     degrees). Check bone clearance and self-contact separately. This reduced model has no collision, \
     volume or sliding constraints.",
    &[CHARACTER, PATH, SETTINGS],
    &["{path}/positions", "{path}/normals", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "unknown_name", "bundled_data"]);

pub const REPLAY: replay::Replay =
    replay::Replay::new(SPEC.name, replay::call).reads(|step| replay::named(step, "/settings/driver/path"));

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Driver {
    path: String,
    step: String,
}

fn resolve(tree: &PartTree, path: &str, mut raw: Value) -> Result<(Drape, Value), Error> {
    let source = if let Some(value) = raw.as_object_mut().and_then(|obj| obj.remove("driver")) {
        let driver: Driver = typed("driver", &value)?;
        if driver.path == path {
            return Err(input("select a different part for the drape driver"));
        }
        let trace = super::register::trace::read(tree, &driver.path, &driver.step)?;
        let mut routes = serde_json::Map::new();
        let bands = raw
            .get_mut("bands")
            .and_then(Value::as_object_mut)
            .ok_or_else(|| input("give named drape bands"))?;
        for band in bands.values_mut() {
            if let Some(name) = band["path_m"].as_str() {
                let route = trace["paths_m"]
                    .get(name)
                    .ok_or_else(|| input(format!("unknown traced path {name}")))?;
                routes.insert(name.into(), route.clone());
                band["path_m"] = route.clone();
            }
        }
        json!({"paths_m": routes, "steps":trace["steps"], "frozen":trace["frozen"], "unmapped":trace["unmapped"]})
    } else {
        Value::Null
    };
    Ok((typed("settings", &raw)?, source))
}

fn solve(
    tree: &PartTree,
    path: &str,
    settings: &Value,
    names: &[String],
) -> Result<kata_anatomy::tissue::drape::Solution, Error> {
    let source = part(tree, path)?;
    let (system, driver) = resolve(tree, path, settings.clone())?;
    let mut result = system.solve(source, names).map_err(input)?;
    if !driver.is_null() {
        result.report["driver"] = driver;
    }
    Ok(result)
}

pub const BASIS: OpSpec = op(
    "tissue_drape_basis",
    "Query a CUDA drape and its response to band lift_m and profile values_m. Returns (basis, report). \
     Column zero gives draped positions in metres. Later columns give XYZ change per metre of lift, \
     in controls order. The membrane response is linear for fixed rest geometry, supports and tension. \
     Check convergence for the base and each entry in report.responses. No recipe or mesh changes.",
    &[
        CHARACTER,
        PATH,
        SETTINGS,
        param("controls", "Ordered support band or profile names, excluding anchors.").of(Ty::List(&Ty::Str)),
    ],
    &[],
)
.returns(Ty::Tuple(&[Ty::Array("float32", &["N", "3", "C+1"]), JSON_TY]))
.errors(&["invalid_input", "unknown_part", "unknown_name", "bundled_data"]);

pub fn run_basis(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let names: Vec<String> = args.json("controls")?;
    let solution = solve(tree, args.str("path")?, &args.json("settings")?, &names)?;
    let count = solution.positions.len();
    let width = 1 + names.len();
    let mut values = Vec::with_capacity(count * 3 * width);
    for (i, point) in solution.positions.iter().enumerate() {
        for (j, &p) in point.iter().enumerate() {
            values.push(p);
            values.extend(solution.derivatives.iter().map(|col| col[i][j]));
        }
    }
    Ok(Out::Tuple(vec![
        Out::F32(Array {
            shape: vec![count, 3, width],
            values,
        }),
        Out::json(&solution.report),
    ]))
}

pub fn run_drape(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let settings: Value = args.json("settings")?;
    let solution = solve(tree, path, &settings, &[])?;
    let info = solution.report;
    let source = part(tree, path)?;
    let mut mesh = source.clone();
    mesh.positions = solution.positions.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    checkpoint(&mut mesh.recipe, source);
    append(&mut mesh, SPEC.name, json!({"path":path, "settings":settings}));
    let value = crate::insert_part(tree.clone(), parse(path)?, mesh)?;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    if info["converged"] == false {
        receipt.warnings.push("Drape stopped at the iteration limit.".into());
    }
    if info["reversed_face_ids"].as_array().is_some_and(|v| !v.is_empty()) {
        receipt
            .warnings
            .push("Inspect drape.reversed_face_ids for local folds.".into());
    }
    Ok(Out::edit(receipt.with("drape", info).into_edit(value)))
}
