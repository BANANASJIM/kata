pub mod basis;
pub mod chain;
pub mod estimate;
pub mod follow;
mod frames;
mod rings;
pub mod trace;
mod turns;

use crate::recipe::replay::{self, Ran, Replay};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, part, reshape};
use glam::{DMat3, DVec3};
use kata_anatomy::registration::{Pair, Ramp, Samples, Spline, map_points};
use kata_kernel::spec::FieldSpec;
use kata_model::{EDIT_TY, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub const SPEC: OpSpec = op(
    "anatomy_register",
    "Register a rest atlas (one part with bone regions), its skeleton, muscle paths and anchors together. \
     Interpolate landmarks on CUDA, then apply optional world-space corrections. Joint axes follow the polar rotation of the local map. \
     The registration receipt gives cuda.device and cuda.samples, resolved values and targets_m, paths_m, anchors_m, residual_m per pair, and sampled Jacobian determinants. \
     Use anatomy_trace for later maps. Nonpositive samples warn of folding. Check contact and unseen areas separately. Revise the recorded fit to rerun.",
    &[
        CHARACTER,
        PATH,
        param(
            "fit",
            "{probe_m: positive central-difference distance, pairs: [{source: XYZ, target: XYZ}] and/or \
             rings: [{center_m: XYZ, side_m: XYZ, depth_m: XYZ, sides: int, optional controls: \
             {name: [side shift, depth shift, side radius change, depth radius change]}, optional \
             radial_mm: {name: [gain,...]}}], \
             ring vectors are independent semi-axes in metres. Ring controls are mm per coefficient \
             along the unit axes. Each ring appends its centre then at least three rim sites from side \
             towards depth after the explicit pairs. Each radial_mm profile adds rim displacement \
             along the unit centre-to-rim direction, in mm per coefficient. Give at least three \
             periodic cubic B-spline poles in rim order, starting at side, without repeating the seam. \
             The centre stays fixed under this contribution. Provide distinct sites. The fit also accepts \
             paths: {name: [XYZ,...]}, anchors: {name: XYZ or {point_id: u64}}, \
             turns: [{name, pivot_m: XYZ, axis: XYZ, weights: [[pair index, angle multiplier], ...]}], \
             controls: {name: [[zero-based pair index, offset XYZ in metres], ...]}, \
             falloff_m: [[start XYZ, end XYZ], ...], field: {terms: world-space deform terms}}. Turns rotate target sites about fixed world axes \
             in list order before linear offsets. List distal joints first to carry them with their parents. \
             Default thin-plate interpolation requires four or more distinct noncoplanar sites. \
             For local displacements, set support_m to a positive Wendland C2 radius in metres. \
             This needs one or more distinct sites. Beyond all support balls the spline is the identity. \
             Each optional falloff_m pair defines parallel rest planes through the points, normal to \
             end minus start. Spline displacement blends from zero at start to full at end by \
             clamped smoothstep. Weights multiply before applying field. Residuals include this blend. \
             Use an unposed mesh without morphs.",
        )
        .of(Ty::Object("AnatomyFit"))
        .unit("m"),
        param(
            "values",
            "Named coefficients for turns (radians) and controls (additive offsets). Shared names drive all their entries. Omitted coefficients are zero.",
        )
        .of(Ty::Map(&Ty::Float))
        .unit("coefficient")
        .keyword()
        .optional(),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe", "skeleton/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"]);

pub const REPLAY: Replay = Replay::new(SPEC.name, rebuild)
    .apply(frames::sync)
    .recapture(frames::capture);

pub const WARP: OpSpec = op(
    "anatomy_warp",
    "Apply a CUDA registration to one rest mesh, its paths and anchors while keeping the skeleton fixed. \
     Uses the fit, coefficients and registration receipt of anatomy_register. Inspect folded_point_ids. \
     Revise the fit or values to replay the part and its readers. Use anatomy_follow to share this map.",
    SPEC.params,
    &[
        "{path}/positions",
        "{path}/normals",
        "{path}/recipe",
        "<dependent layers>/*",
    ],
)
.returns(EDIT_TY)
.errors(SPEC.errors);

pub const WARP_REPLAY: Replay = Replay::new(WARP.name, rebuild);

fn declares_fit(op: &str) -> bool {
    op == SPEC.name || op == WARP.name
}

type Point = [f32; 3];
type Controls = BTreeMap<String, Vec<(usize, [f64; 3])>>;
type Values = BTreeMap<String, f64>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Fit {
    #[serde(default)]
    pairs: Vec<Pair>,
    #[serde(default)]
    rings: Vec<rings::Ring>,
    probe_m: f64,
    support_m: Option<f64>,
    #[serde(default)]
    falloff_m: Vec<Ramp>,
    #[serde(default)]
    controls: Controls,
    #[serde(default)]
    turns: Vec<turns::Turn>,
    #[serde(default)]
    paths: BTreeMap<String, Vec<Point>>,
    #[serde(default)]
    anchors: BTreeMap<String, Site>,
    #[serde(default)]
    field: FieldSpec,
}

impl Fit {
    fn resolve(&mut self, mut values: Values) -> Result<Values, Error> {
        for ring in &self.rings {
            ring.expand(&mut self.pairs, &mut self.controls)?;
        }
        let derivatives = turns::apply(&self.turns, &mut self.pairs, &mut values)?;
        for (name, offsets) in &self.controls {
            let value = *values.entry(name.clone()).or_default();
            for &(index, delta) in offsets {
                let pair = self
                    .pairs
                    .get_mut(index)
                    .ok_or_else(|| input(format!("control {name} references missing pair {index}")))?;
                pair.target = (DVec3::from(pair.target) + DVec3::from(delta) * value).to_array();
            }
        }
        for (name, offsets) in derivatives {
            self.controls.entry(name).or_default().extend(offsets);
        }
        if let Some(name) = values.keys().find(|k| !self.controls.contains_key(*k)) {
            return Err(input(format!("unknown registration control {name}")));
        }
        Ok(values)
    }
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Site {
    World(Point),
    Vertex { point_id: u64 },
}

struct Map {
    fit: Fit,
    values: Values,
    spline: Spline,
    field: kata_kernel::field::Field,
}

impl Map {
    fn read(step: &Step) -> Result<Self, Error> {
        Self::new(fit_of(step)?, values_of(step)?)
    }

    fn new(mut fit: Fit, values: Values) -> Result<Self, Error> {
        let values = fit.resolve(values)?;
        if fit.probe_m <= 0. {
            return Err(input("provide a positive probe_m"));
        }
        let spline = Spline::fit(&fit.pairs, fit.support_m, &fit.falloff_m).map_err(input)?;
        let spec = &fit.field;
        if spec.parts.is_some()
            || spec.joints.is_some()
            || spec.rigid.is_some()
            || spec.terms.iter().any(|t| t.parts.is_some() || !t.geodesic.is_empty())
        {
            return Err(input(
                "give an ambient field without part, joint, rigid or geodesic masks",
            ));
        }
        let field = kata_kernel::spec::resolve(
            &PartTree::default(),
            spec,
            &BTreeMap::new(),
            reshape::control_set(None)?.tolerance,
        )?;
        Ok(Self {
            fit,
            values,
            spline,
            field,
        })
    }

    fn sample(&self, points: &mut [Point]) -> Result<Samples, Error> {
        let mut samples = map_points(&self.spline, points).map_err(input)?;
        if !self.field.terms.is_empty() {
            let adjust = self.field.ambient();
            let field = |q: DVec3| adjust(q.as_vec3()).as_dvec3();
            for (x, det) in &mut samples.mapped {
                *det *= jacobian(&field, *x, self.fit.probe_m).determinant();
                *x = field(*x);
            }
        }
        for (p, (mapped, _)) in points.iter_mut().zip(&samples.mapped) {
            *p = mapped.as_vec3().to_array();
        }
        Ok(samples)
    }

    fn function(&self) -> impl Fn(DVec3) -> DVec3 + '_ {
        let adjust = self.field.ambient();
        move |p| {
            let q = self.spline.at(p);
            if self.field.terms.is_empty() {
                q
            } else {
                adjust(q.as_vec3()).as_dvec3()
            }
        }
    }
}

fn fit_of(step: &Step) -> Result<Fit, Error> {
    serde_json::from_value(step.params["fit"].clone()).map_err(input)
}

fn values_of(step: &Step) -> Result<Values, Error> {
    step.params
        .get("values")
        .cloned()
        .map(serde_json::from_value)
        .transpose()
        .map_err(input)
        .map(Option::unwrap_or_default)
}

fn jacobian(map: &impl Fn(DVec3) -> DVec3, p: DVec3, probe: f64) -> DMat3 {
    let [x, y, z] = DVec3::AXES.map(|axis| {
        let d = axis * probe;
        (map(p + d) - map(p - d)) / (2. * probe)
    });
    DMat3::from_cols(x, y, z)
}

fn rebuild(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    transform(tree, path, &Map::read(step)?)
}

fn transform(tree: &PartTree, path: &SemanticPath, registration: &Map) -> Result<Ran, Error> {
    let fit = &registration.fit;
    let map = registration.function();
    let mut mesh = tree.parts[path].clone();
    if !mesh.morphs.is_empty() {
        return Err(input("use a rest anatomy atlas without morph targets"));
    }
    let mut minimum = f64::INFINITY;
    let mut folded = Vec::new();
    let ids = mesh.point_keys();
    let count = ids.len();
    let mut positions = mesh.positions.to_vec();
    positions.extend(trace::points(fit));
    let samples = registration.sample(&mut positions)?;
    for (&id, &(_, det)) in ids.iter().zip(&samples.mapped) {
        minimum = minimum.min(det);
        if det <= 0. {
            folded.push(id);
        }
    }
    let (anchors_m, paths_m) = trace::collect(fit, &ids, &positions[..count], &positions[count..])?;
    positions.truncate(count);
    let targets_m: Vec<_> = fit.pairs.iter().map(|p| p.target).collect();
    let residual_m: Vec<_> = fit
        .pairs
        .iter()
        .map(|p| map(p.source.into()).distance(p.target.into()))
        .collect();
    mesh.positions = positions.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    Ok(Ran {
        mesh,
        params: None,
        notes: json!({
            "cuda":{"device":samples.device,"samples":count},
            "support_m":fit.support_m, "falloff_m":fit.falloff_m, "values":registration.values, "targets_m":targets_m, "anchors_m":anchors_m, "paths_m":paths_m,
            "residual_m":residual_m, "min_determinant":minimum, "folded_point_ids":folded
        }),
    })
}

pub fn run_register(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let mut step = declaration(args, SPEC.name)?;
    step.stash = frames::capture(tree);
    append(tree, args.str("path")?, SPEC.name, step)
}

pub fn run_warp(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    append(tree, args.str("path")?, WARP.name, declaration(args, WARP.name)?)
}

fn declaration(args: &Args<'_>, op: &'static str) -> Result<Step, Error> {
    let fit: Value = args.json("fit")?;
    let values: Values = args.json_opt("values")?.unwrap_or_default();
    Ok(Step::new(op, json!({"fit":fit,"values":values})))
}

fn append(tree: &PartTree, path: &str, op: &'static str, step: Step) -> Result<Out, Error> {
    let key = parse(path)?;
    part(tree, path)?;
    let (value, report) = replay::append_step(tree, &key, step)?;
    let mesh = &value.parts[&key];
    let i = mesh.recipe.len() - 1;
    let label = format!("{key}:{}", mesh.recipe[i].name(i));
    let notes = report
        .notes
        .get(&label)
        .ok_or_else(|| input("missing registration receipt"))?;
    let mut receipt = Receipt::new(op, tree, &value).with("registration", notes);
    report.annotate(&mut receipt);
    if notes["min_determinant"].as_f64().is_some_and(|d| d <= 0.) {
        receipt
            .warnings
            .push("Registration folds at sampled vertices. Inspect folded_point_ids.".into());
    }
    Ok(Out::edit(receipt.into_edit(value)))
}
