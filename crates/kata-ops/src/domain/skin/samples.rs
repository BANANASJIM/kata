use crate::spec::{CHARACTER, LIMIT, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, part, recipe};
use glam::Vec3;
use kata_kernel::Pose;
use kata_model::{EDIT_TY, Mesh, OpSpec, Param, PartTree, SemanticPath, Step, Ty, element_id};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const SAMPLES: Param = param(
    "samples",
    "List of {pose,positions} with post-skin XYZ rows in mesh order. Use a unique pose.name per corrective.",
)
.of(Ty::List(&Ty::Object("SkinSample")))
.unit("m");
pub const FIT: OpSpec = op(
    "skin_fit",
    "Fit convex LBS weights by enumerating supports up to limit within the candidate list. \
     Existing weights supply the prior and remain outside the selected region. \
     Receipt errors_m gives pointwise packed errors by sample in input order.",
    &[
        CHARACTER,
        PATH,
        SAMPLES,
        param(
            "joints",
            "Local candidate skeleton joint names. Cost grows combinatorially.",
        )
        .of(Ty::List(&Ty::Str)),
        param(
            "prior_m",
            "Length scaling the L2 weight prior in stacked least squares. Zero disables.",
        )
        .of(Ty::Float)
        .unit("m"),
        LIMIT,
        super::REGION,
    ],
    &["{path}/joints", "{path}/weights", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub const CORRECT: OpSpec = op(
    "skin_correctives",
    "Bind each sample residual as a pre-skin morph named by pose.name. Supply poses before corrective activation. \
     Reference the new morphs from a coupling shape grid to drive them.",
    &[
        CHARACTER,
        PATH,
        SAMPLES,
        param("mask", "Optional per-vertex residual factors in [0,1].")
            .of(Ty::List(&Ty::Float))
            .unit("factor")
            .optional(),
    ],
    &["{path}/morphs.*", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
struct Sample {
    pose: Pose,
    positions: Vec<[f32; 3]>,
}

fn samples(args: &Args<'_>, mesh: &Mesh) -> Result<Vec<Sample>, Error> {
    let samples: Vec<Sample> = args.json("samples")?;
    if samples.is_empty() || samples.iter().any(|s| s.positions.len() != mesh.positions.len()) {
        return Err(input("provide at least one pose with one position per vertex"));
    }
    Ok(samples)
}

pub(super) fn finish(
    tree: &PartTree,
    path: &str,
    op: &'static str,
    mut mesh: Mesh,
    params: Value,
    notes: impl FnOnce(Receipt) -> Receipt,
) -> Result<Out, Error> {
    recipe::edit::checkpoint(&mut mesh.recipe, part(tree, path)?);
    recipe::append(&mut mesh, op, params);
    if op == FIT.name || op == CORRECT.name {
        let layout = element_id(&mesh.point_keys());
        let step = mesh.recipe.last_mut().expect("appended step");
        std::sync::Arc::make_mut(step).stash = json!(layout);
    }
    let value = insert_part(tree.clone(), parse(path)?, mesh)?;
    Ok(Out::edit(notes(Receipt::new(op, tree, &value)).into_edit(value)))
}

pub(super) fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<recipe::replay::Ran, Error> {
    if step.stash.as_u64() != Some(element_id(&part(tree, path.as_str())?.point_keys())) {
        return Err(input("point order changed since sampling, supply new solve samples"));
    }
    recipe::replay::call(tree, path, step)
}

pub(super) fn candidates(tree: &PartTree, names: &[String]) -> Result<Vec<u16>, Error> {
    let rig = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| input("skin_fit needs a skeleton"))?;
    if names.is_empty() || names.iter().collect::<BTreeSet<_>>().len() != names.len() {
        return Err(input("supply distinct candidate joints"));
    }
    names
        .iter()
        .map(|name| {
            rig.index(name)
                .and_then(|i| u16::try_from(i).ok())
                .ok_or_else(|| input(format!("unknown joint {name}")))
        })
        .collect()
}

pub fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let mut mesh = part(tree, path)?.clone();
    let samples = samples(args, &mesh)?;
    let names: Vec<String> = args.json("joints")?;
    let ids = candidates(tree, &names)?;
    let prior: f64 = args.json("prior_m")?;
    let limit = args.json("limit")?;
    if samples
        .iter()
        .any(|sample| !sample.pose.morphs.is_empty() || !sample.pose.expressions.is_empty())
    {
        return Err(input("fit from joint motion before adding morphs"));
    }
    let region = args.str_opt("region")?;
    let keys = mesh.point_keys();
    let selection = region
        .map(|name| {
            super::faces(&mesh, Some(name)).map(|faces| {
                faces
                    .into_iter()
                    .flat_map(|i| mesh.indices[i].map(|v| keys[v as usize]))
                    .collect::<BTreeSet<_>>()
            })
        })
        .transpose()?;
    let matrices: Vec<_> = samples
        .iter()
        .map(|s| crate::pose(tree, &s.pose, None).map(|t| kata_kernel::skinning(&t)))
        .collect::<Result<_, _>>()?;
    let mut fitted: BTreeMap<u64, (usize, _, _)> = BTreeMap::new();
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    for (i, &point) in mesh.positions.iter().enumerate() {
        let old = mesh.joints.iter().zip(&mesh.weights).map(|(j, w)| (j[i], w[i])).next();
        let key = keys[i];
        let (j, w) = if selection.as_ref().is_some_and(|ids| !ids.contains(&key)) {
            old.ok_or_else(|| input("partial fitting needs weights for the other vertices"))?
        } else if let Some(&(first, j, w)) = fitted.get(&key) {
            if samples
                .iter()
                .any(|s| s.positions[i].map(f32::to_bits) != s.positions[first].map(f32::to_bits))
            {
                return Err(input(format!("sample seam copies disagree at point {key}")));
            }
            (j, w)
        } else {
            let prior_row = old.into_iter().flat_map(|(j, w)| j.into_iter().zip(w));
            let targets = samples
                .iter()
                .zip(&matrices)
                .map(|(s, m)| (Vec3::from(s.positions[i]), m.as_slice()));
            let row = kata_kernel::fit::fit(&ids, point.into(), targets, prior_row, prior, limit).map_err(input)?;
            fitted.insert(key, (i, row.joints, row.weights));
            (row.joints, row.weights)
        };
        joints.push(j);
        weights.push(w);
    }
    mesh.joints = Some(joints.into());
    mesh.weights = Some(weights.into());
    let errors: Vec<_> = samples
        .iter()
        .zip(matrices)
        .map(|(s, m)| {
            kata_kernel::skin_points(&mesh, &m)
                .iter()
                .zip(&s.positions)
                .map(|(&x, &y)| Vec3::from(x).distance(y.into()))
                .collect::<Vec<_>>()
        })
        .collect();
    let params = json!({"path":path,"samples":samples,"joints":names,"prior_m":prior,"limit":limit,"region":region});
    finish(tree, path, FIT.name, mesh, params, |r| r.with("errors_m", errors))
}

pub fn run_correctives(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let id = parse(path)?;
    let mut mesh = part(tree, path)?.clone();
    let samples = samples(args, &mesh)?;
    let mask: Option<Vec<f32>> = args.json_opt("mask")?;
    if mask
        .as_ref()
        .is_some_and(|m| m.len() != mesh.positions.len() || m.iter().any(|x| !(0.0..=1.).contains(x)))
    {
        return Err(input("mask needs one coefficient in [0,1] per vertex"));
    }
    for sample in &samples {
        let name = &sample.pose.name;
        if name.is_empty() || mesh.morphs.iter().any(|(key, _)| key == name) {
            return Err(input(format!("give each corrective a new, nonempty name: {name}")));
        }
        let posed = crate::pose(tree, &sample.pose, None)?;
        let x = kata_kernel::evaluate(&posed);
        let delta: Vec<_> = sample
            .positions
            .iter()
            .zip(x[&id].iter())
            .enumerate()
            .map(|(i, (&a, &b))| (Vec3::from(a) - Vec3::from(b)) * mask.as_ref().map_or(1., |m| m[i]))
            .collect();
        let shift = kata_kernel::corrective::unskin(&posed, &mesh, &delta).map_err(input)?;
        mesh.morphs
            .push((name.clone(), kata_kernel::field::morph_target(&mesh, shift.to_vec())));
    }
    let params = json!({"path":path,"samples":samples,"mask":mask});
    finish(tree, path, CORRECT.name, mesh, params, std::convert::identity)
}
