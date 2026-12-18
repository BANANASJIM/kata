use crate::spec::{CHARACTER, LIMIT, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, part, recipe};
use kata_kernel::Pose;
use kata_kernel::fit::{Training, strain::Strain};
use kata_model::{EDIT_TY, Mesh, OpSpec, Param, PartTree, SemanticPath, Step, Ty, element_id};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

const SAMPLES: Param = param(
    "samples",
    "List of {pose,positions} with post-skin XYZ rows in mesh order. Use a unique pose.name per corrective. \
     To bake a solved joint state, give only pose.name and add matrices from joint_frames.solution, \
     mapping every skeleton joint to its row-major bind-to-posed affine transform in metres. Positions and supplied matrices are \
     fixed snapshots. Replace samples after changing their inputs. See frozen_samples and stale_samples.",
)
.of(Ty::List(&Ty::Object("SkinSample")))
.unit("m");
pub const FIT: OpSpec = op(
    "skin_fit",
    "Fit four-slot runtime LBS weights by enumerating supports up to limit within the candidate list. \
     Measure wider skins with skin_compress first. Existing weights supply the prior and remain outside the selected region. \
     A sample may add importance, positive position weights per vertex. \
     GPU float32. Receipt errors_m gives pointwise errors by sample, gpu names the adapter, sweeps counts \
     surface passes, and movement_m gives [worst pose RMS, peak] vertex displacement during the last batch.",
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
        param(
            "strain",
            "Surface-gradient fit {length_m,ceiling_m,target,ratio,passes}. Penalize triangle deformation error \
             with length_m. Between batches of sweeps in passes, multiply the squared penalty by the gradient \
             norm over target, clamped to ratio [min,max]. Length stays within [length_m,ceiling_m]. \
             Optional bending {length_m,normal_weight} penalizes signed fold changes and normal displacement. \
             Optional seed restricts the initial joint list. Optional positive settle_m stops after a batch \
             when every pose has RMS displacement below that many metres on the selected material points.",
        )
        .of(Ty::Object("StrainFit"))
        .optional(),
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
    #[serde(skip_serializing_if = "Option::is_none")]
    matrices: Option<BTreeMap<String, [[f32; 4]; 4]>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    importance: Option<Vec<f32>>,
}

impl Sample {
    fn state(&self, tree: &PartTree) -> Result<(Vec<glam::Mat4>, Option<PartTree>), Error> {
        let Some(map) = &self.matrices else {
            let posed = crate::pose(tree, &self.pose, None)?;
            return Ok((kata_kernel::skinning(&posed), Some(posed)));
        };
        if !self.pose.bones.is_empty()
            || !self.pose.joints.is_empty()
            || !self.pose.morphs.is_empty()
            || !self.pose.expressions.is_empty()
        {
            return Err(input("use only pose.name with resolved matrices"));
        }
        let rig = tree
            .skeleton
            .as_ref()
            .ok_or_else(|| input("matrices need a skeleton"))?;
        let matrices = rig
            .names
            .iter()
            .map(|name| {
                let rows = map
                    .get(name)
                    .ok_or_else(|| input(format!("missing matrix for {name}")))?;
                let m = kata_kernel::matrix(rows);
                if !m.is_finite() || !m.row(3).abs_diff_eq(glam::Vec4::W, f32::EPSILON) {
                    return Err(input(format!("expected an affine matrix for {name}")));
                }
                Ok(m)
            })
            .collect::<Result<_, _>>()?;
        Ok((matrices, None))
    }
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
    let mut frozen = None;
    if op == FIT.name || op == CORRECT.name {
        let layout = element_id(&mesh.point_keys());
        let step = mesh.recipe.last_mut().expect("appended step");
        frozen = Some(recipe::samples::frozen(step));
        std::sync::Arc::make_mut(step).stash = json!({"layout":layout, "sample_inputs":recipe::samples::inputs(tree)});
    }
    let value = insert_part(tree.clone(), parse(path)?, mesh)?;
    let mut receipt = notes(Receipt::new(op, tree, &value));
    if let Some(inputs) = frozen {
        receipt = receipt.with("frozen_samples", inputs);
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

pub(super) fn replay(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<recipe::replay::Ran, Error> {
    let layout = step.stash.get("layout").unwrap_or(&step.stash);
    if layout.as_u64() != Some(element_id(&part(tree, path.as_str())?.point_keys())) {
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

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Refit {
    poses: Vec<Pose>,
    #[serde(flatten)]
    fit: Settings,
}

#[derive(Deserialize, Serialize)]
struct Settings {
    joints: Vec<String>,
    prior_m: f32,
    #[serde(skip_serializing_if = "Option::is_none")]
    strain: Option<Strain>,
}

fn solve(
    tree: &PartTree,
    mesh: &Mesh,
    samples: &[Sample],
    settings: &Settings,
    region: Option<&str>,
    limit: usize,
) -> Result<kata_kernel::fit::Fit, Error> {
    let ids = candidates(tree, &settings.joints)?;
    if samples
        .iter()
        .any(|sample| !sample.pose.morphs.is_empty() || !sample.pose.expressions.is_empty())
    {
        return Err(input("fit from joint motion before adding morphs"));
    }
    let keys = mesh.point_keys();
    let selection = region
        .map(|name| {
            super::faces(mesh, Some(name)).map(|faces| {
                faces
                    .into_iter()
                    .flat_map(|i| mesh.indices[i].map(|v| keys[v as usize]))
                    .collect::<BTreeSet<_>>()
            })
        })
        .transpose()?;
    let matrices: Vec<_> = samples
        .iter()
        .map(|s| s.state(tree).map(|(m, _)| m))
        .collect::<Result<_, _>>()?;
    let seed = settings
        .strain
        .as_ref()
        .and_then(|s| s.seed.as_ref())
        .map(|names| candidates(tree, names))
        .transpose()?;
    let layout = super::fit::Layout::new(mesh, selection.as_ref());
    let data = Training {
        samples: samples
            .iter()
            .zip(&matrices)
            .map(|(s, m)| kata_kernel::fit::Sample {
                positions: &s.positions,
                transforms: m,
                importance: s.importance.as_deref(),
            })
            .collect(),
        candidates: &ids,
        seed: seed.as_deref(),
        prior_m: settings.prior_m,
        limit,
    };
    layout.weights(mesh, &data, settings.strain.as_ref())
}

pub(super) fn refit(
    tree: &PartTree,
    source: &Mesh,
    packed: &Mesh,
    settings: &Refit,
    limit: usize,
) -> Result<kata_kernel::fit::Fit, Error> {
    let mut samples = Vec::new();
    for pose in &settings.poses {
        let frame = crate::pose(tree, pose, None)?;
        samples.push(Sample {
            pose: pose.clone(),
            matrices: None,
            positions: kata_kernel::skin_points(source, &kata_kernel::skinning(&frame))?.to_vec(),
            importance: None,
        });
    }
    solve(tree, packed, &samples, &settings.fit, None, limit)
}

pub fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let mesh = part(tree, path)?;
    let samples = samples(args, mesh)?;
    let limit = args.json("limit")?;
    let region = args.str_opt("region")?;
    let settings = Settings {
        joints: args.json("joints")?,
        prior_m: args.json("prior_m")?,
        strain: args.json_opt("strain")?,
    };
    let fit = solve(tree, mesh, &samples, &settings, region, limit)?;
    let params = json!({
        "path":path, "samples":samples, "joints":settings.joints, "prior_m":settings.prior_m,
        "limit":limit, "region":region, "strain":settings.strain,
    });
    finish(tree, path, FIT.name, fit.mesh, params, |r| {
        r.with("errors_m", fit.errors)
            .with("gpu", fit.device)
            .with("sweeps", fit.sweeps)
            .with("movement_m", fit.movement)
    })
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
        if sample.importance.is_some() {
            return Err(input("sample importance applies only to skin_fit"));
        }
        let name = &sample.pose.name;
        if name.is_empty() || mesh.morphs.iter().any(|(key, _)| key == name) {
            return Err(input(format!("give each corrective a new, nonempty name: {name}")));
        }
        let (matrices, posed) = sample.state(tree)?;
        let input_mesh = &posed.as_ref().unwrap_or(tree).parts[&id];
        let shift = kata_kernel::corrective::residual(&matrices, input_mesh, &sample.positions, mask.as_deref())
            .map_err(input)?;
        mesh.morphs
            .push((name.clone(), kata_kernel::field::morph_target(&mesh, shift.to_vec())));
    }
    let params = json!({"path":path,"samples":samples,"mask":mask});
    let gpu = &kata_kernel::gpu::context().map_err(input)?.name;
    finish(tree, path, CORRECT.name, mesh, params, |r| r.with("gpu", gpu))
}
