//! The caller owns the algorithm. A recipe stores its inputs and the last sample, before any local edits.
mod replace;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_lib::panels::{Layout, station::Grid};
use kata_model::{EDIT_TY, Field, Mesh, MorphBind, OpSpec, PartTree, Read, SemanticPath, Step, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::core::connections;
use crate::recipe::picked::Picked;
use crate::recipe::replay::{self, Ran, Replay, Replayed};
use crate::recipe::stations::{self, Charts};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, part, typed};

pub const SPEC: OpSpec = op(
    crate::recipe::FREEFORM,
    "Install a caller-built Part or refresh the same generator, replaying subsequent steps and dependents. \
     New morphs bind to like-named expressions. Refresh keeps custom bindings. Supply fresh samples before local edits. Inspect requests \
     in the receipt in order and return each result with freeform on the latest candidate. No code is stored or run.",
    &[
        CHARACTER, PATH,
        param("part","Bind mesh, including any UVs, material, weights and morphs. Only charts from sheets carry over from its recipe. \
        Give stable point and face IDs when resampling, or use sheets.").of(Ty::Value("Part")),
        param("source","{name: your algorithm key, reads: [other part paths, or {part, step} for the output of one step of it], params: JSON object}. \
        A read of one step does not follow that part's later steps, so the part may read this one after it. \
        Omit to reuse the recorded source, or for a standalone part. revise the freeform step to change these inputs. \
        Returning a sample for a pending path answers its current request, even if the geometry is unchanged. \
        To drive this part with edit_connection, supply a sample independent of its support and leave reads empty. \
        To drive it through reads, detach its surface connections first. The new sample replaces the detached placement.").of(Ty::Object("Source")).keyword().optional(),
        param("replace","Replace an existing source with a new rest sample. Supply mapping to retain connections and hand edits. Without it, pause downstream supports and list suspended local steps. Keep the original character to recover.").of(Ty::Bool).keyword().or("False"),
        param("mapping","One old point ID per new vertex. Requires the same oriented triangles in face order. Explicit correspondence, even when IDs are implicit.").of(Ty::List(&Ty::Int)).unit("point ID").keyword().optional(),
        param("joint","Rigid weight 1 on this joint (mapped or literal). Omit to reuse it. Supplied weights take precedence.").of(Ty::Str).keyword().optional(),
    ],
    &["<path>/*","mapping/expressions","<parts reading path>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["made = kata.freeform(character, 'accessory.head', part, joint='head', source={'name':'band','reads':['head.face'],'params':{'width':0.02}})"]);

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Source {
    name: Option<String>,
    #[serde(default)]
    reads: Vec<Read>,
    #[serde(default)]
    params: Map<String, Value>,
    joint: Option<String>,
}

impl Source {
    /// With `steps`, also that each step read exists. A rebuild can reach a kept sample before a step it
    /// read, which a later stage installs; the sample does not read it again.
    fn check(&self, tree: &PartTree, path: &SemanticPath, steps: bool) -> Result<(), Error> {
        if self.name.as_ref().is_some_and(|s| s.trim().is_empty())
            || (self.name.is_none() && (!self.reads.is_empty() || !self.params.is_empty()))
        {
            return Err(input(
                "give source.name to identify the algorithm for these reads and params",
            ));
        }
        for read in &self.reads {
            if read.part() == path {
                return Err(input(format!(
                    "{path}: dependency cycle, a generator cannot read itself"
                )));
            }
            let mesh = part(tree, read.part().as_str())?;
            if let Read::Step { part, step } = read
                && steps
            {
                replay::find(mesh, part.as_str(), step)?;
            }
        }
        Ok(())
    }

    fn select_joint(&mut self, mesh: &Mesh, joint: Option<&str>, previous: Option<&Step>) {
        self.joint = if mesh.weights.is_some() {
            None
        } else {
            joint
                .map(str::to_owned)
                .or_else(|| self.joint.take())
                .or_else(|| previous.and_then(|s| s.params["joint"].as_str()).map(str::to_owned))
        };
    }

    fn bind(&self, tree: &PartTree, mesh: &mut Mesh) -> Result<(), Error> {
        if let Some(joint) = &self.joint {
            let name = tree.mapping.bones.get(joint).unwrap_or(joint);
            let index = tree.skeleton.as_ref().and_then(|s| s.index(name)).ok_or_else(|| {
                input(format!(
                    "no joint {joint}, use a name in character.skeleton.names or mapping.bones"
                ))
            })?;
            let id = u16::try_from(index).map_err(input)?;
            mesh.joints = Some(vec![[id, 0, 0, 0]; mesh.positions.len()].into());
            mesh.weights = Some(vec![[1., 0., 0., 0.]; mesh.positions.len()].into());
        }
        Ok(())
    }
}

fn replay_sample(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let source: Source = typed("source", &step.params)?;
    source.check(tree, path, false)?;
    let mut mesh = step
        .output
        .as_deref()
        .ok_or_else(|| input(format!("{path}: missing freeform sample")))?
        .clone();
    source.bind(tree, &mut mesh)?;
    let mut ran = Ran::from(mesh);
    if let Some(mut job) = crate::recipe::pending::request(path, step) {
        let changed =
            crate::recipe::inputs::changed(tree, step, &crate::recipe::stale::Stale::new(BTreeMap::new()), false)?;
        if !changed.is_null() {
            job["changed"] = changed;
            ran.notes =
                json!({"request":job,"blocked":"waiting for the caller's sample. Return the new Part with freeform"});
        }
    }
    Ok(ran)
}

/// The grids `sheets` sampled, for a part built with it.
fn grids(step: &Step) -> Result<Option<Vec<Grid>>, Error> {
    let charts: Layout = typed("charts", &step.stash["charts"])?;
    charts
        .into_iter()
        .map(|(name, chart)| chart.grid(name))
        .collect::<Result<_, _>>()
        .map(Some)
        .map_err(input)
}

fn describe(picked: &Picked, step: &Step, _: &mut Value) -> Option<Value> {
    let mesh = &picked.tree.parts[picked.path];
    replay::live(mesh)?;
    let grids = stations::grids(step).ok()??;
    let corners = stations::corners(step, &grids, mesh, picked.anchor.face)?;
    let (grid, rc) = stations::place(&grids, corners, picked.anchor.barycentric)?;
    Some(json!({"sheet":grid.name,"grid_rc":rc}))
}

pub const REPLAY: Replay = Replay {
    row_ids: replay::RowIds::Topology,
    charts: Some(Charts {
        basis: |step| {
            step.stash["charts"]
                .is_object()
                .then_some("sheet name, normalized column u and row v")
        },
        grids,
    }),
    describe: Some(describe),
    ..Replay::new(SPEC.name, replay_sample).start().reads(|step| {
        let reads: Vec<Read> = serde_json::from_value(step.params["reads"].clone()).unwrap_or_default();
        reads
            .into_iter()
            .filter_map(|read| match read {
                Read::Part(part) => Some(part),
                Read::Step { .. } => None,
            })
            .collect()
    })
};

fn expressions(tree: &mut PartTree, path: &SemanticPath, prior: Option<&Mesh>) {
    let morphs = &tree.parts[path].morphs;
    let expressions = &mut tree.mapping.expressions;
    expressions.retain(|_, binds| {
        let empty = binds.is_empty();
        binds.retain(|b| b.part != *path || morphs.iter().any(|(name, _)| name == &b.morph));
        empty || !binds.is_empty()
    });
    for (name, _) in morphs {
        if prior.is_some_and(|old| old.morphs.iter().any(|(key, _)| key == name)) {
            continue;
        }
        expressions.entry(name.clone()).or_default().push(MorphBind {
            part: path.clone(),
            morph: name.clone(),
            weight: 1.0,
        });
    }
}

fn check_sample(path: &SemanticPath, mesh: &Mesh) -> Result<(), Error> {
    for (name, field) in mesh.fields() {
        let values = match field {
            Field::Uvs(uv) => uv.as_flattened(),
            Field::Weights(w) => &w.values[..],
            Field::Attribute(a) => a.as_floats().unwrap_or_default(),
            _ => continue,
        };
        if let Some(i) = values.iter().position(|x| !x.is_finite()) {
            return Err(input(format!(
                "{path}.{name}: give finite values, scalar {i} is {}",
                values[i]
            )));
        }
    }
    Ok(())
}

fn previous_source<'a>(
    path: &SemanticPath,
    prior: Option<&'a Mesh>,
    replace: bool,
    mapped: bool,
) -> Result<Option<&'a Step>, Error> {
    let previous = prior
        .and_then(|m| m.recipe.first())
        .map(Arc::as_ref)
        .filter(|s| s.op == SPEC.name);
    if (replace && prior.is_none()) || (!replace && mapped) {
        return Err(input("use replace=True on an existing path with an optional mapping"));
    }
    if !replace && prior.is_some() && previous.is_none() {
        return Err(input(format!(
            "{path} already has a different source. Use a new path or remove the part first"
        )));
    }
    if previous.is_some_and(|s| !s.freeze.is_off()) {
        return Err(input(format!(
            "{path}: unfreeze the generator with revise(..., freeze=False) before replacing its sample"
        )));
    }
    Ok(previous)
}

fn refresh(
    tree: &mut PartTree,
    path: &SemanticPath,
    source: &Source,
    old: &Mesh,
) -> Result<(Vec<Arc<Step>>, bool, bool), Error> {
    // The caller builds a fresh sample from the visible inputs. It already
    // includes any field shared with those inputs. Release just those memberships.
    let inputs: BTreeSet<_> = source
        .reads
        .iter()
        .flat_map(|read| &tree.parts[read.part()].recipe)
        .filter_map(|s| s.stash["transform"].as_u64())
        .collect();
    let absorbed = |s: &Step| s.stash["transform"].as_u64().is_some_and(|id| inputs.contains(&id));
    let refreshed = old.recipe.iter().any(|s| absorbed(s));
    if refreshed {
        replay::members::leave(tree, path, absorbed)?;
    }
    let mut tail = old.recipe[1..].to_vec();
    tail.retain(|s| !absorbed(s));
    let replaced_placement = !source.reads.is_empty() && connections::clear_detached_placement(&mut tail)?;
    Ok((tail, refreshed, replaced_placement))
}

// Replay edits over the new rest mesh. A generator that reads the visible
// character supplies a sample in the current pose instead.
fn inputs(tree: &PartTree, rest: bool) -> Result<(PartTree, replay::timeline::Stages), Error> {
    replay::timeline::first(tree).filter(|_| rest).map_or_else(
        || Ok((tree.clone(), replay::timeline::Stages::default())),
        |start| replay::timeline::Stages::take(tree, start),
    )
}

// A generator refresh samples the current inputs. A replacement changes
// the starting mesh and replays its readers before the later fields.
fn followers(
    tree: &PartTree,
    value: PartTree,
    path: &SemanticPath,
    refresh: bool,
    report: &mut Replayed,
) -> Result<PartTree, Error> {
    let roots = BTreeSet::from([path.clone()]);
    if refresh {
        replay::timeline::Placements::default().advance(tree, value, roots, report)
    } else {
        replay::downstream(value, roots, report)
    }
}

/// The step for this sample, with what it was computed from.
fn new_step(tree: &PartTree, source: &Source, sample: &Mesh, unverified: bool) -> Result<Step, Error> {
    let mut step = Step::new(SPEC.name, json!(source));
    if let Some(info) = sample.params(crate::recipe::SHEETS) {
        step.stash = info.clone();
    }
    if unverified {
        step.stash["params_unverified"] = json!(true);
    }
    if source.name.is_some() {
        step.inputs = crate::recipe::inputs::signatures(tree, &step)?;
        // A read that still waits for its own sample will change once answered, as a replay would say.
        let changed =
            crate::recipe::inputs::changed(tree, &step, &crate::recipe::stale::Stale::new(BTreeMap::new()), true)?;
        crate::recipe::pending::settle(&mut step, &changed);
    }
    Ok(step)
}

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let prior = tree.parts.get(&path);
    let replace: bool = args.json("replace")?;
    let ids: Option<Vec<u64>> = args.json_opt("mapping")?;
    let previous = previous_source(&path, prior, replace, ids.is_some())?;
    let declared = args.json_opt::<Value>("source")?;
    let inherited = declared.is_none();
    let mut source: Source = declared
        .or_else(|| previous.map(|s| s.params.clone()))
        .as_ref()
        .map(|v| typed("source", v))
        .transpose()?
        .unwrap_or_default();
    source.check(tree, &path, true)?;
    let sample = args.part("part")?;
    check_sample(&path, sample)?;
    let mut mesh = sample.bare();
    let joint = args.str_opt("joint")?;
    let supplied_skin = mesh.weights.is_some() && joint.is_some();
    source.select_joint(&mesh, joint, previous);
    source.bind(tree, &mut mesh)?;
    if let Some(old) = prior {
        mesh.material = mesh.material.or_else(|| old.material.clone());
        mesh.layer = mesh.layer.or(old.layer);
        mesh.smooth_grazing = mesh.smooth_grazing.or(old.smooth_grazing);
    }
    let prior_source = previous.filter(|_| inherited && source.name.is_some());
    let unchanged = prior_source.is_some_and(|prev| prev.output.as_deref() == Some(&mesh));
    let answering = prior_source.is_some_and(crate::recipe::pending::waiting);
    let unverified = prior_source.is_some_and(|prev| {
        !answering && !source.params.is_empty() && (!unchanged || prev.stash["params_unverified"] == true)
    });
    let mut step = new_step(tree, &source, sample, unverified)?;
    let mut report = Replayed::default();
    let refreshing = !replace && prior.is_some();
    let current = refreshing && !source.reads.is_empty();
    let rest = ids.is_some() || (refreshing && source.reads.is_empty());
    let (mut work, stages) = inputs(tree, rest)?;
    let unmapped = replace && ids.is_none();
    let (tail, refreshed, replaced_placement) = if replace {
        let steps = replace::prepare(&mut work, &path, &mut mesh, &mut step, ids, &mut report)?;
        (steps, false, false)
    } else if previous.is_some() {
        let old = work.parts[&path].clone();
        refresh(&mut work, &path, &source, &old)?
    } else {
        (Vec::new(), false, false)
    };
    step.output = Some(Arc::new(mesh.bare()));
    report.rebuilt.push(format!("{path}:{}", step.name(0)));
    mesh.recipe.push(Arc::new(step));
    let mut value = insert_part(work, path.clone(), mesh)?;
    value = replay::extend(value, &path, &tail, &mut report)?;
    expressions(&mut value, &path, prior);
    let value = followers(tree, value, &path, current, &mut report)?;
    let value = stages.replay(value, &mut report)?;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    report.annotate(&mut receipt);
    if refreshed {
        receipt.warnings.push(format!(
            "{path}: refreshed from current inputs. Left shared fields already included in the sample."
        ));
    }
    if unmapped {
        let suspended = &value.parts[&path].recipe[0].stash["suspended"];
        receipt = receipt.with("suspended", suspended);
        receipt.warnings.push(format!("{path}: no mapping. Paused dependent captures and suspended local edits. Use edit_connection to reconnect or retry on the original with mapping."));
    }
    if replaced_placement {
        receipt.warnings.push(format!(
            "{path}: the generator now supplies placement. Replaced the detached connection offset"
        ));
    }
    if answering && unchanged {
        receipt.warnings.push(format!(
            "{path}: accepted an unchanged sample. Check that it was computed from the current inputs"
        ));
    }
    if unverified {
        receipt.warnings.push(format!("{path}: inherited params are unverified. Pass source if the inputs changed. Kata cannot infer them from the mesh"));
    }
    if supplied_skin {
        receipt.warnings.push(format!(
            "{path}: using the supplied weights. Omit skin columns to assign a rigid joint"
        ));
    }
    if let Some(charts) = sample.params(crate::recipe::SHEETS) {
        receipt = receipt.with("charts", &charts["charts"]);
    }
    check_asset(&path, &value, &mut receipt);
    Ok(Out::edit(receipt.into_edit(value)))
}

fn check_asset(path: &SemanticPath, tree: &PartTree, receipt: &mut Receipt) {
    let made = &tree.parts[path];
    if made.weights.is_none() && tree.skeleton.is_some() {
        receipt.warnings.push(format!(
            "{path} follows no joint. Give joint or supply weights on the Part"
        ));
    }
    if let Some(weights) = &made.weights
        && let Some(i) = weights
            .iter()
            .position(|row| row.iter().any(|&w| w < 0.) || (row.iter().sum::<f32>() - 1.).abs() > f32::EPSILON)
    {
        receipt.warnings.push(format!(
            "{path} vertex {i}: weights should be nonnegative and sum to one"
        ));
    }
    if made.uvs.is_none() {
        receipt
            .warnings
            .push(format!("{path} has no UVs. Supply uvs for texture mapping"));
    }
}
