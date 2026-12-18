//! The caller owns the algorithm. A recipe stores its inputs and the last sample, before any local edits.
mod replace;
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_lib::panels::{Layout, station::Grid};
use kata_model::{EDIT_TY, Field, Mesh, OpSpec, PartTree, Read, SemanticPath, Step, Ty};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::core::connections;
use crate::recipe::algorithms;
use crate::recipe::picked::Picked;
use crate::recipe::replay::{self, Ran, Replay, Replayed};
use crate::recipe::stations::{self, Charts};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, insert_part, parse, part, typed};

pub const SPEC: OpSpec = op(
    crate::recipe::FREEFORM,
    "Install a caller-built Part as a step of a part, or refresh one, replaying subsequent steps and dependents. \
     Without step it makes the part, its first step. With step it adds that step after the part's last one, or updates \
     the step of that name, which may be anywhere in the part; the step then takes the part as the steps before it left it. \
     New morphs bind to like-named expressions. Refresh keeps custom bindings. When inputs change, Kata runs the \
     algorithm again itself if this session registered that name and version (register_algorithm); otherwise \
     requests in the receipt say why, in order. Return each result with freeform on the latest candidate.",
    &[
        CHARACTER, PATH,
        param("part","Bind mesh, including any UVs, material, weights and morphs. Only charts from sheets carry over from its recipe. \
        Give stable point and face IDs when resampling, or use sheets. With writes, only those columns are taken.").of(Ty::Value("Part")),
        param("source","{name: algorithm key, version: integer or string, reads: [other part paths, or {part, step} for the output of one step of it], \
        params: JSON object, writes: columns this step owns}. Give name and version together; the version is how Kata finds the code to run again. \
        In place of name, asset names an algorithm asset of the local index: Kata pins its content hash, and without version takes its latest version. \
        writes lists positions, normals, uvs, joints, weights, attributes, morphs, regions or landmarks; omit it for the whole part. \
        A first step owns the whole part. A read of one step does not follow that part's later steps, so the part may read this one after it. \
        Omit source to reuse the recorded one, or for a part handed in by hand. revise the freeform step to change these inputs. \
        Returning a sample for a pending step answers its current request, even if the geometry is unchanged. \
        To drive this part with edit_connection, supply a sample independent of its support and leave reads empty. \
        To drive it through reads, detach its surface connections first. The new sample replaces the detached placement.").of(Ty::Object("Source")).keyword().optional(),
        param("step","Name of the step to add or update. Omit for the first step that makes the part.").of(Ty::Str).keyword().optional(),
        param("replace","Replace an existing source with a new rest sample. Supply mapping to retain connections and hand edits. Without it, pause downstream supports and list suspended local steps. Keep the original character to recover. First step only.").of(Ty::Bool).keyword().or("False"),
        param("mapping","One old point ID per new vertex. Requires the same oriented triangles in face order. Explicit correspondence, even when IDs are implicit.").of(Ty::List(&Ty::Int)).unit("point ID").keyword().optional(),
        param("joint","Rigid weight 1 on this joint (mapped or literal). Omit to reuse it. Supplied weights take precedence.").of(Ty::Str).keyword().optional(),
    ],
    &["<path>/*","mapping/expressions","<parts reading path>/*"],
).returns(EDIT_TY).errors(&["invalid_input","unknown_part"])
.examples(&["made = kata.freeform(character, 'accessory.head', part, joint='head', source={'name':'band','version':1,'reads':['head.face'],'params':{'width':0.02}})"]);

const VERSION: u32 = crate::recipe::FREEFORM_VERSION;
/// The columns a step can own.
const COLUMNS: &[&str] = &[
    "positions",
    "normals",
    "uvs",
    "joints",
    "weights",
    "attributes",
    "morphs",
    "regions",
    "landmarks",
];

#[derive(Serialize, Deserialize, Default)]
#[serde(deny_unknown_fields)]
struct Source {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    name: Option<String>,
    /// An algorithm asset in the local index, in place of a name.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    asset: Option<String>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    version: Value,
    /// The asset's content hash, which Kata records when the step is made.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    sha256: Option<String>,
    /// The Python packages the asset needs, by name and exact version, which Kata records with the hash.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    requires: Option<BTreeMap<String, String>>,
    #[serde(default)]
    reads: Vec<Read>,
    #[serde(default)]
    params: Map<String, Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    writes: Option<Vec<String>>,
    joint: Option<String>,
}

impl Source {
    /// With `steps`, also that each step read exists. A rebuild can reach a kept sample before a step it
    /// read, which a later stage installs; the sample does not read it again.
    fn check(&self, tree: &PartTree, path: &SemanticPath, steps: bool) -> Result<(), Error> {
        let named = self.name.is_some() || self.asset.is_some();
        if self.name.as_ref().is_some_and(|s| s.trim().is_empty())
            || (self.name.is_some() && self.asset.is_some())
            || (!named && (!self.reads.is_empty() || !self.params.is_empty()))
        {
            return Err(input(
                "give source.name and source.version, or source.asset, to identify the algorithm for these reads and params",
            ));
        }
        if self.name.is_some() && algorithms::version_key(&self.version).is_none() {
            return Err(input(
                "give source.version, a whole number or a string, with source.name: it is how Kata finds the code to run again",
            ));
        }
        if self.writes.as_ref().is_some_and(Vec::is_empty) {
            return Err(input(
                "source.writes lists at least one column. Omit it for the whole part",
            ));
        }
        if let Some(column) = self.columns().iter().find(|c| !COLUMNS.contains(&c.as_str())) {
            return Err(input(format!(
                "source.writes: no column {column}; columns: {}",
                COLUMNS.join(", ")
            )));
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

    /// A declared asset at the version the index has, the latest one when none is given, with its hash pinned.
    fn resolve(&mut self) -> Result<Option<Value>, Error> {
        let Some(id) = &self.asset else {
            return Ok(None);
        };
        let wanted = match &self.version {
            Value::Null => None,
            v => Some(v.as_u64().and_then(|v| u32::try_from(v).ok()).ok_or_else(|| {
                input(format!(
                    "source.version of algorithm asset {id} is a whole number, the index version"
                ))
            })?),
        };
        let located = crate::core::resources::algorithm::locate(id, wanted)?;
        self.version = json!(located.version);
        self.sha256 = Some(located.sha256.clone());
        self.requires = Some(located.requires.clone());
        Ok(Some(json!({
            "asset": id, "version": located.version, "sha256": located.sha256, "license": located.license,
            "author": located.author, "source": located.source, "public": located.public, "uses": located.uses,
            "requires": located.requires,
        })))
    }

    /// What a run of this step used, for its replay note: the algorithm and, for an asset, its hash, the packages
    /// it needs and its license.
    fn ran(&self) -> Value {
        let mut ran = json!({"name": self.name, "asset": self.asset, "version": self.version, "sha256": self.sha256});
        if let Some(requires) = &self.requires {
            ran["requires"] = json!(requires);
        }
        if let Some(id) = &self.asset
            && let Some(version) = self.version.as_u64().and_then(|v| u32::try_from(v).ok())
            && let Ok(located) = crate::core::resources::algorithm::locate(id, Some(version))
        {
            ran["license"] = json!(located.license);
        }
        ran
    }

    /// The columns this step owns; empty for the whole part.
    fn columns(&self) -> &[String] {
        self.writes.as_deref().filter(|w| *w != ["*"]).unwrap_or_default()
    }

    /// The part this step makes: the part it found with the owned columns of `made`, or `made` when it owns the
    /// whole part.
    fn merge(&self, found: Option<&Mesh>, made: &Mesh) -> Result<Mesh, String> {
        let (Some(found), false) = (found, self.columns().is_empty()) else {
            return Ok(made.bare());
        };
        if found.positions.len() != made.positions.len() || found.indices != made.indices {
            return Err(format!(
                "the result has {} points and {} triangles but the part this step finds has {} and {}. A step that \
                 writes only some columns keeps the topology",
                made.positions.len(),
                made.indices.len(),
                found.positions.len(),
                found.indices.len()
            ));
        }
        let mut mesh = found.bare();
        for column in self.columns() {
            match column.as_str() {
                "positions" => mesh.positions.clone_from(&made.positions),
                "normals" => mesh.normals.clone_from(&made.normals),
                "uvs" => mesh.uvs.clone_from(&made.uvs),
                "joints" => mesh.joints.clone_from(&made.joints),
                "weights" => mesh.weights.clone_from(&made.weights),
                "attributes" => mesh.attributes.clone_from(&made.attributes),
                "morphs" => mesh.morphs.clone_from(&made.morphs),
                "regions" => mesh.regions.clone_from(&made.regions),
                "landmarks" => mesh.landmarks.clone_from(&made.landmarks),
                _ => unreachable!("checked columns"),
            }
        }
        Ok(mesh)
    }

    /// The algorithm's result on the inputs as the tree holds them, when this session registered its code;
    /// else why Kata cannot run it.
    fn rerun(&self, tree: &PartTree, found: Option<&Mesh>) -> Result<Mesh, String> {
        let run = algorithms::code(&json!(self))?;
        let name = self.name.as_ref().or(self.asset.as_ref()).cloned().unwrap_or_default();
        let version = algorithms::version_text(&self.version);
        let mut reads = Vec::new();
        for read in &self.reads {
            let mesh = crate::recipe::inputs::read_output(tree, read)
                .ok_or_else(|| format!("{} cannot give read {}", read.part(), read.key()))?
                .map_err(|e| e.to_string())?;
            reads.push((read.key(), mesh));
        }
        let params = Value::Object(self.params.clone());
        // The code may call ops of its own, on another character.
        let _isolated = crate::recipe::pending::Isolated::new();
        run(algorithms::Input {
            part: found,
            reads,
            params: &params,
        })
        .map_err(|error| format!("{name} version {version} failed: {error}"))
    }

    /// Whether this step writes the skin, so that a joint may set it. A first step owns the whole part.
    fn owns_skin(&self, first: bool) -> bool {
        let columns = self.columns();
        first || columns.is_empty() || ["joints", "weights"].iter().all(|c| columns.iter().any(|w| w == c))
    }

    /// The joint for this sample: none if it carries weights, which take precedence, or if the step does not
    /// write the skin; else the one given, or the one recorded.
    fn select_joint(&mut self, mesh: &Mesh, joint: Option<&str>, previous: Option<&Step>, first: bool) {
        self.joint = if mesh.weights.is_some() || !self.owns_skin(first) {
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
    let mut source: Source = typed("source", &step.params)?;
    source.check(tree, path, false)?;
    let index = tree.parts.get(path).map_or(0, |mesh| mesh.recipe.len());
    let found = (index > 0).then(|| &tree.parts[path]);
    // The last sample: kept apart while it did not fit, else what the step handed on.
    let stored = step
        .sample
        .as_deref()
        .or(step.output.as_deref())
        .ok_or_else(|| input(format!("{path}: missing freeform sample")))?;
    // A part that changed its topology under a step owning some columns keeps what it found.
    let (mut mesh, mut why) = match source.merge(found, stored) {
        Ok(mesh) => (mesh, None),
        Err(why) => (found.expect("a step that owns columns finds a part").bare(), Some(why)),
    };
    let mut kept = why.is_some();
    // A joint sets the skin only for a step that writes it, also after a revise of writes.
    let mut params = if source.joint.is_some() && !source.owns_skin(index == 0) {
        source.joint = None;
        let mut without = step.params.clone();
        without["joint"] = Value::Null;
        Some(without)
    } else {
        None
    };
    let changed = if crate::recipe::pending::asks(step) {
        crate::recipe::inputs::changed(
            tree,
            path,
            index,
            step,
            &crate::recipe::stale::Stale::new(BTreeMap::new()),
            false,
        )?
    } else {
        Value::Null
    };
    let mut notes = Value::Null;
    let mut fresh = false;
    if !changed.is_null() || why.is_some() {
        // Weights the code returns take precedence over the joint, as weights handed in do.
        let accepted = |made: Mesh| -> Result<(Mesh, bool), String> {
            let weighted = made.weights.is_some() && source.owns_skin(index == 0);
            let mut made = source.merge(found, &made)?;
            if !weighted {
                source.bind(tree, &mut made).map_err(|e| e.to_string())?;
            }
            check_sample(path, &made)
                .and_then(|()| crate::validate::check_part(tree, path, &made))
                .map_err(|e| format!("the result cannot go in the character: {e}"))?;
            Ok((made, weighted))
        };
        // Kata runs the code only within the boundary, and only on inputs that do not wait themselves.
        let withheld = crate::recipe::pending::unsupported(tree, path, step)
            .map(str::to_owned)
            .or_else(|| crate::recipe::inputs::awaited(tree, path, index, step));
        let run = withheld.map_or_else(|| source.rerun(tree, found), Err);
        match run.and_then(accepted) {
            Ok((made, weighted)) => {
                mesh = made;
                why = None;
                kept = false;
                fresh = true;
                notes = json!({"ran": source.ran()});
                if weighted && source.joint.is_some() {
                    let mut without = step.params.clone();
                    without["joint"] = Value::Null;
                    params = Some(without);
                }
            }
            // This run's failure comes first; the last sample may not fit either.
            Err(error) => {
                why = Some(match why {
                    Some(old) => format!("{error}. The last sample does not fit either: {old}"),
                    None => error,
                });
            }
        }
    }
    if !fresh {
        source.bind(tree, &mut mesh)?;
    }
    let mut ran = Ran::from(mesh);
    ran.params = params;
    if let Some(why) = why
        && let Some(mut job) = crate::recipe::pending::request(path, index, step)
    {
        job["changed"] = changed;
        job["why"] = json!(why);
        notes = json!({"request": job, "blocked": format!("waiting for the caller: {why}"), "kept": kept});
    }
    ran.notes = notes;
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
    revised: Some(repin),
    version: VERSION,
    ..Replay::new(SPEC.name, replay_sample)
        // A first step makes the part; any later one finds the part the steps before it made.
        .starts_when(|_, index| index == 0)
        .reads(|step| {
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

/// A revise that names another algorithm asset or version pins the content the index has for it, unless it
/// gives the hash itself.
fn repin(prior: &Step, step: &mut Step, _: Option<&kata_model::Freeze>) -> Result<(), Error> {
    let moved = ["asset", "version"]
        .iter()
        .any(|key| prior.params[key] != step.params[key]);
    if !moved || step.params["asset"].is_null() || prior.params["sha256"] != step.params["sha256"] {
        return Ok(());
    }
    let mut source: Source = typed("source", &step.params)?;
    if prior.params["asset"] != step.params["asset"] && prior.params["version"] == step.params["version"] {
        source.version = Value::Null;
    }
    source.resolve()?;
    step.params = json!(source);
    Ok(())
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

/// The step for this sample at position `index` of `path`, with what it was computed from.
fn new_step(
    tree: &PartTree,
    path: &SemanticPath,
    index: usize,
    source: &Source,
    sample: &Mesh,
    unverified: bool,
) -> Result<Step, Error> {
    let mut step = Step::new(SPEC.name, json!(source));
    step.version = VERSION;
    if let Some(info) = sample.params(crate::recipe::SHEETS) {
        step.stash = info.clone();
    }
    if unverified {
        step.stash["params_unverified"] = json!(true);
    }
    step.inputs = crate::recipe::inputs::signatures(tree, path, index, &step)?;
    // A read that still waits for its own sample will change once answered, as a replay would say.
    let stale = crate::recipe::stale::Stale::new(BTreeMap::new());
    let changed = crate::recipe::inputs::changed(tree, path, index, &step, &stale, true)?;
    crate::recipe::pending::settle(&mut step, &changed);
    Ok(step)
}

/// The asset as the receipt states it and, when it replaces another asset or version, the one it replaced.
fn upgraded(mut asset: Value, previous: Option<&Step>) -> Value {
    if let Some(prior) = previous
        .map(|step| &step.params)
        .filter(|p| p["asset"].is_string() && ["asset", "version", "sha256"].iter().any(|key| p[key] != asset[key]))
    {
        asset["was"] = json!({"asset": prior["asset"], "version": prior["version"], "sha256": prior["sha256"]});
    }
    asset
}

/// The source this call gives, checked and with a named asset resolved, or else the one `previous` recorded;
/// with the asset as the receipt states it and whether the source was inherited.
fn given_source(
    args: &Args<'_>,
    tree: &PartTree,
    path: &SemanticPath,
    previous: Option<&Step>,
) -> Result<(Source, Option<Value>, bool), Error> {
    let declared = args.json_opt::<Value>("source")?;
    let inherited = declared.is_none();
    let mut source: Source = declared
        .or_else(|| previous.map(|s| s.params.clone()))
        .as_ref()
        .map(|v| typed("source", v))
        .transpose()?
        .unwrap_or_default();
    source.check(tree, path, true)?;
    let asset = if inherited { None } else { source.resolve()? };
    Ok((source, asset, inherited))
}

/// Adds the step `name` after the part's last step, or updates the step of that name past the first, then
/// replays the steps after it and the parts that read this one.
fn install(args: &Args<'_>, tree: &PartTree, path: &SemanticPath, name: &str) -> Result<Out, Error> {
    let prior = tree.parts.get(path).ok_or_else(|| {
        input(format!(
            "{path}: freeform with step adds to an existing part. Omit step to make the part first"
        ))
    })?;
    let existing = replay::find(prior, path.as_str(), name).ok();
    let index = existing.unwrap_or(prior.recipe.len());
    let previous = existing.map(|i| prior.recipe[i].as_ref());
    if let Some(step) = previous {
        if step.op != SPEC.name {
            return Err(input(format!(
                "{path}:{name} is a {} step. Give the freeform step a new name",
                step.op
            )));
        }
        if !step.freeze.is_off() {
            return Err(input(format!(
                "{path}:{name}: unfreeze it with revise(..., freeze=False) before replacing its sample"
            )));
        }
    }
    if args.json::<bool>("replace")? || args.json_opt::<Vec<u64>>("mapping")?.is_some() {
        return Err(input(
            "replace and mapping apply to the first step. Omit step, or omit them",
        ));
    }
    let (mut source, asset, inherited) = given_source(args, tree, path, previous)?;
    let sample = args.part("part")?;
    check_sample(path, sample)?;
    let joint = args.str_opt("joint")?;
    if joint.is_some() && !source.owns_skin(false) {
        return Err(input(format!(
            "{path}:{name}: joint sets the skin, which this step does not write. Add joints and weights to source.writes, or omit joint"
        )));
    }
    source.select_joint(sample, joint, previous, false);
    let found = replay::rewind(tree, path, index, &mut Replayed::scratch())?;
    let mut mesh = source
        .merge(Some(&found), sample)
        .map_err(|why| input(format!("{path}:{name}: {why}")))?;
    source.bind(tree, &mut mesh)?;
    let mut step = new_step(tree, path, index, &source, sample, false)?;
    step.id = Some(name.to_owned());
    step.output = Some(Arc::new(mesh.bare()));
    let answering = inherited && previous.is_some_and(crate::recipe::pending::waiting);
    let unchanged = previous.is_some_and(|prev| prev.output.as_deref() == Some(&mesh.bare()));
    let mut report = Replayed::default();
    report.rebuilt.push(format!("{path}:{name}"));
    // Keep what the step found, in memory and as a checkpoint a reopened file can start from.
    let mut steps = found.recipe.clone();
    crate::recipe::edit::checkpoint(&mut steps, &found);
    step.before = Some(Arc::new(found.bare()));
    steps.push(Arc::new(step));
    mesh.recipe = steps;
    mesh.material.clone_from(&prior.material);
    mesh.layer = prior.layer;
    mesh.smooth_grazing = prior.smooth_grazing;
    let tail = prior.recipe[index + usize::from(existing.is_some())..].to_vec();
    let at = mesh.recipe.len() - 1;
    let value = insert_part(tree.clone(), path.clone(), mesh)?;
    let value = replay::run_from(value, path, at, &tail, &mut report)?;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    if let Some(asset) = asset {
        receipt = receipt.with("algorithm", upgraded(asset, previous));
    }
    report.annotate(&mut receipt);
    note_boundary(&value, path, at, &mut receipt);
    if answering && unchanged {
        receipt.warnings.push(format!(
            "{path}:{name}: accepted an unchanged sample. Check that it was computed from the current inputs"
        ));
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

pub fn run(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let prior = tree.parts.get(&path);
    if let Some(name) = args.str_opt("step")?
        && prior.is_none_or(|mesh| replay::find(mesh, path.as_str(), name).ok() != Some(0))
    {
        return install(args, tree, &path, name);
    }
    let replace: bool = args.json("replace")?;
    let ids: Option<Vec<u64>> = args.json_opt("mapping")?;
    let previous = previous_source(&path, prior, replace, ids.is_some())?;
    let (mut source, asset, inherited) = given_source(args, tree, &path, previous)?;
    let sample = args.part("part")?;
    check_sample(&path, sample)?;
    let mut mesh = sample.bare();
    let joint = args.str_opt("joint")?;
    let supplied_skin = mesh.weights.is_some() && joint.is_some();
    source.select_joint(&mesh, joint, previous, true);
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
    let mut step = new_step(tree, &path, 0, &source, sample, unverified)?;
    let mut report = Replayed::default();
    let refreshing = !replace && prior.is_some();
    // A sample from the current inputs: readers follow it, built-in followers by placement.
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
    let value = insert_part(work, path.clone(), mesh)?;
    // The rest of the part and its readers run in segment order.
    let value = if current {
        replay::follow(tree, value, &path, &tail, &mut report)?
    } else {
        replay::run_from(value, &path, 0, &tail, &mut report)?
    };
    let value = stages.replay(value, &mut report)?;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    if let Some(asset) = asset {
        receipt = receipt.with("algorithm", upgraded(asset, previous));
    }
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
    note_boundary(&value, &path, 0, &mut receipt);
    check_asset(&path, &value, &mut receipt);
    Ok(Out::edit(receipt.into_edit(value)))
}

/// Says so when Kata will not rerun the step at `index` itself, though the session may register its code.
fn note_boundary(tree: &PartTree, path: &SemanticPath, index: usize, receipt: &mut Receipt) {
    let Some(step) = tree.parts.get(path).and_then(|mesh| mesh.recipe.get(index)) else {
        return;
    };
    if crate::recipe::pending::asks(step)
        && (step.params["name"].is_string() || step.params["asset"].is_string())
        && let Some(why) = crate::recipe::pending::unsupported(tree, path, step)
    {
        receipt.warnings.push(format!(
            "{path}:{}: Kata will not rerun this step itself: {why}",
            step.name(index)
        ));
    }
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
