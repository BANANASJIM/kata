//! A proposal touches recipe metadata only. No rewind, generator replay, or geometric diff.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use kata_lib::subd::patch::{Patch, lining, station};
use kata_model::{Freeze, PartTree, SemanticPath, Step};
use serde::Serialize;
use serde_json::{Value, json};

use crate::core::{patch, structure, subdivision};
use crate::recipe::{edit, fields, replay, stations};
use crate::{Edit, Error, Receipt, input, parse, part, typed};

#[derive(Default, Serialize)]
struct Impact {
    requests: Vec<Value>,
    would_rebuild: Vec<String>,
    kept: Vec<String>,
    masked: BTreeMap<String, Vec<String>>,
    conflicts: Vec<String>,
    #[serde(skip)]
    blocked: BTreeMap<String, String>,
    invalidated: BTreeMap<String, Vec<u64>>,
    transfers: BTreeMap<String, Value>,
    unknown_edits: BTreeMap<String, Vec<u64>>,
    unchecked_freezes: Vec<String>,
    edits: BTreeMap<String, usize>,
    recheck: Vec<String>,
    patches: BTreeMap<String, Value>,
    coarse: BTreeMap<String, Value>,
    /// The revision changes something, so the caller's samples it reaches may be out of date.
    #[serde(skip)]
    changes: bool,
    /// Parts whose output the revision changes, from which step on. A caller's sample keeps its output.
    #[serde(skip)]
    moved: BTreeMap<SemanticPath, usize>,
}

#[derive(Default)]
struct Grid {
    charts: Option<Vec<kata_lib::panels::station::Grid>>,
    axes: Option<(Vec<f64>, Vec<f64>)>,
    shell: bool,
    keys: Option<BTreeSet<u64>>,
}

impl Grid {
    fn points(&mut self) -> Option<&BTreeSet<u64>> {
        let (u, v) = self.axes.as_ref()?;
        Some(self.keys.get_or_insert_with(|| {
            let mut ids = BTreeSet::new();
            for &y in v {
                for &x in u {
                    let id = station(x, y);
                    ids.insert(id);
                    if self.shell {
                        ids.insert(lining(id));
                    }
                }
            }
            ids
        }))
    }
}

impl Impact {
    fn patch(&mut self, key: &str, design: Patch, stride: Option<usize>) -> Grid {
        let mut grid = Grid::default();
        if let Err(error) = design.validate() {
            self.conflicts.push(format!("{key}: {error}"));
            return grid;
        }
        self.patches
            .insert(key.into(), json!({"shape":[design.rows.len(),design.columns.len()]}));
        grid.axes = Some((design.columns.clone(), design.rows.clone()));
        if let Some(stride) = stride {
            let coarse = design.coarse(stride).unwrap_or_else(|e| json!({"unavailable":e}));
            self.coarse.insert(key.into(), coarse);
        }
        grid
    }

    fn check(
        &mut self,
        key: &str,
        step: &Step,
        grid: &mut Grid,
        previous: Option<&kata_model::Mesh>,
    ) -> Result<(), Error> {
        if matches!(step.op.as_str(), edit::EDIT | subdivision::ADAPT) {
            let ids: Vec<u64> = typed("edit ids", &step.stash["ids"])?;
            self.edits.insert(key.into(), ids.len());
            if let Some(transfer) = stations::transfer(step, grid.charts.is_some()) {
                self.transfers.insert(key.into(), transfer);
            }
            let charts;
            let keys = if let Some(grids) = &grid.charts {
                charts = stations::survivors(grids, step)?;
                charts.as_ref()
            } else {
                grid.points()
            };
            if let Some(keys) = keys {
                // Each generated quad ID hashes its corner IDs. A missing point also loses its old quad.
                let gone: Vec<_> = ids.into_iter().filter(|id| !keys.contains(id)).collect();
                if !gone.is_empty() {
                    self.invalidated.insert(key.into(), gone);
                }
            } else if !ids.is_empty() {
                self.unknown_edits.insert(key.into(), ids);
            }
        }
        if !step.freeze.is_off() {
            let held = match (&step.freeze, step.output.as_deref().or(previous)) {
                (Freeze::Ids { ids }, _) => ids.iter().copied().collect(),
                (_, Some(out)) => match edit::selection(out, step) {
                    Ok(ids) => ids,
                    Err(e) => {
                        self.conflicts.push(format!("{key}: {e}"));
                        return Ok(());
                    }
                },
                _ => {
                    self.unchecked_freezes.push(key.into());
                    return Ok(());
                }
            };
            let samples;
            let keys = if let Some(charts) = &grid.charts {
                samples = charts
                    .iter()
                    .flat_map(kata_lib::panels::station::Grid::samples)
                    .map(|s| s.id())
                    .collect();
                Some(&samples)
            } else {
                grid.points()
            };
            if let Some(keys) = keys {
                for id in held.difference(keys) {
                    self.conflicts.push(format!("{key}: missing frozen point {id}"));
                }
            } else {
                self.unchecked_freezes.push(key.into());
            }
        }
        Ok(())
    }

    fn binding(&mut self, key: &str, step: &Step, grid: &mut Grid) {
        let check = structure::Binding::inputs(step).and_then(|(source, rules)| {
            rules.curve.path().map_err(input)?;
            if let Some(keys) = grid.points() {
                for id in source.ids.iter().filter(|id| !keys.contains(id)) {
                    self.conflicts.push(format!("{key}: missing bound point {id}"));
                }
            }
            Ok(())
        });
        if let Err(e) = check {
            self.conflicts.push(format!("{key}: {e}"));
        }
    }

    fn block(&mut self, key: &str, reason: String) {
        self.conflicts.push(format!("{key}: {reason}"));
        self.blocked.insert(key.into(), reason);
    }

    fn runs(&mut self, key: &str, step: &Step, begin: usize) -> bool {
        let kept = step.freeze == Freeze::Whole(true) || replay::passes(step);
        if (kept || !step.freeze.is_off()) && begin < self.would_rebuild.len() {
            self.masked.insert(key.into(), self.would_rebuild[begin..].to_vec());
        }
        if kept {
            self.kept.push(key.into());
        }
        let available = replay::available(step).is_some();
        if !(available || kept && step.op == edit::BASE) {
            self.block(key, replay::reason(step));
        }
        !kept && available
    }

    /// Decides a caller's step with the rule a replay uses, counting parts this revision moves as changed.
    fn settle(&mut self, tree: &mut PartTree, path: &SemanticPath, start: usize) -> Result<(), Error> {
        if crate::recipe::pending::asks(&tree.parts[path].recipe[start]) {
            crate::recipe::pending::check(tree, path, start, &crate::recipe::stale::Stale::new(self.moved.clone()))?;
        }
        let changed = self.moved.keys().cloned().collect();
        if let Some(from) = crate::recipe::pending::moves(tree, path, start, &changed) {
            self.moved.insert(path.clone(), from);
        }
        // A caller's step later in this part finds what the replayed steps before it make.
        for index in start + 1..tree.parts[path].recipe.len() {
            if crate::recipe::pending::asks(&tree.parts[path].recipe[index]) {
                crate::recipe::pending::check(
                    tree,
                    path,
                    index,
                    &crate::recipe::stale::Stale::new(self.moved.clone()),
                )?;
            }
        }
        Ok(())
    }

    fn visit(
        &mut self,
        tree: &mut PartTree,
        path: &SemanticPath,
        start: usize,
        stride: Option<usize>,
    ) -> Result<(), Error> {
        let mut grid = Grid::default();
        let begin = self.would_rebuild.len();
        if let Some(reason) = crate::core::connections::freeform_conflict(tree.parts[path].recipe.iter()) {
            self.block(
                &format!("{path}:{}", tree.parts[path].recipe[start].name(start)),
                reason.into(),
            );
            return Ok(());
        }
        if self.changes {
            self.settle(tree, path, start)?;
        }
        let mesh = &tree.parts[path];
        if let Err(reason) = replay::origin(mesh, start) {
            self.block(&format!("{path}:{}", mesh.recipe[start].name(start)), reason);
            return Ok(());
        }
        for (index, step) in mesh.recipe.iter().enumerate() {
            if subdivision::has_constraints(step) {
                self.recheck.push(format!("{path}:{}", step.name(index)));
            }
            if index < start {
                continue;
            }
            let key = format!("{path}:{}", step.name(index));
            if !self.runs(&key, step, begin) {
                grid = Grid::default();
                continue;
            }
            for read in replay::reads(step) {
                if !tree.parts.contains_key(&read) {
                    self.conflicts.push(format!("{key}: missing input {read}"));
                }
            }
            if step.params["patch"]["curves"].is_object() {
                grid = match patch::design(tree, path, &step.op, &step.params["patch"]) {
                    Ok(design) => self.patch(&key, design, stride),
                    Err(e) => {
                        self.conflicts.push(format!("{key}: {e}"));
                        Grid::default()
                    }
                };
            } else {
                match step.op.as_str() {
                    patch::OFFSET | patch::SHELL => {
                        if let Err(e) = patch::offset(step) {
                            self.conflicts.push(format!("{key}: {e}"));
                        }
                        if step.op == patch::SHELL {
                            if grid.shell {
                                grid = Grid::default();
                            }
                            grid.shell = true;
                            grid.keys = None;
                        }
                    }
                    edit::EDIT | subdivision::ADAPT | subdivision::FAIR => {}
                    fields::FIELDS | crate::recipe::DEFORM | crate::recipe::JOINT_POSE => {
                        self.recheck.push(key.clone());
                    }
                    structure::BIND => {
                        self.binding(&key, step, &mut grid);
                        grid = Grid::default();
                    }
                    _ => {
                        grid = Grid::default();
                        // The next sample can have any density.
                        if !crate::recipe::pending::waiting(step) {
                            match stations::grids(step) {
                                Ok(charts) => grid.charts = charts,
                                Err(e) => self.conflicts.push(format!("{key}: {e}")),
                            }
                        }
                    }
                }
            }
            let previous = mesh.recipe.get(index + 1).map_or(Some(mesh), |s| s.before.as_deref());
            self.check(&key, step, &mut grid, previous)?;
            self.would_rebuild.push(key);
        }
        Ok(())
    }
}

impl Impact {
    fn annotate(self, receipt: &mut Receipt, path: &str, coarse: bool) {
        for label in &self.recheck {
            receipt.readings.check(
                label,
                crate::receipt::Status::Unknown,
                Value::Null,
                Value::Null,
                "pending",
            );
        }
        if !self.conflicts.is_empty() {
            super::inspect(receipt, path);
        }
        receipt.warnings = self.conflicts;
        for (step, transfer) in &self.transfers {
            if let Some(how) = transfer["recovery"].as_str() {
                receipt.warnings.push(format!("{step}: check dry_run='exact'. {how}"));
            }
        }
        for key in self
            .unknown_edits
            .keys()
            .filter(|key| self.transfers.contains_key(*key))
        {
            receipt.warnings.push(format!(
                "{key}: material stations unresolved until the generator runs. dry_run='exact' or the next freeform sample reports orphans"
            ));
        }
        for (step, ids) in &self.invalidated {
            receipt.warnings.push(format!(
                "{step}: {} edits would be orphaned. Restore their samples or inspect dry_run='exact'",
                ids.len()
            ));
        }
        if coarse && self.coarse.is_empty() {
            receipt.warnings.push("no curve-built patch to preview".into());
        }
        receipt.scope.blocked = self.blocked;
        receipt.scope.rebuilt = self.would_rebuild;
        receipt.scope.kept = self.kept;
        receipt.scope.masked = self.masked;
        receipt.scope.unknown_edits = self.unknown_edits;
        receipt.scope.invalidated = self.invalidated;
    }
}

pub(super) fn preview(
    tree: &PartTree,
    path: &str,
    name: &str,
    changes: &Value,
    freeze: Option<Freeze>,
    stride: Option<usize>,
) -> Result<Edit, Error> {
    if stride.is_some_and(|s| s < 2) {
        return Err(input("coarse stride must be at least two"));
    }
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    let index = replay::find(mesh, path, name)?;
    let old = &mesh.recipe[index];
    let next = super::revision(path, name, changes, freeze.as_ref(), "exact");
    let mode = stride.map_or(Value::Bool(true), |n| json!({"stride":n}));
    let repeat = super::revision(path, name, changes, freeze.as_ref(), mode);
    let proposed = replay::prepare(old, changes, freeze).map_err(|e| input(format!("{path}:{name}: {e}")))?;
    let reads = replay::reads(&proposed);
    let mut impact = Impact {
        changes: old.params != proposed.params || old.freeze != proposed.freeze,
        ..Impact::default()
    };
    if old.op == edit::BASE && old.params != proposed.params {
        impact.block(
            &format!("{path}:{name}"),
            format!("cannot run again. {}", replay::reason(old)),
        );
    }
    let group = replay::membership(tree, &key, old, &proposed)?;
    if let Some(warnings) = group.as_ref().and_then(|group| group.notes["warnings"].as_array()) {
        impact
            .conflicts
            .extend(warnings.iter().filter_map(Value::as_str).map(str::to_owned));
    }
    let mut draft = tree.clone();
    draft.parts.get_mut(&key).expect("part").recipe[index] = Arc::new(proposed);
    if !group.as_ref().is_some_and(|g| g.unchanged.contains(&key)) {
        impact.visit(&mut draft, &key, index, stride)?;
    }
    let downstream = replay::schedule(&draft, replay::Changed::from([(key.clone(), index)]), group.as_ref())?;
    for (reader, first) in downstream {
        if reads.contains(&reader) {
            impact
                .conflicts
                .push(format!("{path} and {reader} form a dependency cycle"));
        }
        impact.visit(&mut draft, &reader, first, stride)?;
    }
    impact.requests = crate::recipe::pending::requests(&draft, &crate::recipe::pending::paths(&draft));
    let proposed = &draft.parts[&key].recipe[index];
    let mut receipt = Receipt {
        op: super::REVISE.name,
        mode: if stride.is_some() {
            crate::receipt::Mode::Coarse
        } else {
            crate::receipt::Mode::Plan
        },
        next,
        repeat,
        ..Receipt::default()
    }
    .with("step", name)
    .with("dry_run", true)
    .with("changes", changes)
    .with("stride", stride)
    .with("freeze", &proposed.freeze)
    .with("reads", json!({"before":replay::reads(old),"after":reads}))
    .with("requests", &impact.requests)
    .with("impact", &impact)
    .with("evaluation", if stride.is_some() { "coarse_patches" } else { "plan" })
    .with("constraints", Value::Null)
    .with("orphans", Value::Null);
    if replay::available(old).is_none() {
        super::inspect(&mut receipt, path);
    }
    impact.annotate(&mut receipt, path, stride.is_some());
    super::describe(&mut receipt, path, name, changes, None);
    Ok(receipt.into_edit(tree.clone()))
}
