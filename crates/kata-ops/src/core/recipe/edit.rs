//! Edit layers: hand edits kept as offsets of stable points in their local frames, and frozen elements.
mod panel;

use std::collections::{BTreeSet, HashMap};
use std::sync::Arc;

use glam::DVec3;
use kata_lib::mesh::vertex_normals;
use kata_model::{Freeze, Mesh, PartTree, SemanticPath, Step};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::replay::{self, Ran};
use crate::{Error, input};

pub const EDIT: &str = "edit";
pub const BASE: &str = "base";

/// A frame's offsets agree with the recorded world offset to this relative tolerance when it has not turned.
const SAME_FRAME: f64 = 1e-9;

/// A removed support releases all its connections at once. A manual pause
/// can instead affect just one binding on one part.
#[derive(Serialize, Deserialize)]
#[serde(untagged)]
pub(crate) enum Release {
    Removed(SemanticPath),
    Paused { path: SemanticPath, op: String, id: String },
}

/// The edited points, one row each, as a step keeps them.
#[derive(Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    order: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    released: Option<Release>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    identity: Option<Identity>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    constraints: Option<kata_lib::subd::Constraints>,
    #[serde(default, skip_serializing_if = "Value::is_null")]
    transfer: Value,
    ids: Vec<u64>,
    /// Offsets in each point's frame: tangent, bitangent, normal.
    local: Vec<[f64; 3]>,
    /// Offsets in model axes, exact for an unchanged input.
    world: Vec<[f64; 3]>,
    /// Where each point was when it was edited.
    at: Vec<[f32; 3]>,
    /// The polygon each point is a corner of, the triangle of it and the point's barycentric weights there.
    faces: Vec<u64>,
    triangles: Vec<u32>,
    barycentric: Vec<[f32; 3]>,
}

// Default IDs are row numbers. Their domain is the topology that was edited,
// even after several unsuccessful replays have replaced the last input.
#[derive(Serialize, Deserialize)]
struct Identity {
    topology: u64,
    points: bool,
    faces: bool,
}

impl Identity {
    fn of(mesh: &Mesh) -> Self {
        Self {
            topology: super::fields::topology(mesh),
            points: mesh.point_ids.is_some(),
            faces: mesh.face_ids.is_some(),
        }
    }
    fn same(&self, mesh: &Mesh) -> bool {
        self.topology == super::fields::topology(mesh)
    }
    fn matching(&self, mesh: &Mesh) -> (bool, bool) {
        let same = self.same(mesh);
        (
            same || (self.points && mesh.point_ids.is_some()),
            same || (self.faces && mesh.face_ids.is_some()),
        )
    }
}

fn topology_scoped(step: &Step) -> bool {
    replay::available(step).is_some_and(|op| op.row_ids == replay::RowIds::Topology)
}

fn topology_source(steps: &[Arc<Step>]) -> Option<&Step> {
    steps.first().map(Arc::as_ref).filter(|step| topology_scoped(step))
}

// In memory the edit keeps its input. After loading an older file, rewind
// starts the generator on the saved part, whose topology still includes the edit.
pub(super) fn remember_identity(step: &mut Step, state: &Mesh) {
    if step.op == EDIT
        && step.stash.get("identity").is_none()
        && let Some(source) = topology_source(&state.recipe)
        && let Some(before) = step.before.as_ref().or(source.before.as_ref())
    {
        step.stash["identity"] = json!(Identity::of(before));
    }
}

type Frame = [DVec3; 3];

impl Layer {
    fn offset(&self, index: usize, frame: &Frame) -> DVec3 {
        let world = DVec3::from_array(self.world[index]);
        // A neighbouring point can resume independently and turn this
        // triangle. A paused point keeps its offset in model axes.
        if matches!(self.released, Some(Release::Paused { .. })) {
            return world;
        }
        let turned = rotate(frame, self.local[index]);
        if (turned - world).length() <= SAME_FRAME * world.length() {
            world
        } else {
            turned
        }
    }
}

fn dvec(p: [f32; 3]) -> DVec3 {
    DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
}

fn frame(normal: DVec3, toward: DVec3) -> Frame {
    let n = normal.normalize_or(DVec3::Z);
    let t = (toward - n * toward.dot(n)).normalize_or(n.any_orthonormal_vector());
    [t, n.cross(t), n]
}

/// Orient the area-weighted normal by material direction on a chart, otherwise by the lowest-ID neighbor.
fn frames(mesh: &Mesh, steps: &[Arc<Step>]) -> Result<HashMap<u64, Frame>, Error> {
    let chart = super::stations::source(steps).is_some();
    let keys = mesh.point_keys();
    let mut normals: HashMap<u64, DVec3> = HashMap::new();
    let mut nearest: HashMap<u64, (u64, DVec3)> = HashMap::new();
    for triangle in mesh.indices.iter() {
        let p = triangle.map(|v| dvec(mesh.positions[v as usize]));
        let area = (p[1] - p[0]).cross(p[2] - p[0]);
        for corner in 0..3 {
            let (here, next) = (
                keys[triangle[corner] as usize],
                keys[triangle[(corner + 1) % 3] as usize],
            );
            *normals.entry(here).or_default() += area;
            for (a, b, edge) in [
                (here, next, p[(corner + 1) % 3] - p[corner]),
                (next, here, p[corner] - p[(corner + 1) % 3]),
            ] {
                // On a sheet, adjacent columns point along increasing material u at any density.
                let (b, edge) = if chart {
                    let i = triangle[corner];
                    let j = triangle[(corner + 1) % 3];
                    let forward = (i < j) == (a == here);
                    (u64::from(i.abs_diff(j)), if forward { edge } else { -edge })
                } else {
                    (b, edge)
                };
                let best = nearest.entry(a).or_insert((b, edge));
                if b < best.0 {
                    *best = (b, edge);
                }
            }
        }
    }
    let mut frames: HashMap<_, _> = normals
        .into_iter()
        .map(|(id, normal)| (id, frame(normal, nearest.get(&id).map_or(DVec3::X, |n| n.1))))
        .collect();
    // Mesh adjacency changes when resampling. The directed curve gives the same material axes across densities.
    for step in steps.iter().filter(|s| s.op == crate::core::structure::BIND) {
        let binding = crate::core::structure::Binding::read(step)?;
        let guide = binding.guide()?;
        let path = guide.curve.path().map_err(input)?;
        for (id, t) in guide.chain {
            if let Some(axes) = frames.get_mut(&id) {
                let normal = guide.plane.map_or(axes[2], |p| p.normal.into());
                *axes = frame(normal, path.direction(t));
            }
        }
    }
    Ok(frames)
}

fn rotate(frame: &Frame, local: [f64; 3]) -> DVec3 {
    frame[0] * local[0] + frame[1] * local[1] + frame[2] * local[2]
}

pub(crate) fn rows_by_id(mesh: &Mesh) -> HashMap<u64, Vec<usize>> {
    let mut rows: HashMap<u64, Vec<usize>> = HashMap::new();
    for (row, &id) in mesh.point_keys().iter().enumerate() {
        rows.entry(id).or_default().push(row);
    }
    rows
}

/// The polygon, triangle and corner each row lies at first, by polygon ID.
fn anchors(mesh: &Mesh) -> HashMap<usize, (u64, u32, usize)> {
    let faces = mesh.face_keys();
    let mut found = HashMap::new();
    for (polygon, shape) in mesh.polygons().iter().enumerate() {
        for (k, triangle) in shape.triangles.clone().enumerate() {
            for (corner, &row) in mesh.indices[triangle].iter().enumerate() {
                let anchor = (
                    faces[polygon],
                    u32::try_from(k).expect("triangle counts fit u32"),
                    corner,
                );
                found
                    .entry(row as usize)
                    .and_modify(|old: &mut (u64, u32, usize)| *old = (*old).min(anchor))
                    .or_insert(anchor);
            }
        }
    }
    found
}

/// The layer that moves `before` to `after`, or None when copies of one point moved apart.
pub(crate) fn layer_stash(before: &Mesh, after: &Mesh, steps: &[Arc<Step>]) -> Option<Value> {
    let frames = frames(before, steps).ok()?;
    let anchors = anchors(before);
    let mut layer = Layer::default();
    if topology_source(steps).is_some() {
        layer.identity = Some(Identity::of(before));
    }
    let mut ids = rows_by_id(before).into_iter().collect::<Vec<_>>();
    ids.sort_unstable();
    for (id, rows) in ids {
        let offset = |row: usize| dvec(after.positions[row]) - dvec(before.positions[row]);
        let world = offset(rows[0]);
        if rows.iter().any(|&row| offset(row) != world) {
            return None;
        }
        if world == DVec3::ZERO {
            continue;
        }
        let frame = frames.get(&id).copied().unwrap_or([DVec3::X, DVec3::Y, DVec3::Z]);
        let (face, triangle, corner) = anchors.get(&rows[0]).copied().unwrap_or((0, 0, 0));
        let mut weights = [0.0; 3];
        weights[corner] = 1.0;
        layer.ids.push(id);
        layer
            .local
            .push([world.dot(frame[0]), world.dot(frame[1]), world.dot(frame[2])]);
        layer.world.push(world.to_array());
        layer.at.push(before.positions[rows[0]]);
        layer.faces.push(face);
        layer.triangles.push(triangle);
        layer.barycentric.push(weights);
    }
    if let Some(source) = super::stations::source(steps) {
        layer.transfer = super::stations::basis(source, &layer.ids);
    }
    Some(serde_json::to_value(layer).expect("layers serialize"))
}

fn fresh_id(steps: &[Arc<Step>], op: &str) -> String {
    let taken: BTreeSet<String> = steps.iter().enumerate().map(|(i, s)| s.name(i)).collect();
    (steps.len()..=steps.len() + taken.len())
        .map(|n| format!("{op}#{n}"))
        .find(|name| !taken.contains(name))
        .expect("a free name")
}

/// Keeps the part as `before` at the top of its steps when nothing below could make it again.
pub fn checkpoint(steps: &mut Vec<Arc<Step>>, before: &Mesh) {
    if replay::restart(steps, false).is_ok() {
        return;
    }
    if let Some(top) = steps.last_mut() {
        Arc::make_mut(top).output = Some(Arc::new(before.bare()));
    } else {
        let mut base = Step::new(BASE, json!({}));
        base.id = Some(BASE.to_owned());
        base.output = Some(Arc::new(before.bare()));
        steps.push(Arc::new(base));
    }
}

/// A removed step can leave the next numeric name in use. A result handed in through `with_part` is named as
/// main names it (`agent#N`), so it keeps that name when a link turns it into main's frozen agent step.
pub(crate) fn push(steps: &mut Vec<Arc<Step>>, mut step: Step, before: Mesh) {
    let op = if handed_columns(&step).is_some() {
        super::AGENT
    } else {
        step.op.as_str()
    };
    step.id = Some(fresh_id(steps, op));
    step.before = Some(Arc::new(before));
    steps.push(Arc::new(step));
}

/// A result handed in through `with_part` that #74 records as a freeform step: its columns, if it is one.
fn handed_columns(step: &Step) -> Option<&Value> {
    (step.op == super::FREEFORM
        && step.params["name"].is_null()
        && step.params["asset"].is_null()
        && step.stash["handed"].is_array())
    .then(|| &step.stash["handed"])
}

/// Whether a result handed in through `with_part` is still exactly what main would keep frozen: as recorded,
/// with no request, no reason, no sample of its own and no changed parameters.
fn clean(step: &Step) -> bool {
    step.params == json!({"reads": [], "params": {}, "joint": null})
        && step.stash.as_object().is_some_and(|stash| stash.len() == 1)
        && step.sample.is_none()
        && step.freeze.is_off()
        && step.output.is_some()
}

/// Turns each result handed in through `with_part` into main's frozen agent step holding the same output, under
/// the same name, so whatever reads it by name still finds it.
///
/// A hand-in that waits, keeps a sample or was revised is not converted: the name of the first is returned,
/// and nothing changes, so the caller can refuse rather than lose it.
pub fn as_main_agent(recipe: &mut [Arc<Step>]) -> Result<(), String> {
    if let Some((i, step)) = recipe
        .iter()
        .enumerate()
        .find(|(_, s)| handed_columns(s).is_some() && !clean(s))
    {
        return Err(step.name(i));
    }
    for step in recipe.iter_mut() {
        let Some(columns) = handed_columns(step).cloned() else {
            continue;
        };
        let old = step.clone();
        *step = Arc::new(Step {
            id: old.id.clone(),
            output: old.output.clone(),
            before: old.before.clone(),
            freeze: Freeze::Whole(true),
            ..Step::new(super::AGENT, json!({"changed": columns}))
        });
    }
    Ok(())
}

#[must_use]
pub fn kept_reason(step: &Step) -> String {
    step.params.get("changed").map_or_else(
        || replay::KEPT.to_owned(),
        |fields| format!("{}. Reapply these fields: {fields}", replay::KEPT),
    )
}

/// Separate point displacements from local columns even when supplied in one replacement.
pub fn record(old: &Mesh, mesh: &mut Mesh, changed: &[&str]) {
    let (fields, geometry): (Vec<_>, Vec<_>) = changed.iter().copied().partition(|key| {
        matches!(
            *key,
            "attributes" | "regions" | "landmarks" | "uvs" | "morphs" | "weights" | "joints"
        )
    });
    if !fields.is_empty() && geometry.iter().all(|key| matches!(*key, "positions" | "normals")) {
        let mut base = old.clone();
        base.positions.clone_from(&mesh.positions);
        base.normals.clone_from(&mesh.normals);
        if !geometry.is_empty() {
            record(old, &mut base, &geometry);
        }
        let mut steps = base.recipe.clone();
        checkpoint(&mut steps, &base);
        push(&mut steps, super::fields::record(&base, mesh, &fields), base.bare());
        mesh.recipe = steps;
        return;
    }
    let mut steps = old.recipe.clone();
    let recompute = changed.contains(&"normals");
    let points = changed.iter().all(|name| matches!(*name, "positions" | "normals"))
        && (!recompute || mesh.normals == Some(vertex_normals(&mesh.positions, &mesh.indices)));
    let before = if points
        && let Some(top) = old.top().filter(|step| {
            step.op == EDIT && step.freeze.is_off() && step.order.is_none() && step.stash.get("order").is_none()
        })
        && let Some(under) = &top.before
        && top.stash.get("identity").map_or_else(
            || top.stash.get("transfer").is_none(),
            |basis| basis["topology"] == super::fields::topology(old),
        ) {
        steps.pop();
        under.as_ref().clone()
    } else {
        old.bare()
    };
    let layer = points.then(|| layer_stash(&before, mesh, &steps)).flatten();
    checkpoint(&mut steps, &before);
    let step = layer.map_or_else(
        || super::inputs::handed(&before, mesh, changed),
        |stash| Step {
            stash,
            ..Step::new(EDIT, json!({"normals": if recompute { "recompute" } else { "kept" }}))
        },
    );
    push(&mut steps, step, before);
    mesh.recipe = steps;
}

/// Applies an edit layer to the part the tree holds: by point ID in its frame, else carried to its polygon,
/// else kept as an orphan and reported.
pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let mut mesh = tree.parts[path].clone();
    let layer = Layer::deserialize(&step.stash).map_err(input)?;
    let rows = rows_by_id(&mesh);
    let frames = frames(&mesh, if step.op == EDIT { &mesh.recipe } else { &[] })?;
    let edited: BTreeSet<u64> = layer.ids.iter().copied().collect();
    let (points_match, faces_match) = layer
        .identity
        .as_ref()
        .map_or((true, true), |basis| basis.matching(&mesh));
    let faces: HashMap<u64, usize> = mesh.face_keys().iter().enumerate().map(|(i, &id)| (id, i)).collect();
    let polygons = mesh.polygons();
    let keys = mesh.point_keys().into_owned();
    let mut positions = mesh.positions.to_vec();
    let (mut applied, mut transported, mut orphans) = (HashMap::new(), Vec::new(), Vec::new());
    let mut moved = Vec::new();
    for (i, &id) in layer.ids.iter().enumerate() {
        if points_match && rows.contains_key(&id) {
            let frame = frames.get(&id).copied().unwrap_or([DVec3::X, DVec3::Y, DVec3::Z]);
            applied.insert(id, layer.offset(i, &frame));
            continue;
        }
        let corners = faces
            .get(&layer.faces[i])
            .filter(|_| faces_match)
            .and_then(|&polygon| polygons[polygon].triangles.clone().nth(layer.triangles[i] as usize))
            .map(|triangle| mesh.indices[triangle]);
        let Some(corners) = corners else {
            let reason = if points_match && faces_match {
                "point and polygon gone"
            } else {
                "topology changed without stable IDs. Supply point_ids and face_ids or restore the old topology"
            };
            orphans.push(json!({"id": id, "at": layer.at[i], "world": layer.world[i], "reason": reason}));
            continue;
        };
        let p = corners.map(|v| dvec(mesh.positions[v as usize]));
        let normal = (p[1] - p[0]).cross(p[2] - p[0]);
        let offset = rotate(&frame(normal, p[1] - p[0]), layer.local[i]);
        let mut to = Vec::new();
        for (&corner, &weight) in corners.iter().zip(&layer.barycentric[i]) {
            let target = keys[corner as usize];
            if weight == 0.0 || edited.contains(&target) {
                continue;
            }
            moved.push((target, offset * f64::from(weight)));
            to.push(target);
        }
        transported.push(json!({"id": id, "to": to}));
    }
    let sampled = super::stations::source(&mesh.recipe).is_some();
    let mut notes = json!({"applied": applied.len(), "transported": transported, "orphans": orphans});
    if let Some(resolution) = layer.transfer.get("panel_resolution") {
        let (inferred, missed) = panel::interpolate(&mesh, resolution, &applied, &rows)?;
        let direct = applied.len();
        for (id, offset) in inferred.into_iter().filter(|(id, _)| rows.contains_key(id)) {
            applied.entry(id).or_insert(offset);
        }
        notes["interpolation"] = json!({"method":"bilinear", "count":applied.len() - direct});
        if missed {
            notes["unfilled"] = json!(
                "Some points between edited ones stayed in place. The part no longer has the sheet samples around them. Repeat the stroke at this density, or keep the point IDs and separate borders that sheets gives"
            );
        }
    } else if sampled
        && let Some(identity) = &layer.identity
        && !identity.same(&mesh)
    {
        notes["unfilled"] = json!(
            "Points added between edited ones stayed in place. This stroke was saved without the density of its sheet. Repeat it at this density"
        );
    }
    for (id, offset) in applied.into_iter().chain(moved) {
        for &row in &rows[&id] {
            positions[row] = (dvec(positions[row]) + offset).as_vec3().to_array();
        }
    }
    if let Some(transfer) = super::stations::transfer(step, sampled) {
        notes["transfer"] = transfer;
    }
    if let Some((vertex, offset)) = positions
        .iter()
        .zip(mesh.positions.iter())
        .enumerate()
        .map(|(i, (&new, &old))| (i, dvec(new) - dvec(old)))
        .filter(|(_, d)| *d != DVec3::ZERO)
        .max_by(|a, b| a.1.length_squared().total_cmp(&b.1.length_squared()))
    {
        let delta = offset * f64::from(kata_model::MM_PER_M);
        notes["largest_move"] =
            json!({"vertex":vertex,"point_id":keys[vertex],"delta_mm":delta.to_array(),"length_mm":delta.length()});
    }
    mesh.positions = positions.into();
    if step.params["normals"] == "recompute" {
        mesh.normals = Some(vertex_normals(&mesh.positions, &mesh.indices));
    }
    Ok(Ran {
        mesh,
        notes,
        params: None,
    })
}

pub(crate) fn frozen_ids(output: &Mesh, freeze: &Freeze) -> Result<BTreeSet<u64>, Error> {
    Ok(match freeze {
        Freeze::Ids { ids } => ids.iter().copied().collect(),
        Freeze::Region { region } => {
            let faces = output
                .regions
                .get(region)
                .ok_or_else(|| input(format!("no region {region} to freeze")))?;
            let keys = output.point_keys();
            output.face_vertices(faces).iter().map(|&v| keys[v as usize]).collect()
        }
        Freeze::Whole(_) => BTreeSet::new(),
    })
}

/// What a partly frozen step keeps.
#[derive(Default)]
pub struct Frozen {
    pub ids: BTreeSet<u64>,
    /// Refuse to run once any of the points is gone.
    pub all: bool,
    /// Pairs of points that should meet, measured with the border of the frozen ones.
    pub joins: Vec<[u64; 2]>,
}

pub fn frozen(output: &Mesh, step: &Step) -> Result<Frozen, Error> {
    let frozen = Frozen {
        ids: frozen_ids(output, &step.freeze)?,
        ..Frozen::default()
    };
    match replay::of(&step.op).and_then(|replay| replay.freezes) {
        Some(extend) => extend(step, frozen),
        None => Ok(frozen),
    }
}

pub fn selection(output: &Mesh, step: &Step) -> Result<BTreeSet<u64>, Error> {
    frozen(output, step).map(|frozen| frozen.ids)
}

/// Puts frozen points back where `output` has them; returns how many and the largest jump at their border.
pub fn hold(mesh: &mut Mesh, output: &Mesh, frozen: &BTreeSet<u64>, step: &Step) -> Result<Value, Error> {
    if !frozen.is_empty() && topology_scoped(step) && !Identity::of(output).matching(mesh).0 {
        return Err(input(
            "cannot match frozen points across a topology change without stable point IDs. \
             Keep the original sampling or revise with freeze=False and select the points again",
        ));
    }
    let kept = rows_by_id(output);
    let rows = rows_by_id(mesh);
    let mut positions = mesh.positions.to_vec();
    let mut normals = mesh.normals.as_deref().map(<[_]>::to_vec);
    let mut held = 0;
    let mut pairs = Vec::new();
    for id in frozen {
        let (Some(from), Some(to)) = (kept.get(id), rows.get(id)) else {
            continue;
        };
        for &row in to {
            positions[row] = output.positions[from[0]];
            if let (Some(normals), Some(source)) = (&mut normals, &output.normals) {
                normals[row] = source[from[0]];
            }
            pairs.push((row, from[0]));
        }
        held += 1;
    }
    kata_anatomy::objects::hold_rest(mesh, output, &pairs);
    let keys = mesh.point_keys().into_owned();
    let mut seam = 0.0_f32;
    for triangle in mesh.indices.iter() {
        let ids = triangle.map(|v| keys[v as usize]);
        if !ids.iter().any(|id| frozen.contains(id)) {
            continue;
        }
        for (&v, id) in triangle.iter().zip(ids) {
            if let (false, Some(from)) = (frozen.contains(&id), kept.get(&id)) {
                let jump = glam::Vec3::from(positions[v as usize]) - glam::Vec3::from(output.positions[from[0]]);
                seam = seam.max(jump.length());
            }
        }
    }
    mesh.positions = positions.into();
    mesh.normals = normals.map(Into::into);
    Ok(json!({"requested": frozen.len(), "held": held, "seam_m": seam}))
}
