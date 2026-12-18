//! A bound layer is ordinary geometry. Compile its anchors to skin and morph targets.
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use glam::Vec3;
use kata_kernel::{
    field::morph_target,
    spec::{landmarks, point},
    weights,
};
use kata_lib::mesh::vertex_normals;
use kata_model::{Anchor, DROPPED_WEIGHT, Mesh, MorphBind, PartTree, SemanticPath, Step};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use super::replay::{Ran, Replay, Seams};
use super::{attached, generation_receipt};
use crate::geometry::{closest_points, strip};
use crate::{Edit, Error, input, parse, part};

type Rows = Vec<[f32; 3]>;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Row {
    curve: String,
    offsets: Rows,
    v: f32,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Seam {
    id: SemanticPath,
    at: kata_lib::strip::Profile,
    origin: Option<[f32; 3]>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Layer {
    #[serde(skip_serializing_if = "Option::is_none")]
    seam: Option<Seam>,
    #[serde(skip_serializing_if = "Option::is_none")]
    seat: Option<super::seat::Seat>,
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    keep_skin: bool,
    driver: SemanticPath,
    #[serde(default)]
    rows: Vec<Row>,
    region: Option<String>,
    #[serde(default)]
    anchors: Vec<Anchor>,
    #[serde(default)]
    offsets: Rows,
    morphs: Option<Vec<String>>,
    #[serde(default)]
    responses: BTreeMap<String, Rows>,
}

fn expanded(values: &Rows, count: usize) -> Result<Rows, Error> {
    match values.as_slice() {
        [one] => Ok(vec![*one; count]),
        all if all.len() == count => Ok(values.clone()),
        _ => Err(input(format!("expected one or {count} vectors, got {}", values.len()))),
    }
}

fn strip_on(driver: &Mesh, rows: &[Row]) -> Result<(Mesh, Vec<Anchor>), Error> {
    let mut anchors = Vec::new();
    let mut points = Vec::new();
    for row in rows {
        let chain = landmarks(driver, &row.curve);
        if chain.is_empty() {
            return Err(input(format!("no marks on curve {}", row.curve)));
        }
        let offsets = expanded(&row.offsets, chain.len())?;
        points.push(
            chain
                .into_iter()
                .zip(offsets)
                .map(|((_, a), d)| {
                    anchors.push(a);
                    (point(driver, &driver.positions, a) + Vec3::from(d)).to_array()
                })
                .collect(),
        );
    }
    let mesh = strip(&points, &rows.iter().map(|r| r.v).collect::<Vec<_>>())?;
    Ok((mesh, anchors))
}

fn surface(tree: &PartTree, path: &SemanticPath, layer: &mut Layer) -> Result<(Mesh, Vec<Anchor>), Error> {
    let mut mesh = part(tree, path.as_str())?.clone();
    let driver = &tree.parts[&layer.driver];
    let mut seat = layer.seat.as_ref();
    if let Some(seam) = &layer.seam {
        let (step, _, seams) = sewn(driver).ok_or_else(|| {
            input(format!(
                "{} has no named seams. Bind with anchors, or use a sewn driver",
                layer.driver
            ))
        })?;
        let at = seam.at.values("at", mesh.positions.len()).map_err(input)?;
        layer.anchors = seams(driver, step, &seam.id, &at)?;
        if layer.offsets.is_empty()
            && let Some(origin) = seam.origin
        {
            let origin = Vec3::from(origin);
            layer.offsets = mesh
                .positions
                .iter()
                .map(|&p| (Vec3::from(p) - origin).to_array())
                .collect();
        }
    } else if layer.anchors.is_empty() {
        // Pick skin and morph donors on the seated side of a folded sheet.
        // A saved bind instead reconstructs its anchors and offsets first.
        if layer.offsets.is_empty()
            && let Some(initial) = seat.take()
        {
            initial
                .apply(&mut mesh, driver, layer.region.as_deref())
                .map_err(input)?;
        }
        layer.anchors = closest_points(tree, layer.driver.as_str(), &mesh.positions, layer.region.as_deref())?
            .into_iter()
            .map(|p| p.anchor)
            .collect();
    }
    if layer.anchors.len() != mesh.positions.len()
        || layer.anchors.iter().any(|a| a.face as usize >= driver.indices.len())
    {
        return Err(input(format!("{path}: give one valid driver anchor per vertex")));
    }
    let feet = layer.anchors.iter().map(|&a| point(driver, &driver.positions, a));
    // A shared origin lets a rigid base follow the driver without inheriting its shear.
    let center = layer
        .seat
        .as_ref()
        .filter(|s| !s.pins.is_empty())
        .map(|_| kata_kernel::field::mean(feet.clone()));
    let feet = feet.map(|p| center.unwrap_or(p));
    if layer.offsets.is_empty() {
        layer.offsets = feet
            .zip(mesh.positions.iter())
            .map(|(p, &v)| (Vec3::from(v) - p).to_array())
            .collect();
    } else {
        let offsets = expanded(&layer.offsets, mesh.positions.len())?;
        mesh.positions = feet.zip(offsets).map(|(p, d)| (p + Vec3::from(d)).to_array()).collect();
    }
    if let Some(seat) = seat {
        seat.apply(&mut mesh, driver, layer.region.as_deref()).map_err(input)?;
    }
    Ok((mesh, layer.anchors.clone()))
}

fn bind_skin(mesh: &mut Mesh, driver: &Mesh, anchors: &[Anchor], seam: bool) -> Result<(), Error> {
    mesh.joints = None;
    mesh.weights = None;
    mesh.attributes.remove(DROPPED_WEIGHT);
    if let (Some(joints), Some(weights)) = (&driver.joints, &driver.weights) {
        let skin = anchors
            .iter()
            .map(|&a| {
                // A coincident stitch needs the same accumulation order in
                // every pose. Re-ranking its influences can open a tiny gap.
                if seam && let Some(k) = a.barycentric.iter().position(|&w| w >= 1.) {
                    let i = driver.indices[a.face as usize][k] as usize;
                    return Ok(joints[i].iter().copied().zip(weights[i].iter().copied()).collect());
                }
                weights::interpolate(driver, a).map(|v| weights::normalized(v.into_iter()))
            })
            .collect::<Result<Vec<_>, _>>()
            .map_err(input)?;
        weights::bind(mesh, skin);
    }
    Ok(())
}

fn bake(tree: &mut PartTree, path: &SemanticPath, mut layer: Layer) -> Result<(), Error> {
    let driver = part(tree, layer.driver.as_str())?;
    let (mut mesh, anchors) = if layer.rows.is_empty() {
        surface(tree, path, &mut layer)?
    } else {
        if layer.keep_skin
            || layer.seat.is_some()
            || layer.seam.is_some()
            || !layer.anchors.is_empty()
            || !layer.offsets.is_empty()
            || layer.region.is_some()
        {
            return Err(input("give rows or a surface binding, not both"));
        }
        strip_on(driver, &layer.rows)?
    };
    if let Some(old) = tree.parts.get(path) {
        mesh.material.clone_from(&old.material);
        mesh.layer = old.layer;
        mesh.smooth_grazing = old.smooth_grazing;
    }
    if layer.rows.is_empty() {
        mesh.normals = Some(vertex_normals(&mesh.positions, &mesh.indices));
    }
    if !layer.keep_skin {
        bind_skin(&mut mesh, driver, &anchors, layer.seam.is_some())?;
    }
    let inherit = |name: &String| layer.morphs.as_ref().is_none_or(|names| names.contains(name));
    if let Some(name) = layer
        .morphs
        .iter()
        .flatten()
        .find(|name| !driver.morphs.iter().any(|(m, _)| m == *name))
    {
        return Err(input(format!("{} has no morph {name}", layer.driver)));
    }
    mesh.morphs.clear();
    for (name, morph) in &driver.morphs {
        if inherit(name) {
            let values = anchors
                .iter()
                .map(|&a| point(driver, &morph.positions, a).to_array())
                .collect();
            mesh.morphs.push((name.clone(), morph_target(&mesh, values)));
        }
    }
    // Keep the driver's target order stable for fold comparisons, but avoid exporting
    // empty binds when an expression only moves a distant part of the surface.
    let moving: BTreeSet<_> = mesh
        .morphs
        .iter()
        .filter(|(_, target)| target.positions.as_flattened().iter().any(|&v| v != 0.))
        .map(|(name, _)| name)
        .collect();
    for binds in tree.mapping.expressions.values_mut() {
        // Direct responses belong to the mapping. Only inherited targets follow the driver.
        binds.retain(|b| {
            b.part != *path
                || b.morph
                    .strip_prefix("response.")
                    .is_some_and(|k| layer.responses.contains_key(k))
        });
        let follows = binds
            .iter()
            .filter(|b| b.part == layer.driver && moving.contains(&b.morph))
            .map(|b| MorphBind {
                part: path.clone(),
                ..b.clone()
            })
            .collect::<Vec<_>>();
        binds.extend(follows);
    }
    for (name, values) in &layer.responses {
        let morph = format!("response.{name}");
        if mesh.morphs.iter().any(|(m, _)| *m == morph) {
            return Err(input(format!(
                "{path}: response conflicts with inherited morph {morph}"
            )));
        }
        let offsets = expanded(values, anchors.len())?;
        mesh.morphs.push((morph, morph_target(&mesh, offsets)));
    }
    mesh.validate().map_err(input)?;
    stamp_layer(&mut mesh, tree.parts.get(path), path, &layer, tree.skeleton.as_ref());
    tree.parts.insert(path.clone(), mesh);
    Ok(())
}

// A bound sheet keeps its design, so trim can still name its seams.
fn sewn(mesh: &Mesh) -> Option<(&Step, &'static Replay, Seams)> {
    mesh.recipe.iter().rev().find_map(|step| {
        let replay = super::replay::of(&step.op)?;
        Some((step.as_ref(), replay, replay.seams?))
    })
}

// A surface rebind keeps the rest UVs and their editable paint alongside the material.
/// Where a layer binding keeps the columns it carries from the part it replaces.
const CARRIED: &str = "carried";

/// One carried column of `mesh` as the step keeps it.
fn column_value(mesh: &Mesh, name: &str) -> Value {
    match name {
        "uvs" => json!(mesh.uvs.as_ref().map(|uvs| uvs.to_vec())),
        "attributes" => json!(mesh.attributes),
        "regions" => json!(
            mesh.regions
                .iter()
                .map(|(n, rows)| (n.clone(), rows.to_vec()))
                .collect::<BTreeMap<_, _>>()
        ),
        "landmarks" => json!(mesh.landmarks),
        "joints" => json!(mesh.joints.as_ref().map(|rows| rows.iter().collect::<Vec<_>>())),
        "weights" => json!(mesh.weights.as_ref().map(|rows| rows.iter().collect::<Vec<_>>())),
        _ => unreachable!("a carried column"),
    }
}

/// The columns a binding carries from `old`, the part it replaces: UVs, attributes, regions and landmarks, and
/// its skin when it keeps its own. Where `old` came from an asset, the step refers to the asset and keeps only
/// the columns the caller changed or removed since; the others are read from the asset again on rebuild.
fn carried_of(old: &Mesh, layer: &Layer, skeleton: Option<&kata_model::Skeleton>) -> Value {
    let mut names = vec!["uvs", "attributes", "regions", "landmarks"];
    if layer.keep_skin {
        names.extend(["joints", "weights"]);
    }
    let asset = old
        .recipe
        .first()
        .filter(|s| s.op == crate::core::resources::asset::SPEC.name)
        .and_then(|first| {
            let source = crate::core::resources::asset::fetched(&first.params, skeleton).ok()?;
            Some((first.params.clone(), source))
        });
    let mut carried = serde_json::Map::new();
    if let Some((params, _)) = &asset {
        carried.insert("asset".into(), params.clone());
    }
    for name in names {
        let value = column_value(old, name);
        if asset
            .as_ref()
            .is_none_or(|(_, source)| column_value(source, name) != value)
        {
            carried.insert(name.into(), value);
        }
    }
    Value::Object(carried)
}

/// Puts the carried columns on `mesh`, where they fit its points: those the step keeps, and the others from the
/// asset it refers to.
fn carry(tree: &PartTree, mesh: &mut Mesh, carried: &Value, keep_skin: bool) -> Result<(), Error> {
    let source = carried
        .get("asset")
        .map(|asset| crate::core::resources::asset::fetched(asset, tree.skeleton.as_ref()))
        .transpose()?;
    let pick = |name: &str| -> Option<Value> {
        carried
            .get(name)
            .cloned()
            .or_else(|| source.as_ref().map(|s| column_value(s, name)))
    };
    let fits = |rows: usize| rows == mesh.positions.len();
    if let Some(value) = pick("uvs") {
        let uvs: Option<Vec<[f32; 2]>> = crate::typed("carried uvs", &value)?;
        if uvs.as_ref().is_none_or(|uvs| fits(uvs.len())) {
            mesh.uvs = uvs.map(Into::into);
        }
    }
    if let Some(value) = pick("attributes") {
        mesh.attributes = crate::typed("carried attributes", &value)?;
    }
    if let Some(value) = pick("regions") {
        let regions: BTreeMap<String, Vec<u32>> = crate::typed("carried regions", &value)?;
        mesh.regions = regions.into_iter().map(|(name, rows)| (name, rows.into())).collect();
    }
    if let Some(value) = pick("landmarks") {
        mesh.landmarks = crate::typed("carried landmarks", &value)?;
    }
    if keep_skin && (carried.get("joints").is_some() || source.is_some()) {
        let joints: Option<Vec<[u16; 4]>> = crate::typed("carried joints", &pick("joints").unwrap_or_default())?;
        let weights: Option<Vec<[f32; 4]>> = crate::typed("carried weights", &pick("weights").unwrap_or_default())?;
        if joints.as_ref().is_none_or(|rows| fits(rows.len())) && weights.as_ref().is_none_or(|rows| fits(rows.len())) {
            mesh.joints = joints.map(Into::into);
            mesh.weights = weights.map(Into::into);
        }
    }
    Ok(())
}

fn stamp_layer(
    mesh: &mut Mesh,
    old: Option<&Mesh>,
    path: &SemanticPath,
    layer: &Layer,
    skeleton: Option<&kata_model::Skeleton>,
) {
    let design = layer
        .rows
        .is_empty()
        .then(|| sewn(mesh))
        .flatten()
        .map(|(step, replay, _)| {
            let mut design = json!({"path":path});
            for &name in replay.takes.unwrap_or_default() {
                design[name] = step.params[name].clone();
            }
            Arc::new(Step::new(&step.op, design))
        });
    let mut params = json!({"path":path,"layer":layer});
    if let Some(top) = old.and_then(Mesh::top) {
        for key in ["paint", "paint_slot"] {
            if let Some(value) = top.params.get(key) {
                params[key] = value.clone();
            }
        }
    }
    let mut step = Step::new(super::LAYER_BIND, params);
    // The columns the binding carries from the part it replaces: its own record when it binds again.
    let carried = old
        .and_then(Mesh::top)
        .filter(|s| s.op == super::LAYER_BIND)
        .and_then(|s| s.stash.get(CARRIED).cloned())
        .or_else(|| old.map(|old| carried_of(old, layer, skeleton)));
    if let Some(carried) = carried {
        step.stash = json!({CARRIED: carried});
    }
    mesh.recipe = design.into_iter().chain([Arc::new(step)]).collect();
}

fn saved(mesh: &Mesh) -> Option<&Value> {
    let step = mesh.top()?;
    (step.op == super::LAYER_BIND).then(|| &step.params["layer"])
}

pub(crate) fn active(mesh: &Mesh) -> Option<usize> {
    active_before(mesh, mesh.recipe.len())
}

pub(super) fn active_before(mesh: &Mesh, end: usize) -> Option<usize> {
    let at = mesh.recipe[..end]
        .iter()
        .rposition(|s| !matches!(s.op.as_str(), super::edit::EDIT | super::fields::FIELDS))?;
    (mesh.recipe[at].op == super::LAYER_BIND).then_some(at)
}

// Drivers precede their children even when lexical order puts lashes before skin.
pub fn refresh(tree: &mut PartTree) -> Result<(), Error> {
    refresh_layers(tree, None)
}

pub fn refresh_from(tree: &mut PartTree, driver: &SemanticPath) -> Result<(), Error> {
    refresh_layers(tree, Some(driver))
}

fn refresh_layers(tree: &mut PartTree, root: Option<&SemanticPath>) -> Result<(), Error> {
    let mut changed = std::collections::BTreeSet::from_iter(root.cloned());
    let mut pending = tree
        .parts
        .iter()
        .filter_map(|(p, m)| Some((p.clone(), m, active(m)?)))
        .map(|(p, mesh, at)| {
            Ok((
                p,
                (at, Layer::deserialize(&mesh.recipe[at].params["layer"]).map_err(input)?),
            ))
        })
        .collect::<Result<BTreeMap<_, _>, Error>>()?;
    while !pending.is_empty() {
        let path = pending
            .iter()
            .find(|(_, (_, l))| !pending.contains_key(&l.driver))
            .map(|(p, _)| p.clone())
            .ok_or_else(|| input(format!("cycle in layer drivers: {:?}", pending.keys())))?;
        let (at, layer) = pending.remove(&path).expect("pending layer");
        if root.is_none() || changed.contains(&layer.driver) {
            let steps = &tree.parts[&path].recipe[at..];
            if steps.len() == 1 && steps[0].freeze.is_off() {
                bake(tree, &path, layer)?;
            } else {
                *tree = super::replay::rebuild(tree, &path, at, steps, &mut super::replay::Replayed::default())?;
            }
            changed.insert(path);
        }
    }
    Ok(())
}

pub fn bind(tree: &PartTree, path: &str, raw: Option<&Value>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let raw = raw
        .or_else(|| tree.parts.get(&key).and_then(saved))
        .ok_or_else(|| input(format!("give a layer recipe for {path}")))?;
    let layer = Layer::deserialize(raw).map_err(input)?;
    let mut value = attached(tree.clone(), &key, None);
    let mut placeholder = value.parts.get(&key).cloned().unwrap_or_default();
    if !value.parts.contains_key(&key) && layer.rows.is_empty() {
        return Err(input(format!("give rows to generate {path}")));
    }
    stamp_layer(
        &mut placeholder,
        tree.parts.get(&key),
        &key,
        &layer,
        tree.skeleton.as_ref(),
    );
    value.parts.insert(key.clone(), placeholder);
    // Install direct bindings once. Refreshing the geometry must respect
    // edited weights, empty mixes and expressions removed by the author.
    for name in layer.responses.keys() {
        let binds = value.mapping.expressions.entry(name.clone()).or_default();
        let morph = format!("response.{name}");
        if !binds.iter().any(|b| b.part == key && b.morph == morph) {
            binds.push(MorphBind {
                part: key.clone(),
                morph,
                weight: 1.,
            });
        }
    }
    refresh(&mut value)?;
    let mut receipt = generation_receipt(super::LAYER_BIND, tree, &value, path, "layer", raw)?;
    if let Some(seat) = &layer.seat
        && !seat.pins.is_empty()
    {
        let pins = seat
            .inspect(&value.parts[&key], &value.parts[&layer.driver], layer.region.as_deref())
            .map_err(input)?;
        receipt = receipt.with("pins", pins);
    }
    if let Some(old) = tree
        .parts
        .get(&key)
        .filter(|m| saved(m).is_none() && !m.morphs.is_empty())
    {
        receipt.losses.push(format!(
            "{path}: replaced {} original morphs with driver targets",
            old.morphs.len()
        ));
    }
    Ok(receipt.into_edit(value))
}

/// Bakes a bound layer step again from its saved recipe.
pub fn run(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    let layer = Layer::deserialize(&step.params["layer"]).map_err(input)?;
    let mut work = tree.clone();
    // Run again, the binding starts from the columns it carried from the part it replaced, not from what
    // later steps wrote.
    if let (Some(carried), Some(current)) = (step.stash.get(CARRIED), tree.parts.get(path)) {
        let mut base = current.clone();
        carry(tree, &mut base, carried, layer.keep_skin)?;
        work.parts.insert(path.clone(), base);
    }
    bake(&mut work, path, layer)?;
    let mesh = work.parts.remove(path).expect("baked layer");
    let mut params = step.params.clone();
    params["layer"] = mesh.top().expect("baked layer").params["layer"].clone();
    Ok(Ran {
        params: Some(params),
        notes: Value::Null,
        mesh,
    })
}
