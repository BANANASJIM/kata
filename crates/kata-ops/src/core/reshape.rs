//! Reshaping the rest shape: control sets, the field engine with its sculpt replay, displacement
//! transport, and the receipt every reshaping op returns.
use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::field::{Diagnostics, FieldError, Tools, displace_mesh};
use kata_kernel::fold::Folds;
pub use kata_kernel::spec::FieldSpec;
use kata_kernel::spec::{Bones, Control, Measure, controls, measure, resolve};
use kata_kernel::surface;
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_model::{Mapping, Mesh, PartTree, Ty, within};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::receipt::{Edit, Receipt};
use crate::recipe::{replay, sculpt};
use crate::spec::param;
use crate::{Error, Param, input, parse, part};

pub mod group;
pub mod record;

pub const SET: &str = include_str!("../../../../assets/controls.json");

pub const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        input(error)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ControlSet {
    #[serde(skip)]
    bundled: bool,
    pub folds: kata_kernel::fold::Policy,
    pub gap: f32,
    pub tolerance: f32,
    pub controls: BTreeMap<String, Control>,
    pub measures: BTreeMap<String, Measure>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Transport {
    #[default]
    Surface,
    Vertex,
}

pub type Displacements = BTreeMap<String, Vec<[f32; 3]>>;

#[derive(Default)]
pub struct Request<'a> {
    pub field: Option<&'a FieldSpec>,
    pub controls: Option<&'a BTreeMap<String, f64>>,
    pub displacements: Option<&'a Displacements>,
    pub transport: Option<Transport>,
    pub mapping: Option<&'a Mapping>,
}

pub const SET_PARAM: Param = param(
    "control_set",
    "the control set: {folds, gap, tolerance, controls, measures}; None is data('deform_controls')",
)
.of(Ty::Object("ControlSet"))
.optional();

pub fn control_set(set: Option<ControlSet>) -> Result<ControlSet, Error> {
    if let Some(set) = set {
        return Ok(set);
    }
    let mut bundled: ControlSet = crate::bundled("bundled control set", SET)?;
    bundled.bundled = true;
    Ok(bundled)
}

fn spec(request: &Request, set: &ControlSet) -> Result<(FieldSpec, Vec<String>), Error> {
    if !set.gap.is_finite() || set.gap < 0.0 || !set.tolerance.is_finite() || set.tolerance < 0.0 {
        return Err(input("gap and tolerance must be finite and non-negative"));
    }
    let mut spec = request.field.cloned().unwrap_or_default();
    let Some(values) = request.controls else {
        return Ok((spec, Vec::new()));
    };
    let (more, hints) =
        controls(&set.controls, values).map_err(|e| input(e).suggest("kata.data('deform_controls')"))?;
    spec.terms.extend(more.terms);
    spec.changes.extend(more.changes);
    spec.joints = spec.joints.or(more.joints);
    Ok((spec, hints))
}

fn detach_sculpts(tree: &PartTree, edited: &mut PartTree, request: &Request, field: &kata_kernel::field::Field) {
    for (path, mesh) in &mut edited.parts {
        if crate::recipe::layer::active(mesh).is_some()
            && mesh.positions != tree.parts[path].positions
            && (request.displacements.is_some_and(|d| d.contains_key(path.as_str()))
                || field.parts.as_ref().is_some_and(|ps| ps.contains(path))
                || field
                    .terms
                    .iter()
                    .any(|t| t.parts.as_ref().is_some_and(|ps| ps.contains(path))))
        {
            mesh.recipe.clear();
        }
    }
}

pub fn deform(tree: &PartTree, request: &Request, set: &ControlSet) -> Result<Edit, Error> {
    let mut replayed = replay::Replayed::default();
    // Static selections act on visible points, including earlier details.
    if request.controls.is_none()
        && request
            .field
            .is_some_and(|f| f.parts.is_some() || f.joints.as_ref().is_some_and(Vec::is_empty))
    {
        return apply(tree, tree, request, set, Some((&BTreeMap::new(), replayed)));
    }
    // A single replayable write can reshape the input of a current detail
    // stack. A retained write must capture all its visible outputs together.
    // Reapplying a sculpt afterwards would move its followers twice.
    let targets = request
        .displacements
        .filter(|_| request.field.is_none() && request.controls.is_none());
    let (base, stacks) = sculpt::peel(tree, &mut replayed, |p| {
        targets.is_none_or(|rows| {
            rows.len() == 1 && rows.contains_key(p.as_str()) && sculpt::current_details(tree, &tree.parts[p])
        })
    })?;
    apply(tree, &base, request, set, Some((&stacks, replayed)))
}

pub fn deform_with_preview(tree: &PartTree, request: &Request, set: &ControlSet, dry: Value) -> Result<Edit, Error> {
    let preview = crate::core::connections::preview(&dry)?;
    let mut edit = deform(tree, request, set)?;
    if preview {
        edit.value = crate::recipe::pending::previewed(&edit.value, tree)?;
        edit.receipt.mode = crate::Mode::Exact;
        edit.receipt.preview = Value::Null;
        edit.receipt.next = edit.receipt.repeat.clone();
        edit.receipt.repeat["args"]["dry_run"] = dry;
    }
    Ok(edit)
}

fn apply(
    tree: &PartTree,
    base: &PartTree,
    request: &Request,
    set: &ControlSet,
    mut detail: Option<(&sculpt::Stacks, replay::Replayed)>,
) -> Result<Edit, Error> {
    let (spec, hints) = spec(request, set)?;
    let bones = &request.mapping.unwrap_or(&tree.mapping).bones;
    let field = resolve(base, &spec, bones, set.tolerance).map_err(input)?;
    let mut info = Diagnostics::default();
    let mut defaults = Vec::new();
    if set.bundled {
        defaults.push("control_set: bundled".to_owned());
    }
    if request.mapping.is_none() {
        defaults.push(crate::OWN_MAPPING.to_owned());
    }
    if request.displacements.is_some() && request.transport.is_none() {
        defaults.push("transport: surface".to_owned());
    }
    let mut blocked = BTreeMap::new();
    let mut edited = kata_kernel::field::apply(base, &field, TOOLS, &mut info)?;
    let transport = request
        .displacements
        .map(|arrays| displace_parts(&mut edited, arrays, request.transport.unwrap_or_default()))
        .transpose()?;
    detach_sculpts(base, &mut edited, request, &field);
    let turned = crate::core::rest::carry_tree(base, &mut edited);
    if let Some((stacks, replayed)) = &mut detail {
        let order = replay::timeline::next(base);
        if !group::stamp(base, &mut edited, request, set, order)? {
            blocked = record::stamp(base, &mut edited, request, set, order)?;
        }
        sculpt::replay_edit(tree, &mut edited, stacks, replayed, true)?;
    }
    let folds = Folds::find(tree, &edited, set.folds, &info.rigid)?;
    let mut receipt = receipt(tree, &edited, set, bones, Some(&spec.changes))?;
    for (path, old) in &tree.parts {
        if crate::recipe::layer::active(old).is_some()
            && edited.parts[path].top().is_some_and(|s| s.op == crate::recipe::DEFORM)
        {
            receipt.losses.push(format!(
                "{path}: direct sculpt detached layer, previous binding in kata.recipe(character, path)"
            ));
        }
    }
    if let Some((_, replayed)) = &detail {
        if let Some(spec) = request.field
            && spec.joints.as_ref().is_some_and(Vec::is_empty)
        {
            receipt = receipt.with("selection", group::describe(tree, &edited, spec)?);
        }
        record::annotate(&mut receipt, request, set, blocked);
        replayed.annotate(&mut receipt);
    }
    receipt.defaults = defaults;
    receipt.warnings.splice(0..0, hints.iter().cloned());
    receipt.folded(&folds);
    let folded = folds.inverted + folds.collapsed;
    receipt.readings.check(
        "folded faces",
        crate::receipt::Status::tested(folded == 0),
        0,
        folded,
        "faces",
    );
    if !info.joint_skin_mismatch.is_empty() {
        receipt.warnings.push(format!(
            "joints that left their skin by more than tolerance: {} (see joint_skin_mismatch)",
            json!(info.joint_skin_mismatch)
        ));
    }
    if let Some(transport) = &transport {
        let carried = ["joints", "followers", "morphs"]
            .into_iter()
            .filter(|key| {
                transport[key].as_array().is_some_and(|v| !v.is_empty())
                    || transport[key].as_object().is_some_and(|v| !v.is_empty())
            })
            .collect::<Vec<_>>();
        if !carried.is_empty() {
            receipt.warnings.push(format!(
                "displacements did not carry {}; see transport",
                carried.join(", ")
            ));
        }
    }
    let mut receipt = receipt
        .with("unreachable", info.unreachable)
        .with("joint_skin_mismatch", info.joint_skin_mismatch)
        .with("hints", hints);
    crate::core::rest::written(&mut receipt, &turned);
    if let Some(transport) = transport {
        receipt = receipt.with("transport", transport);
    }
    Ok(receipt.into_edit(edited))
}

pub fn displace_parts(edited: &mut PartTree, arrays: &Displacements, policy: Transport) -> Result<Value, Error> {
    let mut joints = BTreeSet::new();
    let mut morphs = Map::new();
    let mut followers = BTreeSet::new();
    for (path, rows) in arrays {
        let key = parse(path)?;
        let mesh = part(edited, path)?;
        if rows.len() != mesh.positions.len() {
            return Err(Error::Input(format!(
                "displacements for {path} has {} rows; the part has {} vertices",
                rows.len(),
                mesh.positions.len()
            )));
        }
        let shifts: Vec<Vec3> = rows.iter().copied().map(Vec3::from).collect();
        if shifts.iter().any(|d| !d.is_finite()) {
            return Err(Error::Input(format!("non-finite displacement on {path}")));
        }
        let moved: Vec<usize> = mesh
            .indices
            .as_flattened()
            .iter()
            .map(|&v| v as usize)
            .filter(|&v| shifts[v] != Vec3::ZERO)
            .collect();
        let carried = match policy {
            Transport::Vertex => {
                let names: Vec<&String> = mesh
                    .morphs
                    .iter()
                    .filter(|(_, morph)| moved.iter().any(|&v| Vec3::from(morph.positions[v]) != Vec3::ZERO))
                    .map(|(name, _)| name)
                    .collect();
                if !names.is_empty() {
                    morphs.insert(path.clone(), json!(names));
                }
                displace_mesh(mesh, &|vertex, _| shifts[vertex])
            }
            Transport::Surface => {
                let projector = Projector::new(mesh, None).map_err(|e| Error::Input(format!("{path}: {e}")))?;
                displace_mesh(mesh, &|vertex, p| {
                    if p == Vec3::from(mesh.positions[vertex]) {
                        return shifts[vertex];
                    }
                    let anchor = projector.closest(p.to_array()).anchor;
                    mesh.indices[anchor.face as usize]
                        .iter()
                        .zip(anchor.barycentric)
                        .map(|(&corner, weight)| shifts[corner as usize] * weight)
                        .sum()
                })
            }
        };
        joints.extend(skinned(edited, mesh, &moved));
        followers.extend(
            edited
                .relations
                .attachments
                .iter()
                .filter(|attachment| attachment.surface == key)
                .map(|attachment| attachment.part.to_string()),
        );
        if let Some(carried) = carried {
            edited.parts.insert(key, carried);
        }
    }
    Ok(json!({"policy": policy, "joints": joints, "followers": followers, "morphs": morphs}))
}

fn skinned(tree: &PartTree, mesh: &Mesh, vertices: &[usize]) -> BTreeSet<String> {
    let (Some(skeleton), Some(joints), Some(weights)) = (&tree.skeleton, &mesh.joints, &mesh.weights) else {
        return BTreeSet::new();
    };
    vertices
        .iter()
        .flat_map(|&v| joints[v].iter().copied().zip(weights[v].iter().copied()))
        .filter(|&(_, weight)| weight > 0.0)
        .map(|(joint, _)| skeleton.names[usize::from(joint)].clone())
        .collect()
}

pub fn moved(tree: &PartTree, edited: &PartTree) -> Result<BTreeMap<String, Value>, Error> {
    let mut parts = BTreeMap::new();
    for (path, mesh) in &edited.parts {
        let Some(old) = tree.parts.get(path) else { continue };
        let mut vertices = 0usize;
        let mut max = 0.0f64;
        for (&a, &b) in mesh.positions.iter().zip(old.positions.iter()) {
            let step = Vec3::from(a).as_dvec3().distance(Vec3::from(b).as_dvec3());
            if step == 0.0 {
                continue;
            }
            if !step.is_finite() {
                return Err(input(format!("non-finite movement on {path}")));
            }
            vertices += 1;
            max = max.max(step);
        }
        if vertices > 0 {
            parts.insert(path.to_string(), json!({"vertices": vertices, "max": max}));
        }
    }
    Ok(parts)
}

#[must_use]
pub fn joints(tree: &PartTree, edited: &PartTree, tolerance: f32) -> Map<String, Value> {
    let (Some(old), Some(new)) = (&tree.skeleton, &edited.skeleton) else {
        return Map::new();
    };
    let (was, now) = (kata_kernel::world_matrices(old), kata_kernel::world_matrices(new));
    old.names
        .iter()
        .zip(was.iter().zip(now.iter()))
        .filter_map(|(name, (was, now))| {
            let shift = [now[0][3] - was[0][3], now[1][3] - was[1][3], now[2][3] - was[2][3]];
            (Vec3::from(shift).length() > tolerance).then(|| (name.clone(), json!(shift)))
        })
        .collect()
}

fn unclosed(tree: &PartTree, edited: &PartTree, gap: f32) -> Vec<Value> {
    let mut found = Vec::new();
    for (path, mesh) in &edited.parts {
        let Some(before) = tree.parts.get(path) else { continue };
        if mesh.positions == before.positions && mesh.morphs == before.morphs {
            continue;
        }
        // Contacts name points and faces: compare a morph only where both sides have it and the same topology.
        if mesh.positions.len() != before.positions.len() || mesh.indices != before.indices {
            continue;
        }
        let twins = position_remap(&before.positions);
        for (index, (name, _)) in mesh.morphs.iter().enumerate() {
            let Some(was) = before.morphs.iter().position(|(key, _)| key == name) else {
                continue;
            };
            let contacts = surface::contacts(before, was, gap, &twins);
            let openings: Vec<f32> = contacts
                .iter()
                .map(|contact| (surface::gap(before, was, contact), surface::gap(mesh, index, contact)))
                .filter(|&(was, now)| now - was > gap)
                .map(|(_, now)| now)
                .collect();
            if !openings.is_empty() {
                found.push(json!({
                    "part": path,
                    "morph": name,
                    "opened": openings.len(),
                    "contacts": contacts.len(),
                    "opening": openings.iter().copied().fold(0.0, f32::max),
                }));
            }
        }
    }
    found
}

pub fn receipt(
    tree: &PartTree,
    edited: &PartTree,
    set: &ControlSet,
    bones: &Bones,
    changes: Option<&[String]>,
) -> Result<Receipt, Error> {
    let moved = moved(tree, edited)?;
    let bound = moved
        .values()
        .filter_map(|part| part["max"].as_f64())
        .fold(0.0, f64::max);
    let declared = |name: &str| changes.is_some_and(|names| names.iter().any(|change| within(name, change)));
    let mut measures = Map::new();
    let mut unmeasured = Map::new();
    for (name, spec) in &set.measures {
        match (measure(tree, bones, spec), measure(edited, bones, spec)) {
            (Ok(was), Ok(now)) => {
                if (now - was).abs() > set.tolerance {
                    measures.insert(name.clone(), json!([was, now]));
                }
            }
            (Err(error), _) | (_, Err(error)) if declared(name) => {
                unmeasured.insert(name.clone(), json!(error.0));
            }
            _ => {}
        }
    }
    let undeclared_measures: Vec<String> = measures
        .keys()
        .filter(|name| changes.is_some() && !declared(name))
        .cloned()
        .collect();
    let unclosed = unclosed(tree, edited, set.gap);
    let mut receipt = Receipt::new(crate::recipe::DEFORM, tree, edited);
    receipt.warnings.extend(
        undeclared_measures
            .iter()
            .map(|name| format!("measure {name} moved though no control declares it")),
    );
    receipt.warnings.extend(unclosed.iter().map(|open| {
        format!(
            "{} {} opened {} of {} contacts, up to {} m",
            open["part"].as_str().unwrap_or_default(),
            open["morph"].as_str().unwrap_or_default(),
            open["opened"],
            open["contacts"],
            open["opening"]
        )
    }));
    receipt.warnings.extend(
        unmeasured
            .iter()
            .map(|(name, why)| format!("measure {name} not measured: {}", why.as_str().unwrap_or_default())),
    );
    receipt.measures = measures;
    Ok(receipt
        .with("moved", moved)
        .with("bound", bound)
        .with("joints", joints(tree, edited, set.tolerance))
        .with("unmeasured", unmeasured)
        .with("undeclared_measures", undeclared_measures)
        .with("unclosed", unclosed))
}

pub fn displace(
    tree: &PartTree,
    points: &[[f32; 3]],
    request: &Request,
    path: Option<&str>,
    set: &ControlSet,
) -> Result<Vec<[f32; 3]>, Error> {
    if let Some(path) = path
        && let Some(mesh) = tree.parts.get(&parse(path)?)
        && mesh.positions.as_ref() == points
        && tree.parts.values().any(crate::recipe::sculpt::has_layers)
    {
        let edit = deform(tree, request, set)?;
        return Ok(part(&edit.value, path)?.positions.to_vec());
    }
    let (spec, _) = spec(request, set)?;
    let bones = &request.mapping.unwrap_or(&tree.mapping).bones;
    let (base, _) = sculpt::peel(tree, &mut replay::Replayed::default(), |_| true)?;
    let field = resolve(&base, &spec, bones, set.tolerance).map_err(input)?;
    let path = path.map(parse).transpose()?;
    kata_kernel::field::displace_points(&base, &field, path.as_ref(), points, TOOLS).map_err(input)
}
