use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::field::{Diagnostics, FieldError, Tools, displace_mesh};
pub use kata_kernel::spec::FieldSpec;
use kata_kernel::spec::{Bones, Control, Measure, controls, measure, resolve};
use kata_kernel::surface;
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_model::{CHARACTER_TY, EDIT_TY, JSON_TY, Mapping, Mesh, POINTS_TY, PartTree, SemanticPath, Ty, within};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use crate::modeling::{attached, stamp};
use crate::receipt::{Edit, Receipt};
use crate::spec::{CHARACTER, MAPPING, PATH, param};
use crate::{Error, Footprint, OpSpec, Param, diff, input, parse, part};

pub const SET: &str = include_str!("../../../../../assets/controls.json");

pub(crate) const TOOLS: Tools = Tools {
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

const FIELD: Param = param(
    "field",
    "{terms: [TERM], parts: [PATH] (None: every part), joints: [JOINT] (None: every joint), rigid: [{joint, parts}] \
     (omitted uses rigid attachments grouped by joint), changes: [intended measures]}, a JSON file in the CLI. TERM \
     is {at: POINT, frame: world | {joint: JOINT} | {along: {from: POINT, to: POINT, up}} | {axes: [x, y, z]}, \
     space: a frame for the motion (None: frame), extent: meters | [POINT, POINT], shape: [x, y, z] (multiplies \
     extent per frame axis), falloff: [full, none] in reaches, pivot: [x, y, z] in space from at, move: [x, y, z] \
     meters in space, scale: [x, y, z] fractions about pivot, turn: {axis in space, degrees} about pivot, parts: \
     [PATH], geodesic: [PATH], seeds: [PATH, REGION] (where geodesic distance starts; None: at's region), mirror: \
     bool, group: NAME}. POINT is {landmark: [PATH, NAME]} (a name, or the prefix of names one segment longer, \
     averaged), {region: [PATH, NAME]} (mean of its vertices), {joint: JOINT}, {point: [x, y, z]} or {mix: [[POINT, \
     weight], ...]} (weights summing to 1; negative ones extrapolate). An along frame \
     uses the direction from the first point to the second, orthogonalized up and their cross product. Explicit axes \
     must be orthonormal and right-handed. Joint names resolve through the mapping, then by literal name. A group \
     blends terms smoothly by weight. Groups add. Mirror reflects a term across the midplane. Geodesic uses triangle \
     chords from the seed region, else the nearest referenced vertex, on each listed part. Unreachable components get \
     zero weight",
)
.of(Ty::Object("FieldSpec"))
.unit("meters; turns in degrees")
.optional();
const CONTROLS: Param = param(
    "controls",
    "{control: value} from the control set (deform_controls), a JSON file in the CLI; each adds its terms times the \
     value to the field, lets its joints move (all when one of them names none; a field's joints decide when \
     given) and declares its changes; values outside the typical range are hinted",
)
.of(Ty::Map(&Ty::Float))
.unit("per control, as deform_controls lists")
.optional();
pub const SET_PARAM: Param = param(
    "control_set",
    "the control set: {folds, gap, tolerance, controls, measures}, a JSON file in the CLI; None is deform_controls",
)
.of(Ty::Object("ControlSet"))
.optional();
const REGION: Param = param("region", "a face region of surface; None uses every face")
    .of(Ty::Str)
    .optional();
const SURFACE: Param = param("surface", "the part to attach to, like body.skin").of(Ty::Str);

pub const DEFORM: OpSpec = OpSpec::new(
    "deform",
    "Reshape the rest shape of an assembled character with a field (and controls) or per-vertex displacements. Each \
     term moves, scales or turns points about its pivot in its frame, fully within falloff[0] reaches of at and \
     fading smoothly to nothing at falloff[1], where reach is extent times shape. Morph targets go through the same \
     field, rigid groups move by one fitted similarity, joints move with nearby skin and inverse binds follow. \
     Returns the character and a receipt: diff, hints, defaults, moved vertices per part, bound (largest move), \
     joints (world moves), joint_skin_mismatch (distance in meters above tolerance), unreachable (fraction of \
     referenced rows per geodesic term), folds (sampled minimum determinant, inverted and collapsed triangle counts, \
     applied factor and backtracks), measures (before, after) of the control set, unmeasured (declared changes it \
     could not measure), undeclared_measures (measures that moved though no change names them or a prefix of them, \
     like eye.L for eye.L.width), unclosed (points that met a surface within gap in a morph target and moved more \
     than gap away from it) and, with displacements, transport (what the policy did not carry)",
    &[
        CHARACTER,
        FIELD,
        CONTROLS,
        param(
            "displacements",
            "{path: (N, 3)} meters per vertex, a JSON file in the CLI; applied after the field",
        )
        .of(Ty::Map(&POINTS_TY))
        .unit("m")
        .optional(),
        param(
            "transport",
            "how displacements reach morph targets: surface (a target takes the displacement at its closest point on \
             the part's rest surface, so a blink that lands on the lower lid stays on it) or vertex (a target keeps \
             its vertex's displacement); None is surface",
        )
        .of(Ty::Choice(&["surface", "vertex"]))
        .optional(),
        SET_PARAM,
        MAPPING.optional(),
    ],
)
.footprint(Footprint {
    changes: &[
        "<covered parts>/positions",
        "<covered parts>/normals",
        "<covered parts>/morphs",
        "<covered parts>/source",
        "<bound layers>/*",
        "mapping/expressions",
        "skeleton/translations",
        "skeleton/inverse_binds",
        "skeleton/bind_reference",
    ],
    knock_on: &[
        "sculpt brushes replay on the changed rest shape with the saved vertex weights",
        "expression profiles solve again. Bound layers follow their driver. Explicitly targeting a bound part in deform detaches it",
        "morph deltas store displaced target minus displaced rest. Check intermediate blends separately",
        "joints follow nearby skinned vertices of the field's parts under its geodesic weights; a term's parts limit \
         what it moves, not the skin joints follow. Rigid group joints follow the fitted similarity. Inverse binds \
         retain the original rest transform",
        "hair and garments in parts follow by the same field; for large edits leave them out, then follow, clearance \
         and transfer_weights",
        "displacements move only their parts: joints, rigid groups and attached parts are not carried and are listed \
         under transport",
    ],
    side_effects: &[
        "rigid groups can carry vertices beyond the falloff. Authored normals turn with the surface",
        "backtracks the edit if a sampled fold is found. Use check for intersections",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"])
.examples(&["edit = kata.deform(character, controls={\"waist_width\": -0.02})\nprint(edit.receipt.summary())"]);

pub const DISPLACE: OpSpec = crate::spec::op(
    "deform_displace",
    "Where these points would go under deform with this field and controls; with path, that part's masks, rigid \
     group and geodesic distance (interpolated on the rest surface) apply, so the part's own positions come back as \
     deform would move them; None applies every term",
    &[
        CHARACTER,
        param("points", "points (N, 3), a JSON file in the CLI")
            .of(POINTS_TY)
            .unit("m"),
        FIELD,
        CONTROLS,
        PATH.optional(),
        SET_PARAM,
        MAPPING.optional(),
    ],
    &[],
)
.returns(POINTS_TY)
.errors(&["invalid_input", "unknown_part", "bundled_data"]);

pub const CONTROL_SET: OpSpec = crate::spec::op(
    "deform_controls",
    "The bundled control set, body and face: controls (help, unit, typical range, terms per unit, the joints each may \
     move with its skin (None: any), the measures each changes), measures (span between two points, height of a point, tilt in degrees of the line from one point to \
     another, width of a part or region in a band at a point), gap for unclosed, tolerance for measures and joint \
     motion, folds for sampling and backtracking. Face controls anchor on the standard landmarks annotate finds \
     (eye corners and lid chains, mouth corners and lip chains, nose tip) and on brow regions",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub const ATTACH: OpSpec = crate::spec::op(
    "attach",
    "Attach every vertex of a part to its closest point on a surface part: _ANCHOR (face, barycentric) and _OFFSET \
     (the offset in that face's frame: first edge, across, normal) per vertex, and an attachment relation, so follow \
     can put it back after the surface changes",
    &[CHARACTER, PATH, SURFACE, REGION],
    &[],
)
.footprint(Footprint {
    changes: &[
        "<path>/attributes._ANCHOR",
        "<path>/attributes._OFFSET",
        "relations/attachments",
    ],
    knock_on: &[],
    side_effects: &["replaces the part's earlier anchors, including a hair guide's shared root anchor"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub const FOLLOW: OpSpec = crate::spec::op(
    "follow",
    "Add the change in anchor position and rotated offset since was to each attached vertex. Unchanged faces give \
     exactly zero motion. Returns the character and a receipt with diff and moved",
    &[
        CHARACTER,
        PATH,
        param(
            "was",
            "the character before the surface changed, with the same attached faces",
        )
        .of(CHARACTER_TY),
    ],
    &[],
)
.footprint(Footprint {
    changes: &["<path>/positions", "<path>/normals", "<path>/source"],
    knock_on: &["morph deltas stay as they are"],
    side_effects: &[
        "joints are not moved, a hair chain's included; deform moves them with the field",
        "points keep their offsets, so a surface that bulges toward them can still reach them; run clearance",
        "offsets rotate with the face and keep their length under stretch",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub const CLEARANCE: OpSpec = crate::spec::op(
    "clearance",
    "Push vertices of a part that are nearer than clearance to a surface part out to clearance from it, along the \
     line from their closest point (out of a closed surface when inside it; along the face normal on open regions or \
     at contact). Returns the character and a receipt: diff and moved",
    &[
        CHARACTER,
        PATH,
        SURFACE,
        param("clearance", "meters: one number or one per vertex")
            .of(Ty::Union(&[Ty::Float, Ty::Array("float32", &["N"])]))
            .unit("m"),
        REGION,
    ],
    &[],
)
.footprint(Footprint {
    changes: &["<path>/positions", "<path>/normals", "<path>/source"],
    knock_on: &["attachments keep their old offsets; attach again to record the new ones"],
    side_effects: &["only pushes out; points already clear stay bit for bit"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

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
    let (more, hints) = controls(&set.controls, values).map_err(input)?;
    spec.terms.extend(more.terms);
    spec.changes.extend(more.changes);
    spec.joints = spec.joints.or(more.joints);
    Ok((spec, hints))
}

fn detach_sculpts(tree: &PartTree, edited: &mut PartTree, request: &Request, field: &kata_kernel::field::Field) {
    for (path, mesh) in &mut edited.parts {
        if mesh.source.as_ref().is_some_and(|s| s.op == crate::layer::BIND.name)
            && mesh.positions != tree.parts[path].positions
            && (request.displacements.is_some_and(|d| d.contains_key(path.as_str()))
                || field.parts.as_ref().is_some_and(|ps| ps.contains(path))
                || field
                    .terms
                    .iter()
                    .any(|t| t.parts.as_ref().is_some_and(|ps| ps.contains(path))))
        {
            mesh.source = None;
        }
    }
}

fn stamp_deform(tree: &PartTree, edited: &mut PartTree, request: &Request) {
    let counts: Option<BTreeMap<&String, usize>> = request
        .displacements
        .map(|arrays| arrays.iter().map(|(path, rows)| (path, rows.len())).collect());
    for (path, mesh) in &mut edited.parts {
        let before = &tree.parts[path];
        if mesh.source.as_ref().is_some_and(|s| s.op == crate::layer::BIND.name) {
            continue;
        }
        if mesh.positions != before.positions || mesh.morphs != before.morphs {
            let on = before.source.as_ref().map(|source| json!(source));
            let params = json!({
                "field": request.field,
                "controls": request.controls,
                "displacements": counts,
                "transport": request.transport,
                "on": on,
            });
            stamp(mesh, DEFORM.name, params);
        }
    }
}

pub fn deform(tree: &PartTree, request: &Request, set: &ControlSet) -> Result<Edit, Error> {
    let (spec, hints) = spec(request, set)?;
    let bones = &request.mapping.unwrap_or(&tree.mapping).bones;
    let (base, stacks) = crate::sculpt::peel(tree)?;
    let field = resolve(&base, &spec, bones, set.tolerance).map_err(input)?;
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
    let mut transport = None;
    let (edited, folds) = kata_kernel::fold::guard(tree, set.folds, |factor, samples| -> Result<_, Error> {
        info = Diagnostics::default();
        let mut edited = kata_kernel::field::apply(&base, &field, TOOLS, set.folds, factor, samples, &mut info)?;
        if factor == 0.0 {
            transport = None;
            return Ok(tree.clone());
        }
        if let Some(arrays) = request.displacements {
            for path in arrays.keys() {
                samples.displacement(parse(path)?);
            }
        }
        transport = request
            .displacements
            .map(|arrays| displace_parts(&mut edited, arrays, request.transport.unwrap_or_default(), factor))
            .transpose()?;
        detach_sculpts(&base, &mut edited, request, &field);
        stamp_deform(&base, &mut edited, request);
        crate::sculpt::replay(&mut edited, &stacks)?;
        Ok(edited)
    })?;
    let mut receipt = receipt(tree, &edited, set, bones, Some(&spec.changes))?;
    for (path, old) in &tree.parts {
        if old.source.as_ref().is_some_and(|s| s.op == crate::layer::BIND.name)
            && edited.parts[path].source.as_ref().is_some_and(|s| s.op == DEFORM.name)
        {
            receipt.losses.push(format!(
                "{path}: direct sculpt detached layer, previous binding in params.on"
            ));
        }
    }
    receipt.defaults = defaults;
    receipt.warnings.splice(0..0, hints.iter().cloned());
    receipt.warnings.extend(crate::receipt::folded(&folds));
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
        .with("folds", folds)
        .with("unreachable", info.unreachable)
        .with("joint_skin_mismatch", info.joint_skin_mismatch)
        .with("hints", hints);
    if let Some(transport) = transport {
        receipt = receipt.with("transport", transport);
    }
    Ok(receipt.into_edit(edited))
}

pub(crate) fn displace_parts(
    edited: &mut PartTree,
    arrays: &Displacements,
    policy: Transport,
    factor: f32,
) -> Result<Value, Error> {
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
        let shifts: Vec<Vec3> = rows.iter().copied().map(|d| Vec3::from(d) * factor).collect();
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
        .flat_map(|&v| joints[v].into_iter().zip(weights[v]))
        .filter(|&(_, weight)| weight > 0.0)
        .map(|(joint, _)| skeleton.names[usize::from(joint)].clone())
        .collect()
}

pub(crate) fn moved(tree: &PartTree, edited: &PartTree) -> Result<BTreeMap<String, Value>, Error> {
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

pub(crate) fn joints(tree: &PartTree, edited: &PartTree, tolerance: f32) -> Map<String, Value> {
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
        let before = &tree.parts[path];
        if mesh.positions == before.positions && mesh.morphs == before.morphs {
            continue;
        }
        let twins = position_remap(&before.positions);
        for (index, (name, _)) in mesh.morphs.iter().enumerate() {
            let contacts = surface::contacts(before, index, gap, &twins);
            let openings: Vec<f32> = contacts
                .iter()
                .map(|contact| (surface::gap(before, index, contact), surface::gap(mesh, index, contact)))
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

pub(crate) fn receipt(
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
    let mut receipt = Receipt::new(DEFORM.name, tree, edited);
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
        && tree.parts.values().any(crate::sculpt::has_layers)
    {
        let edit = deform(tree, request, set)?;
        return Ok(part(&edit.value, path)?.positions.to_vec());
    }
    let (spec, _) = spec(request, set)?;
    let bones = &request.mapping.unwrap_or(&tree.mapping).bones;
    let (base, _) = crate::sculpt::peel(tree)?;
    let field = resolve(&base, &spec, bones, set.tolerance).map_err(input)?;
    let path = path.map(parse).transpose()?;
    kata_kernel::field::displace_points(&base, &field, path.as_ref(), points, TOOLS, set.folds).map_err(input)
}

fn stamped(
    tree: &PartTree,
    path: &SemanticPath,
    mut mesh: Mesh,
    op: &'static str,
    params: Value,
) -> Result<Edit, Error> {
    let before = &tree.parts[path];
    let on = before.source.as_ref().map(|source| json!(source));
    let mut params = params;
    params["on"] = json!(on);
    stamp(&mut mesh, op, params);
    let mut edited = tree.clone();
    edited.parts.insert(path.clone(), mesh);
    let receipt = Receipt::new(op, tree, &edited).with("moved", moved(tree, &edited)?);
    Ok(receipt.into_edit(edited))
}

pub fn attach(tree: &PartTree, path: &str, surface: &str, region: Option<&str>) -> Result<Edit, Error> {
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    let target = part(tree, surface)?;
    let projector = Projector::new(target, region).map_err(|e| Error::Input(format!("{surface}: {e}")))?;
    let anchors: Vec<_> = mesh.positions.iter().map(|&p| projector.closest(p).anchor).collect();
    let offsets: Vec<_> = anchors
        .iter()
        .zip(mesh.positions.iter())
        .map(|(&anchor, &p)| surface::offset(target, anchor, p.into()))
        .collect::<Result<_, _>>()
        .map_err(input)?;
    let mut attached_mesh = mesh.clone();
    attached_mesh
        .attributes
        .extend(surface::attachments(&anchors, &offsets));
    let params = json!({"surface": surface, "region": region});
    let edit = stamped(tree, &key, attached_mesh, ATTACH.name, params)?;
    let value = attached(edit.value, &key, Some(&parse(surface)?));
    let mut receipt = edit.receipt;
    receipt.diff = diff(tree, &value);
    Ok(receipt.into_edit(value))
}

pub fn follow(tree: &PartTree, path: &str, was: &PartTree) -> Result<Edit, Error> {
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    let attachment = tree
        .relations
        .attachments
        .iter()
        .find(|attachment| attachment.part == key)
        .ok_or_else(|| Error::Input(format!("{path} is attached to no surface; attach it first")))?;
    let rows = surface::anchors(mesh)
        .ok_or_else(|| Error::Input(format!("{path} has no _ANCHOR and _OFFSET attributes; attach it first")))?;
    let target = part(tree, attachment.surface.as_str())?;
    let old = part(was, attachment.surface.as_str())?;
    let shifts: Vec<Vec3> = rows
        .iter()
        .map(|&(anchor, offset)| surface::follow(target, old, anchor, offset))
        .collect::<Result<_, _>>()
        .map_err(input)?;
    let Some(followed) = displace_mesh(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok(Receipt::new(FOLLOW.name, tree, tree)
            .with("moved", json!({}))
            .into_edit(tree.clone()));
    };
    let params = json!({"surface": attachment.surface});
    stamped(tree, &key, followed, FOLLOW.name, params)
}

pub fn clearance(
    tree: &PartTree,
    path: &str,
    surface: &str,
    clearance: &Profile,
    region: Option<&str>,
) -> Result<Edit, Error> {
    let key = parse(path)?;
    let mesh = part(tree, path)?;
    let target = part(tree, surface)?;
    let projector = Projector::new(target, region).map_err(|e| Error::Input(format!("{surface}: {e}")))?;
    let wanted = clearance
        .values("clearance", mesh.positions.len())
        .map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let shifts: Vec<Vec3> = mesh
        .positions
        .iter()
        .zip(&wanted)
        .map(|(&p, &wanted)| {
            let hit = projector.closest(p);
            let point = Vec3::from(p);
            let foot = Vec3::from(hit.point);
            let (signed, outward) = if let Some(signed) = hit.signed_distance.filter(|s| *s != 0.0) {
                (signed, (point - foot) / signed)
            } else {
                let normal = surface::frame(target, hit.anchor)?.1.0[2];
                ((point - foot).dot(normal), normal)
            };
            Ok(outward * (wanted - signed).max(0.0))
        })
        .collect::<Result<_, String>>()
        .map_err(input)?;
    let Some(cleared) = displace_mesh(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok(Receipt::new(CLEARANCE.name, tree, tree)
            .with("moved", json!({}))
            .into_edit(tree.clone()));
    };
    let params = json!({"surface": surface, "clearance": clearance, "region": region});
    stamped(tree, &key, cleared, CLEARANCE.name, params)
}

/// The field, controls, control set and mapping deform and `deform_displace` share.
struct Shared {
    field: Option<FieldSpec>,
    controls: Option<BTreeMap<String, f64>>,
    set: ControlSet,
    mapping: Option<Mapping>,
}

impl Shared {
    fn read(args: &crate::Args<'_>) -> Result<Self, Error> {
        Ok(Self {
            field: args.json_opt("field")?,
            controls: args.json_opt("controls")?,
            set: control_set(args.json_opt("control_set")?)?,
            mapping: args.json_opt("mapping")?,
        })
    }

    fn request(&self) -> Request<'_> {
        Request {
            field: self.field.as_ref(),
            controls: self.controls.as_ref(),
            mapping: self.mapping.as_ref(),
            ..Request::default()
        }
    }
}

fn displacements(args: &crate::Args<'_>) -> Result<Option<Displacements>, Error> {
    match args.get("displacements") {
        crate::Arg::Map(entries) => entries
            .iter()
            .map(|(path, rows)| match rows {
                crate::Arg::F32(rows) => Ok((
                    path.clone(),
                    rows.rows::<3>(&format!("displacements[{path}]"))?.to_vec(),
                )),
                _ => Err(Error::Input(format!("displacements[{path}] needs a float32 array"))),
            })
            .collect::<Result<_, _>>()
            .map(Some),
        _ => args.json_opt("displacements"),
    }
}

fn run_deform(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shared = Shared::read(args)?;
    let displacements = displacements(args)?;
    let request = Request {
        displacements: displacements.as_ref(),
        transport: args.json_opt("transport")?,
        ..shared.request()
    };
    deform(args.character("character")?, &request, &shared.set).map(crate::Out::edit)
}

fn run_displace(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shared = Shared::read(args)?;
    let points = args.f32("points")?.rows::<3>("points")?;
    let moved = displace(
        args.character("character")?,
        points,
        &shared.request(),
        args.str_opt("path")?,
        &shared.set,
    )?;
    Ok(crate::Out::rows(&moved))
}

fn run_attach(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    attach(
        args.character("character")?,
        args.str("path")?,
        args.str("surface")?,
        args.str_opt("region")?,
    )
    .map(crate::Out::edit)
}

fn run_follow(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    follow(args.character("character")?, args.str("path")?, args.character("was")?).map(crate::Out::edit)
}

fn run_clearance(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    clearance(
        args.character("character")?,
        args.str("path")?,
        args.str("surface")?,
        &args.json("clearance")?,
        args.str_opt("region")?,
    )
    .map(crate::Out::edit)
}

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "deform",
    summary: "reshape the rest shape with fields and controls, and keep parts on surfaces",
    ops: &[
        crate::Op::new(DEFORM, run_deform),
        crate::Op::new(DISPLACE, run_displace),
        crate::Op::new(CONTROL_SET, |_| Ok(crate::Out::Json(SET.to_owned()))),
        crate::Op::new(ATTACH, run_attach),
        crate::Op::new(FOLLOW, run_follow),
        crate::Op::new(CLEARANCE, run_clearance),
    ],
};
