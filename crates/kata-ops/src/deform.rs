use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_face::TOOLS;
use kata_kernel::field::{Diagnostics, FieldError, carry};
pub use kata_kernel::spec::FieldSpec;
use kata_kernel::spec::{Bones, Control, Measure, controls, measure, resolve};
use kata_kernel::surface;
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_model::{Mapping, Mesh, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::modeling::{attached, stamp};
use super::{CHARACTER, Error, Footprint, MAPPING, OpSpec, PATH, Param, diff, from_json, param, parse, part};

pub const BODY: &str = include_str!("../../../assets/body.json");

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        input(error)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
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

impl Request<'_> {
    fn bones(&self) -> Bones {
        self.mapping.map_or_else(Bones::new, |mapping| mapping.bones.clone())
    }
}

const FIELD: Param = Param {
    default: Some("None"),
    ..param(
        "field",
        "{terms: [TERM], parts: [PATH] (None: every part), joints: [JOINT] (None: every joint), rigid: [{joint, \
         parts}] (omitted uses rigid attachments grouped by joint), changes: [intended measures]}, a JSON file in the CLI. TERM is {at: POINT, frame: \
         world | {joint: JOINT} | {along: {from: POINT, to: POINT, up}} | {axes: [x, y, z]}, space: a frame for the motion (None: \
         frame), extent: meters | [POINT, POINT], shape: [x, y, z] (multiplies extent per frame axis), falloff: [full, \
         none] in reaches, pivot: [x, y, z] in space from at, move: [x, y, z] meters in space, scale: [x, y, z] \
         fractions about pivot, turn: {axis in space, degrees} about pivot, parts: [PATH], geodesic: [PATH], mirror: bool, group: NAME}. POINT is \
         {landmark: [PATH, NAME]} (a numbered prefix averages), {region: [PATH, NAME]} (mean of its vertices), {joint: \
         JOINT} or {point: [x, y, z]}. An along frame uses the direction from the first point to the second, \
         orthogonalized up and their cross product. Explicit axes must be orthonormal and right-handed. \
         A group blends terms smoothly by weight. Groups add. Mirror reflects a term across the midplane. \
         Geodesic uses triangle chords from the nearest referenced vertex or the anchor region on each listed part. \
         Unreachable components get zero weight",
    )
};
const CONTROLS: Param = Param {
    default: Some("None"),
    ..param(
        "controls",
        "{control: value} from the body set (deform_controls), a JSON file in the CLI; each adds its terms times the \
         value to the field and declares its changes; values outside the typical range are hinted",
    )
};
const BODY_SET: Param = Param {
    default: Some("None"),
    ..param(
        "body",
        "the control set: {folds, gap, tolerance, controls, measures}, a JSON file in the CLI; None is \
         deform_controls",
    )
};
const BONES: Param = Param {
    default: Some("None"),
    help: "{bones: {Kata joint: rig joint}}, a JSON file in the CLI. Joint names in fields, controls and measures \
           resolve through bones first. For example map thigh.L and shin.L to the source rig's left thigh and shin. \
           None uses literal names",
    ..MAPPING
};
const REGION: Param = Param {
    default: Some("None"),
    ..param("region", "a face region of surface; None uses every face")
};
const SURFACE: Param = param("surface", "the part to attach to, like body");

pub const DEFORM: OpSpec = OpSpec {
    name: "deform",
    summary: "Reshape the rest shape of an assembled character with a field (and controls) or per-vertex displacements. \
              Each term moves, scales or turns points about its pivot in its frame, fully within falloff[0] reaches \
              of at and fading smoothly to nothing at falloff[1], where reach is extent times shape. Morph targets go \
              through the same field, rigid groups move by one fitted similarity, joints move with nearby skin and \
              inverse binds follow. Returns the character and a receipt: diff, hints, defaults, moved vertices per \
              part, bound (largest move), joints (world moves), joint_skin_mismatch (distance in meters above tolerance), \
              unreachable (fraction of referenced rows per geodesic term), folds (sampled minimum determinant, inverted \
              and collapsed triangle counts, applied factor and backtracks), measures (before, after) of the body set, unmeasured, \
              undeclared_measures (measures moved though not declared in changes), unclosed (points that met a surface within gap in \
              a morph target and moved more than gap away from it) and, with displacements, transport (what the policy did not carry)",
    params: &[
        CHARACTER,
        FIELD,
        CONTROLS,
        Param {
            default: Some("None"),
            ..param(
                "displacements",
                "{path: (N, 3)} meters per vertex, a JSON file in the CLI; applied after the field",
            )
        },
        Param {
            default: Some("None"),
            ..param(
                "transport",
                "how displacements reach morph targets: surface (a target takes the displacement at its closest \
                 point on the part's rest surface, so a blink that lands on the lower lid stays on it) or vertex (a \
                 target keeps its vertex's displacement); None is surface",
            )
        },
        BODY_SET,
        BONES,
    ],
    footprint: Footprint {
        changes: &[
            "<covered parts>/positions",
            "<covered parts>/normals",
            "<covered parts>/morphs",
            "<covered parts>/source",
            "skeleton/translations",
            "skeleton/inverse_binds",
            "skeleton/bind_reference",
        ],
        knock_on: &[
            "morph deltas store displaced target minus displaced rest. Check intermediate blends separately",
            "joints follow nearby skinned vertices under the same masks and geodesic weights. Rigid group joints \
             follow the fitted similarity. Inverse binds retain the original rest transform",
            "hair and garments in parts follow by the same field; for large edits leave them out, then follow, \
             clearance and transfer_weights",
            "displacements move only their parts: joints, rigid groups and attached parts are not carried and are \
             listed under transport",
        ],
        side_effects: &[
            "rigid groups can carry vertices beyond the falloff. Authored normals turn with the surface",
            "backtracks the edit if a sampled fold is found. Use check for intersections",
        ],
    },
};

pub const DISPLACE: OpSpec = super::op(
    "deform_displace",
    "Where these points would go under deform with this field and controls; with path, that part's masks, rigid group \
     and geodesic distance (interpolated on the rest surface) apply, so the part's own positions come back as deform \
     would move them; None applies every term",
    &[
        CHARACTER,
        param("points", "points (N, 3), a JSON file in the CLI"),
        FIELD,
        CONTROLS,
        Param {
            default: Some("None"),
            ..PATH
        },
        BODY_SET,
        BONES,
    ],
    &[],
);

pub const CONTROL_SET: OpSpec = super::op(
    "deform_controls",
    "The bundled body control set: controls (help, unit, typical range, terms per unit, the measures each changes), \
     measures (span between two points, height of a point, width of a region in a band at a point), gap for \
     unclosed, tolerance for measures and joint motion, folds for sampling and backtracking",
    &[],
    &[],
);

pub const ATTACH: OpSpec = OpSpec {
    footprint: Footprint {
        changes: &[
            "<path>/attributes._ANCHOR",
            "<path>/attributes._OFFSET",
            "relations/attachments",
        ],
        knock_on: &[],
        side_effects: &["replaces the part's earlier anchors, including a hair guide's shared root anchor"],
    },
    ..super::op(
        "attach",
        "Attach every vertex of a part to its closest point on a surface part: _ANCHOR (face, barycentric) and \
         _OFFSET (the offset in that face's frame: first edge, across, normal) per vertex, and an attachment \
         relation, so follow can put it back after the surface changes",
        &[CHARACTER, PATH, SURFACE, REGION],
        &[],
    )
};

pub const FOLLOW: OpSpec = OpSpec {
    footprint: Footprint {
        changes: &["<path>/positions", "<path>/normals", "<path>/source"],
        knock_on: &["morph deltas stay as they are"],
        side_effects: &[
            "joints are not moved, a hair chain's included; deform moves them with the field",
            "points keep their offsets, so a surface that bulges toward them can still reach them; run clearance",
            "offsets rotate with the face and keep their length under stretch",
        ],
    },
    ..super::op(
        "follow",
        "Add the change in anchor position and rotated offset since was to each attached vertex. Unchanged faces give exactly zero motion. Returns the character and a receipt with diff and moved",
        &[
            CHARACTER,
            PATH,
            param(
                "was",
                "the character before the surface changed, with the same attached faces",
            ),
        ],
        &[],
    )
};

pub const CLEARANCE: OpSpec = OpSpec {
    footprint: Footprint {
        changes: &["<path>/positions", "<path>/normals", "<path>/source"],
        knock_on: &["attachments keep their old offsets; attach again to record the new ones"],
        side_effects: &["only pushes out; points already clear stay bit for bit"],
    },
    ..super::op(
        "clearance",
        "Push vertices of a part that are nearer than clearance to a surface part out to clearance from it, along \
         the line from their closest point (out of a closed surface when inside it; along the face normal on open regions or at contact). Returns the character and a receipt: diff and moved",
        &[
            CHARACTER,
            PATH,
            SURFACE,
            param("clearance", "meters: one number or one per vertex"),
            REGION,
        ],
        &[],
    )
};

fn input(error: impl std::fmt::Display) -> Error {
    Error::Input(error.to_string())
}

pub fn body(body: Option<Body>) -> Result<Body, Error> {
    if let Some(body) = body {
        return Ok(body);
    }
    let mut bundled: Body = from_json("bundled body controls", BODY)?;
    bundled.bundled = true;
    Ok(bundled)
}

fn spec(request: &Request, body: &Body) -> Result<(FieldSpec, Vec<String>), Error> {
    if !body.gap.is_finite() || body.gap < 0.0 || !body.tolerance.is_finite() || body.tolerance < 0.0 {
        return Err(input("gap and tolerance must be finite and non-negative"));
    }
    let mut spec = request.field.cloned().unwrap_or_default();
    let Some(values) = request.controls else {
        return Ok((spec, Vec::new()));
    };
    let (more, hints) = controls(&body.controls, values).map_err(input)?;
    spec.terms.extend(more.terms);
    spec.changes.extend(more.changes);
    Ok((spec, hints))
}

pub fn deform(tree: &PartTree, request: &Request, body: &Body) -> Result<(PartTree, Value), Error> {
    let (spec, hints) = spec(request, body)?;
    let bones = request.bones();
    let field = resolve(tree, &spec, &bones, body.tolerance).map_err(input)?;
    let mut info = Diagnostics::default();
    let mut defaults = Vec::new();
    if body.bundled {
        defaults.push("body: bundled".to_owned());
    }
    if request.displacements.is_some() && request.transport.is_none() {
        defaults.push("transport: surface".to_owned());
    }
    let mut transport = None;
    let (mut edited, folds) = kata_kernel::fold::guard(tree, body.folds, |factor, samples| -> Result<_, Error> {
        info = Diagnostics::default();
        let mut edited = kata_kernel::field::apply(tree, &field, TOOLS, body.folds, factor, samples, &mut info)?;
        if factor == 0.0 {
            transport = None;
            return Ok(edited);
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
        Ok(edited)
    })?;
    let counts: Option<BTreeMap<&String, usize>> = request
        .displacements
        .map(|arrays| arrays.iter().map(|(path, rows)| (path, rows.len())).collect());
    for (path, mesh) in &mut edited.parts {
        let before = &tree.parts[path];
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
    let mut receipt = receipt(tree, &edited, body, &bones, &spec.changes)?;
    receipt["folds"] = json!(folds);
    receipt["unreachable"] = json!(info.unreachable);
    receipt["joint_skin_mismatch"] = json!(info.joint_skin_mismatch);
    receipt["hints"] = json!(hints);
    receipt["defaults"] = json!(defaults);
    if let Some(transport) = transport {
        receipt["transport"] = transport;
    }
    Ok((edited, receipt))
}

fn displace_parts(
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
                carry(mesh, &|vertex, _| shifts[vertex])
            }
            Transport::Surface => {
                let projector = Projector::new(mesh, None).map_err(|e| Error::Input(format!("{path}: {e}")))?;
                carry(mesh, &|vertex, p| {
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

fn joints(tree: &PartTree, edited: &PartTree, tolerance: f32) -> Map<String, Value> {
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

fn receipt(tree: &PartTree, edited: &PartTree, body: &Body, bones: &Bones, changes: &[String]) -> Result<Value, Error> {
    let moved = moved(tree, edited)?;
    let bound = moved
        .values()
        .filter_map(|part| part["max"].as_f64())
        .fold(0.0, f64::max);
    let mut measures = Map::new();
    let mut unmeasured = Map::new();
    for (name, spec) in &body.measures {
        match (measure(tree, bones, spec), measure(edited, bones, spec)) {
            (Ok(was), Ok(now)) => {
                if (now - was).abs() > body.tolerance {
                    measures.insert(name.clone(), json!([was, now]));
                }
            }
            (Err(error), _) | (_, Err(error)) => {
                unmeasured.insert(name.clone(), json!(error.0));
            }
        }
    }
    let undeclared_measures: Vec<&String> = measures.keys().filter(|name| !changes.contains(name)).collect();
    Ok(json!({
        "diff": diff(tree, edited),
        "moved": moved,
        "bound": bound,
        "joints": joints(tree, edited,body.tolerance),
        "measures": measures,
        "unmeasured": unmeasured,
        "undeclared_measures": undeclared_measures,
        "unclosed": unclosed(tree, edited, body.gap),
    }))
}

pub fn displace(
    tree: &PartTree,
    points: &[[f32; 3]],
    request: &Request,
    path: Option<&str>,
    body: &Body,
) -> Result<Vec<[f32; 3]>, Error> {
    let (spec, _) = spec(request, body)?;
    let field = resolve(tree, &spec, &request.bones(), body.tolerance).map_err(input)?;
    let path = path.map(parse).transpose()?;
    kata_kernel::field::displace_points(tree, &field, path.as_ref(), points, TOOLS, body.folds).map_err(input)
}

fn stamped(
    tree: &PartTree,
    path: &SemanticPath,
    mut mesh: Mesh,
    op: &str,
    params: Value,
) -> Result<(PartTree, Value), Error> {
    let before = &tree.parts[path];
    let on = before.source.as_ref().map(|source| json!(source));
    let mut params = params;
    params["on"] = json!(on);
    stamp(&mut mesh, op, params);
    let mut edited = tree.clone();
    edited.parts.insert(path.clone(), mesh);
    let receipt = json!({"diff": diff(tree, &edited), "moved": moved(tree, &edited)?});
    Ok((edited, receipt))
}

pub fn attach(tree: &PartTree, path: &str, surface: &str, region: Option<&str>) -> Result<(PartTree, Value), Error> {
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
    let (edited, receipt) = stamped(tree, &key, attached_mesh, ATTACH.name, params)?;
    Ok((attached(edited, &key, Some(&parse(surface)?)), receipt))
}

pub fn follow(tree: &PartTree, path: &str, was: &PartTree) -> Result<(PartTree, Value), Error> {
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
    let Some(followed) = carry(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok((tree.clone(), json!({"diff": diff(tree, tree), "moved": {}})));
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
) -> Result<(PartTree, Value), Error> {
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
    let Some(cleared) = carry(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok((tree.clone(), json!({"diff": diff(tree, tree), "moved": {}})));
    };
    let params = json!({"surface": surface, "clearance": clearance, "region": region});
    stamped(tree, &key, cleared, CLEARANCE.name, params)
}
