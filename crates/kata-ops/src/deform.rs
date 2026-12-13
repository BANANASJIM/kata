use std::collections::{BTreeMap, BTreeSet};

use glam::Vec3;
use kata_kernel::field::{Tools, carry};
pub use kata_kernel::spec::FieldSpec;
use kata_kernel::spec::{Bones, Control, Measure, controls, measure, resolve};
use kata_kernel::surface;
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_model::{Mapping, Mesh, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

use super::modeling::{attached, stamp};
use super::{CHARACTER, Error, Footprint, MAPPING, OpSpec, PATH, Param, diff, from_json, param, parse, part};

pub const BODY: &str = include_str!("../../../assets/body.json");

const TOOLS: Tools = Tools {
    normals: vertex_normals,
    remap: position_remap,
};

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Body {
    pub iterations: usize,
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
         parts}], changes: [measure names you mean to move]}, a JSON file in the CLI. TERM is {at: POINT, frame: \
         world | {joint: JOINT} | {along: {from: POINT, to: POINT, up}} | {axes: [x, y, z]}, space: a frame for the motion (None: \
         frame), extent: meters | [POINT, POINT], shape: [x, y, z] (multiplies extent per frame axis), falloff: [full, \
         none] in reaches, pivot: [x, y, z] in space from at, move: [x, y, z] meters in space, scale: [x, y, z] \
         fractions about pivot, turn: {axis in space, degrees} about pivot, parts: [PATH], geodesic: [PATH], mirror: bool, group: NAME}. POINT is \
         {landmark: [PATH, NAME]} (a numbered prefix averages), {region: [PATH, NAME]} (mean of its vertices), {joint: \
         JOINT} or {point: [x, y, z]}. An along frame's first axis runs from from to to, its second is up made square \
         to it. Terms of one group blend (weighted mean times the strongest weight), groups add; mirror adds the \
         term's reflection across the midplane to its group. geodesic lists parts where distance runs along the \
         surface from the vertex nearest at (edge paths, so a little tighter than straight distance), so a field does \
         not jump a gap",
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
        "the control set: {iterations, gap, tolerance, controls, measures}, a JSON file in the CLI; None is \
         deform_controls",
    )
};
const BONES: Param = Param {
    default: Some("None"),
    help: "{bones: {humanoid bone: joint name}}, a JSON file in the CLI; joint names in the field, the controls and \
           the measures resolve through bones first, so the bundled controls (written with humanoid bone names) work \
           on any rig with a mapping; None takes joint names as they are",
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
              through the same field, rigid groups move by one fitted similarity, joints move with the field and \
              inverse binds follow. Returns the character and a receipt: diff, hints, defaults, moved vertices per \
              part, bound (largest move), joints (world moves), measures (before, after) of the body set, unmeasured, \
              surprises (measures moved though not declared in changes), unclosed (points that met a surface within gap in \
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
        ],
        knock_on: &[
            "morph deltas become displaced target minus displaced rest, so closures stay closed",
            "joints inside the field (all terms, part masks aside) move with it; rigid group joints move by their \
             similarity; inverse binds follow so the rest pose holds",
            "hair and garments in parts follow by the same field; for large edits leave them out, then follow, \
             clearance and transfer_weights",
            "displacements move only their parts: joints, rigid groups and attached parts are not carried and are \
             listed under transport",
        ],
        side_effects: &[
            "local: nothing beyond falloff[1] reaches moves, bit for bit",
            "steep falloffs with large values can fold the surface; check finds crossings",
        ],
    },
};

pub const DISPLACE: OpSpec = super::op(
    "deform_displace",
    "Where these points would go under deform with this field and controls; with path, that part's masks, rigid group \
     and geodesic distance (from each point's nearest vertex) apply, so the part's own positions come back as deform \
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
     unclosed, tolerance for measures, iterations for rigid fits",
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
            "a vertex whose surface did not change can still move by rounding, about 1e-7 m",
        ],
    },
    ..super::op(
        "follow",
        "Put each attached vertex of a part back on its surface: the anchor's point on the surface as it is now plus \
         the stored offset turned with the face. Returns the character and a receipt: diff and moved",
        &[CHARACTER, PATH],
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
         the line from their closest point (out of a closed surface when inside it; along the face normal when on \
         it). Returns the character and a receipt: diff and moved",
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
    body.map_or_else(|| from_json("bundled body controls", BODY), Ok)
}

fn spec(request: &Request, body: &Body) -> Result<(FieldSpec, Vec<String>), Error> {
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
    let field = resolve(tree, &spec, &bones, body.iterations).map_err(input)?;
    let mut edited = kata_kernel::field::apply(tree, &field, TOOLS).map_err(input)?;
    let mut defaults = Vec::new();
    let transport = request
        .displacements
        .map(|arrays| {
            let policy = request.transport.unwrap_or_else(|| {
                defaults.push("transport: surface".to_owned());
                Transport::default()
            });
            displace_parts(&mut edited, arrays, policy)
        })
        .transpose()?;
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
    let mut receipt = receipt(tree, &edited, body, &bones, &spec.changes);
    receipt["hints"] = json!(hints);
    receipt["defaults"] = json!(defaults);
    if let Some(transport) = transport {
        receipt["transport"] = transport;
    }
    Ok((edited, receipt))
}

fn displace_parts(edited: &mut PartTree, arrays: &Displacements, policy: Transport) -> Result<Value, Error> {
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
        let moved: Vec<usize> = (0..shifts.len()).filter(|&v| shifts[v] != Vec3::ZERO).collect();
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
                carry(mesh, &|vertex, _| shifts[vertex], TOOLS)
            }
            Transport::Surface => {
                let projector = Projector::new(mesh, None).map_err(|e| Error::Input(format!("{path}: {e}")))?;
                carry(
                    mesh,
                    &|vertex, p| {
                        if p == Vec3::from(mesh.positions[vertex]) {
                            return shifts[vertex];
                        }
                        let anchor = projector.closest(p.to_array()).anchor;
                        mesh.indices[anchor.face as usize]
                            .iter()
                            .zip(anchor.barycentric)
                            .map(|(&corner, weight)| shifts[corner as usize] * weight)
                            .sum()
                    },
                    TOOLS,
                )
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

pub(crate) fn moved(tree: &PartTree, edited: &PartTree) -> BTreeMap<String, Value> {
    edited
        .parts
        .iter()
        .filter_map(|(path, mesh)| {
            let steps: Vec<f32> = mesh
                .positions
                .iter()
                .zip(tree.parts.get(path)?.positions.iter())
                .map(|(&a, &b)| Vec3::from(a).distance(b.into()))
                .filter(|&step| step > 0.0)
                .collect();
            (!steps.is_empty()).then(|| {
                (
                    path.to_string(),
                    json!({"vertices": steps.len(), "max": steps.iter().copied().fold(0.0, f32::max)}),
                )
            })
        })
        .collect()
}

fn joints(tree: &PartTree, edited: &PartTree) -> Map<String, Value> {
    let (Some(old), Some(new)) = (&tree.skeleton, &edited.skeleton) else {
        return Map::new();
    };
    let (was, now) = (kata_kernel::world_matrices(old), kata_kernel::world_matrices(new));
    old.names
        .iter()
        .zip(was.iter().zip(now.iter()))
        .filter_map(|(name, (was, now))| {
            let shift = [now[0][3] - was[0][3], now[1][3] - was[1][3], now[2][3] - was[2][3]];
            (Vec3::from(shift) != Vec3::ZERO).then(|| (name.clone(), json!(shift)))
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
        for (index, (name, morph)) in mesh.morphs.iter().enumerate() {
            let was = &before.morphs[index].1;
            let touched = (0..was.positions.len()).any(|v| {
                Vec3::from(was.positions[v]) != Vec3::ZERO
                    && (Vec3::from(mesh.positions[v]) != Vec3::from(before.positions[v])
                        || Vec3::from(morph.positions[v]) != Vec3::from(was.positions[v]))
            });
            if !touched {
                continue;
            }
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

fn receipt(tree: &PartTree, edited: &PartTree, body: &Body, bones: &Bones, changes: &[String]) -> Value {
    let moved = moved(tree, edited);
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
    let surprises: Vec<&String> = measures.keys().filter(|name| !changes.contains(name)).collect();
    json!({
        "diff": diff(tree, edited),
        "moved": moved,
        "bound": bound,
        "joints": joints(tree, edited),
        "measures": measures,
        "unmeasured": unmeasured,
        "surprises": surprises,
        "unclosed": unclosed(tree, edited, body.gap),
    })
}

pub fn displace(
    tree: &PartTree,
    points: &[[f32; 3]],
    request: &Request,
    path: Option<&str>,
    body: &Body,
) -> Result<Vec<[f32; 3]>, Error> {
    let (spec, _) = spec(request, body)?;
    let field = resolve(tree, &spec, &request.bones(), body.iterations).map_err(input)?;
    let path = path.map(parse).transpose()?;
    kata_kernel::field::displace_points(tree, &field, path.as_ref(), points, TOOLS).map_err(input)
}

fn stamped(tree: &PartTree, path: &SemanticPath, mut mesh: Mesh, op: &str, params: Value) -> (PartTree, Value) {
    let before = &tree.parts[path];
    let on = before.source.as_ref().map(|source| json!(source));
    let mut params = params;
    params["on"] = json!(on);
    stamp(&mut mesh, op, params);
    let mut edited = tree.clone();
    edited.parts.insert(path.clone(), mesh);
    let receipt = json!({"diff": diff(tree, &edited), "moved": moved(tree, &edited)});
    (edited, receipt)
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
        .collect();
    let mut attached_mesh = mesh.clone();
    attached_mesh
        .attributes
        .extend(surface::attachments(&anchors, &offsets));
    let params = json!({"surface": surface, "region": region});
    let (edited, receipt) = stamped(tree, &key, attached_mesh, ATTACH.name, params);
    Ok((attached(edited, &key, Some(&parse(surface)?)), receipt))
}

pub fn follow(tree: &PartTree, path: &str) -> Result<(PartTree, Value), Error> {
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
    let shifts: Vec<Vec3> = rows
        .iter()
        .zip(mesh.positions.iter())
        .map(|(&(anchor, offset), &p)| surface::place(target, anchor, offset) - Vec3::from(p))
        .collect();
    let Some(followed) = carry(mesh, &|vertex, _| shifts[vertex], TOOLS) else {
        return Ok((tree.clone(), json!({"diff": diff(tree, tree), "moved": {}})));
    };
    let params = json!({"surface": attachment.surface});
    Ok(stamped(tree, &key, followed, FOLLOW.name, params))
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
            let signed = hit.signed_distance.unwrap_or(hit.distance);
            if signed >= wanted {
                return Vec3::ZERO;
            }
            let (point, foot) = (Vec3::from(p), Vec3::from(hit.point));
            let outward = if hit.distance == 0.0 {
                surface::frame(target, &target.positions, hit.anchor).1.0[2]
            } else {
                (point - foot) / signed
            };
            foot + outward * wanted - point
        })
        .collect();
    let Some(cleared) = carry(mesh, &|vertex, _| shifts[vertex], TOOLS) else {
        return Ok((tree.clone(), json!({"diff": diff(tree, tree), "moved": {}})));
    };
    let params = json!({"surface": surface, "clearance": clearance, "region": region});
    Ok(stamped(tree, &key, cleared, CLEARANCE.name, params))
}
