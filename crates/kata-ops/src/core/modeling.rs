use kata_kernel::weights::{Weights, transfer};
use kata_lib::project::{Projection, Projector};
use kata_model::{Attachment, CHARACTER_TY, EDIT_TY, FACES_TY, POINTS_TY, SemanticPath, Source, Ty};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use crate::receipt::{Edit, Receipt};
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Error, Footprint, Mesh, OpSpec, Param, PartTree, insert_part, parse, part};

const POINTS: Param = param("points", "query points (N, 3), a JSON file in the CLI")
    .of(POINTS_TY)
    .unit("m");
const REGION: Param = param("region", "optional named face region in path; None uses all triangles")
    .of(Ty::Str)
    .optional();
const SKIN: Ty = Ty::Map(&Ty::Array("any", &["N"]));

pub const CLOSEST: OpSpec = op(
    "closest_points",
    "Closest point, original face, barycentric coordinates, distance and signed_distance for each query. Negative \
     inside a closed outward-wound surface, NaN (JSON null) for open or invalid topology. Python also accepts \
     (positions, faces, points) arrays.",
    &[
        CHARACTER
            .of(Ty::Union(&[CHARACTER_TY, POINTS_TY]))
            .unit("m, when positions are given"),
        PATH.of(Ty::Union(&[Ty::Str, FACES_TY]))
            .unit("vertex index, when faces are given"),
        POINTS,
        REGION,
    ],
    &[],
)
.returns(SKIN)
.errors(&["invalid_input", "unknown_part"]);

pub const TRANSFER: OpSpec = op(
    "transfer_weights",
    "Closest-face barycentric skin per query: joints, normalized weights and dropped mass before normalization. Zero \
     rows stay zero with dropped=1. Duplicate joints sum before retaining the four strongest (ties by joint index).",
    &[CHARACTER, PATH, POINTS, REGION],
    &[],
)
.returns(SKIN)
.errors(&["invalid_input", "unknown_part"]);

pub const HAIR: OpSpec = OpSpec::new(
    "hair_cards",
    "Return a character with one UV strip mesh, a region per guide and optional named chains. V \
             follows arc length. _HAIR_FLOW points down V.",
    &[
        CHARACTER,
        PATH,
        param(
            "group",
            "JSON object (file in CLI): {material: optional material name, head: JOINT or null (unskinned), guides: {NAME: {points: [[x,y,z],...], \
             width, thickness, twist, across (perpendicular fallback), sides for thick sections, section: optional OPEN array of [across, depth] in half-width and half-thickness units overriding sides}}, chains: {NAME: \
             {guides: [driver,...], joints: [root,...]}}, surface: {part: PATH, region} (optional)}. Profiles are \
             numbers or one value per point. Each chain follows its first guide in equal arc intervals. Unlisted \
             guides follow head. With surface, every vertex of a guide is attached to the surface point closest to \
             the guide's first point, for follow.",
        )
        .of(Ty::Object("HairGroup"))
        .defaults(group_defaults)
        .unit("width and thickness are full diameters in meters; twist is degrees around the guide"),
    ],
)
.footprint(Footprint {
    changes: &["<path>/*", "skeleton/*"],
    knock_on: &[
        "appends <path>.<chain>.<joint> under head; weights progress from head to the last joint",
        "with surface: _ANCHOR (face, barycentric) and _OFFSET (in the face's frame) per vertex, and an attachment \
         relation to the surface part",
    ],
    side_effects: &["nonzero thickness without section switches two columns to sides+1; strips may cross each other or the body"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "edit = kata.hair_cards(character, \"hair.lock\", {\"head\": \"head\", \"guides\": {\"lock\": {\"points\": [[0, \
     1.7, 0.07], [0.01, 1.56, 0.11]], \"width\": 0.03}}})",
]);

pub const GARMENT: OpSpec = OpSpec::new(
    "garment_shell",
    "Loft a UV shell with uncapped ends. Transfer skin from the body if present. V runs from first to last row.",
    &[
        CHARACTER,
        PATH,
        param(
            "shell",
            "JSON object (file in CLI): {body: PATH, region, layer: integer, open, optional blend, rows: [{points: \
             [[x,y,z],...], clearance: number or one per point},...]}. Use matching rows, no repeated seam point. \
             Row direction cross column direction faces outward. Open cuts the seam. Blend {target, amount} mixes \
             closest skin toward a joint name or {from, to, amount} of two targets. Each amount is a number, one \
             value per input point in row order, or {ramps: [{axis: x|y|z, start, end}, ...]}. Ramps multiply, each \
             rising from 0 to 1 over the specified fitted position interval in meters. Amounts clamp to [0,1].",
        )
        .of(Ty::Object("GarmentShell"))
        .defaults(shell_defaults)
        .unit("clearance in meters is a minimum at control points; higher layers are outer"),
    ],
)
.footprint(Footprint {
    changes: &["<path>/*"],
    knock_on: &[
        "skin uses the closest triangle in body/region and records mass beyond four joints in _DROPPED_WEIGHT (1 on \
         unweighted rows)",
        "each vertex is attached to its closest body/region point: _ANCHOR (face, barycentric) and _OFFSET (in the \
         face's frame), plus an attachment relation to body, for follow",
    ],
    side_effects: &[
        "open regions have unsigned distance; authored side determines offset. The receipt warns when clearance cannot \
         be verified (open body, with how many vertices lie behind its face normals) or is violated. Check faces, \
         concavities and poses for crossings. Layer order is metadata.",
    ],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "edit = kata.garment_shell(character, \"cloth.collar\", {\"body\": \"body\", \"layer\": 1, \"rows\": \
     rows})\nprint(edit.receipt.losses)",
]);

fn projector(mesh: &Mesh, path: &str, region: Option<&str>) -> Result<Projector, Error> {
    Projector::new(mesh, region).map_err(|e| Error::Input(format!("{path}: {e}")))
}

pub fn closest_points(
    tree: &PartTree,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Projection>, Error> {
    project_points(part(tree, path)?, path, points, region)
}

pub fn project_points(
    mesh: &Mesh,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Projection>, Error> {
    let surface = projector(mesh, path, region)?;
    Ok(points.iter().map(|&p| surface.closest(p)).collect())
}

pub fn transfer_weights(
    tree: &PartTree,
    path: &str,
    points: &[[f32; 3]],
    region: Option<&str>,
) -> Result<Vec<Weights>, Error> {
    let mesh = part(tree, path)?;
    let surface = projector(mesh, path, region)?;
    points
        .iter()
        .enumerate()
        .map(|(i, &point)| {
            transfer(mesh, surface.closest(point).anchor).map_err(|e| Error::Input(format!("{path} query {i}: {e}")))
        })
        .collect()
}

pub fn typed<T: DeserializeOwned>(flag: &str, raw: &Value) -> Result<T, Error> {
    T::deserialize(raw).map_err(|e| Error::Input(format!("{flag}: {e}")))
}

/// Hair cards from guides, with a receipt of the defaults the group took.
pub fn hair_cards(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let edited = cards(tree, path, &typed("group", raw)?)?;
    Ok(generation_receipt(HAIR.name, tree, &edited, path, "group", raw)?.into_edit(edited))
}

/// A lofted shell, with a receipt of the defaults it took and the skin it lost.
pub fn garment_shell(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let shell_value: kata_garment::Shell = typed("shell", raw)?;
    let edited = shell(tree, path, &shell_value)?;
    let mut receipt = generation_receipt(GARMENT.name, tree, &edited, path, "shell", raw)?;
    let audit = kata_garment::audit(
        part(tree, shell_value.body.as_str())?,
        &shell_value,
        part(&edited, path)?,
    )
    .map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let body = &shell_value.body;
    if audit.unknown > 0 {
        receipt.warnings.push(format!(
            "{path}: clearance unverified for {} of {} vertices: {body} is an open surface, so it has no signed \
             distance; {} of them lie behind its face normals",
            audit.unknown, audit.vertices, audit.behind
        ));
    }
    if audit.short > 0 {
        receipt.warnings.push(format!(
            "{path}: {} of {} vertices are closer to {body} than their clearance or behind it, by up to {:.2} mm",
            audit.short,
            audit.vertices,
            -audit.margin * 1000.0
        ));
    }
    Ok(receipt.with("clearance", audit).into_edit(edited))
}

fn cards(tree: &PartTree, path: &str, group: &kata_hair::Group) -> Result<PartTree, Error> {
    let path = parse(path)?;
    let surface = group
        .surface
        .as_ref()
        .map(|surface| part(tree, surface.part.as_str()))
        .transpose()?;
    let (mesh, skeleton) = kata_hair::cards(&path, group, tree.skeleton.as_ref(), surface)
        .map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let tree = PartTree {
        skeleton,
        ..tree.clone()
    };
    let surface = group.surface.as_ref().map(|surface| &surface.part);
    generated(attached(tree, &path, surface), path, mesh, &HAIR, group)
}

pub fn attached(mut tree: PartTree, path: &SemanticPath, surface: Option<&SemanticPath>) -> PartTree {
    tree.relations.attachments.retain(|attachment| attachment.part != *path);
    if let Some(surface) = surface {
        tree.relations.attachments.push(Attachment {
            part: path.clone(),
            surface: surface.clone(),
        });
    }
    tree
}

fn shell(tree: &PartTree, path: &str, shell: &kata_garment::Shell) -> Result<PartTree, Error> {
    let body = part(tree, shell.body.as_str())?;
    let names = tree.skeleton.as_ref().map_or(&[][..], |s| &s.names);
    let mesh = kata_garment::loft(body, names, shell).map_err(|e| Error::Input(format!("{path}: {e}")))?;
    let path = parse(path)?;
    generated(
        attached(tree.clone(), &path, Some(&shell.body)),
        path,
        mesh,
        &GARMENT,
        shell,
    )
}

pub fn generated(
    tree: PartTree,
    path: SemanticPath,
    mut mesh: Mesh,
    op: &OpSpec,
    params: &impl Serialize,
) -> Result<PartTree, Error> {
    let field = op.params.last().expect("generator parameters").name;
    stamp(&mut mesh, op.name, json!({"path":path, (field):params}));
    insert_part(tree, path, mesh)
}

pub fn stamp(mesh: &mut Mesh, op: &str, params: Value) {
    mesh.source = Some(Source { op: op.into(), params }.into());
}

pub fn mark_edited(mesh: &mut Mesh) {
    stamp(mesh, "agent", json!({}));
}

/// A source owns the data its op produced; appearance (material, layer) and the source itself stay editable.
///
/// Replacing owned data under an unchanged generator source turns it into `agent`, recording what changed.
pub fn invalidate(old: &Mesh, mesh: &mut Mesh) {
    let owned = [
        ("positions", old.positions == mesh.positions),
        ("indices", old.indices == mesh.indices),
        ("polygon_sizes", old.polygon_sizes == mesh.polygon_sizes),
        ("point_ids", old.point_ids == mesh.point_ids),
        ("face_ids", old.face_ids == mesh.face_ids),
        ("normals", old.normals == mesh.normals),
        ("uvs", old.uvs == mesh.uvs),
        ("joints", old.joints == mesh.joints),
        ("weights", old.weights == mesh.weights),
        ("attributes", old.attributes == mesh.attributes),
        ("morphs", old.morphs == mesh.morphs),
        ("regions", old.regions == mesh.regions),
        ("landmarks", old.landmarks == mesh.landmarks),
    ];
    let changed: Vec<_> = owned.iter().filter(|(_, same)| !same).map(|(name, _)| name).collect();
    if let Some(was) = old.source.as_ref().filter(|source| source.op != "agent")
        && !changed.is_empty()
        && mesh.source == old.source
    {
        // Hair controls address chart vertices independently of their skin. Record a
        // skin override so edits can keep those rows and disclose a sampling change.
        if was.op == crate::hair::LAYOUT.name
            && was.params.is_object()
            && changed.iter().all(|key| matches!(**key, "joints" | "weights"))
        {
            let mut source = was.as_ref().clone();
            source.params["skin_override"] = json!(true);
            mesh.source = Some(source.into());
            return;
        }
        let mut params = json!({"changed": changed, "was": was.op});
        if crate::garment::source(old).is_ok() {
            params["on"] = json!(was);
        }
        stamp(mesh, "agent", params);
    }
}

pub fn generation_receipt(
    op: &'static str,
    tree: &PartTree,
    edited: &PartTree,
    path: &str,
    flag: &str,
    raw: &Value,
) -> Result<Receipt, Error> {
    let mut receipt = Receipt::new(op, tree, edited);
    let mesh = part(edited, path)?;
    let source = mesh
        .source
        .as_ref()
        .ok_or_else(|| Error::Input(format!("{path} has no source")))?;
    flatten(flag, &defaults_used(raw, &source.params[flag]), &mut receipt.defaults);
    if let Some(loss) = mesh.attributes.get(kata_model::DROPPED_WEIGHT) {
        let unweighted = mesh
            .weights
            .iter()
            .flat_map(|w| w.iter())
            .filter(|row| row.iter().all(|&w| w == 0.0))
            .count();
        let dropped = loss.as_floats().unwrap_or_default().iter().sum::<f32>();
        if unweighted > 0 {
            receipt
                .losses
                .push(format!("{path}: {unweighted} vertices found no weight on the body"));
        }
        if dropped > 0.0 {
            receipt.losses.push(format!(
                "{path}: weight {dropped} beyond four joints dropped (per vertex in {})",
                kata_model::DROPPED_WEIGHT
            ));
        }
        receipt = receipt.with("skin", json!({"unweighted": unweighted, "dropped": dropped}));
    }
    Ok(receipt)
}

pub fn flatten(prefix: &str, value: &Value, out: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            for (key, item) in map {
                flatten(&format!("{prefix}.{key}"), item, out);
            }
        }
        leaf => out.push(format!("{prefix}: {leaf}")),
    }
}

pub fn defaults_used(input: &Value, resolved: &Value) -> Value {
    let mut defaults = serde_json::Map::new();
    if let Value::Object(object) = resolved {
        for (key, value) in object {
            if let Some(given) = input.get(key) {
                if value.is_object() {
                    let nested = defaults_used(given, value);
                    if nested != json!({}) {
                        defaults.insert(key.clone(), nested);
                    }
                }
            } else {
                defaults.insert(key.clone(), value.clone());
            }
        }
    }
    Value::Object(defaults)
}

pub fn defaults<T: Serialize + DeserializeOwned>(input: &Value) -> Value {
    let resolved: T = serde_json::from_value(input.clone()).expect("required parameters");
    defaults_used(input, &json!(resolved))
}

fn group_defaults() -> Value {
    let mut group = defaults::<kata_hair::Group>(&json!({"guides":{}}));
    group["guides"]["*"] = defaults::<kata_hair::Guide>(&json!({"points":[], "width":0}));
    group
}

fn shell_defaults() -> Value {
    defaults::<kata_garment::Shell>(&json!({"body":"body","rows":[],"layer":0}))
}
