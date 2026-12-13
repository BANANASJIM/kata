use kata_kernel::weights::{Weights, transfer};
use kata_lib::project::{Projection, Projector};
use kata_model::{Attachment, Defaults, SemanticPath, Source};
use serde::{Serialize, de::DeserializeOwned};
use serde_json::{Value, json};

use super::{CHARACTER, Error, Footprint, Mesh, OpSpec, PATH, Param, PartTree, insert_part, op, param, parse, part};

const SURFACE: &[Param] = &[
    CHARACTER,
    PATH,
    param("points", "query points (N, 3), a JSON file in the CLI"),
    Param {
        default: Some("None"),
        ..param("region", "optional named face region in path; None uses all triangles")
    },
];

pub const CLOSEST: OpSpec = op(
    "closest_points",
    "Closest point, original face, barycentric coordinates, distance and signed_distance for each query. \
    Negative inside a closed outward-wound surface, NaN (JSON null) for open or invalid topology. \
    Python also accepts (positions, faces, points) arrays.",
    SURFACE,
    &[],
);

pub const TRANSFER: OpSpec = op(
    "transfer_weights",
    "Closest-face barycentric skin per query: joints, normalized weights and dropped mass before normalization. \
    Zero rows stay zero with dropped=1. Duplicate joints sum before retaining the four strongest (ties by joint index).",
    SURFACE,
    &[],
);

pub const HAIR: OpSpec = OpSpec {
    name: "hair_cards",
    summary: "Return a character with one UV strip mesh, a region per guide and optional named chains. V follows arc length.",
    params: &[
        CHARACTER,
        PATH,
        Param {
            defaults: Some(Defaults(group_defaults)),
            per_unit: Some("width and thickness are full diameters in meters; twist is degrees around the guide"),
            ..param(
                "group",
                "JSON object (file in CLI): {head: JOINT or null (unskinned), guides: {NAME: {points: [[x,y,z],...], \
        width, thickness, twist, across (perpendicular fallback), sides for thick sections}}, \
        chains: {NAME: {guides: [driver,...], joints: [root,...]}}, surface: {part: PATH, region} (optional)}. \
        Profiles are numbers or one value per point. Each chain follows its first guide in equal arc intervals. \
        Unlisted guides follow head. With surface, every vertex of a guide is attached to the surface point closest \
        to the guide's first point, for follow.",
            )
        },
    ],
    footprint: Footprint {
        changes: &["<path>/*", "skeleton/*"],
        knock_on: &[
            "appends <path>.<chain>.<joint> under head; weights progress from head to the last joint",
            "with surface: _ANCHOR (face, barycentric) and _OFFSET (in the face's frame) per vertex, and an \
             attachment relation to the surface part",
        ],
        side_effects: &["nonzero thickness switches two columns to sides+1; strips may cross each other or the body"],
    },
};

pub const GARMENT: OpSpec = OpSpec {
    name: "garment_shell",
    summary: "Loft a UV shell with uncapped ends. Transfer skin from the body if present. V runs from first to last row.",
    params: &[
        CHARACTER,
        PATH,
        Param {
            defaults: Some(Defaults(shell_defaults)),
            per_unit: Some("clearance in meters is a minimum at control points; higher layers are outer"),
            ..param(
                "shell",
                "JSON object (file in CLI): {body: PATH, region, layer: integer, open, optional blend, \
        rows: [{points: [[x,y,z],...], clearance: number or one per point},...]}. Use matching rows, \
        no repeated seam point. Row direction cross column direction faces outward. Open cuts the seam. \
        Blend {target, amount} mixes closest skin toward a joint name or {from, to, amount} of two targets. \
        Each amount is a number, one value per input point in row order, or {ramps: [{axis: x|y|z, start, end}, ...]}. \
        Ramps multiply, each rising from 0 to 1 over the specified fitted position interval in meters. Amounts clamp to [0,1].",
            )
        },
    ],
    footprint: Footprint {
        changes: &["<path>/*"],
        knock_on: &[
            "skin uses the closest triangle in body/region and records mass beyond four joints in _DROPPED_WEIGHT (1 on unweighted rows)",
            "each vertex is attached to its closest body/region point: _ANCHOR (face, barycentric) and _OFFSET (in the \
             face's frame), plus an attachment relation to body, for follow",
        ],
        side_effects: &[
            "open regions have unsigned distance; authored side determines offset. Check faces, concavities and poses for crossings. Layer order is metadata.",
        ],
    },
};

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

pub fn hair_cards(tree: &PartTree, path: &str, group: &kata_hair::Group) -> Result<PartTree, Error> {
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

pub fn garment_shell(tree: &PartTree, path: &str, shell: &kata_garment::Shell) -> Result<PartTree, Error> {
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

fn generated(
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

pub fn generation_receipt(
    tree: &PartTree,
    edited: &PartTree,
    path: &str,
    flag: &str,
    raw: &Value,
) -> Result<Value, Error> {
    let mut receipt = json!(super::diff(tree, edited));
    let mesh = part(edited, path)?;
    let source = mesh
        .source
        .as_ref()
        .ok_or_else(|| Error::Input(format!("{path} has no source")))?;
    receipt["defaults"][flag] = defaults_used(raw, &source.params[flag]);
    if let Some(loss) = mesh.attributes.get(kata_garment::DROPPED_WEIGHT) {
        let unweighted = mesh
            .weights
            .iter()
            .flat_map(|w| w.iter())
            .filter(|row| row.iter().all(|&w| w == 0.0))
            .count();
        receipt["losses"] = json!({"unweighted":unweighted,"dropped":loss.values.iter().sum::<f32>()});
    }
    Ok(receipt)
}

fn defaults_used(input: &Value, resolved: &Value) -> Value {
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

fn defaults<T: Serialize + DeserializeOwned>(input: &Value) -> Value {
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
