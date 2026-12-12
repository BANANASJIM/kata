use kata_kernel::skin::{Weights, transfer};
use kata_lib::project::{Projection, Projector};

use super::{CHARACTER, Error, Footprint, Mesh, OpSpec, PATH, Param, PartTree, op, param, parse, part, with_part};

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
    Negative inside a closed outward-wound surface, null sign for open or invalid topology.",
    SURFACE,
    &[],
);

pub const TRANSFER: OpSpec = op(
    "transfer_weights",
    "Closest-face barycentric skin per query: joints, normalized weights and dropped mass before normalization. \
    Duplicate joints sum before retaining the four strongest (ties by joint index).",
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
            per_unit: Some("width and thickness are full diameters in meters; twist is degrees around the guide"),
            ..param(
                "group",
                "JSON object (file in CLI): {head: JOINT or null (unskinned), guides: {NAME: {points: [[x,y,z],...], \
        width, thickness=0, twist=0, across=+X (perpendicular fallback), sides=8 for thick sections}}, \
        chains={}: {NAME: {guides: [driver,...], joints: [root,...]}}}. Profiles are numbers or one value per point. \
        Each chain follows its first guide in equal arc intervals. Unlisted guides follow head.",
            )
        },
    ],
    footprint: Footprint {
        changes: &["<path>/*", "skeleton/*"],
        knock_on: &["appends <path>.<chain>.<joint> under head; weights progress from head to the last joint"],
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
            per_unit: Some("clearance in meters is a minimum at control points; higher layers are outer"),
            ..param(
                "shell",
                "JSON object (file in CLI): {body: PATH, region=null, layer: integer, open=false, \
        rows: [{points: [[x,y,z],...], clearance: number or one per point},...]}. Use matching rows, \
        no repeated seam point. Row direction cross column direction faces outward. Open cuts the seam.",
            )
        },
    ],
    footprint: Footprint {
        changes: &["<path>/*"],
        knock_on: &[
            "skin uses the closest triangle in body/region and records mass beyond four joints in _DROPPED_WEIGHT",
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
    let surface = projector(part(tree, path)?, path, region)?;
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
    let (mesh, skeleton) =
        kata_hair::cards(&path, group, tree.skeleton.as_ref()).map_err(|e| Error::Input(format!("{path}: {e}")))?;
    super::insert_part(
        PartTree {
            skeleton,
            ..tree.clone()
        },
        path,
        mesh,
    )
}

pub fn garment_shell(tree: &PartTree, path: &str, shell: &kata_garment::Shell) -> Result<PartTree, Error> {
    let body = part(tree, shell.body.as_str())?;
    let mesh = kata_garment::loft(&parse(path)?, body, shell).map_err(|e| Error::Input(format!("{path}: {e}")))?;
    with_part(tree, path, mesh)
}
