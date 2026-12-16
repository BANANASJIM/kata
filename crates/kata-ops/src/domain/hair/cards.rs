use kata_model::{EDIT_TY, Footprint, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::recipe::{attached, defaults, generated, generation_receipt};
use crate::spec::{CHARACTER, PATH, param};
use crate::{Edit, Error, parse, part, typed};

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
             the guide's first point.",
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
        "with surface: _ANCHOR (face, barycentric) and _OFFSET (in the face's frame: first edge, across, \
         normal) per vertex, and an attachment relation to the surface part",
    ],
    side_effects: &["nonzero thickness without section switches two columns to sides+1; strips may cross each other or the body"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"])
.examples(&[
    "edit = kata.hair_cards(character, \"hair.lock\", {\"head\": \"head\", \"guides\": {\"lock\": {\"points\": [[0, \
     1.7, 0.07], [0.01, 1.56, 0.11]], \"width\": 0.03}}})",
]);

/// Hair cards from guides, with a receipt of the defaults the group took.
pub fn hair_cards(tree: &PartTree, path: &str, raw: &Value) -> Result<Edit, Error> {
    let edited = cards(tree, path, &typed("group", raw)?)?;
    Ok(generation_receipt(HAIR.name, tree, &edited, path, "group", raw)?.into_edit(edited))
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

fn group_defaults() -> Value {
    let mut group = defaults::<kata_hair::Group>(&json!({"guides":{}}));
    group["guides"]["*"] = defaults::<kata_hair::Guide>(&json!({"points":[], "width":0}));
    group
}
