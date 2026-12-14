//! Keep a part on a surface: anchor it, carry it along when the surface changes, push it clear.
use glam::Vec3;
use kata_kernel::field::displace_mesh;
use kata_kernel::surface;
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_model::{CHARACTER_TY, EDIT_TY, Footprint, Mesh, OpSpec, Param, PartTree, SemanticPath, Ty};
use serde_json::{Value, json};

use crate::receipt::{Edit, Receipt};
use crate::source::{attached, stamp};
use crate::spec::{CHARACTER, PATH, param};
use crate::{Error, diff, input, parse, part};

const REGION: Param = param("region", "a face region of surface; None uses every face")
    .of(Ty::Str)
    .optional();
const SURFACE: Param = param("surface", "the part to attach to, like body.skin").of(Ty::Str);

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
    let receipt = Receipt::new(op, tree, &edited).with("moved", crate::reshape::moved(tree, &edited)?);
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

pub(super) fn run_attach(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    attach(
        args.character("character")?,
        args.str("path")?,
        args.str("surface")?,
        args.str_opt("region")?,
    )
    .map(crate::Out::edit)
}

pub(super) fn run_follow(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    follow(args.character("character")?, args.str("path")?, args.character("was")?).map(crate::Out::edit)
}

pub(super) fn run_clearance(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    clearance(
        args.character("character")?,
        args.str("path")?,
        args.str("surface")?,
        &args.json("clearance")?,
        args.str_opt("region")?,
    )
    .map(crate::Out::edit)
}
