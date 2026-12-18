//! Push a part clear of a surface.
use glam::Vec3;
use kata_kernel::field::displace_mesh;
use kata_kernel::surface;
use kata_lib::project::Projector;
use kata_lib::strip::Profile;
use kata_model::{EDIT_TY, Footprint, OpSpec, Param, PartTree, Ty};
use serde_json::json;

use crate::receipt::{Edit, Receipt};
use crate::recipe::append;
use crate::spec::{CHARACTER, PATH, param};
use crate::{Error, input, parse, part};

pub(super) const REGION: Param = param("region", "a face region of surface; None uses every face")
    .of(Ty::Str)
    .optional();
const SURFACE: Param = param("surface", "the part to stay clear of, like body.skin").of(Ty::Str);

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
    changes: &["<path>/positions", "<path>/normals", "<path>/recipe"],
    knock_on: &["_OFFSET keeps the offsets from before the push"],
    side_effects: &["only pushes out; points already clear stay bit for bit"],
})
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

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
    let Some(mut cleared) = displace_mesh(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok(Receipt::new(CLEARANCE.name, tree, tree)
            .with("moved", json!({}))
            .into_edit(tree.clone()));
    };
    let params = json!({"surface": surface, "clearance": clearance, "region": region});
    cleared.recipe.clone_from(&mesh.recipe);
    append(&mut cleared, CLEARANCE.name, params);
    let mut edited = tree.clone();
    crate::recipe::pending::stamp(&mut edited);
    edited.parts.insert(key, cleared);
    crate::recipe::pending::invalidate(&mut edited)?;
    let receipt = Receipt::new(CLEARANCE.name, tree, &edited).with("moved", crate::reshape::moved(tree, &edited)?);
    Ok(receipt.into_edit(edited))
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
