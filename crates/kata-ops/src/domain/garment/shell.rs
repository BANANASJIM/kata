use kata_model::{EDIT_TY, Footprint, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::recipe::{attached, defaults, generated, generation_receipt};
use crate::spec::{CHARACTER, PATH, param};
use crate::{Edit, Error, parse, part, receipt::Status, typed};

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
        "skin keeps all influences from the closest triangle in body/region. _DROPPED_WEIGHT marks unweighted rows.",
        "each vertex is attached to its closest body/region point: _ANCHOR (face, barycentric) and _OFFSET (in the \
         face's frame: first edge, across, normal), plus an attachment relation to body",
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
    receipt.repeat_with(json!({"path":path,"shell":raw}));
    let margin = audit.margin * kata_model::MM_PER_M;
    let status = if audit.short > 0 {
        Status::Fail
    } else if audit.unknown > 0 {
        Status::Unknown
    } else {
        Status::Pass
    };
    receipt
        .readings
        .check("minimum clearance margin", status, 0., margin, "mm");
    if audit.unknown > 0 {
        receipt
            .readings
            .check("unverified clearance", Status::Unknown, 0, audit.unknown, "vertices");
    }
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
            audit.short, audit.vertices, -margin
        ));
    }
    Ok(receipt.with("clearance", audit).into_edit(edited))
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

fn shell_defaults() -> Value {
    defaults::<kata_garment::Shell>(&json!({"body":"body","rows":[],"layer":0}))
}

pub(super) fn run_shell(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let shell: Value = args.json("shell")?;
    garment_shell(args.character("character")?, args.str("path")?, &shell).map(crate::Out::edit)
}
