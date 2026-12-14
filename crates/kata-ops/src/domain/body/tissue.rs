use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Error, Receipt, input, parse, part, recipe::append};
use kata_anatomy::tissue::{Load, System};
use kata_model::{EDIT_TY, OpSpec, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "tissue_solve",
    "Balance tetrahedral tissue and a sliding skin on the input rest cage. Returns solved cage positions. \
     Receipt equilibrium contains state (nodes then unique controls), skin_m, anchors_m, contact_gaps_m, \
     patch_offsets_m (per face corner [normal gap, slip]), progress, reactions_n by pin group, skin_reaction_n (net forces applied by the constraints), \
     cuda (device, seconds, residual_n, energy_j or null for CPU), and blocks with volumes and per-cell strain [J, fiber length ratio, norm of elastic C-I]. \
     Check progress.converged and geometry.valid (skin, tissue and rigid surface crossings, oriented wedge heights). See examples/anatomy.",
    &[
        CHARACTER,
        PATH,
        param(
            "system",
            "{nodes: XYZ, blocks: {name: {cells: positive node quadruples, density, mu, kappa, fiber: XYZ or one XYZ per cell, stretch}}, \
             optional rigid_faces: {name: pinned node triangles to audit against skin}, patches: {name: {faces: paired coincident node triangles, bond, optional clearance_m for oriented contact}}, skin: {level: Catmull-Clark sampling level \
             (0 for linear triangles), tension and area_modulus N/m, bending N m, optional rest_scale (natural length divided by unloaded sample length, defaults to 1, area scales quadratically), bond, optional anchors: rows of [node,weight] per \
             geometric sample (defaults to limit rows on the first tissue nodes), optional contacts: [[sample,sample],gap,k N/m] pairs}, \
             solver: {iterations, history, tolerance_n, barrier: J onset, armijo}}. Each bond has compression, separation and tangent in N/m³.",
        )
        .of(Ty::Object("Tissue"))
        .unit("m, kg, Pa"),
        param(
            "load",
            "{gravity: XYZ, pins: {structure: [[node,XYZ],...]}, optional fixed_controls: unique skin control indices held at rest, optional start: initial state as in equilibrium, otherwise rest}. \
             Pins and fixed controls override start.",
        )
        .of(Ty::Object("Load"))
        .unit("m, m/s²"),
    ],
    &["{path}/positions", "{path}/normals", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_tissue(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let source = part(tree, path)?;
    let system: Value = args.json("system")?;
    let load: Value = args.json("load")?;
    let model: System = serde_json::from_value(system.clone()).map_err(input)?;
    let boundary: Load = serde_json::from_value(load.clone()).map_err(input)?;
    let solution = model.solve(source, &boundary).map_err(input)?;
    let mut mesh = source.clone();
    mesh.positions = solution.positions.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    crate::recipe::edit::checkpoint(&mut mesh.recipe, source);
    append(&mut mesh, SPEC.name, json!({"path":path,"system":system,"load":load}));
    let value = crate::insert_part(tree.clone(), parse(path)?, mesh)?;
    let invalid = solution.report["geometry"]["valid"] == false;
    let mut receipt = Receipt::new(SPEC.name, tree, &value).with("equilibrium", solution.report);
    if invalid {
        receipt.warnings.push(
            "Invalid geometry. Inspect equilibrium.geometry for crossing faces and nonpositive interface heights."
                .into(),
        );
    }
    if !solution.converged {
        receipt.warnings.push("Free residual exceeds tolerance. Inspect equilibrium.progress and supply a closer start or more iterations.".into());
    }
    Ok(crate::Out::edit(receipt.into_edit(value)))
}
