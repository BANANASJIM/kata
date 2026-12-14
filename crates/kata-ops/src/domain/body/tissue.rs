use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Error, Receipt, input, parse, part, receipt::Status, recipe::append};
use kata_anatomy::tissue::{Load, System};
use kata_model::{EDIT_TY, OpSpec, Ty};
use serde_json::{Value, json};

pub const SPEC: OpSpec = op(
    "tissue_solve",
    "Balance tetrahedral tissue on CUDA and a sliding skin on the input rest cage. Returns solved cage positions. \
     progress.shape_stable marks a visual stop. pin_spans reports edges joining distinct pin groups and fully pinned cells spanning groups by block and zero-based cell index. \
     Receipt equilibrium contains state (nodes then unique controls), skin_m, anchors_m, contact_gaps_m, \
     patch_offsets_m (per face corner [normal gap, slip]), progress, reactions_n by pin group, skin_reaction_n (net forces applied by the constraints), \
     cuda (device, seconds, residual_n, energy_j, interfaces, wedges, contacts), and blocks with volumes and per-cell strain [J, fiber length ratio, norm of elastic C-I]. \
     Check progress.converged and geometry.valid (skin, tissue and rigid surface crossings, oriented wedge heights). See examples/anatomy.",
    &[
        CHARACTER,
        PATH,
        param(
            "system",
            "Use {from_mesh: true} to rebuild system and rest pins from the immediately preceding tissue_mesh on every replay. Otherwise {nodes: XYZ, blocks: {name: {cells: positive node quadruples, density, mu, kappa, fiber: XYZ or one XYZ per cell, stretch}}, \
             optional rigid_faces: {name: pinned node triangles to audit against skin}, patches: {name: {faces: paired coincident node triangles, bond, optional clearance_m for oriented contact}}, skin: {level: Catmull-Clark sampling level \
             (0 for linear triangles), tension and area_modulus N/m, bending N m, optional rest_scale (natural length divided by unloaded sample length, defaults to 1, area scales quadratically), bond, optional anchors: rows of [node,weight] per \
             geometric sample (defaults to limit rows on the first tissue nodes), optional contacts: [[sample,sample],gap,k N/m] pairs}, \
             solver: {iterations, history, tolerance_n, barrier: J onset, armijo, optional shape_stop: {steps, tolerance_m} to also accept a full window when every sampled skin point stayed within tolerance of its start}}. Each bond has compression, separation and tangent in N/m³.",
        )
        .of(Ty::Object("Tissue"))
        .unit("m, kg, Pa"),
        param(
            "load",
            "{gravity: XYZ, pins: {structure: [[node,XYZ],...]} (omit with from_mesh), optional fixed_controls: unique skin control indices held at rest, optional start: initial state as in equilibrium, otherwise rest}. \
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
    let (model, boundary) = if system == json!({"from_mesh":true}) {
        let step = source
            .top()
            .filter(|s| s.op == super::section::MESH.name)
            .ok_or_else(|| input("expected a tissue_mesh step before this solve"))?;
        let piece = super::section::generate(&step.params)?;
        let mut resolved = load.clone();
        let params = resolved.as_object_mut().ok_or_else(|| input("expected load object"))?;
        if params.contains_key("pins") {
            return Err(input(
                "from_mesh supplies rest pins, omit load.pins or pass an explicit system",
            ));
        }
        params.insert("pins".into(), piece.pins);
        (
            serde_json::from_value(piece.system).map_err(input)?,
            serde_json::from_value(resolved).map_err(input)?,
        )
    } else {
        let model: System = serde_json::from_value(system.clone()).map_err(input)?;
        let boundary: Load = serde_json::from_value(load.clone()).map_err(input)?;
        (model, boundary)
    };
    let solution = model.solve(source, &boundary).map_err(input)?;
    let mut mesh = source.clone();
    mesh.positions = solution.positions.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    crate::recipe::edit::checkpoint(&mut mesh.recipe, source);
    append(&mut mesh, SPEC.name, json!({"path":path,"system":system,"load":load}));
    let value = crate::insert_part(tree.clone(), parse(path)?, mesh)?;
    let invalid = solution.report["geometry"]["valid"] == false;
    let mut receipt = Receipt::new(SPEC.name, tree, &value);
    let progress = &solution.report["progress"];
    receipt.readings.effect(
        "iterations",
        model.solver.iterations,
        &progress["iterations"],
        "iterations",
    );
    receipt.readings.check(
        "free residual",
        Status::tested(solution.converged),
        model.solver.tolerance_n,
        &progress["residual_n"],
        "N",
    );
    receipt
        .readings
        .check("valid geometry", Status::tested(!invalid), true, !invalid, "bool");
    receipt.repeat_with(json!({"path":path,"system":system,"load":load}));
    receipt = receipt.with("equilibrium", solution.report);
    if invalid {
        receipt
            .warnings
            .push("Invalid geometry. Check for crossing faces and nonpositive interface heights.".into());
    }
    if !solution.converged {
        receipt
            .warnings
            .push("Free residual exceeds tolerance. Supply a closer start or more iterations.".into());
    }
    Ok(crate::Out::edit(receipt.into_edit(value)))
}
