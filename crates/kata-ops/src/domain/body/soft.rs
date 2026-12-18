use crate::core::connections;
use crate::spec::{CHARACTER, PATH, op, param};
use crate::{
    Args, Error, Out, Receipt, input, parse, part,
    recipe::{append, edit::checkpoint},
};
use kata_anatomy::objects::{self, Material, Settings};
use kata_model::{EDIT_TY, JSON_TY, OpSpec, Ty};
use serde_json::json;
use std::collections::BTreeMap;

pub const MATERIAL: OpSpec = op(
    "soft_body",
    "Store elastic moduli on a part and the undeformed surface in soft_rest_m by point. \
     Shape edits (deform, sculpt, muscle_profile) move the rest shape with the surface. On a posed part each \
     displacement turns back through its point's pose rotation, noted as rest_turned_from_pose. \
     Rows sharing a point ID turn as one point. Without point_ids, rows at one position in both shapes \
     turn as one point within a fan of faces joined across edges two faces share; where separate pieces \
     touch this cannot be told from a seam, and the receipt warns with the rows. Give point_ids then. Receipts give \
     rest_shape: volume (null with the reason unmeasured unless every shell is closed, welded and facing outward) \
     and extent before and after. Rebuild interior nodes of solids after a reshape. Posing and following a support change positions only. Changing material keeps the saved rest shape. \
     Rigid removes both. The receipt reports rest as captured, kept, reset, removed or absent.",
    &[
        CHARACTER,
        PATH,
        param(
            "material",
            "{kind: solid, mu_pa, kappa_pa} (shear and bulk moduli) or {kind: membrane, tension_n_m, area_n_m} \
             (in-plane shear and area moduli), positive, or {kind: rigid}.",
        )
        .of(Ty::Object("SoftMaterial")),
        param(
            "reset",
            "Capture current positions as a new rest shape. The first assignment always captures.",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
    ],
    &["{path}/attributes", "{path}/recipe"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub fn run_material(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let source = part(tree, path)?;
    let material: Material = args.json("material")?;
    let reset: bool = args.json("reset")?;
    let mut mesh = source.clone();
    let disposition = material
        .apply(&mut mesh, reset)
        .map_err(|e| input(format!("{path}: {e}")))?;
    let params = json!({"path":path,"material":material,"reset":reset});
    checkpoint(&mut mesh.recipe, source);
    append(&mut mesh, MATERIAL.name, params.clone());
    let value = crate::insert_part(tree.clone(), parse(path)?, mesh)?;
    let mut receipt = Receipt::new(MATERIAL.name, tree, &value)
        .with("material", json!(material))
        .with("rest", disposition);
    receipt.readings.effect("rest", json!({"reset":reset}), disposition, "");
    receipt.repeat_with(params);
    Ok(Out::edit(receipt.into_edit(value)))
}

pub const SOLVE: OpSpec = op(
    "soft_solve",
    "Balance independent posed parts in quasi-static equilibrium with Stark: Newton's method and frictionless \
     contact; steps that could carry a listed pair through each other are cut back. Uses stored rest coordinates and \
     material. Starts from settings.start (the bodies a previous solve returned) or else the stored positions, and \
     pulls fixed points, attachments and rigid parts from there to their stored (posed) positions; live pose \
     overrides are not read. The start must have no crossings or touching in listed pairs. Pure query: a failed \
     solve leaves the start for a smaller step. Returns bodies with positions_m, interior_m, volume_ratio, peak_m, \
     rest_digest, fixed_ids and attachment_ids; progress with converged (residual within tolerance_n at the returned \
     positions), residual_n, newton_steps, retries, seconds, start (stored or given) and reached (per part, the \
     largest distance of a fixed point from its target and that point ID); geometry with crossing pairs, \
     inverted_cells and distances between paired parts; solver with the Stark commit, adapter version and thread count; \
     warnings. Stark compiles its \
     energies with a C++ compiler on first use.",
    &[
        CHARACTER,
        param(
            "settings",
            "{bodies: {path: {optional attachments: true pins active attachment points at their posed coordinates, fixed: extra point IDs, guide_n_m: spring to posed points, \
             bending_nm: membranes only, Stark's discrete-shell bending stiffness (N m) about the rest shape's fold angles, default 0 (off), \
             refused on a part with caps (see flip_caps), loads_n: \
             point ID to force XYZ, thickness_m: contact cushion (a pair's is the sum; force can press below it, see distances), required in contacts, \
             volume for solids: {cells: positive node quadruples, fiber: XYZ or per cell, \
             stretch: active length ratio, optional interior: [[rest XYZ,current XYZ],...] after surface rows}}}, \
             contacts: [[path, path], ...] pairs that collide, a part paired with itself for self contact, iterations: Newton limit, \
             tolerance_n: largest point force at convergence, optional start: a previous result's bodies, every listed part \
             with the same points, optional threads: Stark threads, default 1 (reproducible; more run faster but differ by \
             round-off between runs)}. Unmarked parts stay rigid.",
        )
        .of(Ty::Object("SoftSolve"))
        .unit("m, N"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input", "unknown_part", "solver_unavailable", "solver_failed"]);

fn solver_error(error: &objects::Error) -> Error {
    let (code, suggestion) = match error {
        objects::Error::Input(message) => return input(message),
        objects::Error::Solver(kata_stark::Error::Unavailable(_)) => (
            "solver_unavailable",
            "rebuild Kata with pixi run develop, or set KATA_STARK and CXX",
        ),
        objects::Error::Solver(kata_stark::Error::Failed(_)) => (
            "solver_failed",
            "read the last output in the message; pose in smaller steps or check the start",
        ),
    };
    Error::Problem(Box::new(crate::Problem {
        code,
        message: error.to_string(),
        suggestion: Some(suggestion.into()),
        ..crate::Problem::default()
    }))
}

pub fn run_solve(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let mut settings: Settings = args.json("settings")?;
    let mut pins = BTreeMap::new();
    for (name, body) in &mut settings.bodies {
        if !body.attachments {
            continue;
        }
        let mesh = part(tree, name)?;
        let (_, step, adapter) = connections::binding(mesh)
            .filter(|(_, step, _)| !crate::recipe::replay::passes(step))
            .ok_or_else(|| input(format!("{name}: supply a live attachment or use fixed point IDs")))?;
        let ids = (adapter.load)(&step.stash).map_err(input)?.active_ids();
        if ids.is_empty() {
            return Err(input(format!("{name}: no active attachment points")));
        }
        body.fixed.extend(&ids);
        pins.insert(name.clone(), ids);
    }
    let meshes = settings
        .bodies
        .keys()
        .map(|path| Ok((path.clone(), part(tree, path)?)))
        .collect::<Result<BTreeMap<_, _>, Error>>()?;
    let mut result = settings.solve(&meshes).map_err(|e| solver_error(&e))?;
    for (name, body) in settings.bodies {
        let output = &mut result["bodies"][&name];
        output["attachment_ids"] = json!(pins.remove(&name).unwrap_or_default());
        output["fixed_ids"] = json!(body.fixed.into_iter().collect::<std::collections::BTreeSet<_>>());
    }
    Ok(Out::json(&result))
}
