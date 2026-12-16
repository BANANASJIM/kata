mod cover;
mod design;
mod digits;
mod drape;
mod envelope;
mod muscle;
mod navel;
mod proportion;
mod register;
mod seams;
mod section;
mod structure;
mod tissue;

use std::sync::Arc;

use glam::Vec3;
use kata_model::{EDIT_TY, JSON_TY, MM_PER_M, Mesh, OpSpec, PartTree, SemanticPath, Step, Ty};
use serde_json::{Value, json};

use crate::recipe::{append, edit::checkpoint, replay::Ran};
use crate::spec::{CHARACTER, op, param};
use crate::{Edit, Error, Receipt, bundled, input, part, typed};
use design::{Base, Design, Layer, Standard};
use envelope::Surface;

const SPEC: OpSpec = op(
    "body_surface_spec",
    "Return the version, anatomical controls as [default, unit], section layout and navel ring profile. \
     See default_standard()['body_surface'] for modules and seams.",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

const SHAPE: OpSpec = op(
    crate::recipe::BODY_SURFACE,
    "Build the static anatomical surface of a subdivided body.generate() body. Preserves cage edits and the \
     neck boundary. Inserts navel rings, returns ordered seam loops by stable point ID, the resolved controls and \
     overlapping layer indices. Revise the body_surface step with layers to replace the stack or controls to \
     append an override layer. The saved recipe keeps the input skin. Replay notes include the resolved controls.",
    &[
        CHARACTER,
        param(
            "layers",
            "Ordered sparse maps of absolute control values from body_surface_spec. Later values win. \
             None uses the anatomical defaults.",
        )
        .of(Ty::List(&Ty::Map(&Ty::Float)))
        .unit("per control in body_surface_spec")
        .keyword()
        .optional(),
    ],
    &["body.skin/*"],
)
.returns(EDIT_TY)
.errors(&["bundled_data", "invalid_input", "unknown_part"])
.examples(&["from kata import body\nskin = kata.body_surface(body.generate(level=2), layers=[{'rib.depth': 8.0}])"]);

pub const DOMAIN: crate::Domain = crate::Domain {
    name: "body",
    summary: "Anatomical body surfaces, module seams, soft tissue equilibrium and atlas skeleton and muscle alignment",
    replays: &[
        crate::recipe::replay::Replay::new(SHAPE.name, replay_surface),
        register::REPLAY,
        register::WARP_REPLAY,
        register::follow::REPLAY,
        crate::recipe::replay::Replay::new(section::MESH.name, crate::recipe::replay::call).start(),
        crate::recipe::replay::Replay::new(tissue::SPEC.name, crate::recipe::replay::call),
        drape::REPLAY,
        proportion::REPLAY,
        muscle::REPLAY.geometry_reads(),
        muscle::PROFILE_REPLAY,
        muscle::ATTACH_REPLAY.geometry_reads(),
        cover::REPLAY.geometry_reads(),
    ],
    ops: &[
        crate::Op::new(SPEC, run_spec),
        crate::Op::new(SHAPE, run_surface),
        crate::Op::new(register::chain::SPEC, register::chain::run_chain),
        crate::Op::new(register::SPEC, register::run_register),
        crate::Op::new(register::WARP, register::run_warp),
        crate::Op::new(register::follow::SPEC, register::follow::run_follow),
        crate::Op::new(register::trace::SPEC, register::trace::run_trace),
        crate::Op::new(register::basis::SPEC, register::basis::run_basis),
        crate::Op::new(register::basis::JACOBIAN, register::basis::run_jacobian),
        crate::Op::new(register::estimate::SPEC, register::estimate::run_estimate),
        crate::Op::new(section::FIT, section::run_fit),
        crate::Op::new(section::MESH, section::run_mesh),
        crate::Op::new(tissue::SPEC, tissue::run_tissue),
        crate::Op::new(drape::SPEC, drape::run_drape),
        crate::Op::new(drape::BASIS, drape::run_basis),
        crate::Op::new(structure::ALIGN, structure::run_align),
        crate::Op::new(structure::CHECK, structure::run_check),
        crate::Op::new(proportion::SPEC, proportion::run),
        crate::Op::new(muscle::SPEC, muscle::run_muscle),
        crate::Op::new(muscle::PROFILE, muscle::run_profile),
        crate::Op::new(muscle::ATTACH, muscle::run_attach),
        crate::Op::new(muscle::connections::QUERY, muscle::connections::run_query),
        crate::Op::new(muscle::connections::EDIT, muscle::connections::run_edit),
        crate::Op::new(cover::SPEC, cover::run_cover),
    ],
};

fn run_spec(_: &crate::Args<'_>) -> Result<crate::Out, Error> {
    Ok(crate::Out::json(&bundled::<Value>("body design", design::DATA)?))
}

fn run_surface(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let layers: Vec<Layer> = args.json_opt("layers")?.unwrap_or_default();
    surface(args.character("character")?, &layers, None).map(crate::Out::edit)
}

fn replay_surface(tree: &PartTree, path: &SemanticPath, step: &Step) -> Result<Ran, Error> {
    #[derive(serde::Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Inputs {
        version: String,
        #[serde(default)]
        layers: Vec<Layer>,
        #[serde(default)]
        controls: Layer,
    }

    let mut inputs: Inputs = typed(SHAPE.name, &step.params)?;
    if !inputs.controls.is_empty() {
        inputs.layers.push(inputs.controls);
    }
    let mut edit = surface(tree, &inputs.layers, Some(&inputs.version))?;
    let mesh = edit
        .value
        .parts
        .remove(path)
        .ok_or_else(|| input(format!("{} made no part {path}", SHAPE.name)))?;
    let notes = Value::Object(std::mem::take(&mut edit.receipt.extras));
    Ok(Ran {
        params: mesh.top().map(|step| step.params.clone()),
        notes: edit.receipt.replay_notes(notes),
        mesh,
    })
}

fn column<'a, const N: usize>(mesh: &'a Mesh, name: &str) -> Result<&'a [[f32; N]], Error> {
    mesh.attributes
        .get(name)
        .filter(|a| a.width == N && a.rows() == mesh.positions.len())
        .and_then(kata_model::Attribute::as_floats)
        .map(|v| v.as_chunks().0)
        .ok_or_else(|| input(format!("Missing {name}, rebuild with body.generate(level=2)")))
}

fn shape(mesh: &Mesh, skin: &Surface<'_>, dorsal: Vec3, design: &Design) -> Result<Mesh, Error> {
    let chart = column::<4>(mesh, "body.chart")?;
    let digits = column::<4>(mesh, "body.digit")?;
    let rest = column::<3>(mesh, "body.rest")?;
    let mut surface = mesh.clone();
    let mut closest = f32::INFINITY;
    let mut center = 0;
    for (i, p) in Arc::make_mut(&mut surface.positions).iter_mut().enumerate() {
        let base = Vec3::from_array(rest[i]) * MM_PER_M;
        let delta = skin.trunk(base, chart[i]) + skin.digit(base, digits[i], dorsal);
        *p = (Vec3::from_array(*p) + delta / MM_PER_M).to_array();
        let [s, c, h, _] = chart[i];
        let distance = s.abs() + (h - design.layout.navel[0]).abs();
        if c > 0.0 && distance < closest {
            closest = distance;
            center = u32::try_from(i).expect("body fits u32");
        }
    }
    let mut out = navel::inset(&surface, center, &design.navel_rings, skin)?;
    out.normals = Some(kata_lib::mesh::vertex_normals(&out.positions, &out.indices));
    Ok(out)
}

fn surface(tree: &PartTree, layers: &[Layer], version: Option<&str>) -> Result<Edit, Error> {
    let standard = bundled::<Standard>("body boundary", crate::STANDARD)?.body_surface;
    let design: Design = bundled("body design", design::DATA)?;
    if let Some(version) = version
        && version != design.version
    {
        return Err(input(format!(
            "body_surface version {version} differs from {}; check layers against body_surface_spec() and revise version",
            design.version
        )));
    }
    let (controls, overlap) = design.resolve(layers)?;
    let mesh = part(tree, &standard.skin)?;
    let source = mesh
        .top()
        .filter(|s| s.op == crate::recipe::BODY)
        .ok_or_else(|| input("Start with body.generate(level=2) before body_surface"))?;
    let base: Base = serde_json::from_value(source.params.clone()).map_err(input)?;
    if base.template != standard.template
        || base.level == 0
        || !mesh.polygon_sizes.as_ref().is_some_and(|s| s.iter().all(|&n| n == 4))
    {
        return Err(input("Supply a subdivided Kata body from body.generate(level=2)"));
    }
    let rig = tree.skeleton.as_ref().ok_or_else(|| input("Missing body skeleton"))?;
    let positions = kata_kernel::joint_positions(rig);
    let joint = |name: &str| {
        rig.names
            .iter()
            .position(|n| n == name)
            .map(|i| positions[i])
            .ok_or_else(|| input(format!("Missing joint {name}")))
    };
    let arm = joint("forearm.L")? - joint("upper_arm.L")?;
    let dorsal = Vec3::Z.cross(arm).normalize();
    let skin = Surface {
        form: &base.form,
        layout: &design.layout,
        controls: &controls,
        pelvis: joint("pelvis")?.y * MM_PER_M,
    };
    let mut out = shape(mesh, &skin, dorsal, &design)?;
    let seams = seams::collect(&out, &standard)?;
    out.recipe.clone_from(&mesh.recipe);
    // The generator is Python-only. Keep its mesh before changing the navel topology.
    checkpoint(&mut out.recipe, mesh);
    append(
        &mut out,
        SHAPE.name,
        json!({"version": design.version, "layers": layers}),
    );
    let mut value = tree.clone();
    value.parts.insert(crate::parse(&standard.skin)?, out);
    let mut receipt = Receipt::new(SHAPE.name, tree, &value);
    receipt.repeat_with(json!({"layers":layers}));
    for (name, actual) in &controls {
        if let Some(requested) = layers.iter().rev().find_map(|layer| layer.get(name)) {
            receipt.readings.effect(name, requested, actual, design.unit(name));
        }
    }
    Ok(receipt
        .with("controls", controls)
        .with("overlap", overlap)
        .with("seams", seams)
        .into_edit(value))
}
