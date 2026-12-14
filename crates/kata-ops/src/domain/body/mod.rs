mod design;
mod digits;
mod envelope;
mod navel;
mod seams;
mod section;
mod tissue;

use std::sync::Arc;

use glam::Vec3;
use kata_model::{EDIT_TY, JSON_TY, MM_PER_M, Mesh, OpSpec, PartTree, Ty};
use serde_json::{Value, json};

use crate::spec::{CHARACTER, op, param};
use crate::{Edit, Error, Receipt, bundled, input, part, recipe::append};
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
    "body_surface",
    "Build the static anatomical surface of a subdivided body.generate() body. Preserves cage edits and the \
     neck boundary. Inserts navel rings, returns ordered seam loops by stable point ID, the resolved controls and \
     overlapping layer indices. Rebuild from the input recipe before changing layers.",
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
    summary: "Anatomical body surfaces, module seams and soft tissue equilibrium",
    replays: &[
        crate::recipe::replay::Replay::new(section::MESH.name, crate::recipe::replay::call).start(),
        crate::recipe::replay::Replay::new(tissue::SPEC.name, crate::recipe::replay::call),
    ],
    ops: &[
        crate::Op::new(SPEC, run_spec),
        crate::Op::new(SHAPE, run_surface),
        crate::Op::new(section::FIT, section::run_fit),
        crate::Op::new(section::MESH, section::run_mesh),
        crate::Op::new(tissue::SPEC, tissue::run_tissue),
    ],
};

fn run_spec(_: &crate::Args<'_>) -> Result<crate::Out, Error> {
    Ok(crate::Out::json(&bundled::<Value>("body design", design::DATA)?))
}

fn run_surface(args: &crate::Args<'_>) -> Result<crate::Out, Error> {
    let layers: Vec<Layer> = args.json_opt("layers")?.unwrap_or_default();
    surface(args.character("character")?, &layers).map(crate::Out::edit)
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

fn surface(tree: &PartTree, layers: &[Layer]) -> Result<Edit, Error> {
    let standard = bundled::<Standard>("body boundary", crate::STANDARD)?.body_surface;
    let design: Design = bundled("body design", design::DATA)?;
    let (controls, overlap) = design.resolve(layers)?;
    let mesh = part(tree, &standard.skin)?;
    let source = mesh
        .top()
        .filter(|s| s.op == "body")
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
    append(
        &mut out,
        SHAPE.name,
        json!({"version": design.version, "layers": layers, "controls": controls}),
    );
    let mut value = tree.clone();
    value.parts.insert(crate::parse(&standard.skin)?, out);
    Ok(Receipt::new(SHAPE.name, tree, &value)
        .with("controls", controls)
        .with("overlap", overlap)
        .with("seams", seams)
        .into_edit(value))
}
