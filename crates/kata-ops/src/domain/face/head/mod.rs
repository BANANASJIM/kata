#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod design;
mod layout;
mod mesh;
mod openings;
mod skin;

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, bundled, input, parse, recipe};
use design::{DATA, Design, Head};
use kata_model::{EDIT_TY, JSON_TY, MM_PER_M, OpSpec, Ty};
use serde_json::{Value, json};

pub(super) const SPEC: OpSpec = op(
    "head_surface_spec",
    "Read the head version, control defaults, skull sections, volume centers and spreads [u,v,sigma_u,sigma_v], \
     aperture counts, radial spline grids and cage layout in design mm.",
    &[],
    &[],
)
.returns(JSON_TY)
.errors(&["bundled_data"]);

pub(super) const SHAPE: OpSpec = op(
    "head_surface",
    "Generate a symmetric Catmull-Clark quad head from skull sections, relief and concentric aperture curves. \
     Use subd_evaluate for the skin. The receipt gives ring indices (outer to inner), neck, limit landmarks \
     in mm, resolved controls, overlapping writers and limit interpolation error in meters.",
    &[
        CHARACTER,
        PATH,
        param(
            "derivatives",
            "Include sparse radial rows [column, weight], names, chart [u,v] and ray directions at limit \
             stations. A design mm changes the limit in meters by ray * weight * scale / 1000.",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
        param(
            "design",
            "Optional {version, controls, layers}. See head_surface_spec. Controls and layers are sparse maps. \
             Last writer wins, controls has writer index zero. The recipe stores the resolved controls.",
        )
        .of(Ty::Object("HeadDesign"))
        .keyword()
        .optional()
        .unit("design mm, scale in mm/design mm"),
    ],
    &["<path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "bundled_data"])
.examples(&[
    "head = kata.head_surface(kata.Character(), 'head.face', design={'controls':{'nose.tip': 1}})\n\
             skin, info = kata.subd_evaluate(head.part('head.face'), 2)",
]);

pub(super) fn run_spec(_: &Args<'_>) -> Result<Out, Error> {
    let mut spec = bundled::<Value>("head", DATA)?;
    let head: Head = bundled("head", DATA)?;
    spec["controls"] = json!(head.defaults());
    Ok(Out::json(&spec))
}

pub(super) fn run_surface(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let head: Head = bundled("head", DATA)?;
    let design: Design = args.json_opt("design")?.unwrap_or_default();
    let (controls, overlap) = head.resolve(design)?;
    let scale = controls["scale"] / f64::from(MM_PER_M);
    let net = layout::Net::build(&head, &controls);
    let skin = skin::Skin::build(&head, &net, &controls);
    let mut mesh = mesh::build(&head.layout, &net, &skin.points, scale);
    let landmarks = mesh::landmarks(&mesh);
    let error = kata_lib::subd::interpolate(&mut mesh, head.layout.inverse_steps).map_err(input)?;
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    let resolved = json!({"version":head.version,"controls":controls});
    let value = recipe::generated(tree.clone(), path, mesh, &SHAPE, &resolved)?;
    let mut receipt = Receipt::new(SHAPE.name, tree, &value)
        .with("design", resolved)
        .with("overlap", overlap)
        .with("rings", net.rings)
        .with("neck", net.neck)
        .with("landmarks_mm", landmarks)
        .with("interpolation_max_m", error);
    if args.json_opt("derivatives")?.unwrap_or_default() {
        receipt = receipt.with(
            "basis",
            json!({"names":skin.names,"rows":skin.rows,
            "uv":net.uv.iter().map(glam::DVec2::to_array).collect::<Vec<_>>(),
            "rays":skin.rays.iter().map(glam::DVec3::to_array).collect::<Vec<_>>()}),
        );
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

fn step(a: f64, b: f64, x: f64) -> f64 {
    let t = ((x - a) / (b - a)).clamp(0., 1.);
    t * t * t.mul_add(-2., 3.)
}
