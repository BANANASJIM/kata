#![allow(clippy::cast_precision_loss, clippy::many_single_char_names)]
mod design;
mod ears;
mod layout;
mod mesh;
mod openings;
mod pinna;
mod skin;
mod skull;

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, recipe};
use design::{Design, Head};

const NEEDS_DESIGN: &str = "head_surface needs a design that names its head version. Pass a preset's design, such as \
     kata.data('head_presets')['heads/start']['design'], edited or whole";
use kata_lib::loft::step;
use kata_model::{EDIT_TY, MM_PER_M, OpSpec, Ty};
use serde_json::json;

pub(super) const SHAPE: OpSpec = op(
    "head_surface",
    "Generate a symmetric Catmull-Clark quad head from skull sections, relief and concentric aperture curves. \
     Use subd_evaluate for the skin. The part has smooth_grazing on. The receipt gives ring indices (outer to inner), neck, limit landmarks \
     in mm, resolved controls, overlapping writers and limit interpolation error in meters.",
    &[
        CHARACTER,
        PATH,
        param(
            "derivatives",
            "Include sparse radial rows [column, weight], names, chart [u,v] and ray directions at limit \
             stations of the base skin (before appended ear points). A design mm changes the limit in meters by ray * weight * scale / 1000. \
             For ears, construction gives a surface_loft patch per side in local meters. Multiply rows by row_scale and add center_m. \
             The first row shares the skin before limit inversion.",
        )
        .of(Ty::Bool)
        .keyword()
        .or("False"),
        param(
            "design",
            "{version, controls, layers, ears}. version names the head construction; start from a preset's design, \
             such as kata.data('head_presets')['heads/start']['design'], edited or whole. Set ears={} for welded pinnae \
             or ears={crown: true} for upright ears. See data('head_surface'). Controls and layers are sparse maps. \
             Last writer wins, controls has writer index zero. The recipe stores the resolved controls.",
        )
        .of(Ty::Object("HeadDesign"))
        .keyword()
        .unit("design mm, scale in mm/design mm"),
    ],
    &["<path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input", "bundled_data"])
.examples(&[
    "start = kata.data('head_presets')['heads/start']['design']\n\
             head = kata.head_surface(kata.Character(), 'head.face', design=start | {'controls':{'nose.tip': 1}})\n\
             skin, info = kata.subd_evaluate(head.part('head.face'), 2)",
]);

pub(super) fn spec() -> Result<Out, Error> {
    let mut spec = skull::specification(None)?;
    let head: Head = serde_json::from_value(spec.clone()).expect("bundled head");
    spec["ears"] = pinna::specification()?;
    spec["controls"] = json!(head.defaults());
    for (name, shape) in &head.volumes {
        spec["relief"][name] = json!({"point":shape,"mirror":head.skull.is_some()});
    }
    Ok(Out::json(&spec))
}

pub(super) fn presets() -> Result<Out, Error> {
    Ok(Out::json(&json!(design::presets()?)))
}

pub(super) fn run_surface(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let mut design: Design = args
        .json_opt("design")?
        .filter(|d: &Design| d.version.is_some())
        .ok_or_else(|| input(NEEDS_DESIGN).suggest("kata.data('head_presets')['heads/start']['design']"))?;
    let head: Head = serde_json::from_value(skull::specification(design.version.as_deref())?).expect("bundled head");
    let mut ears = design.ears.take();
    if ears.is_some() && head.skull.is_none() {
        return Err(input("ears require a whole-head design"));
    }
    let profile = ears.as_mut().map(pinna::Ears::resolve).transpose()?;
    let pinnae = profile.as_ref().zip(ears.as_ref());
    let (controls, overlap) = head.resolve(design)?;
    let scale = controls["scale"] / f64::from(MM_PER_M);
    let mut net = layout::Net::build(&head, &controls, pinnae.map(|(p, e)| p.window(e)));
    let mut skin = skin::Skin::build(&head, &net, &controls);
    let derivatives = args.json_opt("derivatives")?.unwrap_or_default();
    let (patches, construction) = pinnae
        .map(|(p, e)| ears::attach(&mut net, &mut skin.points, e, p, scale, derivatives))
        .transpose()?
        .unwrap_or_default();
    let mut mesh = mesh::build(&head.layout, &net, &skin.points, scale);
    let (cage, error) =
        kata_lib::subd::interpolate(&mut mesh, head.layout.inverse_steps, net.uv.len()).map_err(input)?;
    let landmarks = mesh::landmarks(&mesh);
    mesh.positions = cage.into();
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    mesh.smooth_grazing = Some(true);
    let mut resolved = json!({"version":head.version,"controls":controls});
    if let Some(e) = ears {
        resolved["ears"] = json!(e);
    }
    let value = recipe::generated(tree.clone(), path, mesh, &SHAPE, &resolved)?;
    let mut receipt = Receipt::new(SHAPE.name, tree, &value)
        .with("design", resolved)
        .with("overlap", overlap)
        .with("rings", net.rings)
        .with("neck", net.neck)
        .with("ears", patches)
        .with("source_indices", net.points)
        .with("vault_contacts", skin.contacts)
        .with("landmarks_mm", landmarks)
        .with("interpolation_max_m", error);
    if derivatives {
        if !construction.is_null() {
            receipt = receipt.with("construction", construction);
        }
        receipt = receipt.with(
            "basis",
            json!({"names":skin.names,"rows":skin.rows,
            "uv":net.uv.iter().map(glam::DVec2::to_array).collect::<Vec<_>>(),
            "rays":skin.rays.iter().map(glam::DVec3::to_array).collect::<Vec<_>>()}),
        );
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

pub(super) fn parameters(
    step: &kata_model::Step,
    _: &[(u64, f64)],
    regions: &[&str],
) -> Result<Vec<recipe::replay::Parameter>, Error> {
    let design = &step.params["design"];
    let head: Head = crate::typed("head", &skull::specification(design["version"].as_str())?)?;
    let mut params = Vec::new();
    for &region in regions {
        let name = region.split('.').next().expect("region");
        let prefix = format!("{name}.");
        for key in head
            .form
            .keys()
            .chain(head.volumes.keys())
            .filter(|k| k.starts_with(&prefix))
        {
            params.push(recipe::replay::Parameter {
                pointer: format!("/design/controls/{key}"),
                unit: "design_mm",
            });
        }
        if name == "ear"
            && let Some(controls) = design["ears"]["controls"].as_object()
        {
            for key in controls.keys() {
                params.push(recipe::replay::Parameter {
                    pointer: format!("/design/ears/controls/{key}"),
                    unit: "design_mm",
                });
            }
        }
    }
    Ok(params)
}
