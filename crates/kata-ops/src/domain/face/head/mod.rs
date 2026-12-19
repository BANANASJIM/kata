use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, parse, recipe};
use kata_model::{EDIT_TY, OpSpec, Ty};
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

use kata_face::head;
pub(super) fn spec() -> Result<Out, Error> {
    Ok(Out::json(&head::spec()?))
}
pub(super) fn presets() -> Result<Out, Error> {
    Ok(Out::json(&json!(head::presets()?)))
}

pub(super) fn run_surface(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = parse(args.str("path")?)?;
    let design = args
        .json_opt::<serde_json::Value>("design")?
        .filter(|d| d["version"].is_string())
        .ok_or_else(|| {
            crate::input(head::NEEDS_DESIGN).suggest("kata.data('head_presets')['heads/start']['design']")
        })?;
    let (mut mesh, report) = head::build(&design, args.json_opt("derivatives")?.unwrap_or_default())
        .map_err(|e| Error::from(e).suggest("kata.data('head_surface')"))?;
    mesh.smooth_grazing = Some(true);
    let value = recipe::generated(tree.clone(), path, mesh, &SHAPE, &report["design"])?;
    let mut receipt = Receipt::new(SHAPE.name, tree, &value);
    for (name, v) in report.as_object().expect("head report") {
        receipt = receipt.with(name, v);
    }
    Ok(Out::edit(receipt.into_edit(value)))
}
pub(super) fn parameters(
    step: &kata_model::Step,
    _: &[(u64, f64)],
    regions: &[&str],
) -> Result<Vec<recipe::replay::Parameter>, Error> {
    let design = &step.params["design"];
    let head = head::spec()?;
    let mut params = Vec::new();
    for &region in regions {
        let name = region.split('.').next().expect("region");
        let prefix = format!("{name}.");
        for key in head["form"]
            .as_object()
            .expect("form")
            .keys()
            .chain(head["volumes"].as_object().expect("volumes").keys())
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
