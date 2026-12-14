use crate::{
    Args, Error, Out, input, parse, part, recipe,
    spec::{CHARACTER, PATH, op, param},
};
use kata_garment::drape::Fit;
use kata_kernel::spec::Point;
use kata_model::{EDIT_TY, OpSpec, SemanticPath, Step, Ty};
use serde::Deserialize;
use serde_json::{Value, json};

pub(super) const SPEC: OpSpec = op(
    "garment_fit",
    "Fit an existing thin mesh, including an import. Preserve render rows, project against a public surface, \
     attach and transfer skin. Inspect before and after crossings, gap and strain.",
    &[
        CHARACTER,
        PATH,
        param(
            "fit",
            "{body: {part, region, side, clearance, reach} as surface_review, align: [[from,to],...] point pairs as \
             deform for an initial similarity, pins: fixed garment vertex rows after alignment, friction, solve: as \
             garment_drape}. Equal positions simulate together. Use normal for an outward open skin. steps=0 previews alignment.",
        )
        .of(Ty::Object("GarmentFit"))
        .unit("m, s, kg/m², N/m")
        .defaults(|| recipe::defaults::<Fit>(&json!({"body":{"part":"surface"}}))),
    ],
    super::CHANGES,
)
.returns(EDIT_TY)
.errors(&["invalid_input", "unknown_part"]);

pub(super) fn run_fit(args: &Args<'_>) -> Result<Out, Error> {
    let tree = args.character("character")?;
    let path = args.str("path")?;
    let key = parse(path)?;
    let raw: Value = args.json("fit")?;
    let fit: Fit = crate::typed("fit", &raw)?;
    if key == fit.body.part {
        return Err(input("use a separate body path"));
    }
    let old = part(tree, path)?;
    let body = part(tree, fit.body.part.as_str())?;
    let mut result = fit.apply(tree, old, body).map_err(input)?;
    recipe::edit::checkpoint(&mut result.mesh.recipe, old);
    recipe::append(&mut result.mesh, SPEC.name, json!({"path":path,"fit":fit}));
    let mut value = recipe::attached(tree.clone(), &key, Some(&fit.body.part));
    value.parts.insert(key.clone(), result.mesh);
    recipe::layer::refresh_from(&mut value, &key)?;
    let mut receipt = recipe::generation_receipt(SPEC.name, tree, &value, path, "fit", &raw)?
        .with("before", result.before)
        .with("after", result.after)
        .with("backend", result.backend)
        .with("last_step_m", result.last_step_m);
    if old.weights.is_some() && body.weights.is_some() {
        receipt
            .losses
            .push(format!("{path}: replaced garment skin with driver weights"));
    }
    Ok(Out::edit(receipt.into_edit(value)))
}

pub(super) fn reads(step: &Step) -> Vec<SemanticPath> {
    fn collect(point: &Point, paths: &mut Vec<SemanticPath>) {
        match point {
            Point::Landmark(path, _) | Point::Region(path, _) => paths.push(path.clone()),
            Point::Mix(terms) => {
                for (at, _) in terms {
                    collect(at, paths);
                }
            }
            Point::Joint(_) | Point::Point(_) => {}
        }
    }

    let mut paths = Vec::new();
    if let Ok(pairs) = Vec::<[Point; 2]>::deserialize(&step.params["fit"]["align"]) {
        for point in pairs.iter().flatten() {
            collect(point, &mut paths);
        }
    }
    paths.retain(|path| path.as_str() != step.params["path"]);
    paths
}
