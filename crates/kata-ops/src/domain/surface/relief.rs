use crate::{
    Args, Error, Out, input,
    spec::{op, param},
};
use kata_lib::subd::relief::{self, Ridge, RidgeSpec};
use kata_model::{JSON_TY, OpSpec, Ty};
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

pub(super) const SPEC: OpSpec = op(
    "surface_relief",
    "Evaluate named Gaussian displacement weights on a chart. Returns one array per feature in sample order.",
    &[
        param(
            "features",
            "Map each name to {point: [u,v,sigma_u,sigma_v], mirror?: bool} or {curve: linear Curve with \
             [u,v,0] controls, sigma}. Mirroring across u=0 preserves unit weight at the center.",
        )
        .of(Ty::Object("Relief"))
        .unit("chart coordinates"),
        param("points", "Sample pairs [u,v] in the same chart.")
            .of(Ty::List(&Ty::Tuple(&[Ty::Float, Ty::Float])))
            .unit("chart coordinates"),
    ],
    &[],
)
.returns(JSON_TY)
.errors(&["invalid_input"])
.examples(&["weights = kata.surface_relief({'tip': {'point': [0,0,2,1]}}, [[0,0],[1,0]])"]);

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Feature {
    Point {
        point: [f64; 4],
        #[serde(default)]
        mirror: bool,
    },
    Ridge(RidgeSpec),
}

pub(super) fn run_relief(args: &Args<'_>) -> Result<Out, Error> {
    let features: BTreeMap<String, Feature> = args.json("features")?;
    let points: Vec<[f64; 2]> = args.json("points")?;
    let mut result = json!({});
    for (name, feature) in features {
        let weights: Vec<_> = match feature {
            Feature::Point { point, mirror } => {
                if point[2] <= 0. || point[3] <= 0. {
                    return Err(input("a point needs positive widths"));
                }
                points.iter().map(|&p| relief::point(p, point, mirror)).collect()
            }
            Feature::Ridge(spec) => {
                let ridge = Ridge::try_from(spec).map_err(input)?;
                points.iter().map(|&p| ridge.weight(p)).collect()
            }
        };
        result[name] = json!(weights);
    }
    Ok(Out::json(&result))
}
