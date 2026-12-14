use glam::DVec3;
use kata_lib::{
    loft, subd,
    subd::patch::{identify, station},
};
use kata_model::{EDIT_TY, OpSpec, Ty};
use serde::{Deserialize, Serialize};
use serde_json::json;

use crate::spec::{CHARACTER, PATH, op, param};
use crate::{Args, Error, Out, Receipt, input, parse, recipe};

pub(super) const BASIS: OpSpec = op(
    "surface_basis",
    "Evaluate a bicubic loft at paired coordinates. Each row lists [column, weight] for a weighted sum of \
     scalar or XYZ controls flattened with u varying fastest. Centered secant slopes inside, zero slope \
     and constant extension at the ends. A periodic section uses a uniform cubic B-spline.",
    &[
        param(
            "u",
            "Increasing stations along each section or the number of poles around a closed ring.",
        )
        .of(Ty::Union(&[Ty::List(&Ty::Float), Ty::Int]))
        .unit("u or count"),
        param("v", "Increasing section stations.")
            .of(Ty::List(&Ty::Float))
            .unit("v"),
        param("points", "Sample pairs [u, v]. A closed section uses u in turns.")
            .of(Ty::List(&Ty::Tuple(&[Ty::Float, Ty::Float])))
            .unit("u, v"),
    ],
    &[],
)
.returns(Ty::List(&Ty::List(&Ty::Tuple(&[Ty::Int, Ty::Float]))))
.errors(&["invalid_input"])
.examples(&["rows = kata.surface_basis([0,1], [0,1], [[0.5,0.5]])"]);

pub(super) const LOFT: OpSpec = op(
    "surface_loft",
    "Sample corresponding cubic sections into a quad cage. Column tangent cross row tangent faces out. \
     Rebuild the same surface at different sampling densities. Use surface_basis to fit the poles.",
    &[
        CHARACTER,
        PATH,
        param(
            "patch",
            "Object with u, v as in surface_basis, poles [len(v), width, 3] in meters, columns \
             and rows giving the u and v sample stations. Omit the repeated seam on a closed section. \
             Or curves {name: Curve or {path, step, optional curve}}, sections {name: v}, optional guides {name: u}. \
             Use increasing columns and rows from 0 to 1, omitting 1 on closed axes. Optional alignment {name: {reverse, \
             phase, marks: {label: [patch_t, curve_t]}}}. space is cage or limit (inverse Catmark). \
             Optional fairness {strength, max_error_m, keep?: [bottom/top/left/right]} smooths cage strips within a station and half-step limit tolerance.",
        )
        .of(Ty::Object("Loft"))
        .unit("m, u, v"),
    ],
    &["<path>/*"],
)
.returns(EDIT_TY)
.errors(&["invalid_input"])
.examples(&["skin = kata.surface_loft(character, 'ear.L', patch)"]);

#[derive(Serialize, Deserialize)]
#[serde(untagged)]
enum Axis {
    Open(Vec<f64>),
    Ring(usize),
}

fn check(axis: &[f64], name: &str) -> Result<(), Error> {
    if axis.len() < 2 || axis.windows(2).any(|w| w[1] <= w[0]) {
        return Err(input(format!("{name} needs at least two strictly increasing stations")));
    }
    Ok(())
}

impl Axis {
    fn width(&self, v: &[f64]) -> Result<usize, Error> {
        check(v, "v")?;
        match self {
            Self::Open(axis) => {
                check(axis, "u")?;
                Ok(axis.len())
            }
            Self::Ring(n) if *n >= 3 && u32::try_from(*n).is_ok() => Ok(*n),
            Self::Ring(_) => Err(input("u needs at least three poles in a ring addressable by u32")),
        }
    }

    fn row(&self, v: &[f64], p: [f64; 2]) -> Vec<(usize, f64)> {
        match self {
            Self::Open(u) => loft::tensor(u, v, p),
            Self::Ring(n) => loft::product(&loft::periodic(p[0], *n), &loft::section(v, p[1]), *n),
        }
    }
}

pub(super) fn run_basis(args: &Args<'_>) -> Result<Out, Error> {
    let u: Axis = args.json("u")?;
    let v: Vec<f64> = args.json("v")?;
    u.width(&v)?;
    let points: Vec<[f64; 2]> = args.json("points")?;
    Ok(Out::json(&points.into_iter().map(|p| u.row(&v, p)).collect::<Vec<_>>()))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    u: Axis,
    v: Vec<f64>,
    poles: Vec<Vec<[f64; 3]>>,
    columns: Vec<f64>,
    rows: Vec<f64>,
}

pub(super) fn run_loft(args: &Args<'_>) -> Result<Out, Error> {
    let character = args.character("character")?;
    let target = parse(args.str("path")?)?;
    let raw: serde_json::Value = args.json("patch")?;
    if raw.get("curves").is_some() {
        return super::patch::generate(args, &LOFT, &raw);
    }
    let patch: Patch = crate::typed("patch", &raw)?;
    let width = patch.u.width(&patch.v)?;
    if patch.poles.len() != patch.v.len() || patch.poles.iter().any(|r| r.len() != width) {
        return Err(input(format!(
            "expected poles [{}, {width}, 3] in meters",
            patch.v.len()
        )));
    }
    check(&patch.columns, "columns")?;
    check(&patch.rows, "rows")?;
    let closed = matches!(patch.u, Axis::Ring(_));
    if closed && patch.columns[patch.columns.len() - 1] - patch.columns[0] >= 1. {
        return Err(input("closed columns must span less than one turn"));
    }
    let mut points = Vec::new();
    for &v in &patch.rows {
        for &u in &patch.columns {
            let point: DVec3 = patch
                .u
                .row(&patch.v, [u, v])
                .into_iter()
                .map(|(k, w)| DVec3::from_array(patch.poles[k / width][k % width]) * w)
                .sum();
            points.push(point.as_vec3().to_array());
        }
    }
    let mut mesh = subd::cage(&points, patch.columns.len(), closed).map_err(input)?;
    identify(&mut mesh, &patch.columns, &patch.rows);
    let value = recipe::generated(character.clone(), target, mesh, &LOFT, &patch)?;
    let receipt = Receipt::new(LOFT.name, character, &value)
        .with("shape", json!([patch.rows.len(), patch.columns.len()]))
        .with("closed", closed);
    Ok(Out::edit(receipt.into_edit(value)))
}

pub(super) fn parameters(
    step: &kata_model::Step,
    support: &[(u64, f64)],
    _: &[&str],
) -> Result<Vec<recipe::replay::Parameter>, Error> {
    let patch: Patch = crate::typed("patch", &step.params["patch"])?;
    let width = patch.u.width(&patch.v)?;
    let mut poles = std::collections::BTreeSet::new();
    for &v in &patch.rows {
        for &u in &patch.columns {
            if support.iter().any(|&(id, w)| w != 0. && id == station(u, v)) {
                for (index, w) in patch.u.row(&patch.v, [u, v]) {
                    if w != 0. {
                        poles.insert(index);
                    }
                }
            }
        }
    }
    Ok(poles
        .into_iter()
        .flat_map(|i| {
            (0..3).map(move |axis| recipe::replay::Parameter {
                pointer: format!("/patch/poles/{}/{}/{axis}", i / width, i % width),
                unit: "m",
            })
        })
        .collect())
}
