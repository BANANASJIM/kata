use glam::DVec3;
use kata_lib::{
    loft::{self, Axis, Grid},
    subd,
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
     and constant extension at the ends before any support taper. A periodic section uses a uniform cubic B-spline.",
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
        param(
            "support",
            "Optional open-chart taper [u_full, u_end, v_start, v_full, v_fade, v_end]. \
             Rows fade to zero beyond the full span.",
        )
        .of(Ty::List(&Ty::Float))
        .unit("u, v")
        .keyword()
        .optional(),
    ],
    &[],
)
.returns(Ty::List(&Ty::List(&Ty::Tuple(&[Ty::Int, Ty::Float]))))
.errors(&["invalid_input"])
.examples(&["rows = kata.surface_basis([0,1], [0,1], [[0.5,0.5]])"]);

pub(super) const LOFT: OpSpec = op(
    "surface_loft",
    "Loft corresponding sections into a quad cage. Column tangent cross row tangent faces out. \
     Rebuild the same surface at different sampling densities. Use surface_basis to fit the poles.",
    &[
        CHARACTER,
        PATH,
        param(
            "patch",
            "Object with u, v and optional support as in surface_basis, poles [len(v), width, 3] in meters, columns \
             and rows giving the u and v sample stations. Omit the repeated seam on a closed section. \
             Or curves {name: Curve or {path, step, optional curve}}, sections {name: v}, optional guides {name: u}. Use ruled=true for linear interpolation between sections. \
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

pub(super) fn run_basis(args: &Args<'_>) -> Result<Out, Error> {
    let grid = Grid {
        u: args.json("u")?,
        v: args.json("v")?,
        support: args.json_opt("support")?,
    };
    grid.validate().map_err(input)?;
    let points: Vec<[f64; 2]> = args.json("points")?;
    Ok(Out::json(&points.into_iter().map(|p| grid.row(p)).collect::<Vec<_>>()))
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Patch {
    #[serde(flatten)]
    grid: Grid,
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
    patch.grid.validate().map_err(input)?;
    let width = patch.grid.width();
    if patch.poles.len() != patch.grid.v.len() || patch.poles.iter().any(|r| r.len() != width) {
        return Err(input(format!(
            "expected poles [{}, {width}, 3] in meters",
            patch.grid.v.len()
        )));
    }
    loft::check(&patch.columns, "columns").map_err(input)?;
    loft::check(&patch.rows, "rows").map_err(input)?;
    let closed = matches!(patch.grid.u, Axis::Ring(_));
    if closed && patch.columns[patch.columns.len() - 1] - patch.columns[0] >= 1. {
        return Err(input("closed columns must span less than one turn"));
    }
    let mut points = Vec::new();
    for &v in &patch.rows {
        for &u in &patch.columns {
            let point: DVec3 = patch
                .grid
                .row([u, v])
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
    patch.grid.validate().map_err(input)?;
    let width = patch.grid.width();
    let mut poles = std::collections::BTreeSet::new();
    for &v in &patch.rows {
        for &u in &patch.columns {
            if support.iter().any(|&(id, w)| w != 0. && id == station(u, v)) {
                for (index, w) in patch.grid.row([u, v]) {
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
