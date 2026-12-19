use std::sync::LazyLock;

use glam::{DMat3, Vec3};
use kata_anatomy::objects::reshape_rest;
use kata_kernel::field::sculpt::{Brush, Selection, brush_offsets};
use kata_kernel::field::{Tools, displace_mesh};
use kata_kernel::fold::{MeshFolds, Policy};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::{Map, Value, json};

use super::super::{Part, array, column, owned, to_python};
use super::{Geometry, from_python, input, vectors};

const CONTROLS: &str = include_str!("../../../../assets/controls.json");
const REST_ATTR: &str = "rest";
const SOFT_REST_ATTR: &str = "soft_rest_m";

#[derive(Deserialize)]
struct ControlsFolds {
    folds: Policy,
}

static DEFAULT_FOLDS: LazyLock<Policy> = LazyLock::new(|| {
    serde_json::from_str::<ControlsFolds>(CONTROLS)
        .expect("bundled assets/controls.json")
        .folds
});

const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

#[pyfunction]
pub(super) fn kernel_soft_select<'py>(
    py: Python<'py>,
    mesh: Geometry,
    selection: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let selection: Selection = from_python(selection, "selection")?;
    let (weights, share) = py.detach(|| selection.select(&mesh.0, TOOLS)).map_err(input)?;
    Ok((
        owned(py, &weights, &[weights.len()])?,
        owned(py, &share, &[share.len()])?,
    ))
}

#[pyfunction(signature=(mesh, weights, mirror_share, brush, scale=1.0))]
pub(super) fn kernel_sculpt_brush<'py>(
    py: Python<'py>,
    mesh: Geometry,
    weights: &Bound<'py, PyAny>,
    mirror_share: &Bound<'py, PyAny>,
    brush: &Bound<'py, PyAny>,
    scale: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let weights = array::<f32>(weights, "weights", "float32", &[])?;
    let mirror_share = array::<f32>(mirror_share, "mirror_share", "float32", &[])?;
    let brush: Brush = from_python(brush, "brush")?;
    let deltas = py
        .detach(|| {
            let twins = position_remap(&mesh.0.positions);
            brush_offsets(&mesh.0, &twins, &weights, &mirror_share, &brush, scale)
        })
        .map_err(input)?;
    vectors(py, &deltas)
}

#[pyfunction(signature=(mesh, deltas, *, transport="surface"))]
pub(super) fn kernel_displace_mesh<'py>(
    py: Python<'py>,
    mesh: Geometry,
    deltas: &Bound<'py, PyAny>,
    transport: &str,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let shifts: Vec<Vec3> = column::<f32, 3>(deltas, "deltas", "float32")?
        .iter()
        .copied()
        .map(Vec3::from)
        .collect();
    if shifts.len() != mesh.0.positions.len() {
        return Err(input(format!(
            "deltas has {} rows; the mesh has {} vertices",
            shifts.len(),
            mesh.0.positions.len()
        )));
    }
    if shifts.iter().any(|d| !d.is_finite()) {
        return Err(input("deltas must be finite"));
    }
    let surface = match transport {
        "surface" => true,
        "vertex" => false,
        other => return Err(input(format!("unknown transport {other:?}; use 'surface' or 'vertex'"))),
    };
    let (out, notes) = py
        .detach(move || {
            let mut before = mesh.0;
            // Core Geometry stores `rest`; kata-anatomy's `reshape_rest` reads `soft_rest_m`.
            let had_rest = !before.attributes.contains_key(SOFT_REST_ATTR) && before.attributes.contains_key(REST_ATTR);
            if had_rest && let Some(attr) = before.attributes.remove(REST_ATTR) {
                before.attributes.insert(SOFT_REST_ATTR.into(), attr);
            }
            let projector = (surface && !before.morphs.is_empty() && !before.indices.is_empty())
                .then(|| Projector::new(&before, None))
                .transpose()?;
            let carried = projector.map_or_else(
                || displace_mesh(&before, &|vertex, _| shifts[vertex]),
                |projector| {
                    displace_mesh(&before, &|vertex, p| {
                        if p == Vec3::from(before.positions[vertex]) {
                            return shifts[vertex];
                        }
                        let anchor = projector.closest(p.to_array()).anchor;
                        before.indices[anchor.face as usize]
                            .iter()
                            .zip(anchor.barycentric)
                            .map(|(&corner, weight)| shifts[corner as usize] * weight)
                            .sum()
                    })
                },
            );
            let mut out = carried.unwrap_or_else(|| before.clone());
            let mut notes = Map::new();
            if let Some(turned) = reshape_rest(&before, &mut out) {
                notes.insert("rest_turned_from_pose".into(), json!(true));
                if !turned.unsure.is_empty() {
                    notes.insert("rest_unsure_rows".into(), json!(turned.unsure));
                }
            }
            if had_rest && let Some(attr) = out.attributes.remove(SOFT_REST_ATTR) {
                out.attributes.insert(REST_ATTR.into(), attr);
            }
            Ok::<_, String>((out, Value::Object(notes)))
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &notes)?))
}

#[pyfunction(signature=(before, after, *, min_area_ratio=None, squashed=None))]
pub(super) fn kernel_folds(
    py: Python<'_>,
    before: Geometry,
    after: Geometry,
    min_area_ratio: Option<f32>,
    squashed: Option<f32>,
) -> PyResult<Bound<'_, PyAny>> {
    let policy = Policy {
        min_area_ratio: min_area_ratio.unwrap_or(DEFAULT_FOLDS.min_area_ratio),
        squashed: squashed.unwrap_or(DEFAULT_FOLDS.squashed),
    };
    if !policy.min_area_ratio.is_finite()
        || policy.min_area_ratio < 0.0
        || !policy.squashed.is_finite()
        || policy.squashed < 0.0
    {
        return Err(input("fold policy ratios must be finite and non-negative"));
    }
    let folds = py
        .detach(|| MeshFolds::find(&before.0, &after.0, policy, DMat3::IDENTITY))
        .map_err(input)?;
    to_python(py, &folds)
}
