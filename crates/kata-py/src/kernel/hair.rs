use kata_hair::loft::{SheetSpec, sheet};
use kata_hair::{Around, CanopySpec, CardsSpec, canopy, cards};
use kata_lib::curve::{fullness, natural_thickness};
use pyo3::prelude::*;

use super::super::{Part, to_python};
use super::{from_python, input};

#[pyfunction]
#[pyo3(signature = (curves, spec, *, body = None, cover = None))]
pub(super) fn kernel_hair_cards<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
    body: Option<&Part>,
    cover: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: CardsSpec = from_python(spec, "spec")?;
    let (mesh, report) = py
        .detach(|| {
            let around = Around {
                body: body.map(|part| &part.0),
                cover: cover.map(|part| &part.0),
            };
            cards(&curves.0, &spec, around)
        })
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature = (curves, spec, *, root_seam = None, body = None, cover = None))]
pub(super) fn kernel_hair_canopy<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
    root_seam: Option<&Part>,
    body: Option<&Part>,
    cover: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: CanopySpec = from_python(spec, "spec")?;
    let seam_mesh = root_seam.map(|part| &part.0);
    let around = Around {
        body: body.map(|part| &part.0),
        cover: cover.map(|part| &part.0),
    };
    let (mesh, report) = py
        .detach(|| canopy(&curves.0, &spec, seam_mesh, around))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_hair_sheet<'py>(
    py: Python<'py>,
    rails: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: SheetSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| sheet(&rails.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

/// The thickness of a strand at places with these widths and shares of its length, if its author does not say.
#[pyfunction]
pub(super) fn kernel_strand_thickness(widths: Vec<f64>, shares: Vec<f64>) -> Vec<f64> {
    widths
        .into_iter()
        .zip(shares)
        .map(|(width, share)| natural_thickness(width) * fullness(share))
        .collect()
}
