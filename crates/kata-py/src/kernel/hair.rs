use kata_hair::sheet::Style;
use pyo3::prelude::*;

use super::super::{Part, Skeleton, to_python};
use super::{from_python, input};

#[pyfunction]
pub(super) fn kernel_hair_cards(
    group: &Bound<'_, PyAny>,
    skeleton: Option<&Skeleton>,
    chain_prefix: &str,
) -> PyResult<(Part, Option<Skeleton>)> {
    let group = from_python(group, "group")?;
    let (mesh, rig) = kata_hair::cards(chain_prefix, &group, skeleton.map(|s| &s.inner), None).map_err(input)?;
    Ok((Part(mesh), rig.map(Skeleton::from_model)))
}

#[pyfunction]
pub(super) fn kernel_hair_style_resolve<'py>(
    py: Python<'py>,
    style: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let mut style: Style = from_python(style, "style")?;
    style.resolve().map_err(input)?;
    to_python(py, &style)
}

#[pyfunction]
pub(super) fn kernel_hair_style_edit<'py>(
    py: Python<'py>,
    style: &Bound<'py, PyAny>,
    batch: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let mut style: Style = from_python(style, "style")?;
    let requested = style.edit(&from_python(batch, "batch")?).map_err(input)?;
    Ok((to_python(py, &style)?, to_python(py, &requested)?))
}

#[pyfunction]
pub(super) fn kernel_hair_sheet_build<'py>(
    py: Python<'py>,
    style: &Bound<'py, PyAny>,
    skeleton: Option<&Skeleton>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let style: Style = from_python(style, "style")?;
    let built = style.build(skeleton.map(|s| &s.inner), None).map_err(input)?;
    let report = serde_json::json!({"charts": built.charts, "inner": built.inner, "joins": style.joins()});
    Ok((Part(built.mesh), to_python(py, &report)?))
}
