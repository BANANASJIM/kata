use super::super::Skeleton;
use super::{Part, Parts, from_python, input, to_python};
use kata_model::{Mesh, SemanticPath};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::collections::BTreeMap;

pub(super) fn meshes(parts: Parts) -> PyResult<BTreeMap<SemanticPath, Mesh>> {
    parts
        .into_iter()
        .map(|(path, g)| Ok((path.parse().map_err(input)?, g.0)))
        .collect()
}

#[pyfunction]
pub(super) fn kernel_anatomy_extract<'py>(
    py: Python<'py>,
    parts: Parts,
    standard: &Bound<'py, PyAny>,
    target: &str,
    expressions: &Bound<'py, PyAny>,
    hints: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let parts = meshes(parts)?;
    let positions = parts
        .iter()
        .map(|(path, m)| (path.clone(), m.positions.clone()))
        .collect();
    let paths = parts.keys().cloned().collect::<Vec<_>>();
    let report = kata_anatomy::extract_parts(
        &parts,
        &from_python(expressions, "expressions")?,
        &positions,
        &from_python(standard, "standard")?,
        target,
        &paths,
        &from_python(hints, "hints")?,
    )
    .map_err(input)?;
    to_python(py, &report)
}

#[pyfunction]
pub(super) fn kernel_protocol(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, kata_model::protocol::protocol())
}

#[pyfunction]
pub(super) fn kernel_landmark_names() -> BTreeMap<&'static str, Vec<&'static str>> {
    kata_model::heuristics::landmarks().collect()
}

#[pyfunction]
pub(super) fn kernel_part_role(path: &str) -> Option<&'static str> {
    kata_model::protocol::protocol().part_role(path)
}

#[pyfunction]
pub(super) fn kernel_annotate<'py>(
    py: Python<'py>,
    parts: Parts,
    skeleton: Option<&Skeleton>,
    mapping: &Bound<'py, PyAny>,
    source: Option<&str>,
    rest: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let out = kata_annotate::annotate_raw(
        meshes(parts)?,
        skeleton.map(|s| s.inner.clone()),
        from_python(mapping, "mapping")?,
        source,
        rest,
    )
    .map_err(input)?;
    let result = PyDict::new(py);
    let parts = PyDict::new(py);
    for (path, m) in out.parts {
        parts.set_item(path.as_str(), Part(m))?;
    }
    result.set_item("parts", parts)?;
    result.set_item("skeleton", out.skeleton.map(Skeleton::from_model))?;
    result.set_item("mapping", to_python(py, &out.mapping)?)?;
    result.set_item("report", to_python(py, &out.report)?)?;
    Ok(result)
}
