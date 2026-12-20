use super::super::Skeleton;
use super::{Geometry, Part, Parts, anatomy::meshes, from_python, input, to_python};
use kata_face::{eyes::build, head, review};
use pyo3::prelude::*;
use std::collections::BTreeMap;

#[pyfunction]
pub(super) fn kernel_head_spec(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &head::spec().map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_head_surface<'py>(
    py: Python<'py>,
    design: &Bound<'py, PyAny>,
    derivatives: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let (face, report) = head::build(&from_python(design, "design")?, derivatives).map_err(input)?;
    Ok((Part(face), to_python(py, &report)?))
}
fn context(skeleton: Option<&Skeleton>, supports: Parts, joints: BTreeMap<String, String>) -> PyResult<build::Context> {
    Ok(build::Context {
        supports: meshes(supports)?,
        skeleton: skeleton.map(|s| s.inner.clone()),
        joints,
    })
}

#[pyfunction]
pub(super) fn kernel_eye_rig<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: Option<&Skeleton>,
    design: &Bound<'py, PyAny>,
    keep_rims: Vec<String>,
    joints: BTreeMap<String, String>,
    supports: Parts,
) -> PyResult<(Part, Skeleton, Bound<'py, PyAny>)> {
    let (mesh, rig, report) = build::rig(
        face.0,
        context(skeleton, supports, joints)?,
        &from_python(design, "design")?,
        &keep_rims,
    )
    .map_err(input)?;
    Ok((Part(mesh), Skeleton::from_model(rig), to_python(py, &report)?))
}
#[pyfunction]
pub(super) fn kernel_eye_layers<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: &Skeleton,
    design: &Bound<'py, PyAny>,
    selection: &Bound<'py, PyAny>,
    joints: BTreeMap<String, String>,
    supports: Parts,
) -> PyResult<(BTreeMap<String, Part>, Bound<'py, PyAny>)> {
    let (parts, report) = build::layers(
        &face.0,
        context(Some(skeleton), supports, joints)?,
        &from_python(design, "design")?,
        from_python(selection, "selection")?,
    )
    .map_err(input)?;
    Ok((
        parts.into_iter().map(|(name, m)| (name, Part(m))).collect(),
        to_python(py, &report)?,
    ))
}
#[pyfunction]
pub(super) fn kernel_face_measure<'py>(
    py: Python<'py>,
    parts: Parts,
    skeleton: Option<&Skeleton>,
    mapping: &Bound<'py, PyAny>,
    options: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let report = review::read(
        meshes(parts)?,
        skeleton.map(|s| s.inner.clone()),
        from_python(mapping, "mapping")?,
        from_python(options, "options")?,
    )
    .map_err(input)?;
    to_python(py, &report)
}
