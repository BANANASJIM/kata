use super::super::Skeleton;
use super::{Geometry, Part, Parts, anatomy::meshes, from_python, from_python_opt, input, to_python};
use kata_face::{
    brows,
    eyes::{build, data},
    mouth, review,
};
use pyo3::prelude::*;
use std::collections::BTreeMap;

fn context(skeleton: Option<&Skeleton>, supports: Parts, joints: BTreeMap<String, String>) -> PyResult<build::Context> {
    Ok(build::Context {
        supports: meshes(supports)?,
        skeleton: skeleton.map(|s| s.inner.clone()),
        joints,
    })
}

/// The face, its skeleton, the expressions, the report and what the face remembers of its eyes.
type Rigged<'py> = (Part, Skeleton, Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_brow_design(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &brows::data::data().map_err(input)?.design)
}

type BrowRig<'py> = (Part, Vec<String>, Bound<'py, PyAny>, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_brow_rig<'py>(
    py: Python<'py>,
    face: Geometry,
    known: Option<&Bound<'py, PyAny>>,
    design: Option<&Bound<'py, PyAny>>,
    brows: &Bound<'py, PyAny>,
    cheek_lift: bool,
) -> PyResult<BrowRig<'py>> {
    let (mesh, found) = brows::build::rig(
        face.0,
        from_python_opt(known, "brows")?,
        from_python_opt(design, "design")?.as_ref(),
        from_python(brows, "brows")?,
        cheek_lift,
    )
    .map_err(input)?;
    Ok((
        Part(mesh),
        found.expressions,
        to_python(py, &found.report)?,
        to_python(py, &found.known)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_validate_expression_options(options: &Bound<'_, PyAny>) -> PyResult<()> {
    from_python::<BTreeMap<String, kata_model::ExpressionOptions>>(options, "options").map(drop)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_eye_rig<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: Option<&Skeleton>,
    known: Option<&Bound<'py, PyAny>>,
    design: Option<&Bound<'py, PyAny>>,
    lids: &Bound<'py, PyAny>,
    joints: BTreeMap<String, String>,
    supports: Parts,
) -> PyResult<Rigged<'py>> {
    let (mesh, rig, found) = build::rig(
        face.0,
        context(skeleton, supports, joints)?,
        from_python_opt(known, "eyes")?,
        from_python_opt(design, "design")?.as_ref(),
        &from_python(lids, "lids")?,
    )
    .map_err(input)?;
    Ok((
        Part(mesh),
        Skeleton::from_model(rig),
        to_python(py, &found.expressions)?,
        to_python(py, &found.report)?,
        to_python(py, &found.known)?,
    ))
}
/// Every key of the eye design with its default, unit and meaning.
#[pyfunction]
pub(super) fn kernel_eye_design(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &data::data().map_err(input)?.design)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_eye_layers<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: &Skeleton,
    known: &Bound<'py, PyAny>,
    design: Option<&Bound<'py, PyAny>>,
    selection: &Bound<'py, PyAny>,
    joints: BTreeMap<String, String>,
    supports: Parts,
) -> PyResult<(BTreeMap<String, Part>, Bound<'py, PyAny>)> {
    let (parts, report) = build::layers(
        &face.0,
        context(Some(skeleton), supports, joints)?,
        &from_python(known, "eyes")?,
        from_python_opt(design, "design")?.as_ref(),
        from_python(selection, "selection")?,
    )
    .map_err(input)?;
    Ok((
        parts.into_iter().map(|(name, m)| (name, Part(m))).collect(),
        to_python(py, &report)?,
    ))
}
#[pyfunction]
pub(super) fn kernel_mouth_design(py: Python<'_>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &mouth::data::data().map_err(input)?.design)
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_mouth_rig<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: Option<&Skeleton>,
    known: Option<&Bound<'py, PyAny>>,
    design: Option<&Bound<'py, PyAny>>,
    lips: &Bound<'py, PyAny>,
    opening: Option<&Bound<'py, PyAny>>,
    joints: BTreeMap<String, String>,
    keep_existing: bool,
) -> PyResult<Rigged<'py>> {
    let ctx = mouth::build::Context {
        skeleton: skeleton.map(|s| s.inner.clone()),
        joints,
    };
    let (mesh, rig, found) = mouth::build::rig(
        face.0,
        ctx,
        from_python_opt(known, "mouth")?,
        from_python_opt(design, "design")?.as_ref(),
        &from_python(lips, "lips")?,
        from_python_opt(opening, "opening")?.as_ref(),
        keep_existing,
    )
    .map_err(input)?;
    Ok((
        Part(mesh),
        Skeleton::from_model(rig),
        to_python(py, &found.expressions)?,
        to_python(py, &found.report)?,
        to_python(py, &found.known)?,
    ))
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_mouth_layers<'py>(
    py: Python<'py>,
    face: Geometry,
    skeleton: &Skeleton,
    known: &Bound<'py, PyAny>,
    design: Option<&Bound<'py, PyAny>>,
    selection: &Bound<'py, PyAny>,
    joints: BTreeMap<String, String>,
) -> PyResult<(BTreeMap<String, Part>, Bound<'py, PyAny>)> {
    let ctx = mouth::build::Context {
        skeleton: Some(skeleton.inner.clone()),
        joints,
    };
    let (parts, report) = mouth::build::layers(
        &face.0,
        ctx,
        &from_python(known, "mouth")?,
        from_python_opt(design, "design")?.as_ref(),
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
