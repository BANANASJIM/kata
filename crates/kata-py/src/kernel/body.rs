use super::super::{Part, Skeleton, to_python};
use super::{Geometry, Parts, from_python, input};
use kata_anatomy::{objects, proportion, structure};
use pyo3::prelude::*;
use serde_json::json;
use std::collections::BTreeMap;

type Output = BTreeMap<String, Part>;
type Proportions<'py> = (Output, Option<Skeleton>, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_soft_material(material: &Bound<'_, PyAny>) -> PyResult<()> {
    let material: objects::Material = from_python(material, "material")?;
    material.check().map_err(input)?;
    Ok(())
}

#[pyfunction]
pub(super) fn kernel_soft_solve<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    meshes: Parts,
) -> PyResult<Bound<'py, PyAny>> {
    let settings: objects::Settings = from_python(settings, "settings")?;
    let parts = meshes.iter().map(|(k, v)| (k.clone(), &v.0)).collect();
    to_python(py, &py.detach(|| settings.solve(&parts)).map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_measure_rest(py: Python<'_>, mesh: Geometry) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &objects::measure(&mesh.0))
}

#[pyfunction]
pub(super) fn kernel_structure_align<'py>(
    py: Python<'py>,
    skin: Geometry,
    layout: &Bound<'py, PyAny>,
    joints: &Bound<'py, PyAny>,
    meshes: Parts,
) -> PyResult<(Output, Bound<'py, PyAny>)> {
    let layout = from_python(layout, "layout")?;
    let joints = from_python(joints, "joints")?;
    let parts = meshes.into_iter().map(|(k, v)| (k, v.0)).collect();
    let (placed, report) = py
        .detach(|| structure::place(&parts, &layout, &joints, &skin.0))
        .map_err(input)?;
    Ok((
        placed.into_iter().map(|(k, v)| (k, Part(v))).collect(),
        to_python(py, &report)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_body_proportion<'py>(
    py: Python<'py>,
    layout: &Bound<'py, PyAny>,
    controls: &Bound<'py, PyAny>,
    meshes: Parts,
    skeleton: Option<&Skeleton>,
) -> PyResult<Proportions<'py>> {
    let layout = from_python(layout, "layout")?;
    let controls = from_python(controls, "controls")?;
    let solved = proportion::solve(&layout, &controls).map_err(input)?;
    for path in layout.segments.iter().flat_map(|segment| &segment.parts) {
        if !meshes.contains_key(path) {
            return Err(input(format!("missing part {path}")));
        }
    }
    let (moved, rig) = py
        .detach(|| {
            let rig = skeleton.map(|s| {
                Skeleton::with_meta(
                    proportion::carry(
                        &s.inner,
                        meshes.values().map(|v| &v.0),
                        &layout.landmarks,
                        &solved.joints,
                    ),
                    Some(s),
                )
            });
            let moved = meshes
                .into_iter()
                .map(|(k, v)| solved.apply(&k, &v.0).map(|mesh| (k, Part(mesh))))
                .collect::<Result<_, _>>()?;
            Ok::<_, kata_anatomy::Error>((moved, rig))
        })
        .map_err(input)?;
    Ok((
        moved,
        rig,
        to_python(py, &json!({"joints_m":solved.joints,"lengths_m":solved.lengths_m}))?,
    ))
}

#[pyfunction]
pub(super) fn kernel_muscle_profile<'py>(
    py: Python<'py>,
    mesh: Geometry,
    profile: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let edit: kata_anatomy::muscle::Profile = from_python(profile, "profile")?;
    let (out, report) = py
        .detach(move || super::rest::edit(mesh.0, |m| edit.edit(m, &super::lookup(m))))
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_muscle_shape<'py>(
    py: Python<'py>,
    mesh: Geometry,
    shape: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let edit: kata_anatomy::muscle::TwoEnds = from_python(shape, "shape")?;
    let (out, report) = py
        .detach(move || super::rest::edit(mesh.0, |m| edit.edit(m, &super::lookup(m))))
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}
