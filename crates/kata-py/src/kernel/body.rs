use super::super::{Part, Skeleton, array, column, to_python};
use super::{Geometry, Parts, from_python, input};
use kata_anatomy::{proportion, structure};
use kata_simulate as simulate;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::json;
use std::collections::BTreeMap;

type Output = BTreeMap<String, Part>;
type Proportions<'py> = (Output, Option<Skeleton>, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_contact_gap(py: Python<'_>, moving: Geometry, fixed: Geometry) -> PyResult<f64> {
    py.detach(|| simulate::contact_gap(&moving.0, &fixed.0)).map_err(input)
}

#[pyfunction]
pub(super) fn kernel_soft_material(material: &Bound<'_, PyAny>) -> PyResult<()> {
    let material: simulate::Material = from_python(material, "material")?;
    material.check().map_err(input)?;
    Ok(())
}

fn require_field<'py>(dict: &Bound<'py, PyDict>, body: &str, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| input(format!("volumes[{body:?}] is missing required field {key:?}")))
}

fn extract_fiber(value: Option<Bound<'_, PyAny>>) -> PyResult<simulate::Fiber> {
    let Some(val) = value.filter(|v| !v.is_none()) else {
        return Ok(simulate::Fiber::Uniform([1.0, 0.0, 0.0]));
    };
    let arr = val.py().import("numpy")?.call_method1("asarray", (&val,))?;
    let shape: Vec<usize> = arr.getattr("shape")?.extract()?;
    match shape.as_slice() {
        [3] => {
            let vals = array::<f64>(&arr, "fiber", "float64", &[])?;
            Ok(simulate::Fiber::Uniform([vals[0], vals[1], vals[2]]))
        }
        [_, 3] => Ok(simulate::Fiber::Field(
            column::<f64, 3>(&arr, "fiber", "float64")?.to_vec(),
        )),
        _ => Err(input(format!("fiber needs shape (3,) or (T, 3); got {shape:?}"))),
    }
}

fn extract_volumes(volumes: Option<&Bound<'_, PyDict>>) -> PyResult<BTreeMap<String, simulate::BodyVolume>> {
    let mut out = BTreeMap::new();
    let Some(map) = volumes else {
        return Ok(out);
    };
    for (key, value) in map.iter() {
        let name: String = key.extract()?;
        let dict = value
            .cast::<PyDict>()
            .map_err(|_| input(format!("volumes[{name:?}] must be a dict")))?;
        let cells = column::<u32, 4>(&require_field(dict, &name, "cells")?, "cells", "uint32")?.to_vec();
        let interior_rest = column::<f64, 3>(
            &require_field(dict, &name, "interior_rest")?,
            "interior_rest",
            "float64",
        )?
        .to_vec();
        let interior_position = column::<f64, 3>(
            &require_field(dict, &name, "interior_position")?,
            "interior_position",
            "float64",
        )?
        .to_vec();
        let stretch = match dict.get_item("stretch")?.filter(|v| !v.is_none()) {
            Some(v) => v.extract::<f64>()?,
            None => 1.0,
        };
        let fiber = extract_fiber(dict.get_item("fiber")?)?;
        let cell_moduli_pa = match dict.get_item("cell_moduli_pa")?.filter(|v| !v.is_none()) {
            Some(v) => column::<f64, 2>(&v, "cell_moduli_pa", "float64")?.to_vec(),
            None => Vec::new(),
        };
        out.insert(
            name,
            simulate::BodyVolume {
                cells,
                interior_rest,
                interior_position,
                fiber,
                stretch,
                cell_moduli_pa,
            },
        );
    }
    Ok(out)
}

#[pyfunction(signature=(settings, meshes, volumes=None))]
pub(super) fn kernel_soft_solve<'py>(
    py: Python<'py>,
    settings: &Bound<'py, PyAny>,
    meshes: Parts,
    volumes: Option<&Bound<'py, PyDict>>,
) -> PyResult<Bound<'py, PyAny>> {
    let settings: simulate::Settings = from_python(settings, "settings")?;
    let volumes = extract_volumes(volumes)?;
    let parts = meshes.iter().map(|(k, v)| (k.clone(), &v.0)).collect();
    to_python(py, &py.detach(|| settings.solve(&parts, &volumes)).map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_soft_rest_digest(mesh: Geometry) -> Option<String> {
    simulate::surface_rest_digest(&mesh.0)
}

#[pyfunction]
pub(super) fn kernel_oriented_hinges<'py>(
    py: Python<'py>,
    mesh: Geometry,
    bending_nm: f64,
    bending_regions: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let regions = from_python(bending_regions, "bending_regions")?;
    let hinges = py
        .detach(|| simulate::oriented_hinges(&mesh.0, bending_nm, &regions))
        .map_err(input)?;
    to_python(py, &hinges)
}

#[pyfunction]
pub(super) fn kernel_measure_rest(py: Python<'_>, mesh: Geometry) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &simulate::measure(&mesh.0))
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

#[pyfunction(signature=(layout, controls, meshes, skeleton, *, respect_stiffness=true))]
pub(super) fn kernel_body_proportion<'py>(
    py: Python<'py>,
    layout: &Bound<'py, PyAny>,
    controls: &Bound<'py, PyAny>,
    meshes: Parts,
    skeleton: Option<&Skeleton>,
    respect_stiffness: bool,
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
                .map(|(k, v)| {
                    v.deform(respect_stiffness, |mesh| solved.apply(&k, mesh).map(|out| (out, ())))
                        .map(|(mesh, ())| (k, Part(mesh)))
                })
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
