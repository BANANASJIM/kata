use super::super::{Part, Skeleton, array, column, to_python};
use super::{Geometry, Parts, from_python, from_python_opt, input};
use kata_anatomy::{cuff, proportion, structure};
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

#[pyfunction(signature=(layout, controls, meshes, skeleton, *, respect_stiffness=true, skin=None, mirror=false, pinned_cuffs=None, cuff_mode="rigid"))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_body_proportion<'py>(
    py: Python<'py>,
    layout: &Bound<'py, PyAny>,
    controls: &Bound<'py, PyAny>,
    meshes: Parts,
    skeleton: Option<&Skeleton>,
    respect_stiffness: bool,
    skin: Option<Geometry>,
    mirror: bool,
    pinned_cuffs: Option<&Bound<'py, PyAny>>,
    cuff_mode: &str,
) -> PyResult<Proportions<'py>> {
    let layout: proportion::Layout = from_python(layout, "layout")?;
    let raw_controls: proportion::Controls = from_python(controls, "controls")?;
    let controls = if mirror {
        proportion::mirror_controls(&layout, &raw_controls)
    } else {
        raw_controls
    };
    let cuffs: Vec<proportion::PinnedCuff> = from_python_opt(pinned_cuffs, "pinned_cuffs")?.unwrap_or_default();
    let mode = match cuff_mode {
        "rigid" => proportion::CuffMode::Rigid,
        "fixed" => proportion::CuffMode::Fixed,
        other => return Err(input(format!("cuff_mode must be 'rigid' or 'fixed', got {other:?}"))),
    };
    if !cuffs.is_empty() && skin.is_none() {
        return Err(input("pinned_cuffs requires a skin geometry"));
    }
    let solved = proportion::solve(&layout, &controls).map_err(input)?;
    for path in layout.segments.iter().flat_map(|segment| &segment.parts) {
        if !meshes.contains_key(path) {
            return Err(input(format!("missing part {path}")));
        }
    }
    let (moved, rig, skin_report) = py
        .detach(|| {
            let rig = skeleton.map(|s| {
                let skin_iter = skin.as_ref().map(|g| &g.0);
                Skeleton::with_meta(
                    proportion::carry(
                        &s.inner,
                        meshes.values().map(|v| &v.0).chain(skin_iter),
                        &layout.landmarks,
                        &solved.joints,
                    ),
                    Some(s),
                )
            });
            let mut moved: BTreeMap<String, Part> = meshes
                .into_iter()
                .map(|(k, v)| {
                    v.deform(respect_stiffness, |mesh| solved.apply(&k, mesh).map(|out| (out, ())))
                        .map(|(mesh, ())| (k, Part(mesh)))
                })
                .collect::<Result<_, _>>()?;
            let skin_rep = skin
                .map(|skin_geo| {
                    let skel_ref = skeleton.map(|s| &s.inner);
                    let (deformed, rep) = skin_geo.deform(respect_stiffness, |mesh| {
                        solved.apply_skin(&layout, mesh, skel_ref, &cuffs, mode, mirror)
                    })?;
                    moved.insert("skin".into(), Part(deformed));
                    Ok::<_, kata_anatomy::Error>(rep)
                })
                .transpose()?;
            Ok::<_, kata_anatomy::Error>((moved, rig, skin_rep))
        })
        .map_err(input)?;
    let mut report = json!({"joints_m": solved.joints, "lengths_m": solved.lengths_m});
    if let Some(rep) = skin_report
        && let Some(obj) = rep.as_object()
    {
        for (k, v) in obj {
            report[k] = v.clone();
        }
    }
    Ok((moved, rig, to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, *, cuffs=None, reference=None, reference_cuffs=None, joints=None, symmetry_axis=0))]
pub(super) fn kernel_body_cuff_check<'py>(
    py: Python<'py>,
    mesh: Geometry,
    cuffs: Option<&Bound<'py, PyAny>>,
    reference: Option<Geometry>,
    reference_cuffs: Option<&Bound<'py, PyAny>>,
    joints: Option<&Bound<'py, PyAny>>,
    symmetry_axis: usize,
) -> PyResult<Bound<'py, PyAny>> {
    let cuffs: Option<BTreeMap<String, Vec<usize>>> = from_python_opt(cuffs, "cuffs")?;
    let reference_cuffs: Option<BTreeMap<String, Vec<usize>>> = from_python_opt(reference_cuffs, "reference_cuffs")?;
    let joints: Option<BTreeMap<String, [f64; 3]>> = from_python_opt(joints, "joints")?;
    let report = py
        .detach(|| {
            cuff::cuff_check(
                &mesh.0,
                cuffs.as_ref(),
                reference.as_ref().map(|r| &r.0),
                reference_cuffs.as_ref(),
                joints.as_ref(),
                symmetry_axis,
            )
        })
        .map_err(input)?;
    to_python(py, &report)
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
