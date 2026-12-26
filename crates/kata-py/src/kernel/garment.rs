use super::{Geometry, Part, Parts, from_python, input, to_python};
use kata_garment::{
    drape::{self, Draft},
    fit::{Collider, Contact},
};
use pyo3::prelude::*;

#[pyfunction]
pub(super) fn kernel_garment_assemble<'py>(
    py: Python<'py>,
    pattern: &Bound<'py, PyAny>,
    weld_seams: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let draft = from_python::<Draft>(pattern, "pattern")?;
    let (mesh, report) = py.detach(|| draft.assemble_geometry(weld_seams)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_garment_prepare<'py>(
    py: Python<'py>,
    pattern: &Bound<'py, PyAny>,
    ids: Vec<u64>,
    triangles: Vec<[u32; 3]>,
    moduli: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let d = from_python::<Draft>(pattern, "pattern")?;
    let m = from_python(moduli, "moduli")?;
    let sheet = py.detach(|| d.prepare(&ids, &triangles, &m)).map_err(input)?;
    to_python(py, &sheet)
}

#[pyfunction]
pub(super) fn kernel_garment_align(
    py: Python<'_>,
    mesh: Geometry,
    pairs: Vec<[[f32; 3]; 2]>,
) -> PyResult<(Part, Bound<'_, PyAny>)> {
    let (aligned, report) = py.detach(|| drape::align(&mesh.0, &pairs)).map_err(input)?;
    Ok((Part(aligned), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_garment_fold(
    py: Python<'_>,
    mesh: Geometry,
    folds: &Bound<'_, PyAny>,
    pinned: Vec<u64>,
) -> PyResult<Part> {
    let folds = from_python(folds, "folds")?;
    py.detach(|| drape::apply_folds(&mesh.0, &folds, &pinned.into_iter().collect()))
        .map(Part)
        .map_err(input)
}

#[pyfunction]
pub(super) fn kernel_garment_shell(py: Python<'_>, mesh: Geometry, thickness_m: f32) -> PyResult<Part> {
    py.detach(|| {
        let mut shell = drape::shell(&mesh.0, thickness_m)?;
        kata_garment::region_columns(&mut shell);
        shell.regions.clear();
        Ok::<_, String>(Part(shell))
    })
    .map_err(input)
}

#[pyfunction]
pub(super) fn kernel_garment_measure<'py>(
    py: Python<'py>,
    mesh: Geometry,
    rest: Geometry,
    pattern: &Bound<'py, PyAny>,
    contacts: &Bound<'py, PyAny>,
    colliders: Parts,
) -> PyResult<Bound<'py, PyAny>> {
    let pattern = (!pattern.is_none())
        .then(|| from_python::<Draft>(pattern, "pattern"))
        .transpose()?;
    let rules: Vec<Contact> = from_python(contacts, "contacts")?;
    let result = py
        .detach(|| {
            let surfaces = rules
                .iter()
                .map(|rule| {
                    let part = colliders
                        .get(rule.part.as_str())
                        .ok_or_else(|| format!("missing collider {}", rule.part))?;
                    Collider::new(rule, &part.0)
                })
                .collect::<Result<Vec<_>, String>>()?;
            drape::measure(&mesh.0, &rest.0, pattern.as_ref(), &surfaces)
        })
        .map_err(input)?;
    to_python(py, &result)
}

#[pyfunction]
pub(super) fn kernel_garment_seam_anchors<'py>(
    py: Python<'py>,
    mesh: Geometry,
    pattern: &Bound<'py, PyAny>,
    seam: &str,
    at: Vec<f32>,
) -> PyResult<Bound<'py, PyAny>> {
    let draft = from_python::<Draft>(pattern, "pattern")?;
    let seam = seam.parse().map_err(input)?;
    let anchors = py
        .detach(|| drape::seam_anchors(&mesh.0, &draft, &seam, &at))
        .map_err(input)?;
    to_python(py, &anchors)
}
