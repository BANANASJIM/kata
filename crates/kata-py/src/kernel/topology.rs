use super::{from_python, input, to_python};
use kata_lib::topology::cage::Cage;
use pyo3::prelude::*;

#[pyfunction]
pub(super) fn kernel_cage_topology<'py>(cage: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    to_python(cage.py(), &from_python::<Cage>(cage, "cage")?.metrics().map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_validate_cage(cage: &Bound<'_, PyAny>) -> PyResult<()> {
    from_python::<Cage>(cage, "cage")?.validate().map_err(input)
}

#[pyfunction]
pub(super) fn kernel_topology_edit<'py>(
    cage: &Bound<'py, PyAny>,
    name: &str,
    params: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let result = from_python::<Cage>(cage, "cage")?
        .edit(name, &from_python(params, "params")?)
        .map_err(input)?;
    to_python(cage.py(), &result)
}
