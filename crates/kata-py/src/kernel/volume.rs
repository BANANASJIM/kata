use kata_kernel::tet::{tet_audit, tet_boundary, tet_update_interior};
use kata_kernel::tet_metrics::{tet_deformation_diagnostics, tet_moduli_from_pins};
use pyo3::prelude::*;

use super::super::{array, column, owned, to_python};
use super::input;

#[pyfunction]
pub(super) fn kernel_tet_audit<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    cells: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let points = column::<f64, 3>(points, "points", "float64")?;
    let cells = column::<u32, 4>(cells, "cells", "uint32")?;
    let report = py.detach(|| tet_audit(&points, &cells)).map_err(input)?;
    to_python(py, &report)
}

#[pyfunction]
pub(super) fn kernel_tet_boundary<'py>(py: Python<'py>, cells: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let cells = column::<u32, 4>(cells, "cells", "uint32")?;
    let tris = py.detach(|| tet_boundary(&cells)).map_err(input)?;
    owned(py, tris.as_flattened(), &[tris.len(), 3])
}

#[pyfunction(signature=(old_points, cells, n_surface, new_surface, untangle_iters=32))]
pub(super) fn kernel_tet_update<'py>(
    py: Python<'py>,
    old_points: &Bound<'py, PyAny>,
    cells: &Bound<'py, PyAny>,
    n_surface: usize,
    new_surface: &Bound<'py, PyAny>,
    untangle_iters: usize,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let old_points = column::<f64, 3>(old_points, "old_points", "float64")?;
    let cells = column::<u32, 4>(cells, "cells", "uint32")?;
    let new_surface = column::<f64, 3>(new_surface, "new_surface", "float64")?;
    let (interior, stats) = py
        .detach(|| tet_update_interior(&old_points, &cells, n_surface, &new_surface, untangle_iters))
        .map_err(input)?;
    let arr = owned(py, interior.as_flattened(), &[interior.len(), 3])?;
    Ok((arr, to_python(py, &stats)?))
}

#[pyfunction]
pub(super) fn kernel_tet_moduli_from_pins<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    cells: &Bound<'py, PyAny>,
    pins: &Bound<'py, PyAny>,
    pin_moduli_pa: [f64; 2],
    core_moduli_pa: [f64; 2],
    transition_m: f64,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let points = column::<f64, 3>(points, "points", "float64")?;
    let cells = column::<u32, 4>(cells, "cells", "uint32")?;
    let pins = array::<u32>(pins, "pins", "uint32", &[])?;
    let (moduli, stats) = py
        .detach(|| tet_moduli_from_pins(&points, &cells, &pins, pin_moduli_pa, core_moduli_pa, transition_m))
        .map_err(input)?;
    let arr = owned(py, moduli.as_flattened(), &[moduli.len(), 2])?;
    Ok((arr, to_python(py, &stats)?))
}

#[pyfunction]
pub(super) fn kernel_tet_diagnostics<'py>(
    py: Python<'py>,
    rest_points: &Bound<'py, PyAny>,
    live_points: &Bound<'py, PyAny>,
    cells: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let rest_points = column::<f64, 3>(rest_points, "rest_points", "float64")?;
    let live_points = column::<f64, 3>(live_points, "live_points", "float64")?;
    let cells = column::<u32, 4>(cells, "cells", "uint32")?;
    let report = py
        .detach(|| tet_deformation_diagnostics(&rest_points, &live_points, &cells))
        .map_err(input)?;
    to_python(py, &report)
}
