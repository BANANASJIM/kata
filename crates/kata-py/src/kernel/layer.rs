use kata_connections::layer::{Row, bind_skin, inherit_morphs, strip_on};

use kata_lib::{project::Projector, seat::Seat};
use kata_model::Anchor;
use pyo3::prelude::*;

use super::{Geometry, Part, from_python, from_python_opt, input, to_python};

#[pyfunction]
pub(super) fn kernel_layer_strip<'py>(
    py: Python<'py>,
    driver: Geometry,
    rows: &Bound<'_, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let rows: Vec<Row> = from_python(rows, "rows")?;
    let (mesh, anchors) = strip_on(&driver.0, &rows).map_err(input)?;
    Ok((Part(mesh), to_python(py, &anchors)?))
}

#[pyfunction]
pub(super) fn kernel_layer_seat<'py>(
    py: Python<'py>,
    geometry: Geometry,
    driver: Geometry,
    settings: &Bound<'_, PyAny>,
    region: Option<&str>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let seat: Seat = from_python(settings, "seat")?;
    let mut mesh = geometry.0;
    seat.apply(&mut mesh, &driver.0, region).map_err(input)?;
    let pins = seat.inspect(&mesh, &driver.0, region).map_err(input)?;
    Ok((Part(mesh), to_python(py, &pins)?))
}

#[pyfunction]
pub(super) fn kernel_layer_transfer(
    geometry: Geometry,
    driver: Geometry,
    keep_skin: bool,
    anchors: Option<&Bound<'_, PyAny>>,
    region: Option<&str>,
) -> PyResult<Part> {
    let mut mesh = geometry.0;
    let driver = &driver.0;
    let anchors: Vec<Anchor> = if let Some(values) = from_python_opt(anchors, "anchors")? {
        values
    } else {
        let surface = Projector::new(driver, region).map_err(input)?;
        mesh.positions.iter().map(|&p| surface.closest(p).anchor).collect()
    };
    if anchors.len() != mesh.positions.len() {
        return Err(input("give one anchor per layer point"));
    }
    for a in &anchors {
        a.validate_weights().map_err(input)?;
        if a.face as usize >= driver.indices.len() {
            return Err(input("anchor outside driver"));
        }
    }
    if !keep_skin {
        bind_skin(&mut mesh, driver, &anchors, false).map_err(input)?;
    }
    inherit_morphs(&mut mesh, driver, &anchors, |_| true);
    Ok(Part(mesh))
}
