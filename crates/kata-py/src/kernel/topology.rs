use super::{Geometry, Part, from_python, input, to_python};
use kata_lib::{
    subd::{
        self,
        curve::Curve,
        guide::{Guide, Plane},
    },
    topology::{
        cage::{
            Cage,
            guide::{self, CurveBindSpec},
            slide::EdgeSlideSpec,
            subdivide_region::SubdivideRegionSpec,
        },
        patch,
    },
};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::json;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct CurveBindFitSpec {
    curve: Curve,
    chain: Vec<(u64, f64)>,
    #[serde(default)]
    pins: Vec<(u64, [f32; 3])>,
    plane: Option<Plane>,
    level: u32,
    tolerance_m: Option<f64>,
}

#[pyfunction]
pub(super) fn kernel_quad_patch<'py>(
    py: Python<'py>,
    sides: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let sides: Vec<Vec<[f32; 3]>> = from_python(sides, "sides")?;
    let (mesh, report) = py.detach(|| patch::quad_patch(&sides)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_cage_topology<'py>(cage: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    to_python(cage.py(), &from_python::<Cage>(cage, "cage")?.metrics().map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_trace_loop<'py>(
    cage: &Bound<'py, PyAny>,
    edge: [u32; 2],
    mode: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let report = from_python::<Cage>(cage, "cage")?.trace(edge, mode).map_err(input)?;
    to_python(cage.py(), &report)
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

#[pyfunction]
pub(super) fn kernel_subdivide_region<'py>(
    py: Python<'py>,
    cage: &Bound<'py, PyAny>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let cage: Cage = from_python(cage, "cage")?;
    let spec: SubdivideRegionSpec = from_python(spec, "spec")?;
    let (stencil, report) = py.detach(|| cage.subdivide_region(&spec)).map_err(input)?;
    Ok((to_python(py, &stencil)?, to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_edge_slide<'py>(
    py: Python<'py>,
    cage: &Bound<'py, PyAny>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let cage: Cage = from_python(cage, "cage")?;
    let spec: EdgeSlideSpec = from_python(spec, "spec")?;
    let (stencil, report) = py.detach(|| cage.edge_slide(&spec)).map_err(input)?;
    Ok((to_python(py, &stencil)?, to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_bind_refine<'py>(
    cage: &Bound<'py, PyAny>,
    curve: &Bound<'py, PyAny>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Option<Bound<'py, PyAny>>, Bound<'py, PyAny>)> {
    let py = cage.py();
    let cage: Cage = from_python(cage, "cage")?;
    let curve: Curve = from_python(curve, "curve")?;
    curve.path().map_err(input)?;
    let mut spec: CurveBindSpec = from_python(spec, "spec")?;
    spec.closed = curve.closed;
    let (stencil, refined) = guide::refine(&cage, &spec).map_err(input)?;
    Ok((
        stencil.as_ref().map(|s| to_python(py, s)).transpose()?,
        to_python(py, &refined)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_curve_bind_fit<'py>(
    py: Python<'py>,
    geometry: Geometry,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: CurveBindFitSpec = from_python(spec, "spec")?;
    let tolerance_m = spec.tolerance_m.unwrap_or(subd::TOLERANCE_M);
    if !tolerance_m.is_finite() || tolerance_m <= 0. {
        return Err(input("tolerance_m must be positive"));
    }
    let guide = Guide {
        curve: &spec.curve,
        chain: spec.chain,
        pins: spec.pins.into_iter().collect(),
        plane: spec.plane.as_ref(),
        level: spec.level,
        tolerance_m,
    };
    let mut mesh = geometry.0;
    let fit = guide.fit(&mut mesh).map_err(input)?;
    let constraints = guide.check(&mesh).map_err(input)?;
    Ok((
        Part(mesh),
        to_python(py, &json!({"fit": fit, "constraints": constraints}))?,
    ))
}
