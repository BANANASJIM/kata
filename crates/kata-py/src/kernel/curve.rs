use kata_lib::curve::{
    align::{AlignNormalSpec, curve_align_normal},
    braid::{BraidSpec, curve_braid},
    bundle::{ClumpBundleSpec, curve_clump_bundle},
    clump::{ClumpSpec, curve_clump},
    deform::{FieldDeformSpec, GatherSpec, HelixSpec, curve_field_deform, curve_gather, curve_helix},
    fair::{FairSpec, curve_curvature, curve_fair},
    indent::{IndentSpec, curve_indent_by_collider},
    interpolate::{InterpolateGuidesSpec, curve_interpolate_guides},
    knot::{KnotSpec, curve_knot},
    overlap::{ResolveOverlapSpec, curve_resolve_overlap},
    rmf::{ResampleSpec, curve_resample},
    sub_strands::{SubStrandsSpec, curve_sub_strands},
    wrap::{WrapSpec, curve_wrap_surface},
};
use kata_lib::noise;
use kata_model::Mesh;
use pyo3::prelude::*;

use super::super::{Part, column, owned, to_python};
use super::{from_python, input};

#[pyfunction(signature=(points, *, kind="perlin", seed=0, frequency=4.0, octaves=2, lacunarity=2.0, gain=0.5))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_curl_noise_3d<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    kind: &str,
    seed: i32,
    frequency: f32,
    octaves: i32,
    lacunarity: f32,
    gain: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let pts = column::<f32, 3>(points, "points", "float32")?;
    let vectors = py
        .detach(|| noise::curl_noise_3d(&pts, kind, seed, frequency, octaves, lacunarity, gain))
        .map_err(input)?;
    owned(py, vectors.as_flattened(), &[vectors.len(), 3])
}

#[pyfunction]
pub(super) fn kernel_curve_resample<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: ResampleSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_resample(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_field_deform<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: FieldDeformSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_field_deform(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_helix<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: HelixSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_helix(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (curves, spec, *, surface = None))]
pub(super) fn kernel_curve_braid<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
    surface: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: BraidSpec = from_python(spec, "spec")?;
    let surface_mesh = surface.map(|part| &part.0);
    let (mesh, report) = py
        .detach(|| curve_braid(&curves.0, surface_mesh, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_gather<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: GatherSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_gather(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_sub_strands<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: SubStrandsSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_sub_strands(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_clump_bundle<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: ClumpBundleSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_clump_bundle(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature=(curves, spec, surface=None))]
pub(super) fn kernel_curve_resolve_overlap<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
    surface: Option<PyRef<'py, Part>>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: ResolveOverlapSpec = from_python(spec, "spec")?;
    let surface_mesh: Option<Mesh> = surface.map(|s| s.0.clone());
    let (mesh, report) = py
        .detach(|| curve_resolve_overlap(&curves.0, surface_mesh.as_ref(), &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_fair<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: FairSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_fair(&curves.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_curvature<'py>(py: Python<'py>, curves: &Part) -> PyResult<Bound<'py, PyAny>> {
    let report = py.detach(|| curve_curvature(&curves.0)).map_err(input)?;
    to_python(py, &report)
}

#[pyfunction]
pub(super) fn kernel_curve_indent_by_collider<'py>(
    py: Python<'py>,
    curves: &Part,
    surface: &Part,
    pressers: Vec<PyRef<'py, Part>>,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: IndentSpec = from_python(spec, "spec")?;
    let presser_meshes: Vec<Mesh> = pressers.iter().map(|p| p.0.clone()).collect();
    let (mesh, report) = py
        .detach(|| curve_indent_by_collider(&curves.0, &surface.0, &presser_meshes, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_wrap_surface<'py>(
    py: Python<'py>,
    surface: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: WrapSpec = from_python(spec, "spec")?;
    let (mesh, report) = py.detach(|| curve_wrap_surface(&surface.0, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (spec, *, surface = None))]
pub(super) fn kernel_curve_knot<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    surface: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: KnotSpec = from_python(spec, "spec")?;
    let surface_mesh = surface.map(|part| &part.0);
    let (mesh, report) = py.detach(|| curve_knot(surface_mesh, &spec)).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_curve_interpolate_guides<'py>(
    py: Python<'py>,
    guides: &Part,
    roots: &Part,
    surface: &Part,
    spec: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: InterpolateGuidesSpec = from_python(spec, "spec")?;
    let (mesh, report) = py
        .detach(|| curve_interpolate_guides(&guides.0, &roots.0, &surface.0, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (curves, spec, *, clump_guides = None))]
pub(super) fn kernel_curve_clump<'py>(
    py: Python<'py>,
    curves: &Part,
    spec: &Bound<'py, PyAny>,
    clump_guides: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: ClumpSpec = from_python(spec, "spec")?;
    let guides_mesh = clump_guides.map(|p| &p.0);
    let (mesh, report) = py
        .detach(|| curve_clump(&curves.0, guides_mesh, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (curves, surface, spec, *, outer_shell = None))]
pub(super) fn kernel_curve_align_normal<'py>(
    py: Python<'py>,
    curves: &Part,
    surface: &Part,
    spec: &Bound<'py, PyAny>,
    outer_shell: Option<&Part>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: AlignNormalSpec = from_python(spec, "spec")?;
    let outer_mesh = outer_shell.map(|p| &p.0);
    let (mesh, report) = py
        .detach(|| curve_align_normal(&curves.0, &surface.0, outer_mesh, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}
