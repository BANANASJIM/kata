use super::owned;
use super::{Geometry, Part, input, to_python, vectors};
use kata_kernel::{
    fit::{Sample, Training},
    matrix, weights,
};
use kata_lib::project::Projector;
use pyo3::{prelude::*, types::PyDict};
use std::collections::{BTreeMap, BTreeSet};

type Matrices = Vec<[[f32; 4]; 4]>;
type Points = Vec<[f32; 3]>;
type Frame = (Matrices, Points, Option<Vec<f32>>);

fn transforms(rows: &[[[f32; 4]; 4]]) -> Vec<glam::Mat4> {
    rows.iter().map(matrix).collect()
}

#[pyfunction]
pub(super) fn kernel_pose_skin(
    mesh: Geometry,
    matrices: Matrices,
    morphs: BTreeMap<String, f32>,
    bake: bool,
) -> PyResult<Part> {
    let morphed = kata_kernel::morph_positions(&mesh.0, &morphs).map_err(input)?;
    kata_kernel::skin_mesh(&morphed, &transforms(&matrices), bake)
        .map(Part)
        .map_err(input)
}

fn projector(mesh: &kata_model::Mesh, faces: Vec<u32>) -> PyResult<Projector> {
    let indices = faces
        .iter()
        .map(|&i| {
            mesh.indices
                .get(i as usize)
                .copied()
                .ok_or_else(|| input("invalid triangle"))
        })
        .collect::<PyResult<_>>()?;
    Projector::from_triangles(&mesh.positions, indices, Some(faces.into())).map_err(input)
}

#[pyfunction]
pub(super) fn kernel_closest_points(
    py: Python<'_>,
    mesh: Geometry,
    points: Points,
    faces: Vec<u32>,
) -> PyResult<Bound<'_, PyAny>> {
    let surface = projector(&mesh.0, faces)?;
    let hits: Vec<_> = points.into_iter().map(|p| surface.closest(p)).collect();
    let out = PyDict::new(py);
    let n = hits.len();
    out.set_item("point", vectors(py, &hits.iter().map(|h| h.point).collect::<Vec<_>>())?)?;
    out.set_item(
        "barycentric",
        vectors(py, &hits.iter().map(|h| h.anchor.barycentric).collect::<Vec<_>>())?,
    )?;
    out.set_item(
        "triangle",
        owned(py, &hits.iter().map(|h| h.anchor.face).collect::<Vec<_>>(), &[n])?,
    )?;
    out.set_item(
        "distance",
        owned(py, &hits.iter().map(|h| h.distance).collect::<Vec<_>>(), &[n])?,
    )?;
    out.set_item(
        "signed_distance",
        owned(
            py,
            &hits
                .iter()
                .map(|h| h.signed_distance.unwrap_or(f32::NAN))
                .collect::<Vec<_>>(),
            &[n],
        )?,
    )?;
    Ok(out.into_any())
}

fn weight_columns(py: Python<'_>, rows: impl Iterator<Item = weights::Weights>) -> PyResult<Bound<'_, PyDict>> {
    let mut joints = Vec::new();
    let mut weights = Vec::new();
    let mut dropped = Vec::new();
    for row in rows {
        joints.extend(row.joints);
        weights.extend(row.weights);
        dropped.push(row.dropped);
    }
    let out = PyDict::new(py);
    let shape = [dropped.len(), weights::INFLUENCES];
    out.set_item("skin_joint", owned(py, &joints, &shape)?)?;
    out.set_item("skin_weight", owned(py, &weights, &shape)?)?;
    out.set_item("dropped", dropped)?;
    Ok(out)
}

#[pyfunction]
pub(super) fn kernel_transfer_weights(
    py: Python<'_>,
    mesh: Geometry,
    points: Points,
    faces: Vec<u32>,
    limit: usize,
) -> PyResult<Bound<'_, PyAny>> {
    let surface = projector(&mesh.0, faces)?;
    let rows = points
        .into_iter()
        .map(|p| {
            let weights = weights::interpolate(&mesh.0, surface.closest(p).anchor).map_err(input)?;
            weights::pack_row(weights, limit).map_err(input)
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok(weight_columns(py, rows.into_iter())?.into_any())
}

#[pyfunction]
pub(super) fn kernel_skin_compress(py: Python<'_>, mesh: Geometry, limit: usize) -> PyResult<Bound<'_, PyAny>> {
    let rows = weights::compress(&mesh.0, limit).map_err(input)?;
    let out = weight_columns(
        py,
        rows.iter().map(|row| weights::Weights {
            joints: row.joints.map(|j| u16::try_from(j).expect("skin joint")),
            weights: row.weights,
            dropped: row.dropped,
        }),
    )?;
    out.set_item("mass", rows.iter().map(|r| r.mass).collect::<Vec<_>>())?;
    Ok(out.into_any())
}

#[derive(serde::Deserialize)]
struct Settings {
    candidates: Vec<u16>,
    prior_m: f32,
    limit: usize,
    selection: Option<BTreeSet<u64>>,
    seed: Option<Vec<u16>>,
    strain: Option<kata_kernel::fit::strain::Strain>,
}

#[pyfunction]
pub(super) fn kernel_skin_fit<'py>(
    py: Python<'py>,
    mesh: Geometry,
    frames: Vec<Frame>,
    settings: &Bound<'py, PyAny>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let spec: Settings = super::from_python(settings, "fit")?;
    let matrices: Vec<_> = frames.iter().map(|f| transforms(&f.0)).collect();
    let samples = frames
        .iter()
        .zip(&matrices)
        .map(|((_, positions, importance), transforms)| Sample {
            transforms,
            positions,
            importance: importance.as_deref(),
        })
        .collect();
    let training = Training {
        samples,
        candidates: &spec.candidates,
        seed: spec.seed.as_deref(),
        prior_m: spec.prior_m,
        limit: spec.limit,
    };
    let fit = training
        .fit_mesh(&mesh.0, spec.selection.as_ref(), spec.strain.as_ref())
        .map_err(input)?;
    Ok((
        Part(fit.mesh),
        to_python(
            py,
            &serde_json::json!({"errors_m":fit.errors,"gpu":fit.device,"sweeps":fit.sweeps,"movement_m":fit.movement}),
        )?,
    ))
}

#[pyfunction]
pub(super) fn kernel_skin_correctives(
    py: Python<'_>,
    mesh: Geometry,
    matrices: Matrices,
    positions: Points,
    mask: Option<Vec<f32>>,
) -> PyResult<Bound<'_, PyAny>> {
    if positions.len() != mesh.0.positions.len() || mask.as_ref().is_some_and(|v| v.len() != positions.len()) {
        return Err(input("provide one target and mask weight per point"));
    }
    let delta = kata_kernel::corrective::residual(&transforms(&matrices), &mesh.0, &positions, mask.as_deref())
        .map_err(input)?;
    vectors(py, &delta)
}

#[pyfunction]
pub(super) fn kernel_skin_report(
    py: Python<'_>,
    mesh: Geometry,
    positions: Points,
    reference: Points,
    faces: Vec<usize>,
) -> PyResult<Bound<'_, PyAny>> {
    to_python(
        py,
        &kata_kernel::report::measure_skin(&mesh.0, &positions, &reference, faces).map_err(input)?,
    )
}
