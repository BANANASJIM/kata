use kata_kernel::field::{
    MeshTerm, Tools, Transport, apply_mesh, carry_residual, displace_mesh_arrays, displace_points_mesh, follow_skeleton,
};
use kata_kernel::fold::Policy;
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use pyo3::prelude::*;

use super::super::{Part, Skeleton, array, column, to_python};
use super::{Geometry, from_python, from_python_opt, input, vectors};

const DEFAULT_GAP: f32 = 0.0005;

const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

fn rigid_faces(value: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<u32>>> {
    value
        .filter(|v| !v.is_none())
        .map(|v| array::<u32>(v, "rigid_faces", "uint32", &[]))
        .transpose()
}

#[pyfunction(signature=(mesh, terms, *, rigid_faces=None, folds=None, gap=None))]
pub(super) fn kernel_deform_apply<'py>(
    py: Python<'py>,
    mesh: Geometry,
    terms: &Bound<'py, PyAny>,
    rigid_faces: Option<&Bound<'py, PyAny>>,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let terms: Vec<MeshTerm> = from_python(terms, "terms")?;
    let faces = self::rigid_faces(rigid_faces)?;
    let policy: Policy = from_python_opt(folds, "folds")?.unwrap_or_default();
    let gap = gap.unwrap_or(DEFAULT_GAP);
    let (out, report) = py
        .detach(|| apply_mesh(&mesh.0, &terms, faces.as_deref(), policy, gap, TOOLS))
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(current, before, now, terms, *, rigid_faces=None, folds=None, gap=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_deform_residual<'py>(
    py: Python<'py>,
    current: Geometry,
    before: Geometry,
    now: Geometry,
    terms: &Bound<'py, PyAny>,
    rigid_faces: Option<&Bound<'py, PyAny>>,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let terms: Vec<MeshTerm> = from_python(terms, "terms")?;
    let faces = self::rigid_faces(rigid_faces)?;
    let policy: Policy = from_python_opt(folds, "folds")?.unwrap_or_default();
    let gap = gap.unwrap_or(DEFAULT_GAP);
    let (out, report) = py
        .detach(|| {
            carry_residual(
                &current.0,
                &before.0,
                &now.0,
                &terms,
                faces.as_deref(),
                policy,
                gap,
                TOOLS,
            )
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, displacements, *, transport="surface", folds=None, gap=None))]
pub(super) fn kernel_deform_displace<'py>(
    py: Python<'py>,
    mesh: Geometry,
    displacements: &Bound<'py, PyAny>,
    transport: &str,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let displacements = column::<f32, 3>(displacements, "displacements", "float32")?;
    let policy_transport = match transport {
        "surface" => Transport::Surface,
        "vertex" => Transport::Vertex,
        other => {
            return Err(input(format!(
                "unknown transport {other}; expected 'surface' or 'vertex'"
            )));
        }
    };
    let policy_folds: Policy = from_python_opt(folds, "folds")?.unwrap_or_default();
    let gap = gap.unwrap_or(DEFAULT_GAP);
    let (out, report) = py
        .detach(|| displace_mesh_arrays(&mesh.0, &displacements, policy_transport, policy_folds, gap, TOOLS))
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(points, terms, *, mesh=None, rigid_faces=None))]
pub(super) fn kernel_deform_points<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    terms: &Bound<'py, PyAny>,
    mesh: Option<Geometry>,
    rigid_faces: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let points = column::<f32, 3>(points, "points", "float32")?;
    let terms: Vec<MeshTerm> = from_python(terms, "terms")?;
    let faces = self::rigid_faces(rigid_faces)?;
    let moved = py
        .detach(|| displace_points_mesh(&points, &terms, mesh.as_ref().map(|g| &g.0), faces.as_deref(), TOOLS))
        .map_err(input)?;
    vectors(py, &moved)
}

#[pyfunction(signature=(skeleton, pairs, *, joints=None, tolerance=1e-5))]
pub(super) fn kernel_deform_skeleton<'py>(
    py: Python<'py>,
    skeleton: &Skeleton,
    pairs: Vec<(Geometry, Geometry)>,
    joints: Option<Vec<String>>,
    tolerance: f32,
) -> PyResult<(Skeleton, Bound<'py, PyAny>)> {
    let rig = skeleton.0.clone();
    let (moved, report) = py
        .detach(|| {
            let refs: Vec<_> = pairs.iter().map(|(a, b)| (&a.0, &b.0)).collect();
            follow_skeleton(&rig, &refs, joints.as_deref(), tolerance)
        })
        .map_err(input)?;
    Ok((Skeleton(moved), to_python(py, &report)?))
}
