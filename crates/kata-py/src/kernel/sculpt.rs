use glam::{DMat3, Vec3};
use kata_kernel::field::sculpt::{Brush, Selection, brush_offsets};
use kata_kernel::field::stroke::{StrokeSpec, SurfaceHit, stroke_offsets};
use kata_kernel::field::{Centres, displace_mesh, referenced};
use kata_kernel::fold::{MeshFolds, Policy, Reference};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_lib::proximity::{Facing, Falloff, ProximityWeightSpec, proximity_weights};
use pyo3::prelude::*;
use serde_json::json;

use super::super::{Part, array, column, owned, to_python};
use super::{Geometry, from_python, input, vectors};

#[pyfunction]
pub(super) fn kernel_soft_select<'py>(
    py: Python<'py>,
    mesh: Geometry,
    selection: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let selection: Selection = from_python(selection, "selection")?;
    let (weights, share) = py.detach(|| selection.select(&mesh.0)).map_err(input)?;
    Ok((
        owned(py, &weights, &[weights.len()])?,
        owned(py, &share, &[share.len()])?,
    ))
}

#[allow(clippy::too_many_arguments)]
#[pyfunction(signature=(mesh, near_m, far_m, *, targets, exclude_hops, facing, falloff, invert))]
pub(super) fn kernel_proximity_weights<'py>(
    py: Python<'py>,
    mesh: Geometry,
    near_m: f64,
    far_m: f64,
    targets: Option<Vec<Geometry>>,
    exclude_hops: usize,
    facing: &str,
    falloff: &str,
    invert: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let facing_mode = Facing::parse(facing).map_err(input)?;
    let falloff_mode = Falloff::parse(falloff).map_err(input)?;
    let spec = ProximityWeightSpec {
        near_m,
        far_m,
        exclude_hops,
        facing: facing_mode,
        falloff: falloff_mode,
        invert,
    };
    let (weights, dists) = py
        .detach(|| {
            let refs = targets
                .as_ref()
                .map(|items| items.iter().map(|g| &g.0).collect::<Vec<_>>());
            proximity_weights(&mesh.0, refs.as_deref(), &spec)
        })
        .map_err(input)?;
    Ok((
        owned(py, &weights, &[weights.len()])?,
        owned(py, &dists, &[dists.len()])?,
    ))
}

#[pyfunction(signature=(mesh, weights, mirror_share, brush, scale=1.0))]
pub(super) fn kernel_sculpt_brush<'py>(
    py: Python<'py>,
    mesh: Geometry,
    weights: &Bound<'py, PyAny>,
    mirror_share: &Bound<'py, PyAny>,
    brush: &Bound<'py, PyAny>,
    scale: f32,
) -> PyResult<Bound<'py, PyAny>> {
    let weights = array::<f32>(weights, "weights", "float32", &[])?;
    let mirror_share = array::<f32>(mirror_share, "mirror_share", "float32", &[])?;
    let brush: Brush = from_python(brush, "brush")?;
    let deltas = py
        .detach(|| {
            let twins = position_remap(&mesh.0.positions);
            brush_offsets(&mesh.0, &twins, &weights, &mirror_share, &brush, scale)
        })
        .map_err(input)?;
    vectors(py, &deltas)
}

#[pyfunction(signature=(mesh, spec, pin_free, *, region_faces=None))]
pub(super) fn kernel_sculpt_stroke<'py>(
    py: Python<'py>,
    mesh: Geometry,
    spec: &Bound<'py, PyAny>,
    pin_free: &Bound<'py, PyAny>,
    region_faces: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let spec: StrokeSpec = from_python(spec, "stroke")?;
    let pin_free = array::<f32>(pin_free, "pin_free", "float32", &[])?;
    let region_faces = region_faces
        .filter(|v| !v.is_none())
        .map(|v| array::<u32>(v, "region_faces", "uint32", &[]))
        .transpose()?;
    let result = py
        .detach(|| -> Result<_, String> {
            let twins = position_remap(&mesh.0.positions);
            let allowed = region_faces.as_deref();
            let has_faces = allowed.map_or(!mesh.0.indices.is_empty(), |f| !f.is_empty());
            if mesh.0.positions.is_empty() || !has_faces {
                return stroke_offsets(&mesh.0, &twins, &pin_free, allowed, &spec, &|_| SurfaceHit {
                    face: 0,
                    point: Vec3::ZERO,
                    barycentric: [1.0, 0.0, 0.0],
                })
                .map_err(|e| e.to_string());
            }
            let projector = if let Some(faces) = allowed {
                let mut tris = Vec::with_capacity(faces.len());
                for &f in faces {
                    let &tri = mesh
                        .0
                        .indices
                        .get(f as usize)
                        .ok_or_else(|| format!("region face index {f} out of range 0..{}", mesh.0.indices.len()))?;
                    tris.push(tri);
                }
                Projector::from_triangles(&mesh.0.positions, tris, Some(faces.to_vec().into()))?
            } else {
                Projector::new(&mesh.0, None)?
            };
            stroke_offsets(&mesh.0, &twins, &pin_free, allowed, &spec, &|p| {
                let hit = projector.closest(p);
                SurfaceHit {
                    face: hit.anchor.face,
                    point: Vec3::from(hit.point),
                    barycentric: hit.anchor.barycentric,
                }
            })
            .map_err(|e| e.to_string())
        })
        .map_err(input)?;
    let stats = to_python(
        py,
        &json!({
            "curve_length_m": result.curve_length_m,
            "active_vertices": result.active_vertices,
        }),
    )?;
    Ok((vectors(py, &result.deltas)?, stats))
}

#[pyfunction(signature=(mesh, deltas, *, transport="surface"))]
pub(super) fn kernel_displace_mesh<'py>(
    py: Python<'py>,
    mesh: Geometry,
    deltas: &Bound<'py, PyAny>,
    transport: &str,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let shifts: Vec<Vec3> = column::<f32, 3>(deltas, "deltas", "float32")?
        .iter()
        .copied()
        .map(Vec3::from)
        .collect();
    if shifts.len() != mesh.0.positions.len() {
        return Err(input(format!(
            "deltas has {} rows; the mesh has {} vertices",
            shifts.len(),
            mesh.0.positions.len()
        )));
    }
    if shifts.iter().any(|d| !d.is_finite()) {
        return Err(input("deltas must be finite"));
    }
    let surface = match transport {
        "surface" => true,
        "vertex" => false,
        other => return Err(input(format!("unknown transport {other:?}; use 'surface' or 'vertex'"))),
    };
    let (out, notes) = py
        .detach(move || {
            super::rest::edit(mesh.0, |before| {
                let projector = (surface && !before.morphs.is_empty() && !before.indices.is_empty())
                    .then(|| Projector::new(before, None))
                    .transpose()?;
                let used = referenced(before);
                let carried = projector.map_or_else(
                    || displace_mesh(before, Centres::Stay, &|vertex, _| shifts[vertex]),
                    |projector| {
                        displace_mesh(before, Centres::Stay, &|vertex, p| {
                            if p == Vec3::from(before.positions[vertex]) || !used[vertex] {
                                return shifts[vertex];
                            }
                            let anchor = projector.closest(p.to_array()).anchor;
                            before.indices[anchor.face as usize]
                                .iter()
                                .zip(anchor.barycentric)
                                .map(|(&corner, weight)| shifts[corner as usize] * weight)
                                .sum()
                        })
                    },
                );
                Ok((carried.unwrap_or_else(|| before.clone()), json!({})))
            })
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &notes)?))
}

#[pyfunction(signature=(before, after, *, min_area_ratio=None, squashed=None))]
pub(super) fn kernel_folds(
    py: Python<'_>,
    before: Geometry,
    after: Geometry,
    min_area_ratio: Option<f32>,
    squashed: Option<f32>,
) -> PyResult<Bound<'_, PyAny>> {
    let defaults = Policy::default();
    let policy = Policy {
        min_area_ratio: min_area_ratio.unwrap_or(defaults.min_area_ratio),
        squashed: squashed.unwrap_or(defaults.squashed),
    };
    if !policy.min_area_ratio.is_finite()
        || policy.min_area_ratio < 0.0
        || !policy.squashed.is_finite()
        || policy.squashed < 0.0
    {
        return Err(input("fold policy ratios must be finite and non-negative"));
    }
    let folds = py
        .detach(|| MeshFolds::find(&before.0, &after.0, policy, Reference::Rigid(DMat3::IDENTITY)))
        .map_err(input)?;
    to_python(py, &folds)
}
