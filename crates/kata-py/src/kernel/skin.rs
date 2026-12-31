use super::super::{Skeleton, array, column, skin_rows};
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
    py: Python<'_>,
    mesh: Geometry,
    matrices: Matrices,
    morphs: BTreeMap<String, f32>,
    bake: bool,
) -> PyResult<Part> {
    py.detach(|| {
        let morphed = kata_kernel::morph_positions(&mesh.0, &morphs)?;
        kata_kernel::skin_mesh(&morphed, &transforms(&matrices), bake)
    })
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

#[pyfunction(signature=(mesh, points, faces, *, normals=None, max_angle_deg=None, max_distance_m=None))]
pub(super) fn kernel_closest_points<'py>(
    py: Python<'py>,
    mesh: Geometry,
    points: &Bound<'py, PyAny>,
    faces: Vec<u32>,
    normals: Option<&Bound<'py, PyAny>>,
    max_angle_deg: Option<f64>,
    max_distance_m: Option<f32>,
) -> PyResult<Bound<'py, PyAny>> {
    let points = column::<f32, 3>(points, "points", "float32")?;
    let normals = normals.map(|v| column::<f32, 3>(v, "normals", "float32")).transpose()?;
    if points.iter().flatten().any(|v| !v.is_finite()) {
        return Err(input("points must be finite"));
    }
    if let Some(ns) = &normals {
        if ns.len() != points.len() || ns.iter().any(|&n| glam::Vec3::from(n).try_normalize().is_none()) {
            return Err(input("give one finite nonzero vector in normals per query point"));
        }
    } else if max_angle_deg.is_some() {
        return Err(input("max_angle_deg requires normals"));
    }
    if max_angle_deg.is_some_and(|angle| !(0.0..=180.0).contains(&angle)) {
        return Err(input("max_angle_deg must be finite and in [0, 180]"));
    }
    if max_distance_m.is_some_and(|d| !d.is_finite() || d < 0.0) {
        return Err(input("max_distance_m must be finite and non-negative"));
    }

    let polygons = mesh.0.triangle_polygons();
    let hits = py.detach(|| {
        let surface = projector(&mesh.0, faces)?.with_sides(&polygons);
        if normals.is_none() && max_distance_m.is_none() {
            return Ok::<Vec<_>, PyErr>(surface.closest_to_all(&points).into_iter().map(Some).collect());
        }
        let min_dot = max_angle_deg.map_or_else(
            || if normals.is_some() { 0.0 } else { -1.0 },
            |a| (90.0 - a).to_radians().sin(),
        );
        let reach = max_distance_m.unwrap_or(f32::INFINITY);
        Ok(points
            .iter()
            .enumerate()
            .map(|(i, &p)| {
                let normal = normals.as_ref().map_or(glam::Vec3::ZERO, |ns| ns[i].into());
                surface.closest_aligned(p, normal, min_dot, reach).map(|(hit, _)| hit)
            })
            .collect())
    })?;

    let out = PyDict::new(py);
    let n = hits.len();
    let ids = mesh.0.face_keys();
    let mut points = Vec::with_capacity(n);
    let mut barycentric = Vec::with_capacity(n);
    let mut triangle = Vec::with_capacity(n);
    let mut face = Vec::with_capacity(n);
    let mut distance = Vec::with_capacity(n);
    let mut signed_distance = Vec::with_capacity(n);
    let matched: Vec<_> = hits.iter().map(Option::is_some).collect();
    out.set_item("matched", owned(py, &matched, &[n])?)?;
    for hit in hits {
        let h = hit.as_ref();
        points.push(h.map_or([f32::NAN; 3], |h| h.point));
        barycentric.push(h.map_or([f32::NAN; 3], |h| h.anchor.barycentric));
        triangle.push(h.map_or(u32::MAX, |h| h.anchor.face));
        face.push(h.map_or(u64::MAX, |h| ids[polygons[h.anchor.face as usize] as usize]));
        distance.push(h.map_or(f32::NAN, |h| h.distance));
        signed_distance.push(h.and_then(|h| h.signed_distance).unwrap_or(f32::NAN));
    }
    out.set_item("point", vectors(py, &points)?)?;
    out.set_item("barycentric", vectors(py, &barycentric)?)?;
    out.set_item("triangle", owned(py, &triangle, &[n])?)?;
    out.set_item("face", owned(py, &face, &[n])?)?;
    out.set_item("distance", owned(py, &distance, &[n])?)?;
    out.set_item("signed_distance", owned(py, &signed_distance, &[n])?)?;
    Ok(out.into_any())
}

fn weight_columns(
    py: Python<'_>,
    rows: impl Iterator<Item = weights::Weights>,
) -> PyResult<(Bound<'_, PyDict>, Vec<f32>)> {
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
    Ok((out, dropped))
}

fn transfer_columns<'py>(
    py: Python<'py>,
    rows: Vec<weights::Weights>,
    distances: &[f32],
) -> PyResult<Bound<'py, PyDict>> {
    let (out, dropped) = weight_columns(py, rows.into_iter())?;
    out.set_item("max_dropped_weight", dropped.into_iter().fold(0., f32::max))?;
    out.set_item("distances", owned(py, distances, &[distances.len()])?)?;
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
    let mut distances = Vec::with_capacity(points.len());
    let rows = points
        .into_iter()
        .map(|p| {
            let hit = surface.closest(p);
            distances.push(hit.distance);
            let weights = weights::interpolate(&mesh.0, hit.anchor).map_err(input)?;
            weights::pack_row(weights, limit).map_err(input)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let out = transfer_columns(py, rows, &distances)?;
    out.set_item("confident_vertices", distances.len())?;
    out.set_item("inpainted_vertices", 0)?;
    out.set_item("fallback_vertices", 0)?;
    Ok(out.into_any())
}

#[pyfunction(signature = (mesh, target_positions, target_triangles, source_faces, limit, *, max_distance_ratio = 0.05, max_normal_angle_deg = 30.0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_transfer_weights_robust<'py>(
    py: Python<'py>,
    mesh: Geometry,
    target_positions: &Bound<'py, PyAny>,
    target_triangles: &Bound<'py, PyAny>,
    source_faces: Vec<u32>,
    limit: usize,
    max_distance_ratio: f64,
    max_normal_angle_deg: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let positions: Vec<[f32; 3]> = column::<f32, 3>(target_positions, "target_positions", "float32")?.to_vec();
    let triangles: Vec<[u32; 3]> = column::<u32, 3>(target_triangles, "target_triangles", "uint32")?.to_vec();
    let params = kata_rig::transfer::RobustTransferParams {
        limit,
        max_distance_ratio,
        max_normal_angle_deg,
    };
    let result = py
        .detach(|| kata_rig::transfer::robust_transfer_weights(&mesh.0, &source_faces, &positions, &triangles, &params))
        .map_err(input)?;
    let out = transfer_columns(py, result.rows, &result.distances)?;
    out.set_item("confident_vertices", result.confident_vertices)?;
    out.set_item("inpainted_vertices", result.inpainted_vertices)?;
    out.set_item("fallback_vertices", result.fallback_vertices)?;
    out.set_item("confidence_ratio", result.confidence_ratio)?;
    out.set_item("max_inpaint_residual", result.max_inpaint_residual)?;
    Ok(out.into_any())
}

type Undecided = Vec<(usize, f32)>;

fn undecided(points: &[weights::Undecided]) -> Undecided {
    points.iter().map(|u| (u.point, u.apart)).collect()
}

#[pyfunction]
pub(super) fn kernel_skin_seams<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    corner_points: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    joints: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    cut: Option<Vec<bool>>,
) -> PyResult<(Bound<'py, PyAny>, Undecided)> {
    let pts = column::<f32, 3>(positions, "positions", "float32")?.to_vec();
    let corners = array::<u32>(corner_points, "corner_points", "uint32", &[])?;
    let sizes = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let joints = skin_rows::<u16>(joints, "joints", "uint16")?;
    let weights = skin_rows::<f32>(weights, "weights", "float32")?;
    let skin = joints.as_ref().zip(weights.as_ref());
    let seams = py
        .detach(|| weights::Seams::sheet(&pts, &corners, &sizes, skin, cut.as_deref(), None, None))
        .map_err(input)?;
    Ok((owned(py, &seams.first, &[pts.len()])?, undecided(&seams.undecided)))
}

#[pyfunction]
pub(super) fn kernel_skin_compress(
    py: Python<'_>,
    mesh: Geometry,
    limit: usize,
    min_weight: f32,
    cut: Option<Vec<bool>>,
) -> PyResult<Bound<'_, PyAny>> {
    let result = py
        .detach(|| weights::compress(&mesh.0, limit, min_weight, cut.as_deref()))
        .map_err(input)?;
    let rows = result.rows;
    let (out, dropped) = weight_columns(
        py,
        rows.iter().map(|row| weights::Weights {
            joints: row.joints.map(|j| u16::try_from(j).expect("skin joint")),
            weights: row.weights,
            dropped: row.dropped,
        }),
    )?;
    out.set_item("seam_groups_welded", result.seam_groups_welded)?;
    out.set_item("seam_vertices_welded", result.seam_vertices_welded)?;
    out.set_item("undecided", undecided(&result.undecided))?;
    out.set_item("dropped", dropped)?;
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

#[derive(serde::Deserialize)]
#[serde(deny_unknown_fields)]
struct BoneFitSettings {
    iterations: usize,
    transform_iterations: usize,
    weight_iterations: usize,
    limit: usize,
    fit_weights: bool,
    weights_smooth: f64,
    weights_smooth_step: f64,
    trans_affine: f64,
    trans_affine_norm: f64,
}

#[allow(clippy::too_many_arguments)]
fn extract_bone_fit_input(
    rest_positions: &Bound<'_, PyAny>,
    triangles: &Bound<'_, PyAny>,
    frame_positions: &Bound<'_, PyAny>,
    init_matrices: &Bound<'_, PyAny>,
    skin_joints: &Bound<'_, PyAny>,
    skin_weights: &Bound<'_, PyAny>,
    lock_m: &Bound<'_, PyAny>,
    lock_w: &Bound<'_, PyAny>,
) -> PyResult<kata_rig::bone_fit::Input> {
    let rest: Vec<[f64; 3]> = column::<f64, 3>(rest_positions, "rest_positions", "float64")?.to_vec();
    let tris: Vec<[u32; 3]> = column::<u32, 3>(triangles, "triangles", "uint32")?.to_vec();
    let n_v = rest.len();
    let lock_m = array::<bool>(lock_m, "lock_m", "bool", &[])?;
    let n_b = lock_m.len();
    if n_v == 0 || n_b == 0 {
        return Err(input("rest_positions and lock_m must be non-empty"));
    }
    let lock_w = array::<f64>(lock_w, "lock_w", "float64", &[])?;
    let frames_flat = array::<f64>(frame_positions, "frame_positions", "float64", &[n_v, 3])?;
    let frames: Vec<Vec<[f64; 3]>> = frames_flat
        .as_chunks::<3>()
        .0
        .chunks_exact(n_v)
        .map(<[[f64; 3]]>::to_vec)
        .collect();
    let mats_flat = array::<f64>(init_matrices, "init_matrices", "float64", &[n_b, 4, 4])?;
    let init_mats: Vec<Vec<[[f64; 4]; 4]>> = mats_flat
        .chunks_exact(n_b * 16)
        .map(|frame| frame.as_chunks::<4>().0.as_chunks::<4>().0.to_vec())
        .collect();
    let joints = skin_rows::<u16>(skin_joints, "skin_joints", "uint16")?.ok_or_else(|| input("missing skin_joints"))?;
    let weights =
        skin_rows::<f32>(skin_weights, "skin_weights", "float32")?.ok_or_else(|| input("missing skin_weights"))?;
    if joints.len() != n_v || weights.len() != n_v || joints.width != weights.width {
        return Err(input(
            "skin_joints and skin_weights must match rest_positions length and width",
        ));
    }
    let mut init_weights = Vec::with_capacity(n_v);
    for (js, ws) in joints.iter().zip(weights.iter()) {
        let mut row = Vec::new();
        for (&j, &w) in js.iter().zip(ws.iter()) {
            if !w.is_finite() || w < 0.0 {
                return Err(input("skin_weights must be finite and nonnegative"));
            }
            if w > 0.0 {
                row.push((j, f64::from(w)));
            }
        }
        init_weights.push(row);
    }
    Ok(kata_rig::bone_fit::Input {
        rest_positions: rest,
        triangles: tris,
        frames,
        init_matrices: init_mats,
        lock_m,
        lock_w,
        weights: init_weights,
    })
}

#[pyfunction]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_fit_bone_transforms<'py>(
    py: Python<'py>,
    rest_positions: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    frame_positions: &Bound<'py, PyAny>,
    init_matrices: &Bound<'py, PyAny>,
    skin_joints: &Bound<'py, PyAny>,
    skin_weights: &Bound<'py, PyAny>,
    lock_m: &Bound<'py, PyAny>,
    lock_w: &Bound<'py, PyAny>,
    settings: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyDict>> {
    let solve_input = extract_bone_fit_input(
        rest_positions,
        triangles,
        frame_positions,
        init_matrices,
        skin_joints,
        skin_weights,
        lock_m,
        lock_w,
    )?;
    let spec: BoneFitSettings = super::from_python(settings, "fit_bone_transforms")?;
    let params = kata_rig::bone_fit::Params {
        iterations: spec.iterations,
        transform_iterations: spec.transform_iterations,
        weight_iterations: spec.weight_iterations,
        limit: spec.limit,
        fit_weights: spec.fit_weights,
        weights_smooth: spec.weights_smooth,
        weights_smooth_step: spec.weights_smooth_step,
        trans_affine: spec.trans_affine,
        trans_affine_norm: spec.trans_affine_norm,
    };
    let n_v = solve_input.rest_positions.len();
    let n_b = solve_input.lock_m.len();
    let n_f = solve_input.frames.len();
    let solved = py
        .detach(|| kata_rig::bone_fit::solve(&solve_input, &params))
        .map_err(input)?;
    let flat_mats: Vec<f64> = solved
        .matrices
        .iter()
        .flat_map(|frame| frame.iter().flat_map(|m| m.as_flattened().iter().copied()))
        .collect();
    #[allow(clippy::cast_possible_truncation)]
    let weights_f32: Vec<f32> = solved.weights.iter().map(|&w| w as f32).collect();
    let out = PyDict::new(py);
    out.set_item("matrices", owned(py, &flat_mats, &[n_f, n_b, 4, 4])?)?;
    out.set_item("skin_joint", owned(py, &solved.joints, &[n_v, solved.weight_width])?)?;
    out.set_item("skin_weight", owned(py, &weights_f32, &[n_v, solved.weight_width])?)?;
    out.set_item("initial_rmse_m", solved.initial_rmse_m)?;
    out.set_item("rmse_m", solved.rmse_m)?;
    Ok(out)
}

#[pyfunction(signature = (mesh, matrices, positions, mask = None, base_morphs = None))]
pub(super) fn kernel_skin_correctives(
    py: Python<'_>,
    mesh: Geometry,
    matrices: Matrices,
    positions: Points,
    mask: Option<Vec<f32>>,
    base_morphs: Option<BTreeMap<String, f32>>,
) -> PyResult<Bound<'_, PyAny>> {
    if positions.len() != mesh.0.positions.len() || mask.as_ref().is_some_and(|v| v.len() != positions.len()) {
        return Err(input("provide one target and mask weight per point"));
    }
    let base = if let Some(weights) = base_morphs {
        for (name, weight) in &weights {
            if !mesh.0.morphs.iter().any(|(morph, _)| morph == name) {
                return Err(input(format!("unknown base morph {name:?}")));
            }
            if !weight.is_finite() {
                return Err(input(format!("base morph {name:?} weight must be finite")));
            }
        }
        kata_kernel::morph_positions(&mesh.0, &weights).map_err(input)?
    } else {
        mesh.0
    };
    let delta =
        kata_kernel::corrective::residual(&transforms(&matrices), &base, &positions, mask.as_deref()).map_err(input)?;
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

#[pyfunction(signature = (positions, corner_points, face_sizes, skeleton, chains, root_joint, *, falloff_m = 0.04, root_blend_m = 0.03, smooth_iters = 2, max_influences = 4, mask_weights = None, existing_joints = None, existing_weights = None, point_groups = None, chain_groups = None, metric = "euclidean", cut = None, rings = None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_bind_chains<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    corner_points: &Bound<'py, PyAny>,
    face_sizes: &Bound<'py, PyAny>,
    skeleton: &Skeleton,
    chains: Vec<Vec<String>>,
    root_joint: &str,
    falloff_m: f64,
    root_blend_m: f64,
    smooth_iters: usize,
    max_influences: usize,
    mask_weights: Option<&Bound<'py, PyAny>>,
    existing_joints: Option<&Bound<'py, PyAny>>,
    existing_weights: Option<&Bound<'py, PyAny>>,
    point_groups: Option<&Bound<'py, PyAny>>,
    chain_groups: Option<Vec<Vec<i32>>>,
    metric: &str,
    cut: Option<Vec<bool>>,
    rings: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let use_geodesic = match metric {
        "euclidean" => false,
        "geodesic" => true,
        other => {
            return Err(input(format!(
                "unknown bind_chains metric {other:?}; expected 'euclidean' or 'geodesic'"
            )));
        }
    };
    let pts: Vec<[f32; 3]> = column::<f32, 3>(positions, "positions", "float32")?.to_vec();
    let corners: Vec<u32> = array::<u32>(corner_points, "corner_points", "uint32", &[])?;
    let sizes: Vec<u32> = array::<u32>(face_sizes, "face_sizes", "uint32", &[])?;
    let mask: Option<Vec<f64>> = mask_weights
        .filter(|v| !v.is_none())
        .map(|v| array::<f64>(v, "mask_weights", "float64", &[]))
        .transpose()?;
    let ej = existing_joints
        .map(|v| skin_rows::<u16>(v, "existing_joints", "uint16"))
        .transpose()?
        .flatten();
    let ew = existing_weights
        .map(|v| skin_rows::<f32>(v, "existing_weights", "float32"))
        .transpose()?
        .flatten();
    if ej.is_some() != ew.is_some() {
        return Err(input("existing_joints and existing_weights must be passed together"));
    }
    let pg: Option<Vec<i32>> = point_groups
        .filter(|v| !v.is_none())
        .map(|v| array::<i32>(v, "point_groups", "int32", &[]))
        .transpose()?;
    let rings = rings.map(|v| array::<u32>(v, "rings", "uint32", &[])).transpose()?;
    let skel = skeleton.inner.clone();
    let root_name = root_joint.to_owned();
    let result = py
        .detach(|| -> Result<_, String> {
            let existing = ej.as_ref().zip(ew.as_ref());
            let seams = weights::Seams::sheet(
                &pts,
                &corners,
                &sizes,
                existing,
                cut.as_deref(),
                pg.as_deref(),
                rings.as_deref(),
            )?;
            let geo = if use_geodesic {
                let seg_specs = kata_rig::chains::chain_segments(&skel, &chains).map_err(|e| e.to_string())?;
                let seg_geoms: Vec<kata_connections::geodesic_chains::ChainSegmentGeom> = seg_specs
                    .into_iter()
                    .map(|s| kata_connections::geodesic_chains::ChainSegmentGeom {
                        chain: s.chain,
                        a: s.a,
                        b: s.b,
                        arc_start: s.arc_start,
                        seg_len: s.seg_len,
                    })
                    .collect();
                Some(kata_connections::geodesic_chains::compute_chain_distances(
                    &pts,
                    &corners,
                    &sizes,
                    &seg_geoms,
                    &seams.first,
                    pg.as_deref(),
                    chain_groups.as_deref(),
                )?)
            } else {
                None
            };
            let precomputed = geo.as_ref().map(|g| (g.dists.as_slice(), g.arcs.as_slice()));
            kata_rig::chains::bind_chains_with_distances(
                &pts,
                &corners,
                &sizes,
                &skel,
                &chains,
                &root_name,
                falloff_m,
                root_blend_m,
                smooth_iters,
                max_influences,
                mask.as_deref(),
                existing.filter(|_| mask.is_some()),
                pg.as_deref(),
                chain_groups.as_deref(),
                seams,
                precomputed,
            )
            .map_err(|e| e.to_string())
        })
        .map_err(input)?;
    let report = binding_report(&result, metric);
    let (joints, weights) = result.skin;
    let shape = [joints.len(), joints.width];
    Ok((
        owned(py, &joints.values, &shape)?,
        owned(py, &weights.values, &shape)?,
        to_python(py, &report)?,
    ))
}

fn binding_report(result: &kata_rig::chains::BindOutput, metric: &str) -> serde_json::Value {
    serde_json::json!({
        "bound_points": result.bound_points,
        "chains": result.chains,
        "segments": result.segments,
        "max_influences": result.max_influences,
        "mean_root_weight": result.mean_root_weight,
        "max_dropped_weight": result.max_dropped_weight,
        "metric": metric,
        "seam_groups_welded": result.seam_groups_welded,
        "seam_vertices_welded": result.seam_vertices_welded,
        "undecided": undecided(&result.undecided),
    })
}
