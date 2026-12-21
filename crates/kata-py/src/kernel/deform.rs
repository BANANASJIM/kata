use std::collections::{BTreeSet, HashMap};

use glam::{DVec3, Vec3};
use kata_connections::conform::{Falloff, Options as ConformOptions, conform as surface_conform_mesh};
use kata_kernel::field::{
    DEFAULT_GAP, MeshTerm, Tools, Transport, apply_mesh, carry_residual, displace_mesh_arrays, displace_points_mesh,
    follow_skeleton, referenced,
};
use kata_kernel::fold::Policy;
use kata_lib::cage::{ExteriorMode, bind_green, bind_mvc, bind_tet, eval_green, eval_mvc, eval_tet};
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_model::{Level, Mesh, Values};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde_json::json;

use super::super::{Part, Skeleton, array, column, owned, to_python};
use super::{Geometry, from_python, from_python_opt, input, vectors};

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

fn parse_exterior(mode: &str) -> PyResult<ExteriorMode> {
    match mode {
        "rigid" => Ok(ExteriorMode::Rigid),
        "affine" => Ok(ExteriorMode::Affine),
        other => Err(input(format!(
            "unknown exterior mode {other}; expected 'rigid' or 'affine'"
        ))),
    }
}

fn parse_transport(transport: &str) -> PyResult<Transport> {
    match transport {
        "surface" => Ok(Transport::Surface),
        "vertex" => Ok(Transport::Vertex),
        other => Err(input(format!(
            "unknown transport {other}; expected 'surface' or 'vertex'"
        ))),
    }
}

fn parse_falloff(falloff: &str) -> PyResult<Falloff> {
    match falloff {
        "arap" => Ok(Falloff::Arap),
        "poisson" => Ok(Falloff::Poisson),
        "harmonic" => Ok(Falloff::Harmonic),
        other => Err(input(format!(
            "unknown falloff {other}; expected 'arap', 'poisson' or 'harmonic'"
        ))),
    }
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
    let policy_transport = parse_transport(transport)?;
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
    let rig = skeleton.inner.clone();
    let (moved, report) = py
        .detach(|| {
            let refs: Vec<_> = pairs.iter().map(|(a, b)| (&a.0, &b.0)).collect();
            follow_skeleton(&rig, &refs, joints.as_deref(), tolerance)
        })
        .map_err(input)?;
    Ok((Skeleton::with_meta(moved, Some(skeleton)), to_python(py, &report)?))
}

fn require_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    dict.get_item(key)?
        .ok_or_else(|| input(format!("binding is missing required array {key:?}")))
}

#[pyfunction(signature=(targets, cage_rest, *, method, cage_tris=None, cells=None, exterior="rigid"))]
pub(super) fn kernel_cage_bind<'py>(
    py: Python<'py>,
    targets: &Bound<'py, PyAny>,
    cage_rest: &Bound<'py, PyAny>,
    method: &str,
    cage_tris: Option<&Bound<'py, PyAny>>,
    cells: Option<&Bound<'py, PyAny>>,
    exterior: &str,
) -> PyResult<(Bound<'py, PyDict>, Bound<'py, PyAny>)> {
    let targets = column::<f64, 3>(targets, "targets", "float64")?;
    let cage_rest = column::<f64, 3>(cage_rest, "cage_rest", "float64")?;
    let ext_mode = parse_exterior(exterior)?;
    let arrays = PyDict::new(py);
    let n = targets.len();
    let mut warnings = Vec::new();
    let stats = match method {
        "tet" => {
            let raw_cells = cells
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='tet' requires cells"))?;
            let tets = column::<u32, 4>(raw_cells, "cells", "uint32")?;
            let binding = py
                .detach(|| bind_tet(&targets, &cage_rest, &tets, ext_mode))
                .map_err(input)?;
            arrays.set_item("tet_verts", owned(py, binding.tet_verts.as_flattened(), &[n, 4])?)?;
            arrays.set_item("weights", owned(py, binding.weights.as_flattened(), &[n, 4])?)?;
            arrays.set_item("exterior", owned(py, &binding.exterior, &[n])?)?;
            arrays.set_item("offset", owned(py, binding.offset.as_flattened(), &[n, 3])?)?;
            arrays.set_item(
                "cage_rest_pos",
                owned(py, cage_rest.as_flattened(), &[cage_rest.len(), 3])?,
            )?;
            if ext_mode == ExteriorMode::Affine && binding.stats.max_abs_weight > 5.0 {
                warnings.push(format!(
                    "exterior='affine' produced large extrapolated tet weights (max |w| = {:.3}); consider exterior='rigid'",
                    binding.stats.max_abs_weight
                ));
            }
            binding.stats
        }
        "mvc" => {
            let raw_tris = cage_tris
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='mvc' requires cage triangles"))?;
            let tris = column::<u32, 3>(raw_tris, "cage_tris", "uint32")?;
            let binding = py.detach(|| bind_mvc(&targets, &cage_rest, &tris)).map_err(input)?;
            arrays.set_item("weights", owned(py, &binding.weights, &[n, cage_rest.len()])?)?;
            binding.stats
        }
        "green" => {
            let raw_tris = cage_tris
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='green' requires cage triangles"))?;
            let tris = column::<u32, 3>(raw_tris, "cage_tris", "uint32")?;
            let binding = py.detach(|| bind_green(&targets, &cage_rest, &tris)).map_err(input)?;
            arrays.set_item("phi", owned(py, &binding.phi, &[n, cage_rest.len()])?)?;
            arrays.set_item("psi", owned(py, &binding.psi, &[n, tris.len()])?)?;
            arrays.set_item("cage_tris", owned(py, tris.as_flattened(), &[tris.len(), 3])?)?;
            arrays.set_item(
                "cage_rest_pos",
                owned(py, cage_rest.as_flattened(), &[cage_rest.len(), 3])?,
            )?;
            arrays.set_item("exterior", owned(py, &binding.exterior, &[n])?)?;
            arrays.set_item("ext_face", owned(py, &binding.ext_face, &[n])?)?;
            arrays.set_item("ext_bary", owned(py, binding.ext_bary.as_flattened(), &[n, 3])?)?;
            arrays.set_item("ext_offset", owned(py, binding.ext_offset.as_flattened(), &[n, 3])?)?;
            binding.stats
        }
        other => {
            return Err(input(format!(
                "unknown cage method {other}; expected 'tet', 'mvc' or 'green'"
            )));
        }
    };
    let report = to_python(
        py,
        &json!({
            "method": method,
            "bound": n,
            "inside": stats.inside,
            "exterior": stats.exterior,
            "max_exterior_m": stats.max_exterior_m,
            "max_abs_weight": stats.max_abs_weight,
            "warnings": warnings,
        }),
    )?;
    Ok((arrays, report))
}

fn eval_cage_targets(
    py: Python<'_>,
    method: &str,
    arrays: &Bound<'_, PyDict>,
    cage_curr: &[[f64; 3]],
    n_bound: usize,
    ext_mode: ExteriorMode,
) -> PyResult<Vec<[f64; 3]>> {
    match method {
        "tet" => {
            let rest = column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?;
            let tets = column::<u32, 4>(&require_item(arrays, "tet_verts")?, "tet_verts", "uint32")?;
            let weights = column::<f64, 4>(&require_item(arrays, "weights")?, "weights", "float64")?;
            let ext = array::<u8>(&require_item(arrays, "exterior")?, "exterior", "uint8", &[])?;
            let off = column::<f64, 3>(&require_item(arrays, "offset")?, "offset", "float64")?;
            py.detach(|| eval_tet(&rest, cage_curr, &tets, &weights, &ext, &off, ext_mode))
                .map_err(input)
        }
        "mvc" => {
            let weights = array::<f32>(
                &require_item(arrays, "weights")?,
                "weights",
                "float32",
                &[cage_curr.len()],
            )?;
            py.detach(|| eval_mvc(cage_curr, &weights, n_bound)).map_err(input)
        }
        "green" => {
            let rest = column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?;
            let tris = column::<u32, 3>(&require_item(arrays, "cage_tris")?, "cage_tris", "uint32")?;
            let phi = array::<f32>(&require_item(arrays, "phi")?, "phi", "float32", &[cage_curr.len()])?;
            let psi = array::<f32>(&require_item(arrays, "psi")?, "psi", "float32", &[tris.len()])?;
            let ext = array::<u8>(&require_item(arrays, "exterior")?, "exterior", "uint8", &[])?;
            let ext_face = array::<u32>(&require_item(arrays, "ext_face")?, "ext_face", "uint32", &[])?;
            let ext_bary = column::<f64, 3>(&require_item(arrays, "ext_bary")?, "ext_bary", "float64")?;
            let ext_off = column::<f64, 3>(&require_item(arrays, "ext_offset")?, "ext_offset", "float64")?;
            py.detach(|| {
                eval_green(
                    &rest, cage_curr, &tris, &phi, &psi, &ext, &ext_face, &ext_bary, &ext_off,
                )
            })
            .map_err(input)
        }
        other => Err(input(format!(
            "unknown cage method {other}; expected 'tet', 'mvc' or 'green'"
        ))),
    }
}

fn shift_isolated_vertices(out: &mut Mesh, mesh: &Mesh, displacements: &[[f32; 3]], update_rest: bool) {
    let used = referenced(mesh);
    if used.iter().all(|&u| u) {
        return;
    }
    let mut positions = out.positions.to_vec();
    let mut moved_any = false;
    let nonzero = |d: [f32; 3]| d.iter().any(|&c| c.to_bits() != 0);
    for (v, &is_used) in used.iter().enumerate() {
        if !is_used && nonzero(displacements[v]) {
            positions[v] = (Vec3::from(positions[v]) + Vec3::from(displacements[v])).to_array();
            moved_any = true;
        }
    }
    if !moved_any {
        return;
    }
    out.positions = positions.into();
    if update_rest
        && let Some(attr) = out.attributes.get_mut("rest")
        && attr.level == Level::Point
        && attr.width == 3
        && let Values::F32(values) = &mut attr.values
    {
        let mut next = values.to_vec();
        for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if !used[v] && nonzero(displacements[v]) {
                *chunk = (Vec3::from(*chunk) + Vec3::from(displacements[v])).to_array();
            }
        }
        *values = next.into();
    }
}

fn parse_blend_weights(weights: Option<&Bound<'_, PyAny>>, expected_len: usize) -> PyResult<Option<Vec<f64>>> {
    let blend_weights = weights
        .filter(|v| !v.is_none())
        .map(|v| array::<f64>(v, "weights", "float64", &[]))
        .transpose()?;
    if let Some(ws) = &blend_weights {
        if ws.len() != expected_len {
            return Err(input(format!(
                "weights length {} does not match mesh vertex count {expected_len}",
                ws.len()
            )));
        }
        if !ws.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err(input("weights must be finite and in [0, 1]"));
        }
    }
    Ok(blend_weights)
}

fn restore_frozen_vertices(out: &mut Mesh, original: &Mesh, frozen: &[bool]) {
    if !frozen.iter().any(|&f| f) {
        return;
    }
    let mut positions = out.positions.to_vec();
    for (v, &is_frozen) in frozen.iter().enumerate() {
        if is_frozen {
            positions[v] = original.positions[v];
        }
    }
    out.positions = positions.into();
    if let (Some(orig_normals), Some(out_normals)) = (&original.normals, &mut out.normals) {
        let mut next = out_normals.to_vec();
        for (v, &is_frozen) in frozen.iter().enumerate() {
            if is_frozen {
                next[v] = orig_normals[v];
            }
        }
        *out_normals = next.into();
    }
    for ((_, orig_morph), (_, out_morph)) in original.morphs.iter().zip(out.morphs.iter_mut()) {
        let mut next_pos = out_morph.positions.to_vec();
        for (v, &is_frozen) in frozen.iter().enumerate() {
            if is_frozen {
                next_pos[v] = orig_morph.positions[v];
            }
        }
        out_morph.positions = next_pos.into();
        if let (Some(orig_n), Some(out_n)) = (&orig_morph.normals, &mut out_morph.normals) {
            let mut next_n = out_n.to_vec();
            for (v, &is_frozen) in frozen.iter().enumerate() {
                if is_frozen {
                    next_n[v] = orig_n[v];
                }
            }
            *out_n = next_n.into();
        }
    }
    for name in ["rest", "outline_normal", "shading_normal"] {
        if let (Some(orig_attr), Some(out_attr)) = (original.attributes.get(name), out.attributes.get_mut(name))
            && orig_attr.width == 3
            && out_attr.width == 3
            && let (Values::F32(orig_vals), Values::F32(out_vals)) = (&orig_attr.values, &mut out_attr.values)
            && orig_vals.len() == frozen.len() * 3
            && out_vals.len() == frozen.len() * 3
        {
            let mut next = out_vals.to_vec();
            for (v, (dst, src)) in next
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(orig_vals.as_chunks::<3>().0.iter())
                .enumerate()
            {
                if frozen[v] {
                    *dst = *src;
                }
            }
            *out_vals = next.into();
        }
    }
}

fn reject_active_unbound(
    mesh_keys: &[u64],
    bound_map: &HashMap<u64, usize>,
    blend_weights: Option<&[f64]>,
) -> PyResult<()> {
    let Some(ws) = blend_weights else {
        return Ok(());
    };
    let active_unbound: Vec<u64> = mesh_keys
        .iter()
        .enumerate()
        .filter(|&(idx, id)| ws[idx] > 0.0 && !bound_map.contains_key(id))
        .map(|(_, &id)| id)
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    if !active_unbound.is_empty() {
        let preview = &active_unbound[..active_unbound.len().min(8)];
        return Err(input(format!(
            "cage_deform received positive weight for {} unbound point ID(s) (first {preview:?})",
            active_unbound.len()
        )));
    }
    Ok(())
}

#[pyfunction(signature=(mesh, method, binding_arrays, cage_curr, *, exterior="rigid", transport="surface", update_rest=false, folds=None, gap=None, weights=None, allow_unbound=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_cage_deform<'py>(
    py: Python<'py>,
    mut mesh: Geometry,
    method: &str,
    binding_arrays: &Bound<'py, PyDict>,
    cage_curr: &Bound<'py, PyAny>,
    exterior: &str,
    transport: &str,
    update_rest: bool,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
    weights: Option<&Bound<'py, PyAny>>,
    allow_unbound: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let point_ids = array::<u64>(&require_item(binding_arrays, "point_id")?, "point_id", "uint64", &[])?;
    let cage_curr = column::<f64, 3>(cage_curr, "cage_curr", "float64")?;
    let ext_mode = parse_exterior(exterior)?;
    let policy_transport = parse_transport(transport)?;
    let policy_folds: Policy = from_python_opt(folds, "folds")?.unwrap_or_default();
    let gap = gap.unwrap_or(DEFAULT_GAP);
    let blend_weights = parse_blend_weights(weights, mesh.0.positions.len())?;

    let bound_map: HashMap<u64, usize> = point_ids.iter().copied().enumerate().map(|(i, id)| (id, i)).collect();
    let mesh_keys = mesh.0.point_keys();
    reject_active_unbound(&mesh_keys, &bound_map, blend_weights.as_deref())?;

    let deformed = eval_cage_targets(py, method, binding_arrays, &cage_curr, point_ids.len(), ext_mode)?;
    let mesh_set: BTreeSet<u64> = mesh_keys.iter().copied().collect();
    let unbound_ids: Vec<u64> = mesh_set
        .iter()
        .copied()
        .filter(|id| !bound_map.contains_key(id))
        .collect();
    let missing_ids: Vec<u64> = point_ids
        .iter()
        .copied()
        .filter(|id| !mesh_set.contains(id))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let mut frozen = vec![false; mesh_keys.len()];
    let mut moved_ids = BTreeSet::new();
    let displacements: Vec<[f32; 3]> = mesh_keys
        .iter()
        .zip(mesh.0.positions.iter())
        .enumerate()
        .map(|(idx, (&id, &pos))| {
            let w = blend_weights.as_deref().map_or(1.0, |ws| ws[idx]);
            if w == 0.0 {
                frozen[idx] = true;
                return [0.0; 3];
            }
            bound_map.get(&id).map_or_else(
                || {
                    frozen[idx] = true;
                    [0.0; 3]
                },
                |&row| {
                    moved_ids.insert(id);
                    ((DVec3::from(deformed[row]) - Vec3::from(pos).as_dvec3()) * w)
                        .as_vec3()
                        .to_array()
                },
            )
        })
        .collect();
    let moved = moved_ids.len();

    // Strip `rest` before displacement when `update_rest=false` so `displace_mesh_arrays` skips rest projection.
    let saved_rest = (!update_rest).then(|| mesh.0.attributes.remove("rest")).flatten();
    let (mut out, mut report) = py
        .detach(|| displace_mesh_arrays(&mesh.0, &displacements, policy_transport, policy_folds, gap, TOOLS))
        .map_err(input)?;
    shift_isolated_vertices(&mut out, &mesh.0, &displacements, update_rest);
    restore_frozen_vertices(&mut out, &mesh.0, &frozen);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }
    if blend_weights.is_none() && !allow_unbound && !unbound_ids.is_empty() {
        report.warnings.push(format!(
            "cage_deform left {} unbound target point ID(s) unmoved",
            unbound_ids.len()
        ));
    }
    let summary = to_python(
        py,
        &json!({
            "moved": moved,
            "unbound_ids": unbound_ids,
            "missing_ids": missing_ids,
            "folds": report.folds,
            "unclosed": report.unclosed,
            "warnings": report.warnings,
        }),
    )?;
    Ok((Part(out), summary))
}

#[pyfunction(signature=(mesh, support, *, contact_ids=None, support_region=None, offsets=None, falloff="arap", falloff_m=None, iterations=8, enforce_clearance=true, transport="surface", update_rest=true, folds=None, gap=None))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_surface_conform<'py>(
    py: Python<'py>,
    mesh: Geometry,
    support: Geometry,
    contact_ids: Option<&Bound<'py, PyAny>>,
    support_region: Option<&str>,
    offsets: Option<&Bound<'py, PyAny>>,
    falloff: &str,
    falloff_m: Option<f64>,
    iterations: usize,
    enforce_clearance: bool,
    transport: &str,
    update_rest: bool,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let contact_ids = contact_ids
        .filter(|v| !v.is_none())
        .map(|v| array::<u64>(v, "contact_ids", "uint64", &[]))
        .transpose()?;
    let offsets = match offsets.filter(|v| !v.is_none()) {
        Some(v) => array::<f64>(v, "offsets", "float64", &[])?,
        None => vec![0.0; mesh.0.positions.len()],
    };
    let opts = ConformOptions {
        falloff: parse_falloff(falloff)?,
        falloff_m,
        iterations,
        enforce_clearance,
        transport: parse_transport(transport)?,
        update_rest,
        folds: from_python_opt(folds, "folds")?.unwrap_or_default(),
        gap: gap.unwrap_or(DEFAULT_GAP),
    };
    let (out, report) = py
        .detach(|| {
            surface_conform_mesh(
                &mesh.0,
                &support.0,
                contact_ids.as_deref(),
                support_region,
                &offsets,
                opts,
            )
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}
