use glam::{DMat3, DQuat};
use kata_connections::cage::{CageBinding, Options as CageDeformOptions, deform as deform_cage_mesh};
use kata_connections::clearance::{Options as ClearanceOptions, resolve as resolve_clearance_mesh};
use kata_connections::conform::{Falloff, Options as ConformOptions, conform as surface_conform_mesh};
use kata_connections::relax::{
    BoundaryMode, Options as RelaxOptions, RelaxMode, SlideConstraint, relax as surface_relax_mesh,
};
use kata_connections::relief::{
    Options as ReliefOptions, ReliefGroup, ReliefGroupConfig, apply as envelope_relief_mesh,
};
use kata_kernel::field::{
    DEFAULT_GAP, MeshTerm, Transport, apply_mesh, carry_residual, displace_mesh_arrays, displace_points_mesh,
    follow_skeleton, ring_rotations,
};
use kata_kernel::fold::{MeshFolds, Policy, Reference};
use kata_kernel::rbf::{RbfKernel, RbfOptions, RbfWarp, warp_mesh, warp_skeleton};
use kata_kernel::transfer::{TransferOptions, transfer_morphs as transfer_morphs_kernel};
use kata_lib::cage::{ExteriorMode, SurfaceCoordinates, bind_green, bind_mvc, bind_surface, bind_tet};
use kata_lib::patch_sculpt;
use kata_model::Column;
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict};
use serde_json::json;

use super::super::{Part, Skeleton, array, column, owned, to_python};
use super::{Geometry, from_python, from_python_opt, input, vectors};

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

fn parse_boundary_mode(mode: &str) -> PyResult<BoundaryMode> {
    match mode {
        "fix" => Ok(BoundaryMode::Fix),
        "slide" => Ok(BoundaryMode::Slide),
        "free" => Ok(BoundaryMode::Free),
        other => Err(input(format!(
            "unknown boundary {other}; expected 'fix', 'slide' or 'free'"
        ))),
    }
}

fn parse_relax_mode(mode: &str) -> PyResult<RelaxMode> {
    match mode {
        "laplacian" => Ok(RelaxMode::Laplacian),
        "equalize" => Ok(RelaxMode::Equalize),
        "isotropic" => Ok(RelaxMode::Isotropic),
        other => Err(input(format!(
            "unknown mode {other}; expected 'laplacian', 'equalize' or 'isotropic'"
        ))),
    }
}

fn parse_rbf_kernel(kernel: &str) -> PyResult<RbfKernel> {
    match kernel {
        "thin_plate" => Ok(RbfKernel::ThinPlate),
        "biharmonic" => Ok(RbfKernel::Biharmonic),
        "wendland" => Ok(RbfKernel::Wendland),
        other => Err(input(format!(
            "unknown kernel {other}; expected 'thin_plate', 'biharmonic' or 'wendland'"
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
        .detach(|| apply_mesh(&mesh.0, &terms, faces.as_deref(), policy, gap))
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
        .detach(|| carry_residual(&current.0, &before.0, &now.0, &terms, faces.as_deref(), policy, gap))
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, displacements, *, transport="surface", folds=None, gap=None, rotations=None))]
pub(super) fn kernel_deform_displace<'py>(
    py: Python<'py>,
    mesh: Geometry,
    displacements: &Bound<'py, PyAny>,
    transport: &str,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
    rotations: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let displacements = column::<f32, 3>(displacements, "displacements", "float32")?;
    let policy_transport = parse_transport(transport)?;
    let policy_folds: Policy = from_python_opt(folds, "folds")?.unwrap_or_default();
    let gap = gap.unwrap_or(DEFAULT_GAP);
    let rotations = rotations
        .map(|value| column::<f64, 4>(value, "rotations", "float64"))
        .transpose()?;
    let (out, report) = py
        .detach(|| {
            let (out, mut report) = displace_mesh_arrays(&mesh.0, &displacements, policy_transport, policy_folds, gap)?;
            if let Some(rotations) = rotations {
                let frames: Vec<_> = rotations
                    .iter()
                    .map(|&q| DMat3::from_quat(DQuat::from_array(q)))
                    .collect();
                // The displacement report puts its rest-frame fold warning before contact warnings.
                if report.folds.inverted + report.folds.collapsed > 0 {
                    report.warnings.remove(0);
                }
                report.folds = MeshFolds::find(&mesh.0, &out, policy_folds, Reference::Surface(&frames))?;
                if report.folds.inverted + report.folds.collapsed > 0 {
                    report.warnings.insert(
                        0,
                        format!(
                            "deform found {} triangles with changed winding and {} collapsed triangles (see folds)",
                            report.folds.inverted, report.folds.collapsed,
                        ),
                    );
                }
            }
            Ok::<_, kata_kernel::field::FieldError>((out, report))
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_patch_sculpt<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    cols: usize,
    external: &Bound<'py, PyAny>,
    forward: bool,
    options: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Vec<[f64; 4]>)> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let external = array::<bool>(external, "external", "bool", &[])?;
    let options = from_python(options, "options")?;
    let edit = py
        .detach(|| patch_sculpt::offsets(&positions, cols, &external, forward, &options))
        .map_err(input)?;
    Ok((vectors(py, &edit.shifts)?, edit.rotations))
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
        .detach(|| displace_points_mesh(&points, &terms, mesh.as_ref().map(|g| &g.0), faces.as_deref()))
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

fn reject_nested_booleans(item: &Bound<'_, PyAny>, boolean: &Bound<'_, PyAny>, name: &str) -> PyResult<()> {
    if item.is_instance_of::<PyBool>() || item.is_instance(boolean)? {
        return Err(input(format!("{name} must not contain booleans")));
    }
    if item.hasattr("dtype")? {
        let kind: String = item.getattr("dtype")?.getattr("kind")?.extract()?;
        if kind == "b" {
            return Err(input(format!("{name} must not contain booleans")));
        }
        if kind == "O" {
            for inner in item.getattr("flat")?.try_iter()? {
                reject_nested_booleans(&inner?, boolean, name)?;
            }
        }
    }
    Ok(())
}

fn cage_array<'py>(value: &Bound<'py, PyAny>, name: &str) -> PyResult<Bound<'py, PyAny>> {
    let numpy = value.py().import("numpy")?;
    if !value.hasattr("dtype")? {
        // Object storage preserves boolean leaves and 0-D ndarrays even alongside ints and floats.
        let entries = numpy.call_method1("asarray", (value, "object"))?;
        let boolean = numpy.getattr("bool_")?;
        for item in entries.getattr("flat")?.try_iter()? {
            reject_nested_booleans(&item?, &boolean, name)?;
        }
    }
    let array = numpy.call_method1("asarray", (value,))?;
    let dtype = array.getattr("dtype")?;
    let kind: String = dtype.getattr("kind")?.extract()?;
    if !matches!(kind.as_str(), "f" | "i" | "u") {
        return Err(input(format!("{name} needs a real numeric array, got {dtype}")));
    }
    Ok(array)
}

fn require_item<'py>(dict: &Bound<'py, PyDict>, key: &str) -> PyResult<Bound<'py, PyAny>> {
    let value = dict
        .get_item(key)?
        .ok_or_else(|| input(format!("binding is missing required array {key:?}")))?;
    cage_array(&value, key)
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
    let targets = column::<f64, 3>(&cage_array(targets, "targets")?, "targets", "float64")?;
    let cage_rest = column::<f64, 3>(&cage_array(cage_rest, "cage_rest")?, "cage_rest", "float64")?;
    let ext_mode = parse_exterior(exterior)?;
    let arrays = PyDict::new(py);
    let n = targets.len();
    let mut warnings = Vec::new();
    let stats = match method {
        "tet" => {
            let raw_cells = cells
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='tet' requires cells"))?;
            let tets = column::<u32, 4>(&cage_array(raw_cells, "cells")?, "cells", "uint32")?;
            let binding = py
                .detach(|| bind_tet(&targets, &cage_rest, &tets, ext_mode))
                .map_err(input)?;
            arrays.set_item("cells", owned(py, tets.as_flattened(), &[tets.len(), 4])?)?;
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
        "surface" => {
            let raw_tris = cage_tris.ok_or_else(|| input("method='surface' requires cage triangles"))?;
            let tris = column::<u32, 3>(&cage_array(raw_tris, "cage_tris")?, "cage_tris", "uint32")?;
            let binding = py.detach(|| bind_surface(&targets, &cage_rest, &tris)).map_err(input)?;
            arrays.set_item(
                "cage_rest_pos",
                owned(py, cage_rest.as_flattened(), &[cage_rest.len(), 3])?,
            )?;
            arrays.set_item("cage_tris", owned(py, tris.as_flattened(), &[tris.len(), 3])?)?;
            arrays.set_item("face", owned(py, &binding.faces, &[n])?)?;
            arrays.set_item("bary", owned(py, binding.bary.as_flattened(), &[n, 3])?)?;
            arrays.set_item("offset", owned(py, binding.offsets.as_flattened(), &[n, 3])?)?;
            binding.stats
        }
        "mvc" => {
            let raw_tris = cage_tris
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='mvc' requires cage triangles"))?;
            let tris = column::<u32, 3>(&cage_array(raw_tris, "cage_tris")?, "cage_tris", "uint32")?;
            let binding = py.detach(|| bind_mvc(&targets, &cage_rest, &tris)).map_err(input)?;
            arrays.set_item("weights", owned(py, &binding.weights, &[n, cage_rest.len()])?)?;
            arrays.set_item("cage_tris", owned(py, tris.as_flattened(), &[tris.len(), 3])?)?;
            arrays.set_item(
                "cage_rest_pos",
                owned(py, cage_rest.as_flattened(), &[cage_rest.len(), 3])?,
            )?;
            binding.stats
        }
        "green" => {
            let raw_tris = cage_tris
                .filter(|v| !v.is_none())
                .ok_or_else(|| input("method='green' requires cage triangles"))?;
            let tris = column::<u32, 3>(&cage_array(raw_tris, "cage_tris")?, "cage_tris", "uint32")?;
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
                "unknown cage method {other}; expected 'tet', 'surface', 'mvc' or 'green'"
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

enum ExtractedCageBinding {
    Surface {
        rest: Column<[f64; 3]>,
        tris: Column<[u32; 3]>,
        faces: Vec<u32>,
        bary: Column<[f64; 3]>,
        offsets: Column<[f64; 3]>,
    },
    Tet {
        rest: Column<[f64; 3]>,
        cells: Column<[u32; 4]>,
        tet_verts: Column<[u32; 4]>,
        weights: Column<[f64; 4]>,
        exterior: Vec<u8>,
        offset: Column<[f64; 3]>,
        mode: ExteriorMode,
    },
    Mvc {
        rest: Column<[f64; 3]>,
        tris: Column<[u32; 3]>,
        weights: Vec<f32>,
    },
    Green {
        rest: Column<[f64; 3]>,
        tris: Column<[u32; 3]>,
        phi: Vec<f32>,
        psi: Vec<f32>,
        exterior: Vec<u8>,
        ext_face: Vec<u32>,
        ext_bary: Column<[f64; 3]>,
        ext_offset: Column<[f64; 3]>,
    },
}

impl ExtractedCageBinding {
    fn as_ref(&self) -> CageBinding<'_> {
        match self {
            Self::Tet {
                rest,
                cells,
                tet_verts,
                weights,
                exterior,
                offset,
                mode,
            } => CageBinding::Tet {
                rest,
                cells,
                tet_verts,
                weights,
                exterior,
                offset,
                mode: *mode,
            },
            Self::Surface {
                rest,
                tris,
                faces,
                bary,
                offsets,
            } => CageBinding::Surface(SurfaceCoordinates {
                rest,
                tris,
                faces,
                bary,
                offsets,
            }),
            Self::Mvc { rest, tris, weights } => CageBinding::Mvc { rest, tris, weights },
            Self::Green {
                rest,
                tris,
                phi,
                psi,
                exterior,
                ext_face,
                ext_bary,
                ext_offset,
            } => CageBinding::Green {
                rest,
                tris,
                phi,
                psi,
                exterior,
                ext_face,
                ext_bary,
                ext_offset,
            },
        }
    }
}

fn extract_cage_binding(
    method: &str,
    arrays: &Bound<'_, PyDict>,
    cage_len: usize,
    ext_mode: ExteriorMode,
) -> PyResult<ExtractedCageBinding> {
    match method {
        "tet" => Ok(ExtractedCageBinding::Tet {
            rest: column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?,
            cells: column::<u32, 4>(&require_item(arrays, "cells")?, "cells", "uint32")?,
            tet_verts: column::<u32, 4>(&require_item(arrays, "tet_verts")?, "tet_verts", "uint32")?,
            weights: column::<f64, 4>(&require_item(arrays, "weights")?, "weights", "float64")?,
            exterior: array::<u8>(&require_item(arrays, "exterior")?, "exterior", "uint8", &[])?,
            offset: column::<f64, 3>(&require_item(arrays, "offset")?, "offset", "float64")?,
            mode: ext_mode,
        }),
        "surface" => Ok(ExtractedCageBinding::Surface {
            rest: column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?,
            tris: column::<u32, 3>(&require_item(arrays, "cage_tris")?, "cage_tris", "uint32")?,
            faces: array::<u32>(&require_item(arrays, "face")?, "face", "uint32", &[])?,
            bary: column::<f64, 3>(&require_item(arrays, "bary")?, "bary", "float64")?,
            offsets: column::<f64, 3>(&require_item(arrays, "offset")?, "offset", "float64")?,
        }),
        "mvc" => Ok(ExtractedCageBinding::Mvc {
            rest: column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?,
            tris: column::<u32, 3>(&require_item(arrays, "cage_tris")?, "cage_tris", "uint32")?,
            weights: array::<f32>(&require_item(arrays, "weights")?, "weights", "float32", &[cage_len])?,
        }),
        "green" => {
            let tris = column::<u32, 3>(&require_item(arrays, "cage_tris")?, "cage_tris", "uint32")?;
            let phi = array::<f32>(&require_item(arrays, "phi")?, "phi", "float32", &[cage_len])?;
            let psi = array::<f32>(&require_item(arrays, "psi")?, "psi", "float32", &[tris.len()])?;
            Ok(ExtractedCageBinding::Green {
                rest: column::<f64, 3>(&require_item(arrays, "cage_rest_pos")?, "cage_rest_pos", "float64")?,
                tris,
                phi,
                psi,
                exterior: array::<u8>(&require_item(arrays, "exterior")?, "exterior", "uint8", &[])?,
                ext_face: array::<u32>(&require_item(arrays, "ext_face")?, "ext_face", "uint32", &[])?,
                ext_bary: column::<f64, 3>(&require_item(arrays, "ext_bary")?, "ext_bary", "float64")?,
                ext_offset: column::<f64, 3>(&require_item(arrays, "ext_offset")?, "ext_offset", "float64")?,
            })
        }
        other => Err(input(format!(
            "unknown cage method {other}; expected 'tet', 'surface', 'mvc' or 'green'"
        ))),
    }
}

fn optional_weights(weights: Option<&Bound<'_, PyAny>>) -> PyResult<Option<Vec<f64>>> {
    weights
        .filter(|v| !v.is_none())
        .map(|v| array::<f64>(v, "weights", "float64", &[]))
        .transpose()
}

#[pyfunction(signature=(mesh, method, binding_arrays, cage_curr, *, exterior="rigid", carry=true, update_rest=false, folds=None, gap=None, weights=None, allow_unbound=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_cage_deform<'py>(
    py: Python<'py>,
    mesh: Geometry,
    method: &str,
    binding_arrays: &Bound<'py, PyDict>,
    cage_curr: &Bound<'py, PyAny>,
    exterior: &str,
    carry: bool,
    update_rest: bool,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
    weights: Option<&Bound<'py, PyAny>>,
    allow_unbound: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let point_ids = array::<u64>(&require_item(binding_arrays, "point_id")?, "point_id", "uint64", &[])?;
    let cage_curr = column::<f64, 3>(&cage_array(cage_curr, "cage_curr")?, "cage_curr", "float64")?;
    let cage_ids = array::<u64>(
        &require_item(binding_arrays, "cage_point_id")?,
        "cage_point_id",
        "uint64",
        &[],
    )?;
    if cage_ids.iter().collect::<std::collections::HashSet<_>>().len() != cage_ids.len() {
        return Err(input("duplicate cage_point_id in cage binding"));
    }
    if cage_ids.len() > cage_curr.len() || (method != "tet" && cage_ids.len() != cage_curr.len()) {
        return Err(input("cage_point_id count does not match cage positions"));
    }
    let ext_mode = parse_exterior(exterior)?;
    let binding = extract_cage_binding(method, binding_arrays, cage_curr.len(), ext_mode)?;
    let weights = weights.map(|v| cage_array(v, "weights")).transpose()?;
    let blend_weights = optional_weights(weights.as_ref())?;
    let opts = CageDeformOptions {
        carry,
        update_rest,
        folds: from_python_opt(folds, "folds")?.unwrap_or_default(),
        gap: gap.unwrap_or(DEFAULT_GAP),
        allow_unbound,
    };
    let (out, report) = py
        .detach(|| {
            let binding_ref = binding.as_ref();
            deform_cage_mesh(
                &mesh.0,
                &point_ids,
                &binding_ref,
                &cage_curr,
                blend_weights.as_deref(),
                opts,
            )
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, support, *, contact_ids=None, support_region=None, offsets=None, falloff="arap", falloff_m=None, iterations=8, enforce_clearance=true, transport="surface", update_rest=true, folds=None, gap=None, respect_stiffness=true))]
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
    respect_stiffness: bool,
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
            mesh.deform(respect_stiffness, |input| {
                surface_conform_mesh(
                    input,
                    &support.0,
                    contact_ids.as_deref(),
                    support_region,
                    &offsets,
                    opts,
                )
            })
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, obstacles, *, clearance_m=0.002, falloff_m=0.015, weights=None, smooth_iters=3, max_shift_m=None, update_rest=false))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_resolve_clearance<'py>(
    py: Python<'py>,
    mesh: Geometry,
    obstacles: Vec<Geometry>,
    clearance_m: f64,
    falloff_m: f64,
    weights: Option<&Bound<'py, PyAny>>,
    smooth_iters: usize,
    max_shift_m: Option<f64>,
    update_rest: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let blend_weights = optional_weights(weights)?;
    let opts = ClearanceOptions {
        clearance_m,
        falloff_m,
        smooth_iters,
        max_shift_m,
        update_rest,
    };
    let (out, report) = py
        .detach(|| {
            let obs_refs: Vec<_> = obstacles.iter().map(|g| &g.0).collect();
            resolve_clearance_mesh(&mesh.0, &obs_refs, blend_weights.as_deref(), opts)
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, target, *, target_region=None, iterations=10, step=0.4, mode="laplacian", mirror=false, max_aspect=3.5, fixed=None, slides=None, feature_edges=None, corner_angle_deg=45.0, boundary="fix", max_slide_m=None, min_normal_dot=0.2, weights=None, transport="surface", update_rest=true, folds=None, gap=None, respect_stiffness=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_surface_relax<'py>(
    py: Python<'py>,
    mesh: Geometry,
    target: Geometry,
    target_region: Option<&str>,
    iterations: usize,
    step: f64,
    mode: &str,
    mirror: bool,
    max_aspect: f64,
    fixed: Option<&Bound<'py, PyAny>>,
    slides: Option<&Bound<'py, PyAny>>,
    feature_edges: Option<&Bound<'py, PyAny>>,
    corner_angle_deg: f64,
    boundary: &str,
    max_slide_m: Option<f64>,
    min_normal_dot: f64,
    weights: Option<&Bound<'py, PyAny>>,
    transport: &str,
    update_rest: bool,
    folds: Option<&Bound<'py, PyAny>>,
    gap: Option<f32>,
    respect_stiffness: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let fixed_ids = match fixed.filter(|v| !v.is_none()) {
        Some(v) => array::<u64>(v, "fixed", "uint64", &[])?,
        None => Vec::new(),
    };
    let slides_vec: Vec<SlideConstraint> = from_python_opt(slides, "slides")?.unwrap_or_default();
    let feature_edge_pairs: Vec<[u64; 2]> = match feature_edges.filter(|v| !v.is_none()) {
        Some(v) => column::<u64, 2>(v, "feature_edges", "uint64")?.to_vec(),
        None => Vec::new(),
    };
    let blend_weights = optional_weights(weights)?;
    let opts = RelaxOptions {
        iterations,
        step,
        mode: parse_relax_mode(mode)?,
        mirror,
        max_aspect,
        corner_angle_deg,
        boundary: parse_boundary_mode(boundary)?,
        max_slide_m,
        min_normal_dot,
        transport: parse_transport(transport)?,
        update_rest,
        folds: from_python_opt(folds, "folds")?.unwrap_or_default(),
        gap: gap.unwrap_or(DEFAULT_GAP),
    };
    let (out, report) = py
        .detach(|| {
            mesh.deform(respect_stiffness, |input| {
                surface_relax_mesh(
                    input,
                    &target.0,
                    target_region,
                    &fixed_ids,
                    &slides_vec,
                    &feature_edge_pairs,
                    blend_weights.as_deref(),
                    opts,
                )
            })
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, groups, *, max_outward_m=None, max_inward_m=None, min_clearance_m=None, weights=None, update_rest=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_envelope_relief<'py>(
    py: Python<'py>,
    mesh: Geometry,
    groups: Vec<(Vec<Geometry>, Bound<'py, PyAny>)>,
    max_outward_m: Option<f64>,
    max_inward_m: Option<f64>,
    min_clearance_m: Option<f64>,
    weights: Option<&Bound<'py, PyAny>>,
    update_rest: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let mut parsed_groups: Vec<(Vec<Geometry>, ReliefGroupConfig)> = Vec::with_capacity(groups.len());
    for (idx, (obs_geoms, cfg_obj)) in groups.into_iter().enumerate() {
        let cfg: ReliefGroupConfig = from_python(&cfg_obj, &format!("groups[{idx}]"))?;
        parsed_groups.push((obs_geoms, cfg));
    }
    let blend_weights = optional_weights(weights)?;
    let opts = ReliefOptions {
        max_outward_m,
        max_inward_m,
        min_clearance_m,
        update_rest,
    };
    let (out, report) = py
        .detach(|| {
            let group_refs: Vec<ReliefGroup<'_>> = parsed_groups
                .iter()
                .map(|(obs_geoms, cfg)| ReliefGroup {
                    obstacles: obs_geoms.iter().map(|g| &g.0).collect(),
                    config: *cfg,
                })
                .collect();
            envelope_relief_mesh(&mesh.0, &group_refs, blend_weights.as_deref(), opts)
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(source_positions, target_positions, triangles, source_morphs, *, anchor_rows=None, contact_pairs=None, regularization=1e-6, zero_threshold=1e-7))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_transfer_morphs<'py>(
    py: Python<'py>,
    source_positions: &Bound<'py, PyAny>,
    target_positions: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    source_morphs: Vec<Bound<'py, PyAny>>,
    anchor_rows: Option<&Bound<'py, PyAny>>,
    contact_pairs: Option<&Bound<'py, PyAny>>,
    regularization: f64,
    zero_threshold: f64,
) -> PyResult<(Vec<Bound<'py, PyAny>>, Bound<'py, PyAny>)> {
    let src = column::<f32, 3>(source_positions, "source_positions", "float32")?;
    let dst = column::<f32, 3>(target_positions, "target_positions", "float32")?;
    let tris = column::<u32, 3>(triangles, "triangles", "uint32")?;
    let mut morph_cols = Vec::with_capacity(source_morphs.len());
    for (idx, item) in source_morphs.iter().enumerate() {
        morph_cols.push(column::<f32, 3>(item, &format!("source_morphs[{idx}]"), "float32")?);
    }
    let anchors: Option<Vec<usize>> = anchor_rows
        .filter(|v| !v.is_none())
        .map(|v| {
            array::<u64>(v, "anchor_rows", "uint64", &[])?
                .into_iter()
                .map(|row| usize::try_from(row).map_err(|_| input(format!("anchor index {row} out of range"))))
                .collect::<PyResult<Vec<_>>>()
        })
        .transpose()?;
    let contacts: Vec<[usize; 2]> = match contact_pairs.filter(|v| !v.is_none()) {
        Some(v) => column::<u64, 2>(v, "contact_pairs", "uint64")?
            .iter()
            .map(|&[a, b]| {
                let ia = usize::try_from(a).map_err(|_| input(format!("contact index {a} out of range")))?;
                let ib = usize::try_from(b).map_err(|_| input(format!("contact index {b} out of range")))?;
                Ok([ia, ib])
            })
            .collect::<PyResult<Vec<_>>>()?,
        None => Vec::new(),
    };
    let opts = TransferOptions {
        regularization,
        zero_threshold,
    };
    let (transferred, report) = py
        .detach(|| {
            let morph_refs: Vec<&[[f32; 3]]> = morph_cols.iter().map(AsRef::as_ref).collect();
            transfer_morphs_kernel(&src, &dst, &tris, &morph_refs, anchors.as_deref(), &contacts, opts)
        })
        .map_err(input)?;
    let out_arrays = transferred
        .iter()
        .map(|deltas| vectors(py, deltas))
        .collect::<PyResult<Vec<_>>>()?;
    Ok((out_arrays, to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, source_points, target_points, *, kernel="thin_plate", smoothing=0.0, support_radius=None, carry_morphs=true, update_rest=true, respect_stiffness=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_rbf_warp_mesh<'py>(
    py: Python<'py>,
    mesh: Geometry,
    source_points: &Bound<'py, PyAny>,
    target_points: &Bound<'py, PyAny>,
    kernel: &str,
    smoothing: f64,
    support_radius: Option<f64>,
    carry_morphs: bool,
    update_rest: bool,
    respect_stiffness: bool,
) -> PyResult<(Part, Bound<'py, PyAny>)> {
    let src = column::<f64, 3>(source_points, "source_points", "float64")?;
    let dst = column::<f64, 3>(target_points, "target_points", "float64")?;
    let opts = RbfOptions {
        kernel: parse_rbf_kernel(kernel)?,
        smoothing,
        support_radius,
    };
    let (out, report) = py
        .detach(|| {
            let warp = RbfWarp::fit(&src, &dst, opts)?;
            mesh.deform(respect_stiffness, |input| {
                Ok::<_, String>(warp_mesh(input, &warp, carry_morphs, update_rest))
            })
        })
        .map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction(signature=(skeleton, source_points, target_points, *, kernel="thin_plate", smoothing=0.0, support_radius=None))]
pub(super) fn kernel_rbf_warp_skeleton<'py>(
    py: Python<'py>,
    skeleton: &Skeleton,
    source_points: &Bound<'py, PyAny>,
    target_points: &Bound<'py, PyAny>,
    kernel: &str,
    smoothing: f64,
    support_radius: Option<f64>,
) -> PyResult<(Skeleton, Bound<'py, PyAny>)> {
    let src = column::<f64, 3>(source_points, "source_points", "float64")?;
    let dst = column::<f64, 3>(target_points, "target_points", "float64")?;
    let opts = RbfOptions {
        kernel: parse_rbf_kernel(kernel)?,
        smoothing,
        support_radius,
    };
    let rig = skeleton.inner.clone();
    let (moved, report) = py
        .detach(|| {
            let warp = RbfWarp::fit(&src, &dst, opts)?;
            Ok::<_, String>(warp_skeleton(&rig, &warp))
        })
        .map_err(input)?;
    Ok((Skeleton::with_meta(moved, Some(skeleton)), to_python(py, &report)?))
}

#[pyfunction(signature=(mesh, seeds, *, weld, geodesic_band_m=None))]
pub(super) fn kernel_geodesic_weights(
    py: Python<'_>,
    mesh: Geometry,
    seeds: Vec<(String, Vec<usize>)>,
    weld: bool,
    geodesic_band_m: Option<f64>,
) -> PyResult<(Bound<'_, PyAny>, Vec<String>)> {
    let (weights, warnings) = py
        .detach(|| {
            kata_connections::harmonic_weights::geodesic_harmonic_weights(&mesh.0, &seeds, geodesic_band_m, weld)
        })
        .map_err(input)?;
    Ok((owned(py, &weights, &[mesh.0.positions.len(), seeds.len()])?, warnings))
}

#[pyfunction]
pub(super) fn kernel_ring_rotations<'py>(
    py: Python<'py>,
    before: &Bound<'py, PyAny>,
    after: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let before = column::<f32, 3>(before, "before", "float32")?;
    let after = column::<f32, 3>(after, "after", "float32")?;
    let faces = column::<u32, 3>(triangles, "triangles", "uint32")?;
    let points: Vec<u64> = (0..before.len() as u64).collect();
    if after.len() != before.len() || faces.iter().flatten().any(|&v| v as usize >= before.len()) {
        return Err(input("before and after need the same points, and triangles their rows"));
    }
    let rows: Vec<[[f64; 3]; 3]> = py.detach(|| {
        ring_rotations(&faces, &points, &before, &after)
            .iter()
            .map(|turn| turn.unwrap_or(DMat3::IDENTITY).transpose().to_cols_array_2d())
            .collect()
    });
    owned(py, rows.as_flattened().as_flattened(), &[rows.len(), 3, 3])
}

#[pyfunction(signature=(positions, transforms, weights, *, update_normals))]
pub(super) fn kernel_dqs_deform<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    transforms: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    update_normals: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>, f64)> {
    let points = column(positions, "positions", "float32")?;
    let handles: Vec<kata_kernel::dqs::Handle> = from_python(transforms, "transforms")?;
    let weights = array(weights, "weights", "float32", &[handles.len()])?;
    let posed = py
        .detach(|| kata_kernel::dqs::dqs_deform(&points, &handles, &weights, update_normals))
        .map_err(input)?;
    let rotations = owned(
        py,
        posed.rotations.as_flattened().as_flattened(),
        &[posed.rotations.len(), 3, 3],
    )?;
    Ok((vectors(py, &posed.positions)?, rotations, posed.max_move_m))
}
