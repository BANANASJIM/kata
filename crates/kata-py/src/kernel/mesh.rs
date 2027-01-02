use std::collections::BTreeMap;
use std::sync::{Arc, LazyLock};

use kata_kernel::fair::{FairMode, FairParams, fair_mesh};
use kata_lib::intersect::{self, Hits};
use kata_lib::mesh;
use kata_lib::panels::{Sheet, build_sheets};
use kata_lib::rays::{Hit, Rays, bake_ao, coverage_raycast};
use kata_lib::topology::hinge_faults;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::{array, column, owned, to_python};
use super::{from_python, input, vectors};

const THRESHOLDS: &str = include_str!("../../../../assets/intersection.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Thresholds {
    touch: f32,
}

static DEFAULT_TOUCH: LazyLock<f32> = LazyLock::new(|| {
    serde_json::from_str::<Thresholds>(THRESHOLDS)
        .expect("bundled assets/intersection.json")
        .touch
});

fn check_faces<T>(name: &str, positions: &[T], faces: &[[u32; 3]]) -> PyResult<()> {
    faces
        .iter()
        .flatten()
        .find(|&&vertex| vertex as usize >= positions.len())
        .map_or(Ok(()), |vertex| {
            Err(input(format!(
                "{name} reference vertex {vertex}; valid vertices are 0..{}",
                positions.len()
            )))
        })
}

#[pyfunction]
pub(super) fn kernel_vertex_normals<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    check_faces("faces", &positions, &faces)?;
    let normals = py.detach(|| mesh::vertex_normals(&positions, &faces));
    vectors(py, &normals)
}

#[pyfunction]
pub(super) fn kernel_position_remap<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let remap = py.detach(|| mesh::position_remap(&positions));
    owned(py, &remap, &[remap.len()])
}

#[pyfunction(signature=(positions, faces, weights, *, radius_m=0.0, mode="cotangent", relax=0.5, polygon_sizes=None, preserve_volume=0.6, iterations=1, fix_boundary=true))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_fair<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    weights: &Bound<'py, PyAny>,
    radius_m: f64,
    mode: &str,
    relax: f64,
    polygon_sizes: Option<&Bound<'py, PyAny>>,
    preserve_volume: f64,
    iterations: usize,
    fix_boundary: bool,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    let weights = array::<f32>(weights, "weights", "float32", &[])?;
    let polygon_sizes = polygon_sizes
        .map(|raw| array::<u32>(raw, "polygon_sizes", "uint32", &[]))
        .transpose()?;
    check_faces("faces", &positions, &faces)?;
    if weights.len() != positions.len() {
        return Err(input(format!(
            "weights has {} entries; positions has {} vertices",
            weights.len(),
            positions.len()
        )));
    }
    let mode = match mode {
        "cotangent" => FairMode::Cotangent,
        "uniform" => FairMode::Uniform,
        _ => {
            return Err(input(format!(
                "unknown mode {mode:?}; expected 'cotangent' or 'uniform'"
            )));
        }
    };
    let params = FairParams {
        mode,
        radius_m,
        relax,
        preserve_volume,
        iterations,
        fix_boundary,
    };
    let result = py
        .detach(|| {
            let twins = mesh::position_remap(&positions);
            fair_mesh(&positions, &faces, &twins, &weights, params, polygon_sizes.as_deref())
        })
        .map_err(input)?;
    Ok((vectors(py, &result.deltas)?, to_python(py, &result.stats)?))
}

#[pyfunction]
#[pyo3(signature = (positions, faces, *, point_ids=None, face_ids=None))]
pub(super) fn kernel_flip_caps<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    point_ids: Option<&Bound<'py, PyAny>>,
    face_ids: Option<&Bound<'py, PyAny>>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let positions = column::<f64, 3>(positions, "positions", "float64")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    let point_ids = point_ids
        .map(|ids| array::<u64>(ids, "point_ids", "uint64", &[]))
        .transpose()?;
    if let Some(ids) = point_ids.as_ref()
        && ids.len() != positions.len()
    {
        return Err(input(format!(
            "point_ids has {} entries, expected {}",
            ids.len(),
            positions.len()
        )));
    }
    let face_ids = face_ids
        .map(|ids| array::<u64>(ids, "face_ids", "uint64", &[]))
        .transpose()?;
    if let Some(ids) = face_ids.as_ref()
        && ids.len() != faces.len()
    {
        return Err(input(format!(
            "face_ids has {} entries, expected {}",
            ids.len(),
            faces.len()
        )));
    }
    check_faces("faces", &positions, &faces)?;
    let flipped = py
        .detach(|| kata_connections::flip_caps_with_ids(&positions, &faces, point_ids.as_deref(), face_ids.as_deref()))
        .map_err(input)?;
    let sorted = |mut t: [u32; 3]| {
        t.sort_unstable();
        t
    };
    let mut changed_faces = Vec::new();
    let triangles: Vec<[u32; 3]> = faces
        .iter()
        .zip(flipped.triangles)
        .enumerate()
        .map(|(i, (&old, new))| {
            if sorted(old) == sorted(new) {
                return old;
            }
            changed_faces.push(i);
            new
        })
        .collect();
    let flips: Vec<Value> = flipped
        .flips
        .iter()
        .map(|f| json!({"cap": f.cap, "removed": f.removed, "added": f.added, "faces": f.faces}))
        .collect();
    let report = json!({
        "caps": flipped.found,
        "flips": flips,
        "kept": flipped.left,
        "finished": flipped.left.is_empty(),
        "faces": changed_faces,
        "hinge_faults": hinge_faults(&triangles).len(),
    });
    Ok((
        owned(py, triangles.as_flattened(), &[triangles.len(), 3])?,
        to_python(py, &report)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_boundary_loops<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Vec<Bound<'py, PyAny>>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    check_faces("faces", &positions, &faces)?;
    let loops = py.detach(|| mesh::boundary_loops(&positions, &faces));
    loops.iter().map(|ring| owned(py, ring, &[ring.len()])).collect()
}

#[pyfunction(signature=(a_positions, a_faces, b_positions=None, b_faces=None, *, touch=None))]
pub(super) fn kernel_intersecting_faces<'py>(
    py: Python<'py>,
    a_positions: &Bound<'py, PyAny>,
    a_faces: &Bound<'py, PyAny>,
    b_positions: Option<&Bound<'py, PyAny>>,
    b_faces: Option<&Bound<'py, PyAny>>,
    touch: Option<f32>,
) -> PyResult<Bound<'py, PyDict>> {
    let a_positions = column::<f32, 3>(a_positions, "a_positions", "float32")?;
    let a_faces = column::<u32, 3>(a_faces, "a_faces", "uint32")?;
    check_faces("a_faces", &a_positions, &a_faces)?;
    let b = match (b_positions, b_faces) {
        (None, None) => None,
        (None, Some(_)) | (Some(_), None) => {
            return Err(input("give b_positions and b_faces together, or neither"));
        }
        (Some(positions), Some(faces)) => {
            let positions = column::<f32, 3>(positions, "b_positions", "float32")?;
            let faces = column::<u32, 3>(faces, "b_faces", "uint32")?;
            check_faces("b_faces", &positions, &faces)?;
            Some((positions, faces))
        }
    };
    let touch = touch.unwrap_or(*DEFAULT_TOUCH);
    let hits = py.detach(|| {
        let Some(a) = intersect::surface(&a_positions, &a_faces) else {
            return Hits::default();
        };
        let Some((b_positions, b_faces)) = b else {
            return intersect::self_intersecting_faces(&a, touch);
        };
        intersect::surface(&b_positions, &b_faces)
            .map_or_else(Hits::default, |b| intersect::intersecting_faces(&a, &b, touch))
    });
    let out = PyDict::new(py);
    out.set_item(
        "crossing",
        owned(py, hits.crossing.as_flattened(), &[hits.crossing.len(), 2])?,
    )?;
    out.set_item(
        "touching",
        owned(py, hits.touching.as_flattened(), &[hits.touching.len(), 2])?,
    )?;
    Ok(out)
}

type ParsedMeshes = Vec<(Arc<[[f32; 3]]>, Arc<[[u32; 3]]>)>;
type PairHitRows<'py> = Vec<(usize, usize, Bound<'py, PyDict>)>;

fn resolve_touch(touch: Option<f32>) -> PyResult<f32> {
    let value = touch.unwrap_or(*DEFAULT_TOUCH);
    if !value.is_finite() || value < 0.0 {
        return Err(input("touch must be finite and non-negative"));
    }
    Ok(value)
}

fn parse_mesh_pairs(
    meshes: Vec<(Bound<'_, PyAny>, Bound<'_, PyAny>)>,
    pairs: &[(usize, usize)],
) -> PyResult<ParsedMeshes> {
    let mut parsed = Vec::with_capacity(meshes.len());
    for (idx, (positions, faces)) in meshes.into_iter().enumerate() {
        let positions = column::<f32, 3>(&positions, &format!("meshes[{idx}][0]"), "float32")?;
        let faces = column::<u32, 3>(&faces, &format!("meshes[{idx}][1]"), "uint32")?;
        check_faces(&format!("meshes[{idx}][1]"), &positions, &faces)?;
        parsed.push((positions, faces));
    }
    for &(i, j) in pairs {
        if i >= parsed.len() || j >= parsed.len() {
            return Err(input(format!(
                "pair ({i}, {j}) out of range for {} meshes",
                parsed.len()
            )));
        }
    }
    Ok(parsed)
}

#[pyfunction(signature=(meshes, pairs, *, touch=None))]
pub(super) fn kernel_intersecting_pairs<'py>(
    py: Python<'py>,
    meshes: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    pairs: Vec<(usize, usize)>,
    touch: Option<f32>,
) -> PyResult<PairHitRows<'py>> {
    let parsed = parse_mesh_pairs(meshes, &pairs)?;
    let touch = resolve_touch(touch)?;
    let results = py.detach(|| {
        let slices: Vec<intersect::MeshSlices<'_>> = parsed
            .iter()
            .map(|(pos, faces)| (pos.as_ref(), faces.as_ref()))
            .collect();
        intersect::intersecting_pairs(&slices, &pairs, touch)
    });
    results
        .into_iter()
        .map(|(i, j, hits)| {
            let entry = PyDict::new(py);
            entry.set_item(
                "crossing",
                owned(py, hits.crossing.as_flattened(), &[hits.crossing.len(), 2])?,
            )?;
            entry.set_item(
                "touching",
                owned(py, hits.touching.as_flattened(), &[hits.touching.len(), 2])?,
            )?;
            Ok((i, j, entry))
        })
        .collect()
}

#[pyfunction(signature=(meshes, pairs, *, touch=None))]
pub(super) fn kernel_intersecting_pairs_detailed<'py>(
    py: Python<'py>,
    meshes: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    pairs: Vec<(usize, usize)>,
    touch: Option<f32>,
) -> PyResult<(PairHitRows<'py>, f64)> {
    let parsed = parse_mesh_pairs(meshes, &pairs)?;
    let touch = resolve_touch(touch)?;
    let results = py.detach(|| {
        let slices: Vec<intersect::MeshSlices<'_>> = parsed
            .iter()
            .map(|(pos, faces)| (pos.as_ref(), faces.as_ref()))
            .collect();
        intersect::intersecting_pairs_detailed(&slices, &pairs, touch)
    });
    let rows = results
        .into_iter()
        .map(|(i, j, hits)| {
            let entry = PyDict::new(py);
            entry.set_item(
                "crossing",
                owned(py, hits.crossing.as_flattened(), &[hits.crossing.len(), 2])?,
            )?;
            entry.set_item(
                "touching",
                owned(py, hits.touching.as_flattened(), &[hits.touching.len(), 2])?,
            )?;
            entry.set_item(
                "crossing_depths_m",
                owned(py, &hits.crossing_depths_m, &[hits.crossing_depths_m.len()])?,
            )?;
            entry.set_item(
                "touching_depths_m",
                owned(py, &hits.touching_depths_m, &[hits.touching_depths_m.len()])?,
            )?;
            entry.set_item("max_penetration_m", hits.max_penetration_m)?;
            Ok((i, j, entry))
        })
        .collect::<PyResult<Vec<_>>>()?;
    Ok((rows, f64::from(touch)))
}

#[pyfunction]
pub(super) fn kernel_intersection_segments<'py>(
    py: Python<'py>,
    meshes: Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>,
    parents: Vec<Bound<'py, PyAny>>,
    pairs: Vec<(usize, usize)>,
) -> PyResult<PairHitRows<'py>> {
    let parsed = parse_mesh_pairs(meshes, &pairs)?;
    if parents.len() != parsed.len() {
        return Err(input("need one polygon parent array per mesh"));
    }
    let parents = parents
        .iter()
        .zip(&parsed)
        .enumerate()
        .map(|(idx, (raw, (_, triangles)))| {
            let column = array::<u32>(raw, &format!("parents[{idx}]"), "uint32", &[])?;
            if column.len() != triangles.len() {
                return Err(input(format!("parents[{idx}] needs one entry per triangle")));
            }
            Ok(column)
        })
        .collect::<PyResult<Vec<_>>>()?;
    let results = py.detach(|| {
        let slices: Vec<intersect::PolygonSlices<'_>> = parsed
            .iter()
            .zip(&parents)
            .map(|((points, triangles), parents)| (points.as_ref(), triangles.as_ref(), parents.as_ref()))
            .collect();
        intersect::intersection_segments(&slices, &pairs)
    });
    results
        .into_iter()
        .map(|(a, b, hits)| Ok((a, b, to_python(py, &hits)?.cast_into::<PyDict>()?)))
        .collect()
}

#[pyfunction(signature=(positions, triangles, origins, directions, *, subset=None, all_hits=false))]
pub(super) fn kernel_ray_hits<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    origins: &Bound<'py, PyAny>,
    directions: &Bound<'py, PyAny>,
    subset: Option<&Bound<'py, PyAny>>,
    all_hits: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let triangles = column::<u32, 3>(triangles, "triangles", "uint32")?;
    let origins = column::<f32, 3>(origins, "origins", "float32")?;
    let directions = column::<f32, 3>(directions, "directions", "float32")?;
    let selected = subset
        .map(|ids| array::<u32>(ids, "subset", "uint32", &[]))
        .transpose()?;
    let triangles = match &selected {
        None => triangles.to_vec(),
        Some(ids) => ids
            .iter()
            .map(|&id| {
                triangles
                    .get(id as usize)
                    .copied()
                    .ok_or_else(|| input(format!("no triangle row {id}; valid rows are 0..{}", triangles.len())))
            })
            .collect::<PyResult<_>>()?,
    };
    let hits = py
        .detach(|| Rays::from_triangles(&positions, triangles, selected)?.cast(&origins, &directions, all_hits))
        .map_err(input)?;
    let rows = |f: fn(&Hit) -> [f32; 3]| -> PyResult<Bound<'py, PyAny>> {
        let data: Vec<[f32; 3]> = hits.iter().map(f).collect();
        owned(py, data.as_flattened(), &[data.len(), 3])
    };
    let u32s = |f: fn(&Hit) -> u32| -> PyResult<Bound<'py, PyAny>> {
        let data: Vec<u32> = hits.iter().map(f).collect();
        owned(py, &data, &[data.len()])
    };
    let distances: Vec<f32> = hits.iter().map(|h| h.distance).collect();
    let out = PyDict::new(py);
    out.set_item("ray", u32s(|h| h.ray)?)?;
    out.set_item("triangle_row", u32s(|h| h.triangle_row)?)?;
    out.set_item("barycentric", rows(|h| h.barycentric)?)?;
    out.set_item("point", rows(|h| h.point)?)?;
    out.set_item("distance", owned(py, &distances, &[distances.len()])?)?;
    out.set_item("normal", rows(|h| h.normal)?)?;
    Ok(out)
}

#[pyfunction(signature=(positions, faces, *, occluder_positions=None, occluder_faces=None, rays=32, max_distance_m=0.25, seed=0))]
#[allow(clippy::too_many_arguments)]
pub(super) fn kernel_bake_ao<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    occluder_positions: Option<&Bound<'py, PyAny>>,
    occluder_faces: Option<&Bound<'py, PyAny>>,
    rays: usize,
    max_distance_m: f64,
    seed: u64,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    check_faces("faces", &positions, &faces)?;
    let (occ_pos, occ_faces) = match (occluder_positions, occluder_faces) {
        (None, None) => (Arc::from([]), Arc::from([])),
        (Some(p), Some(f)) => {
            let p = column::<f32, 3>(p, "occluder_positions", "float32")?;
            let f = column::<u32, 3>(f, "occluder_faces", "uint32")?;
            check_faces("occluder_faces", &p, &f)?;
            (p, f)
        }
        _ => return Err(input("give occluder_positions and occluder_faces together, or neither")),
    };
    let values = py
        .detach(|| bake_ao(&positions, &faces, &occ_pos, &occ_faces, rays, max_distance_m, seed))
        .map_err(input)?;
    owned(py, &values, &[values.len()])
}

#[pyfunction(signature=(base_positions, base_faces, cover_positions, cover_faces, *, sample_vertices=None, max_distance_m=0.05))]
pub(super) fn kernel_coverage_raycast<'py>(
    py: Python<'py>,
    base_positions: &Bound<'py, PyAny>,
    base_faces: &Bound<'py, PyAny>,
    cover_positions: &Bound<'py, PyAny>,
    cover_faces: &Bound<'py, PyAny>,
    sample_vertices: Option<&Bound<'py, PyAny>>,
    max_distance_m: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let base_positions = column::<f32, 3>(base_positions, "base_positions", "float32")?;
    let base_faces = column::<u32, 3>(base_faces, "base_faces", "uint32")?;
    check_faces("base_faces", &base_positions, &base_faces)?;
    let cover_positions = column::<f32, 3>(cover_positions, "cover_positions", "float32")?;
    let cover_faces = column::<u32, 3>(cover_faces, "cover_faces", "uint32")?;
    check_faces("cover_faces", &cover_positions, &cover_faces)?;
    let samples = sample_vertices
        .map(|ids| array::<u32>(ids, "sample_vertices", "uint32", &[]))
        .transpose()?;
    let report = py
        .detach(|| {
            coverage_raycast(
                &base_positions,
                &base_faces,
                samples.as_deref(),
                &cover_positions,
                &cover_faces,
                max_distance_m,
            )
        })
        .map_err(input)?;
    let out = to_python(py, &report)?;
    let missed = PyDict::new(py);
    let rays = &report.uncovered;
    missed.set_item("vertex", owned(py, &rays.vertex, &[rays.vertex.len()])?)?;
    missed.set_item("position", vectors(py, &rays.position)?)?;
    missed.set_item("direction", vectors(py, &rays.direction)?)?;
    out.set_item("uncovered", missed)?;
    Ok(out)
}

#[pyfunction]
pub(super) fn kernel_sheets<'py>(py: Python<'py>, grids: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let grids: BTreeMap<String, Sheet> = from_python(grids, "grids")?;
    let built = py.detach(|| build_sheets(grids)).map_err(input)?;
    let out = PyDict::new(py);
    out.set_item("positions", vectors(py, &built.positions)?)?;
    out.set_item(
        "indices",
        owned(py, built.indices.as_flattened(), &[built.indices.len(), 3])?,
    )?;
    out.set_item("point_ids", owned(py, &built.point_ids, &[built.point_ids.len()])?)?;
    out.set_item("face_ids", owned(py, &built.face_ids, &[built.face_ids.len()])?)?;
    out.set_item("uvs", owned(py, built.uvs.as_flattened(), &[built.uvs.len(), 2])?)?;
    out.set_item("normals", vectors(py, &built.normals)?)?;
    let regions = PyDict::new(py);
    for (name, faces) in &built.regions {
        regions.set_item(name, owned(py, faces, &[faces.len()])?)?;
    }
    out.set_item("regions", regions)?;
    let morphs = PyDict::new(py);
    for (name, positions, normals) in &built.morphs {
        let entry = PyDict::new(py);
        entry.set_item("positions", vectors(py, positions)?)?;
        entry.set_item("normals", vectors(py, normals)?)?;
        morphs.set_item(name, entry)?;
    }
    out.set_item("morphs", morphs)?;
    out.set_item("charts", to_python(py, &built.charts)?)?;
    Ok(out)
}
