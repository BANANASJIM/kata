use std::collections::{BTreeMap, BTreeSet, HashMap};

use kata_lib::intersect::{self, Hits};
use kata_lib::mesh;
use kata_lib::panels::{Chart, Layout, append_rows, face_range, sheet_normals};
use kata_lib::rays::{Hit, Rays};
use kata_lib::strip::Strip;
use kata_lib::topology::hinge_faults;
use kata_model::{SemanticPath, element_id};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use serde::Deserialize;
use serde_json::{Value, json};

use super::super::{array, column, from_python, owned, to_python};
use super::{input, vectors};

const THRESHOLDS: &str = include_str!("../../../../assets/intersection.json");

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Thresholds {
    touch: f32,
}

fn default_touch() -> f32 {
    serde_json::from_str::<Thresholds>(THRESHOLDS)
        .expect("bundled assets/intersection.json")
        .touch
}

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

#[pyfunction]
pub(super) fn kernel_flip_caps<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let positions = column::<f64, 3>(positions, "positions", "float64")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    check_faces("faces", &positions, &faces)?;
    let flipped = py
        .detach(|| kata_geodesic::flip_caps(&positions, &faces))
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
    let touch = touch.unwrap_or_else(default_touch);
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

#[pyfunction(signature=(positions, faces, origins, directions, *, subset=None, all_hits=false))]
pub(super) fn kernel_ray_hits<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
    origins: &Bound<'py, PyAny>,
    directions: &Bound<'py, PyAny>,
    subset: Option<&Bound<'py, PyAny>>,
    all_hits: bool,
) -> PyResult<Bound<'py, PyDict>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    let origins = column::<f32, 3>(origins, "origins", "float32")?;
    let directions = column::<f32, 3>(directions, "directions", "float32")?;
    let selected = subset
        .map(|ids| array::<u32>(ids, "subset", "uint32", &[]))
        .transpose()?;
    let triangles = match &selected {
        None => faces.to_vec(),
        Some(ids) => ids
            .iter()
            .map(|&id| {
                faces
                    .get(id as usize)
                    .copied()
                    .ok_or_else(|| input(format!("no face {id}; valid faces are 0..{}", faces.len())))
            })
            .collect::<PyResult<_>>()?,
    };
    let hits = py
        .detach(|| {
            Rays::from_triangles(&positions, triangles, selected.map(Into::into))?.cast(&origins, &directions, all_hits)
        })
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
    out.set_item("face", u32s(|h| h.face)?)?;
    out.set_item("barycentric", rows(|h| h.barycentric)?)?;
    out.set_item("point", rows(|h| h.point)?)?;
    out.set_item("distance", owned(py, &distances, &[distances.len()])?)?;
    out.set_item("normal", rows(|h| h.normal)?)?;
    Ok(out)
}

type Point = [f32; 3];
type Rows = Vec<Vec<Point>>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Sheet {
    rows: Rows,
    #[serde(default)]
    states: BTreeMap<String, Rows>,
    uvs: Option<Vec<Vec<[f32; 2]>>>,
    #[serde(default)]
    closed: bool,
    #[serde(default)]
    mirror: bool,
    #[serde(default)]
    flip: bool,
}

impl Sheet {
    fn prepare(&mut self) -> Result<(), String> {
        let n = self.rows.len();
        let m = self.rows.first().map_or(0, Vec::len);
        if n < 2 || m < 2 + usize::from(self.closed) {
            return Err("give at least two rows and two columns (three around a closed ring)".into());
        }
        for (name, rows) in
            std::iter::once(("rows", &mut self.rows)).chain(self.states.iter_mut().map(|(k, v)| (k.as_str(), v)))
        {
            if rows.len() != n || rows.iter().any(|r| r.len() != m) {
                return Err(format!("{name}: expected {n} rows of {m} points"));
            }
            for row in rows {
                if self.closed {
                    row.push(row[0]);
                }
                if self.mirror {
                    for p in row {
                        p[0] = -p[0];
                    }
                }
            }
        }
        let columns = self.rows[0].len();
        if self
            .uvs
            .as_ref()
            .is_some_and(|uv| uv.len() != n || uv.iter().any(|r| r.len() != columns))
        {
            return Err(format!("uvs: expected {n} rows of {columns} pairs"));
        }
        Ok(())
    }

    fn ids(&self, name: SemanticPath, chart: &Chart) -> Result<Vec<u64>, String> {
        let grid = chart.grid(name)?;
        let mut seen = HashMap::new();
        Ok(grid
            .samples()
            .enumerate()
            .map(|(i, s)| {
                let point = |rows: &Rows| {
                    rows[i / usize::from(grid.columns)][i % usize::from(grid.columns)]
                        .map(|x| if x == 0.0 { 0 } else { x.to_bits() })
                };
                let key = std::iter::once(&self.rows)
                    .chain(self.states.values())
                    .map(point)
                    .collect::<Vec<_>>();
                *seen.entry(key).or_insert_with(|| s.id())
            })
            .collect())
    }
}

fn delta(target: &[Point], rest: &[Point]) -> Vec<Point> {
    target
        .iter()
        .zip(rest)
        .map(|(a, b)| [a[0] - b[0], a[1] - b[1], a[2] - b[2]])
        .collect()
}

struct BuiltSheets {
    positions: Vec<Point>,
    indices: Vec<[u32; 3]>,
    point_ids: Vec<u64>,
    face_ids: Vec<u64>,
    uvs: Vec<[f32; 2]>,
    normals: Vec<Point>,
    regions: BTreeMap<String, Vec<u32>>,
    morphs: Vec<(String, Vec<Point>, Vec<Point>)>,
    charts: Layout,
}

fn build_sheets(grids: BTreeMap<SemanticPath, Sheet>) -> Result<BuiltSheets, String> {
    if grids.is_empty() {
        return Err("give at least one named grid".into());
    }
    let names: BTreeSet<_> = grids.values().flat_map(|s| s.states.keys().cloned()).collect();
    let mut states: BTreeMap<_, Vec<Point>> = names.into_iter().map(|k| (k, Vec::new())).collect();
    let mut strip = Strip::default();
    let mut point_ids = Vec::new();
    let mut regions = BTreeMap::new();
    let mut charts = Layout::new();
    for (name, mut sheet) in grids {
        sheet.prepare().map_err(|e| format!("{name}: {e}"))?;
        let first = strip.indices.len();
        let chart = append_rows(&mut strip, &sheet.rows)?;
        point_ids.extend(sheet.ids(name.clone(), &chart)?);
        if let Some(uvs) = sheet.uvs {
            strip.uvs.truncate(chart.start);
            strip.uvs.extend(uvs.into_iter().flatten());
        }
        for (key, target) in &mut states {
            target.extend(sheet.states.get(key).unwrap_or(&sheet.rows).iter().flatten());
        }
        let faces = strip.indices.split_off(first);
        for mut face in faces {
            let [a, b, c] = face.map(|i| point_ids[i as usize]);
            if a != b && b != c && c != a {
                if sheet.mirror != sheet.flip {
                    face.swap(1, 2);
                }
                strip.indices.push(face);
            }
        }
        if first == strip.indices.len() {
            return Err(format!("{name}: all faces collapsed"));
        }
        regions.insert(name.to_string(), face_range(first, strip.indices.len())?.to_vec());
        charts.insert(name, chart);
    }
    // Separate grids can meet in one pose with opposite normals.
    let normals_at = |points: &[Point]| {
        let mut result = Vec::with_capacity(points.len());
        for (name, chart) in &charts {
            let faces: Vec<_> = regions[name.as_str()]
                .iter()
                .map(|&f| strip.indices[f as usize].map(|v| v - u32::try_from(chart.start).expect("strip index")))
                .collect();
            let sample = &points[chart.start..][..chart.rows * chart.columns];
            result.extend(sheet_normals(sample, &faces).0);
        }
        result
    };
    let normals = normals_at(&strip.positions);
    let mut morphs = Vec::new();
    for (name, target) in states {
        let mut moved = normals_at(&target);
        for (normal, rest) in moved.iter_mut().zip(&normals) {
            if *normal == [0.0, 0.0, 0.0] {
                *normal = *rest;
            }
        }
        morphs.push((name, delta(&target, &strip.positions), delta(&moved, &normals)));
    }
    let face_ids: Vec<u64> = strip
        .indices
        .iter()
        .map(|f| element_id(&f.map(|i| point_ids[i as usize])))
        .collect();
    Ok(BuiltSheets {
        positions: strip.positions,
        indices: strip.indices,
        point_ids,
        face_ids,
        uvs: strip.uvs,
        normals,
        regions,
        morphs,
        charts,
    })
}

#[pyfunction]
pub(super) fn kernel_sheets<'py>(py: Python<'py>, grids: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyDict>> {
    let grids: BTreeMap<SemanticPath, Sheet> = from_python(grids, "grids")?;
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
