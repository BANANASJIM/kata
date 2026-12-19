use super::{Geometry, Part, from_python, from_python_opt, input, to_python};
use glam::DVec3;
use kata_kernel::resample::{Stencil, resample};
use kata_lib::{
    loft::{self, Axis, Grid},
    section::section,
    subd::{
        self,
        curve::{self, Curve},
        patch::{Patch, identify},
        relief::{self, Ridge, RidgeSpec},
    },
};
use kata_model::{Mesh, Values};
use pyo3::prelude::*;
use serde::Deserialize;
use serde_json::json;
use std::collections::BTreeMap;

#[pyfunction]
pub(super) fn kernel_curve_fit<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    controls: Vec<String>,
    closed: bool,
    tangents: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let points: Vec<[f64; 3]> = from_python(points, "points")?;
    let tangents = from_python_opt(tangents, "tangents")?;
    to_python(py, &curve::fit(&points, controls, closed, tangents).map_err(input)?)
}

#[pyfunction]
#[pyo3(signature=(curve,tolerance_m,count,t,s_m))]
pub(super) fn kernel_curve_sample<'py>(
    py: Python<'py>,
    curve: &Bound<'py, PyAny>,
    tolerance_m: Option<f64>,
    count: Option<u32>,
    t: Option<Vec<f64>>,
    s_m: Option<Vec<f64>>,
) -> PyResult<Bound<'py, PyAny>> {
    let curve: Curve = from_python(curve, "curve")?;
    let path = curve.path().map_err(input)?;
    let tolerance_m = tolerance_m.unwrap_or_else(|| curve::ARC_TOLERANCE_M.parse().expect("curve tolerance"));
    let table = path.arc(tolerance_m).map_err(input)?;
    let distances = |s: Vec<f64>| {
        s.into_iter()
            .map(|v| table.parameter(v).map_err(input))
            .collect::<Result<Vec<_>, _>>()
    };
    let params = match (count, t, s_m) {
        (None, None, None) => table.t[..table.t.len() - usize::from(curve.closed)].to_vec(),
        (None, Some(t), None) => t,
        (None, None, Some(s)) => distances(s)?,
        (Some(n), None, None) => {
            if n < 2 + u32::from(curve.closed) {
                return Err(input("too few samples for this curve"));
            }
            let edges = n - u32::from(!curve.closed);
            distances(
                (0..n)
                    .map(|i| table.length() * (f64::from(i) / f64::from(edges)))
                    .collect(),
            )?
        }
        _ => return Err(input("choose only one of count, t or s_m")),
    };
    let samples = params
        .into_iter()
        .map(|t| path.sample(t, &table).map_err(input))
        .collect::<Result<Vec<_>, _>>()?;

    to_python(py, &json!({"length_m":table.length(),"samples":samples}))
}

#[pyfunction]
pub(super) fn kernel_surface_basis(
    grid: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
) -> PyResult<Vec<Vec<(usize, f64)>>> {
    let grid: Grid = from_python(grid, "grid")?;
    grid.validate().map_err(input)?;
    let points: Vec<[f64; 2]> = from_python(points, "points")?;
    Ok(points.into_iter().map(|p| grid.row(p)).collect())
}

#[derive(Deserialize)]
#[serde(untagged, deny_unknown_fields)]
enum Feature {
    Point {
        point: [f64; 4],
        #[serde(default)]
        mirror: bool,
    },
    Ridge(RidgeSpec),
}

#[pyfunction]
pub(super) fn kernel_surface_relief(
    features: &Bound<'_, PyAny>,
    points: &Bound<'_, PyAny>,
) -> PyResult<BTreeMap<String, Vec<f64>>> {
    let features: BTreeMap<String, Feature> = from_python(features, "features")?;
    let points: Vec<[f64; 2]> = from_python(points, "points")?;
    let mut result = BTreeMap::new();
    for (name, feature) in features {
        let weights: Vec<_> = match feature {
            Feature::Point { point, mirror } => {
                if point[2] <= 0. || point[3] <= 0. {
                    return Err(input("a point needs positive widths"));
                }
                points.iter().map(|&p| relief::point(p, point, mirror)).collect()
            }
            Feature::Ridge(spec) => {
                let ridge = Ridge::try_from(spec).map_err(input)?;
                points.iter().map(|&p| ridge.weight(p)).collect()
            }
        };

        result.insert(name, weights);
    }
    Ok(result)
}

#[pyfunction]
pub(super) fn kernel_surface_section<'py>(
    py: Python<'py>,
    mesh: Geometry,
    plane: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    to_python(py, &section(&mesh.0, &from_python(plane, "plane")?).map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_subd_cage(rows: Vec<Vec<[f32; 3]>>, closed: bool) -> PyResult<Part> {
    let cols = rows.first().map_or(0, Vec::len);
    if rows.iter().any(|row| row.len() != cols) {
        return Err(input("give equal width rows"));
    }
    subd::cage(&rows.into_iter().flatten().collect::<Vec<_>>(), cols, closed)
        .map(Part)
        .map_err(input)
}

#[derive(Deserialize)]
struct GridPatch {
    grid: Grid,
    poles: Vec<Vec<[f64; 3]>>,
    columns: Vec<f64>,
    rows: Vec<f64>,
}

#[pyfunction]
pub(super) fn kernel_surface_loft_grid(patch: &Bound<'_, PyAny>) -> PyResult<Part> {
    let patch: GridPatch = from_python(patch, "patch")?;
    patch.grid.validate().map_err(input)?;
    let width = patch.grid.width();
    if patch.poles.len() != patch.grid.v.len() || patch.poles.iter().any(|r| r.len() != width) {
        return Err(input(format!(
            "expected poles [{}, {width}, 3] in meters",
            patch.grid.v.len()
        )));
    }
    loft::check(&patch.columns, "columns").map_err(input)?;
    loft::check(&patch.rows, "rows").map_err(input)?;
    let closed = matches!(patch.grid.u, Axis::Ring(_));
    if closed && patch.columns[patch.columns.len() - 1] - patch.columns[0] >= 1. {
        return Err(input("closed columns must span less than one turn"));
    }
    let mut points = Vec::new();
    for &v in &patch.rows {
        for &u in &patch.columns {
            let point: DVec3 = patch
                .grid
                .row([u, v])
                .into_iter()
                .map(|(k, w)| DVec3::from_array(patch.poles[k / width][k % width]) * w)
                .sum();
            points.push(point.as_vec3().to_array());
        }
    }
    let mut mesh = subd::cage(&points, patch.columns.len(), closed).map_err(input)?;
    identify(&mut mesh, &patch.columns, &patch.rows);

    Ok(Part(mesh))
}

type Edit<'py> = (Part, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_surface_patch<'py>(py: Python<'py>, patch: &Bound<'py, PyAny>) -> PyResult<Edit<'py>> {
    let patch: Patch = from_python(patch, "patch")?;
    let (mesh, report) = patch.build().map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

// Keep the face masks for resampling. Subdivision uses triangle indices for region queries.
fn cage(Geometry(mut mesh): Geometry) -> Mesh {
    for (key, attr) in &mesh.attributes {
        if let (Some(name), Values::I32(mask)) = (key.strip_prefix("region/"), &attr.values) {
            let selected = mask.iter().enumerate().flat_map(|(face, flag)| {
                let count = mesh.polygon_sizes.as_ref().map_or(1, |sizes| sizes[face] - 2);
                std::iter::repeat_n(*flag != 0, count as usize)
            });
            let triangles = (0_u32..)
                .zip(selected)
                .filter_map(|(i, keep)| keep.then_some(i))
                .collect::<Vec<_>>();
            mesh.regions.insert(name.into(), triangles.into());
        }
    }
    mesh
}

#[pyfunction]
pub(super) fn kernel_subd_evaluate(
    py: Python<'_>,
    geometry: Geometry,
    level: u32,
    derivatives: bool,
) -> PyResult<Edit<'_>> {
    let mesh = &geometry.0;
    let eval = subd::evaluate(mesh, level).map_err(input)?;
    let stencil = Stencil {
        placement: None,
        step: u64::from_le_bytes(*b"subdview"),
        origins: Some(
            eval.corners
                .iter()
                .map(|row| row.iter().map(|&(i, _)| i).collect())
                .collect(),
        ),
        rows: eval.rows,
        corners: Some(eval.corners),
        polygon_sizes: Some(vec![4; eval.indices.len() / 2].into()),
        indices: eval.indices,
        parents: eval.parents,
    };
    let sampled = resample(mesh, &stencil).map_err(input)?;
    let mut view = sampled.mesh;
    // Round the f64 limit evaluation only once, exactly as in the fit audit.
    view.positions = eval.positions;
    for name in [subd::LEVEL_KEY, subd::crease::EDGE_KEY, subd::crease::CORNER_KEY] {
        view.attributes.remove(name);
    }

    view.normals = Some(kata_lib::mesh::vertex_normals(&view.positions, &view.indices));

    let mut info = eval.basis.point_info(mesh, derivatives);
    info["omitted_attributes"] = json!(sampled.dropped);
    Ok((Part(view), to_python(py, &info)?))
}

fn settings(raw: Option<&Bound<'_, PyAny>>) -> PyResult<subd::Settings> {
    Ok(from_python_opt(raw, "settings")?.unwrap_or_default())
}

#[pyfunction]
pub(super) fn kernel_subd_fit<'py>(
    py: Python<'py>,
    geometry: Geometry,
    target: Geometry,
    options: Option<&Bound<'py, PyAny>>,
) -> PyResult<Edit<'py>> {
    let mesh = cage(geometry);
    let settings = settings(options)?;
    let (mut result, mut report) = subd::fit(&mesh, &target.0, &settings).map_err(input)?;
    result.attributes.remove(subd::LEVEL_KEY);
    report["constraints"] = settings.constraints(&mesh).map_err(input)?.check(&result);
    Ok((Part(result), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_subd_measure<'py>(
    py: Python<'py>,
    geometry: Geometry,
    target: Geometry,
    level: u32,
    options: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    to_python(
        py,
        &subd::measure(&cage(geometry), &target.0, &settings(options)?, level).map_err(input)?,
    )
}

#[pyfunction]
pub(super) fn kernel_subd_fair<'py>(
    py: Python<'py>,
    geometry: Geometry,
    settings: &Bound<'py, PyAny>,
    level: u32,
) -> PyResult<Edit<'py>> {
    let (mesh, report) = subd::fair(&cage(geometry), &from_python(settings, "settings")?, level).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}
