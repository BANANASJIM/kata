use super::super::{column, owned};
use super::{Geometry, Part, Parts, from_python, from_python_opt, input, to_python, vectors};
use glam::Vec3;
use kata_connections::{
    extract::{self, ExtractStrandsSpec},
    surface as surface_ops,
    surface_curves::{self, GridCurvesSpec, TraceGuidesSpec},
};
use kata_garment::{
    PanelSpec,
    fit::{self, Collider, Contact, Solve},
};
use kata_lib::{
    curve::rmf,
    facets,
    loft::{self, Grid, GridPatch},
    mesh::joined_borders,
    rings::rings,
    section::surface_section,
    subd::{
        self,
        curve::{self, Curve},
        patch::Patch,
        relief::{self, Ridge, RidgeSpec},
    },
    trace::trace,
};
use kata_model::{Level, Mesh, Values, bare_name};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::json;
use std::collections::BTreeMap;

/// A name for each control, or one that numbers them.
#[derive(FromPyObject)]
pub(super) enum Controls {
    Prefix(String),
    Each(Vec<String>),
}

#[pyfunction]
pub(super) fn kernel_curve_fit<'py>(
    py: Python<'py>,
    points: &Bound<'py, PyAny>,
    controls: Controls,
    closed: bool,
    tangents: Option<&Bound<'py, PyAny>>,
    tolerance_m: Option<f64>,
) -> PyResult<Bound<'py, PyAny>> {
    let points: Vec<[f64; 3]> = from_python(points, "points")?;
    let tangents = from_python_opt(tangents, "tangents")?;
    let fitted = match (controls, tolerance_m) {
        (Controls::Each(names), None) => curve::fit(&points, names, closed, tangents),
        (Controls::Each(_), Some(_)) => {
            Err("tolerance_m chooses the controls, so give controls as one name for all of them".into())
        }
        (Controls::Prefix(name), tolerance) => {
            curve::fit_within(&points, &name, closed, tangents, tolerance.unwrap_or(subd::TOLERANCE_M))
        }
    };
    to_python(py, &fitted.map_err(input)?)
}

#[pyfunction]
pub(super) fn kernel_curve_through<'py>(py: Python<'py>, points: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyAny>> {
    let points: Vec<_> = from_python(points, "points")?;
    to_python(py, &curve::through(&points).map_err(input)?)
}

type Lines<'py> = (
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    Bound<'py, PyAny>,
    bool,
    Bound<'py, PyAny>,
);

/// The curve, the dense line with its normals, whether that lies in the mirror plane, and the report.
#[pyfunction]
pub(super) fn kernel_curve_trace<'py>(
    py: Python<'py>,
    mesh: Geometry,
    spec: &Bound<'py, PyAny>,
) -> PyResult<Lines<'py>> {
    let spec = from_python(spec, "spec")?;
    let traced = py.detach(|| trace(&mesh.0, &spec)).map_err(input)?;
    Ok((
        to_python(py, &traced.curve)?,
        vectors(py, &traced.points)?,
        vectors(py, &traced.normals)?,
        traced.flat,
        to_python(py, &traced.report)?,
    ))
}

#[pyfunction]
pub(super) fn kernel_joined_borders<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    faces: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let faces = column::<u32, 3>(faces, "faces", "uint32")?;
    let first = py.detach(|| joined_borders(&positions, &faces));
    owned(py, &first, &[first.len()])
}

/// Positions and triangles of the rounded surface, the triangles in the order of the ones they come from.
#[pyfunction]
pub(super) fn kernel_round_facets<'py>(
    py: Python<'py>,
    positions: &Bound<'py, PyAny>,
    triangles: &Bound<'py, PyAny>,
    normals: &Bound<'py, PyAny>,
) -> PyResult<(Bound<'py, PyAny>, Bound<'py, PyAny>)> {
    let positions = column::<f32, 3>(positions, "positions", "float32")?;
    let triangles = column::<u32, 3>(triangles, "triangles", "uint32")?;
    let normals = column::<f32, 3>(normals, "normals", "float32")?;
    let rounded = py.detach(|| facets::round(&positions, &triangles, normals.as_chunks::<3>().0));
    Ok((
        vectors(py, &rounded.positions)?,
        owned(py, rounded.triangles.as_flattened(), &[rounded.triangles.len(), 3])?,
    ))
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
    to_python(
        py,
        &surface_section(&mesh.0, &from_python(plane, "section")?).map_err(input)?,
    )
}

#[pyfunction]
pub(super) fn kernel_surface_rings(py: Python<'_>, mesh: Geometry, along: Vec<[f32; 3]>) -> PyResult<Bound<'_, PyAny>> {
    to_python(py, &py.detach(|| rings(&mesh.0, &along)).map_err(input)?)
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

#[pyfunction]
pub(super) fn kernel_sheet_sections(
    sections: &Bound<'_, PyAny>,
    columns: usize,
    inherited: Option<rmf::SectionSeed>,
) -> PyResult<Vec<Vec<[f64; 3]>>> {
    let sections: Vec<rmf::Section> = from_python(sections, "sections")?;
    if columns < 2 {
        return Err(input("sections need at least two columns"));
    }
    rmf::sample_sections(&sections, columns, inherited).map_err(input)
}

#[pyfunction]
pub(super) fn kernel_surface_loft_grid(py: Python<'_>, patch: &Bound<'_, PyAny>) -> PyResult<Part> {
    let patch: GridPatch = from_python(patch, "patch")?;
    let mesh = py.detach(|| loft::loft_grid(&patch)).map_err(input)?;
    Ok(Part(mesh))
}

type Edit<'py> = (Part, Bound<'py, PyAny>);

#[pyfunction]
pub(super) fn kernel_surface_patch<'py>(py: Python<'py>, patch: &Bound<'py, PyAny>) -> PyResult<Edit<'py>> {
    let patch: Patch = from_python(patch, "patch")?;
    let (mesh, report) = py.detach(|| patch.build()).map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

// Keep the face masks for resampling. Subdivision uses triangle indices for region queries.
fn cage(Geometry(mut mesh): Geometry) -> Mesh {
    for (key, attr) in &mesh.attributes {
        if let (Level::Face, Some(name), Values::I32(mask)) = (
            attr.level,
            bare_name(key, attr.level).strip_prefix("region/"),
            &attr.values,
        ) {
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
pub(super) fn kernel_subd_max_sharpness() -> u32 {
    subd::crease::POLICY.max_sharpness
}

#[pyfunction]
pub(super) fn kernel_subd_evaluate(
    py: Python<'_>,
    geometry: Geometry,
    level: u32,
    derivatives: bool,
) -> PyResult<Edit<'_>> {
    let (view, info) = py
        .detach(|| surface_ops::subd_evaluate(&geometry.0, level, derivatives))
        .map_err(input)?;
    Ok((Part(view), to_python(py, &info)?))
}

fn settings(raw: Option<&Bound<'_, PyAny>>) -> PyResult<subd::Settings> {
    Ok(from_python_opt(raw, "settings")?.unwrap_or_default())
}

#[pyfunction]
pub(super) fn kernel_subd_fit<'py>(
    py: Python<'py>,
    geometry: Geometry,
    target: Option<Geometry>,
    options: Option<&Bound<'py, PyAny>>,
) -> PyResult<Edit<'py>> {
    let mesh = cage(geometry);
    let settings = settings(options)?;
    let (result, report) = py
        .detach(|| {
            let (mut result, mut report) = subd::fit(&mesh, target.as_ref().map(|t| &t.0), &settings)?;
            result.attributes.remove(subd::LEVEL_KEY);
            let constraints = settings.constraints(&mesh)?;
            if !constraints.is_empty() {
                report["constraints"] = constraints.check(&result);
            }
            Ok::<_, String>((result, report))
        })
        .map_err(input)?;
    Ok((Part(result), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_subd_measure<'py>(
    py: Python<'py>,
    geometry: Geometry,
    start: Option<Geometry>,
    target: Option<Geometry>,
    level: u32,
    options: Option<&Bound<'py, PyAny>>,
    at: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mesh = cage(geometry);
    let settings = settings(options)?;
    let start = start.map(cage);
    let query: Option<subd::ProbeQuery> = from_python_opt(at, "at")?;
    let report = py
        .detach(|| {
            subd::measure(
                &mesh,
                start.as_ref(),
                target.as_ref().map(|t| &t.0),
                &settings,
                level,
                query.as_ref(),
            )
        })
        .map_err(input)?;
    to_python(py, &report)
}

#[pyfunction]
pub(super) fn kernel_subd_curves<'py>(
    py: Python<'py>,
    geometry: Geometry,
    lines: BTreeMap<String, Vec<usize>>,
    start: Option<Geometry>,
    options: Option<&Bound<'py, PyAny>>,
    tolerance_m: Option<&Bound<'py, PyAny>>,
) -> PyResult<Bound<'py, PyAny>> {
    let mesh = cage(geometry);
    let settings = settings(options)?;
    let start = start.map(cage);
    let tolerance_m = from_python_opt(tolerance_m, "tolerance_m")?;
    let found = py
        .detach(|| subd::read(&mesh, start.as_ref(), settings, &lines, tolerance_m))
        .map_err(input)?;
    to_python(py, &found)
}

#[pyfunction]
pub(super) fn kernel_subd_shapes<'py>(
    py: Python<'py>,
    start: Geometry,
    geometry: Geometry,
    shapes: Vec<[Bound<'py, PyAny>; 2]>,
    level: u32,
) -> PyResult<Bound<'py, PyAny>> {
    let points = |shape: &Bound<'py, PyAny>| column::<f32, 3>(shape, "shapes", "float32");
    let shapes = shapes.iter().map(|[a, b]| Ok([points(a)?, points(b)?]));
    let shapes = shapes.collect::<PyResult<Vec<_>>>()?;
    let (start, mesh) = (cage(start), cage(geometry));
    let found = py
        .detach(|| subd::shapes(&start, &mesh, &shapes, level))
        .map_err(input)?;
    to_python(py, &found)
}

#[pyfunction]
pub(super) fn kernel_subd_fair<'py>(
    py: Python<'py>,
    geometry: Geometry,
    settings: &Bound<'py, PyAny>,
    level: u32,
) -> PyResult<Edit<'py>> {
    let mesh = cage(geometry);
    let fair_settings = from_python(settings, "settings")?;
    let (out, report) = py.detach(|| subd::fair(&mesh, &fair_settings, level)).map_err(input)?;
    Ok((Part(out), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature = (spec, body = None, names = None))]
pub(super) fn kernel_surface_panels<'py>(
    py: Python<'py>,
    spec: &Bound<'py, PyAny>,
    body: Option<Geometry>,
    names: Option<Vec<String>>,
) -> PyResult<Edit<'py>> {
    let spec: PanelSpec = from_python(spec, "spec")?;
    let names = names.unwrap_or_default();
    let (mesh, layout) = py
        .detach(|| kata_garment::build_panels(body.as_ref().map(|g| &g.0), &names, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &layout)?))
}

#[pyfunction]
#[pyo3(signature = (geometry, distance_m, scale = None))]
pub(super) fn kernel_surface_offset<'py>(
    py: Python<'py>,
    geometry: Geometry,
    distance_m: f64,
    scale: Option<&str>,
) -> PyResult<Edit<'py>> {
    let (back, report) = py
        .detach(|| surface_ops::surface_offset(&geometry.0, distance_m, scale))
        .map_err(input)?;
    Ok((Part(back), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature = (geometry, thickness_m, scale = None, rim = None))]
pub(super) fn kernel_surface_shell<'py>(
    py: Python<'py>,
    geometry: Geometry,
    thickness_m: f64,
    scale: Option<&str>,
    rim: Option<&Bound<'py, PyAny>>,
) -> PyResult<Edit<'py>> {
    let rim: Option<Vec<[u64; 2]>> = from_python_opt(rim, "rim")?;
    let (mesh, report) = py
        .detach(|| surface_ops::surface_shell(&geometry.0, thickness_m, scale, rim))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
#[pyo3(signature = (geometry, surface, wanted, region = None, mask = None))]
pub(super) fn kernel_surface_clearance<'py>(
    py: Python<'py>,
    geometry: Geometry,
    surface: Geometry,
    wanted: Vec<f32>,
    region: Option<&str>,
    mask: Option<Vec<bool>>,
) -> PyResult<Edit<'py>> {
    let (cleared, report) = py
        .detach(|| surface_ops::surface_clearance(&geometry.0, &surface.0, &wanted, region, mask.as_deref()))
        .map_err(input)?;
    Ok((Part(cleared), to_python(py, &report)?))
}

fn build_colliders<'a>(contacts: &'a [Contact], colliders: &'a Parts) -> Result<Vec<Collider<'a>>, String> {
    contacts
        .iter()
        .map(|rule| {
            let name = rule.part.as_str();
            let mesh = &colliders
                .get(name)
                .ok_or_else(|| {
                    let known: Vec<_> = colliders.keys().map(String::as_str).collect();
                    format!("contact references missing collider {name:?}; given: {known:?}")
                })?
                .0;
            Collider::new(rule, mesh)
        })
        .collect()
}

#[derive(Serialize)]
struct SettleReport {
    max_move_m: f32,
    before: fit::ReviewReport,
    after: fit::ReviewReport,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    warnings: Vec<&'static str>,
}

#[pyfunction]
pub(super) fn kernel_surface_settle<'py>(
    py: Python<'py>,
    geometry: Geometry,
    rest: Geometry,
    solve: &Bound<'py, PyAny>,
    colliders: Parts,
) -> PyResult<Edit<'py>> {
    let solve: Solve = from_python(solve, "solve")?;
    let (settled, report) = py
        .detach(|| {
            let active = build_colliders(&solve.contacts, &colliders)?;
            let before = fit::review_report(&rest.0, &geometry.0, &active)?;
            let mut settled = fit::settle(&rest.0, &geometry.0, &active, &solve)?;
            let max_move_m = settled
                .positions
                .iter()
                .zip(geometry.0.positions.iter())
                .map(|(&a, &b)| Vec3::from(a).distance(Vec3::from(b)))
                .fold(0.0_f32, f32::max);
            if max_move_m > 0.0 {
                settled.normals = Some(
                    kata_lib::panels::sheet_normals(&settled.positions, &settled.indices)
                        .0
                        .into(),
                );
            }
            let after = fit::review_report(&rest.0, &settled, &active)?;
            let warnings = if after.unresolved {
                vec!["inspect after for residual crossings, gaps or unknown samples"]
            } else {
                Vec::new()
            };
            Ok::<_, String>((
                settled,
                SettleReport {
                    max_move_m,
                    before,
                    after,
                    warnings,
                },
            ))
        })
        .map_err(input)?;
    Ok((Part(settled), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_surface_contact_review<'py>(
    py: Python<'py>,
    geometry: Geometry,
    rest: Geometry,
    contacts: &Bound<'py, PyAny>,
    colliders: Parts,
) -> PyResult<Bound<'py, PyAny>> {
    let contacts: Vec<Contact> = from_python(contacts, "contacts")?;
    let report = py
        .detach(|| {
            let active = build_colliders(&contacts, &colliders)?;
            fit::review_report(&rest.0, &geometry.0, &active)
        })
        .map_err(input)?;
    to_python(py, &report)
}

#[pyfunction(signature = (surface, constraints, *, parting_edges = None, point_regions = None, triangle_regions = None, level = "vertex"))]
pub(super) fn kernel_vector_heat_field<'py>(
    py: Python<'py>,
    surface: Geometry,
    constraints: &Bound<'py, PyAny>,
    parting_edges: Option<&Bound<'py, PyAny>>,
    point_regions: Option<Vec<i32>>,
    triangle_regions: Option<Vec<i32>>,
    level: &str,
) -> PyResult<Bound<'py, PyAny>> {
    let constraints: Vec<([f64; 3], [f64; 3])> = from_python(constraints, "constraints")?;
    let parting_edges: Option<Vec<[u64; 2]>> = from_python_opt(parting_edges, "parting_edges")?;
    if point_regions.is_some() && triangle_regions.is_some() {
        return Err(input("provide at most one of point_regions and triangle_regions"));
    }
    if !matches!(level, "vertex" | "corner") {
        return Err(input(format!("level must be 'vertex' or 'corner', got {level:?}")));
    }
    let solved = py
        .detach(|| {
            let regions = match (point_regions.as_deref(), triangle_regions.as_deref()) {
                (Some(p), None) => Some(surface_curves::HeatRegionLabels::Point(p)),
                (None, Some(t)) => Some(surface_curves::HeatRegionLabels::Triangle(t)),
                _ => None,
            };
            surface_curves::vector_heat_field_solved(&surface.0, &constraints, parting_edges.as_deref(), regions)
        })
        .map_err(input)?;
    if level == "corner" {
        let n_tris = solved.corner_field.len();
        let mut flat = Vec::with_capacity(n_tris * 9);
        for tri in solved.corner_field {
            for corner in tri {
                flat.extend_from_slice(&corner);
            }
        }
        return super::owned(py, &flat, &[n_tris, 3, 3]);
    }
    vectors(py, &solved.point_field)
}

#[pyfunction]
pub(super) fn kernel_surface_scatter_points<'py>(
    py: Python<'py>,
    surface: Geometry,
    spec: &Bound<'py, PyAny>,
) -> PyResult<Edit<'py>> {
    let spec: kata_lib::scatter::ScatterSpec = from_python(spec, "spec")?;
    let (mesh, report) = py
        .detach(|| kata_lib::scatter::scatter_points(&surface.0, &spec))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction]
pub(super) fn kernel_surface_curvature(
    py: Python<'_>,
    surface: Geometry,
) -> PyResult<(Bound<'_, PyAny>, Bound<'_, PyAny>, Bound<'_, PyAny>)> {
    let result = py
        .detach(|| surface_ops::surface_curvature(&surface.0))
        .map_err(input)?;
    let n = result.mean_curvature.len();
    let mean = super::owned(py, &result.mean_curvature, &[n])?;
    let gaussian = super::owned(py, &result.gaussian_curvature, &[n])?;
    let report = to_python(py, &result.report)?;
    Ok((mean, gaussian, report))
}

#[pyfunction]
pub(super) fn kernel_heat_distance<'py>(
    py: Python<'py>,
    surface: Geometry,
    seeds: &Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let seeds: Vec<[f64; 3]> = from_python(seeds, "seeds")?;
    let dists = py
        .detach(|| surface_curves::heat_distance(&surface.0, &seeds))
        .map_err(input)?;
    super::owned(py, &dists, &[dists.len()])
}

#[pyfunction]
pub(super) fn kernel_tufted_fiedler(py: Python<'_>, surface: Geometry) -> PyResult<Bound<'_, PyAny>> {
    let values = py
        .detach(|| surface_curves::tufted_fiedler(&surface.0))
        .map_err(input)?;
    super::owned(py, &values, &[values.len()])
}

#[pyfunction]
pub(super) fn kernel_marching_isolines(
    py: Python<'_>,
    surface: Geometry,
    values: Vec<f64>,
    isovalues: Vec<f64>,
) -> PyResult<Vec<Vec<[f64; 3]>>> {
    py.detach(|| surface_curves::marching_isolines(&surface.0, &values, &isovalues))
        .map_err(input)
}

#[pyfunction]
pub(super) fn kernel_stripe_polylines(
    py: Python<'_>,
    surface: Geometry,
    tangent_field: &Bound<'_, PyAny>,
    frequency: f64,
) -> PyResult<Vec<Vec<[f64; 3]>>> {
    let tangent_field: Vec<[f64; 3]> = from_python(tangent_field, "tangent_field")?;
    py.detach(|| surface_curves::stripe_polylines(&surface.0, &tangent_field, frequency))
        .map_err(input)
}

#[pyfunction(signature = (surface, spec, obstacles = None))]
pub(super) fn kernel_surface_trace_guides<'py>(
    py: Python<'py>,
    surface: Geometry,
    spec: &Bound<'py, PyAny>,
    obstacles: Option<Vec<Geometry>>,
) -> PyResult<Edit<'py>> {
    let spec: TraceGuidesSpec = from_python(spec, "spec")?;
    let obs_owned = obstacles.unwrap_or_default();
    let (mesh, report) = py
        .detach(|| {
            let obs_refs: Vec<&Mesh> = obs_owned.iter().map(|g| &g.0).collect();
            surface_curves::trace_surface_guides(&surface.0, &spec, &obs_refs)
        })
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (surface, spec, *, body = None))]
pub(super) fn kernel_surface_grid_curves<'py>(
    py: Python<'py>,
    surface: Geometry,
    spec: &Bound<'py, PyAny>,
    body: Option<Geometry>,
) -> PyResult<Edit<'py>> {
    let spec: GridCurvesSpec = from_python(spec, "spec")?;
    let (mesh, report) = py
        .detach(|| surface_curves::surface_grid_curves(&surface.0, &spec, body.as_ref().map(|body| &body.0)))
        .map_err(input)?;
    Ok((Part(mesh), to_python(py, &report)?))
}

#[pyfunction(signature = (mesh, spec, surface = None))]
pub(super) fn kernel_extract_strands<'py>(
    py: Python<'py>,
    mesh: Geometry,
    spec: &Bound<'py, PyAny>,
    surface: Option<Geometry>,
) -> PyResult<(Part, Part, Bound<'py, PyAny>)> {
    let spec: ExtractStrandsSpec = from_python(spec, "spec")?;
    let output = py
        .detach(|| extract::extract_strands(&mesh.0, surface.as_ref().map(|g| &g.0), &spec))
        .map_err(input)?;
    Ok((
        Part(output.curves),
        Part(output.fallback_shell),
        to_python(py, &output.report)?,
    ))
}
