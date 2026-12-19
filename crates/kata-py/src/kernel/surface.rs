use super::{Geometry, Part, Parts, from_python, from_python_opt, input, to_python};
use glam::{DVec3, Vec3};
use kata_garment::{
    PanelSpec,
    fit::{self, Collider, Contact, Solve},
};
use kata_kernel::resample::{Placement, Stencil, resample};
use kata_lib::{
    loft::{self, Axis, Grid},
    section::section,
    subd::{
        self,
        curve::{self, Curve},
        offset,
        patch::{Patch, identify},
        relief::{self, Ridge, RidgeSpec},
    },
};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use pyo3::prelude::*;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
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
    let (mesh, layout) = kata_garment::build_panels(body.as_ref().map(|g| &g.0), &names, &spec).map_err(input)?;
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
    let front = &geometry.0;
    subd::validate_cage(front).map_err(input)?;
    let (mut back, offsets) = offset::displaced(front, distance_m, scale).map_err(input)?;
    back.normals = Some(kata_lib::mesh::vertex_normals(&back.positions, &back.indices));
    subd::validate_cage(&back).map_err(input)?;
    let report = offset::offset_report(front, &back, &offsets, &back).map_err(input)?;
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
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err(input("shell thickness_m must be finite and positive"));
    }
    let front = &geometry.0;
    for label in ["front", "lining", "rim"] {
        if front.regions.contains_key(label) || front.attributes.contains_key(&format!("region/{label}")) {
            return Err(input(format!("shell needs a free region named {label}")));
        }
    }
    subd::validate_cage(front).map_err(input)?;
    let rim: Option<Vec<[u64; 2]>> = from_python_opt(rim, "rim")?;
    let (back, offsets) = offset::displaced(front, -thickness_m, scale).map_err(input)?;
    if offsets.iter().any(|&d| d >= 0.0) {
        return Err(input("shell thickness must be positive at every point"));
    }
    let plan = offset::shell_plan(front, &back, rim).map_err(input)?;
    let front_tris = plan.front_triangles;
    let front_polys = plan.front_polygons;
    let n = plan.front_vertices;
    let stencil = Stencil {
        step: u64::from_le_bytes(*b"shell_in"),
        rows: (0..n).chain(0..n).map(|i| vec![(i, 1.0)]).collect(),
        indices: plan.indices.into(),
        parents: plan.parents,
        placement: Some(Placement {
            point_ids: plan.point_ids.into(),
            positions: plan.positions.into(),
        }),
        polygon_sizes: Some(plan.polygon_sizes.into()),
        ..Stencil::default()
    };
    let sampled = resample(front, &stencil).map_err(input)?;
    let mut mesh = sampled.mesh;
    mesh.face_ids = Some(plan.face_ids.into());
    mesh.normals = Some(kata_lib::mesh::vertex_normals(&mesh.positions, &mesh.indices));
    let total_polys = mesh.polygon_count();
    let total_tris = mesh.indices.len();
    for (label, poly_begin, poly_end, tri_begin, tri_end) in [
        ("front", 0, front_polys, 0, front_tris),
        ("lining", front_polys, 2 * front_polys, front_tris, 2 * front_tris),
        ("rim", 2 * front_polys, total_polys, 2 * front_tris, total_tris),
    ] {
        let mut mask = vec![0_i32; total_polys];
        mask[poly_begin..poly_end].fill(1);
        mesh.attributes.insert(
            format!("region/{label}"),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(mask.into()),
                edges: None,
            },
        );
        mesh.regions.insert(
            label.into(),
            kata_lib::panels::face_range(tri_begin, tri_end).map_err(input)?,
        );
    }
    subd::validate_cage(&mesh).map_err(input)?;
    let mut report = offset::offset_report(front, &back, &offsets, &mesh).map_err(input)?;
    report["omitted_attributes"] = json!(sampled.dropped);
    report["limit"] = offset::limit_thickness(&mesh).map_err(input)?;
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
    let mesh = &geometry.0;
    let shifts = kata_lib::project::clearance_shifts(&mesh.positions, &surface.0, &wanted, region, mask.as_deref())
        .map_err(input)?;
    let Some(cleared) = kata_kernel::field::displace_mesh(mesh, &|vertex, _| shifts[vertex]) else {
        let report = json!({"moved": 0, "max_m": 0.0, "worst": Value::Null});
        return Ok((Part(geometry.0), to_python(py, &report)?));
    };
    let keys = mesh.point_keys();
    let mut moved_by_id = BTreeMap::<u64, f64>::new();
    for (i, (&old, &new)) in mesh.positions.iter().zip(cleared.positions.iter()).enumerate() {
        if old.iter().zip(new).any(|(a, b)| a.to_bits() != b.to_bits()) {
            let dist = DVec3::from(new.map(f64::from)).distance(DVec3::from(old.map(f64::from)));
            moved_by_id
                .entry(keys[i])
                .and_modify(|best| *best = best.max(dist))
                .or_insert(dist);
        }
    }
    let moved = moved_by_id.len();
    let worst = moved_by_id
        .iter()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map(|(&point_id, &move_m)| json!({"point_id": point_id, "move_m": move_m}));
    let max_m = moved_by_id.values().copied().fold(0.0_f64, f64::max);
    let report = json!({"moved": moved, "max_m": max_m, "worst": worst});
    Ok((Part(cleared), to_python(py, &report)?))
}

fn build_colliders<'a>(contacts: &'a [Contact], colliders: &'a Parts) -> PyResult<Vec<Collider<'a>>> {
    contacts
        .iter()
        .map(|rule| {
            let name = rule.part.as_str();
            let mesh = &colliders
                .get(name)
                .ok_or_else(|| {
                    let known: Vec<_> = colliders.keys().map(String::as_str).collect();
                    input(format!(
                        "contact references missing collider {name:?}; given: {known:?}"
                    ))
                })?
                .0;
            Collider::new(rule, mesh).map_err(input)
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
    let active = build_colliders(&solve.contacts, &colliders)?;
    let before = fit::review_report(&rest.0, &geometry.0, &active).map_err(input)?;
    let mut settled = fit::settle(&rest.0, &geometry.0, &active, &solve).map_err(input)?;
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
    let after = fit::review_report(&rest.0, &settled, &active).map_err(input)?;
    let warnings = if after.unresolved {
        vec!["inspect after for residual crossings, gaps or unknown samples"]
    } else {
        Vec::new()
    };
    let report = SettleReport {
        max_move_m,
        before,
        after,
        warnings,
    };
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
    let active = build_colliders(&contacts, &colliders)?;
    let report = fit::review_report(&rest.0, &geometry.0, &active).map_err(input)?;
    to_python(py, &report)
}
