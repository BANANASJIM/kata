//! Surface evaluation, normal offset, manifold shell thickening, and single-surface clearance orchestration.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_kernel::field::displace_mesh;
use kata_kernel::resample::{Placement, Stencil, resample};
use kata_lib::mesh::vertex_normals;
use kata_lib::panels::face_range;
use kata_lib::project::clearance_shifts;
use kata_lib::subd::{self, offset};
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde_json::{Value, json};

/// Evaluates a Catmull-Clark subdivision cage at `level` and resamples all attributes onto the limit mesh.
pub fn subd_evaluate(mesh: &Mesh, level: u32, derivatives: bool) -> Result<(Mesh, Value), String> {
    let eval = subd::evaluate(mesh, level)?;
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
    let sampled = resample(mesh, &stencil)?;
    let mut view = sampled.mesh;
    // Round the f64 limit evaluation only once, exactly as in the fit audit.
    view.positions = eval.positions;
    for name in [subd::LEVEL_KEY, subd::crease::EDGE_KEY, subd::crease::CORNER_KEY] {
        view.attributes.remove(name);
    }
    view.normals = Some(vertex_normals(&view.positions, &view.indices));

    let mut info = eval.basis.point_info(mesh, derivatives);
    info["omitted_attributes"] = json!(sampled.dropped);
    Ok((view, info))
}

/// Offsets a subdivision cage along welded area normals by `distance_m` (optionally modulated by scalar attribute `scale`).
pub fn surface_offset(front: &Mesh, distance_m: f64, scale: Option<&str>) -> Result<(Mesh, Value), String> {
    subd::validate_cage(front)?;
    let (mut back, offsets) = offset::displaced(front, distance_m, scale)?;
    back.normals = Some(vertex_normals(&back.positions, &back.indices));
    subd::validate_cage(&back)?;
    let report = offset::offset_report(front, &back, &offsets, &back)?;
    Ok((back, report))
}

/// Thickens an open or closed subdivision cage inward by `thickness_m` into a manifold shell with `front`/`lining`/`rim` regions.
pub fn surface_shell(
    front: &Mesh,
    thickness_m: f64,
    scale: Option<&str>,
    rim: Option<Vec<[u64; 2]>>,
) -> Result<(Mesh, Value), String> {
    if !thickness_m.is_finite() || thickness_m <= 0.0 {
        return Err("shell thickness_m must be finite and positive".into());
    }
    for label in ["front", "lining", "rim"] {
        if front.regions.contains_key(label) || front.attributes.contains_key(&format!("region/{label}")) {
            return Err(format!("shell needs a free region named {label}"));
        }
    }
    subd::validate_cage(front)?;
    let (back, offsets) = offset::displaced(front, -thickness_m, scale)?;
    if offsets.iter().any(|&d| d >= 0.0) {
        return Err("shell thickness must be positive at every point".into());
    }
    let plan = offset::shell_plan(front, &back, rim)?;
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
    let sampled = resample(front, &stencil)?;
    let mut mesh = sampled.mesh;
    mesh.face_ids = Some(plan.face_ids.into());
    mesh.normals = Some(vertex_normals(&mesh.positions, &mesh.indices));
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
        mesh.regions.insert(label.into(), face_range(tri_begin, tri_end)?);
    }
    subd::validate_cage(&mesh)?;
    let mut report = offset::offset_report(front, &back, &offsets, &mesh)?;
    report["omitted_attributes"] = json!(sampled.dropped);
    report["limit"] = offset::limit_thickness(&mesh)?;
    Ok((mesh, report))
}

/// Pushes active vertices of `mesh` outward to maintain `wanted` clearance from `surface` (or its `region`).
pub fn surface_clearance(
    mesh: &Mesh,
    surface: &Mesh,
    wanted: &[f32],
    region: Option<&str>,
    mask: Option<&[bool]>,
) -> Result<(Mesh, Value), String> {
    let shifts = clearance_shifts(&mesh.positions, surface, wanted, region, mask)?;
    let Some(cleared) = displace_mesh(mesh, &|vertex, _| shifts[vertex]) else {
        return Ok((mesh.clone(), json!({"moved": 0, "max_m": 0.0, "worst": Value::Null})));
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
    Ok((cleared, json!({"moved": moved, "max_m": max_m, "worst": worst})))
}
