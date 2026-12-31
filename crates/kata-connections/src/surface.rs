//! Surface evaluation, normal offset, manifold shell thickening, and single-surface clearance orchestration.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_kernel::field::{Centres, displace_mesh};
use kata_kernel::resample::{Placement, Stencil, resample, resample_shell};
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::panels::face_range;
use kata_lib::project::clearance_shifts;
use kata_lib::subd::{self, offset};
use kata_model::{Attribute, Carry, Level, Mesh, Values, bare_name, insert_column, smooth_vertex_normals};
use serde_json::{Value, json};

fn filter_omitted(mesh: &Mesh, dropped: Vec<String>) -> Vec<String> {
    let has_edge_index = mesh
        .column(Level::Edge, "point")
        .is_some_and(|attr| attr.carry == Carry::Topology);
    let has_edge_data = mesh
        .attributes
        .iter()
        .any(|(key, attr)| attr.level == Level::Edge && bare_name(key, attr.level) != "point");
    if !has_edge_index || !has_edge_data {
        return dropped;
    }
    let mut removed = false;
    dropped
        .into_iter()
        .filter(|entry| {
            if !removed && entry == "attributes.point (Topology)" {
                removed = true;
                false
            } else {
                true
            }
        })
        .collect()
}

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
    for name in [subd::LEVEL_KEY, subd::crease::EDGE_KEY] {
        view.attributes.remove(name);
    }
    view.normals = Some(smooth_vertex_normals(&view));

    let mut info = if derivatives {
        eval.basis.derivatives(mesh)
    } else {
        json!({})
    };
    info["level"] = json!(level);
    info["omitted_attributes"] = json!(filter_omitted(mesh, sampled.dropped));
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
        if front.regions.contains_key(label) || front.column(Level::Face, &format!("region/{label}")).is_some() {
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
    let rim_end = stencil.indices.len();
    let sampled = resample_shell(front, stencil, rim_end, vertex_normals)?;
    let mut mesh = sampled.mesh;
    mesh.face_ids = Some(plan.face_ids.into());
    let total_polys = mesh.polygon_count();
    let total_tris = mesh.indices.len();
    for (label, poly_begin, poly_end, tri_begin, tri_end) in [
        ("front", 0, front_polys, 0, front_tris),
        ("lining", front_polys, 2 * front_polys, front_tris, 2 * front_tris),
        ("rim", 2 * front_polys, total_polys, 2 * front_tris, total_tris),
    ] {
        let mut mask = vec![0_i32; total_polys];
        mask[poly_begin..poly_end].fill(1);
        insert_column(
            &mut mesh.attributes,
            &format!("region/{label}"),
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
    report["omitted_attributes"] = json!(filter_omitted(front, sampled.dropped));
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
    let Some(cleared) = displace_mesh(mesh, Centres::Stay, &|vertex, _| shifts[vertex]) else {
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

/// Per-point discrete curvature arrays and raw summary statistics for a surface mesh.
#[derive(Clone, Debug)]
pub struct SurfaceCurvature {
    pub mean_curvature: Vec<f32>,
    pub gaussian_curvature: Vec<f32>,
    pub report: Value,
}

fn push_welded_polygon(
    raw: impl IntoIterator<Item = u32>,
    twins: &[u32],
    out: &mut Vec<Vec<usize>>,
) -> Result<(), String> {
    let mut corners: Vec<usize> = Vec::new();
    for v in raw {
        let &twin = twins.get(v as usize).ok_or_else(|| {
            format!(
                "surface curvature face references vertex {v}; valid range is 0..{}",
                twins.len()
            )
        })?;
        let canon = twin as usize;
        if corners.last().copied() != Some(canon) {
            corners.push(canon);
        }
    }
    if corners.len() > 1 && corners.first() == corners.last() {
        corners.pop();
    }
    if corners.len() < 3 {
        return Ok(());
    }
    let has_duplicate = (0..corners.len()).any(|i| corners[(i + 1)..].contains(&corners[i]));
    if !has_duplicate {
        out.push(corners);
        return Ok(());
    }
    // Pinched polygon after seam welding: split into its valid non-degenerate fan triangles.
    let anchor = corners[0];
    for pair in corners[1..].windows(2) {
        let [b, c] = [pair[0], pair[1]];
        if anchor != b && b != c && c != anchor {
            out.push(vec![anchor, b, c]);
        }
    }
    Ok(())
}

fn welded_polygons(mesh: &Mesh, twins: &[u32]) -> Result<Vec<Vec<usize>>, String> {
    let Some(sizes) = mesh.polygon_sizes.as_deref() else {
        let mut polys = Vec::with_capacity(mesh.indices.len());
        for &tri in mesh.indices.iter() {
            push_welded_polygon(tri, twins, &mut polys)?;
        }
        return Ok(polys);
    };
    let mut covered = 0_usize;
    for (poly, &size) in sizes.iter().enumerate() {
        if size < 3 {
            return Err(format!("polygon_sizes[{poly}] is {size}; expected >= 3"));
        }
        covered = covered
            .checked_add(size as usize - 2)
            .ok_or_else(|| "polygon_sizes overflows triangle count".to_owned())?;
    }
    if covered != mesh.indices.len() {
        return Err(format!(
            "polygon_sizes covers {covered} triangles; mesh has {}",
            mesh.indices.len()
        ));
    }
    let mut polys = Vec::with_capacity(sizes.len());
    let mut start = 0_usize;
    for &size in sizes {
        let count = size as usize - 2;
        let fan = &mesh.indices[start..start + count];
        start += count;
        let corners = fan
            .first()
            .into_iter()
            .flat_map(|first| first.iter().copied())
            .chain(fan.iter().skip(1).map(|tri| tri[2]));
        push_welded_polygon(corners, twins, &mut polys)?;
    }
    Ok(polys)
}

fn percentile(sorted: &[f64], p: f64) -> f64 {
    if sorted.is_empty() {
        return 0.0;
    }
    if sorted.len() == 1 {
        return sorted[0];
    }
    #[allow(clippy::cast_precision_loss)]
    let pos = (p / 100.0) * (sorted.len() - 1) as f64;
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let lo = (pos.floor() as usize).min(sorted.len() - 1);
    let hi = (lo + 1).min(sorted.len() - 1);
    #[allow(clippy::cast_precision_loss)]
    let frac = pos - lo as f64;
    sorted[hi].mul_add(frac, sorted[lo] * (1.0 - frac))
}

/// Computes per-point discrete signed mean curvature (`1/m`) and Gaussian curvature (`1/m^2`) on a polygon surface.
///
/// Coincident seam vertices are welded before curvature evaluation so UV splits do not create artificial
/// open boundaries, then scattered back to every input point index.
pub fn surface_curvature(mesh: &Mesh) -> Result<SurfaceCurvature, String> {
    if mesh.positions.len() < 3 || mesh.indices.is_empty() {
        return Err("surface curvature requires a mesh with at least 3 points and 1 face".into());
    }
    let twins = position_remap(&mesh.positions);
    let polys = welded_polygons(mesh, &twins)?;
    if polys.is_empty() {
        return Err("surface curvature requires at least one non-degenerate polygon".into());
    }

    let mut canon_to_compact = vec![u32::MAX; mesh.positions.len()];
    let mut compact_positions = Vec::new();
    for poly in &polys {
        for &canon in poly {
            if canon_to_compact[canon] == u32::MAX {
                let idx = u32::try_from(compact_positions.len())
                    .map_err(|_| "surface vertex count exceeds u32".to_owned())?;
                canon_to_compact[canon] = idx;
                let p = mesh.positions[canon];
                compact_positions.push([f64::from(p[0]), f64::from(p[1]), f64::from(p[2])]);
            }
        }
    }

    let mut poly_vertices = Vec::with_capacity(polys.iter().map(Vec::len).sum());
    let mut poly_offsets = Vec::with_capacity(polys.len() + 1);
    poly_offsets.push(0_u32);
    for poly in &polys {
        for &canon in poly {
            poly_vertices.push(canon_to_compact[canon]);
        }
        let end = u32::try_from(poly_vertices.len()).map_err(|_| "surface corner count exceeds u32".to_owned())?;
        poly_offsets.push(end);
    }

    let solved = kata_geodesic::surface_curvature(&compact_positions, &poly_vertices, &poly_offsets)?;

    let n = mesh.positions.len();
    let mut mean_f64 = vec![0.0_f64; n];
    let mut gauss_f64 = vec![0.0_f64; n];
    let mut mean_curvature = vec![0.0_f32; n];
    let mut gaussian_curvature = vec![0.0_f32; n];
    let mut boundary_points = 0_usize;
    let mut non_manifold_points = 0_usize;

    for (i, &twin) in twins.iter().enumerate() {
        let compact = canon_to_compact[twin as usize];
        if compact == u32::MAX {
            continue;
        }
        let idx = compact as usize;
        let h = solved.mean[idx];
        let k = solved.gaussian[idx];
        mean_f64[i] = h;
        gauss_f64[i] = k;
        let max_f32 = f64::from(f32::MAX);
        #[allow(clippy::cast_possible_truncation)]
        {
            mean_curvature[i] = h.clamp(-max_f32, max_f32) as f32;
            gaussian_curvature[i] = k.clamp(-max_f32, max_f32) as f32;
        }
        if solved.is_boundary[idx] {
            boundary_points += 1;
        }
        if solved.is_non_manifold[idx] {
            non_manifold_points += 1;
        }
    }

    mean_f64.sort_by(f64::total_cmp);
    gauss_f64.sort_by(f64::total_cmp);
    let report = json!({
        "mean_min": mean_f64.first().copied().unwrap_or(0.0),
        "mean_max": mean_f64.last().copied().unwrap_or(0.0),
        "mean_p05": percentile(&mean_f64, 5.0),
        "mean_p50": percentile(&mean_f64, 50.0),
        "mean_p95": percentile(&mean_f64, 95.0),
        "gaussian_min": gauss_f64.first().copied().unwrap_or(0.0),
        "gaussian_max": gauss_f64.last().copied().unwrap_or(0.0),
        "boundary_points": boundary_points,
        "non_manifold_points": non_manifold_points,
    });

    Ok(SurfaceCurvature {
        mean_curvature,
        gaussian_curvature,
        report,
    })
}

#[cfg(test)]
mod tests {
    use super::{subd_evaluate, surface_curvature, surface_shell};
    use kata_lib::subd::{self, patch::Patch};
    use kata_model::{Attribute, Carry, Level, Mesh, Values};

    #[test]
    fn rejects_out_of_bounds_face_vertex_index() {
        let mesh = Mesh {
            positions: vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]].into(),
            indices: vec![[0, 1, 99]].into(),
            ..Mesh::default()
        };
        let err = surface_curvature(&mesh).expect_err("out-of-bounds index must return Err");
        assert!(err.contains("99"), "unexpected error: {err}");
    }

    #[test]
    fn corner_sharpness_stays_on_the_same_control_through_repeated_subdivision() -> Result<(), String> {
        let mut cage = subd::cage(&[[0.; 3], [1., 0., 0.], [0., 1., 0.], [1., 1., 0.]], 2, false)?;
        let selected = u64::MAX - 7;
        cage.point_ids = Some([5, selected, 3, 2].into());
        let mut mesh = subd::crease::set_crease(&cage, &[], &[1], 2.5)?;
        for _ in 0..2 {
            mesh = subd_evaluate(&mesh, 1, false)?.0;
            let attr = &mesh.attributes[subd::crease::CORNER_KEY];
            assert_eq!(attr.carry, Carry::KeepId);
            let ids = mesh.point_keys();
            assert!(ids.contains(&selected));
            let expected: Vec<_> = ids.iter().map(|&id| if id == selected { 2.5 } else { 0. }).collect();
            assert_eq!(attr.as_floats(), Some(expected.as_slice()));
        }
        Ok(())
    }

    #[test]
    fn subd_evaluate_preserves_edge_regions_across_splits() {
        let patch: Patch = serde_json::from_value(serde_json::json!({
            "kind": "loft",
            "curves": {
                "bot": {"order": ["a", "b"], "controls": {"a": [0.0, 0.0, 0.0], "b": [1.0, 0.0, 0.0]}, "linear": true},
                "top": {"order": ["a", "b"], "controls": {"a": [0.0, 1.0, 0.0], "b": [1.0, 1.0, 0.0]}, "linear": true},
                "mid": {"order": ["a", "b"], "controls": {"a": [0.5, 0.0, 0.0], "b": [0.5, 1.0, 0.0]}, "linear": true},
            },
            "sections": {"bot": 0.0, "top": 1.0},
            "guides": {"mid": 0.5},
            "columns": [0.0, 0.5, 1.0],
            "rows": [0.0, 0.5, 1.0],
            "ruled": true,
        }))
        .expect("patch json");
        let (cage, _) = patch.build().expect("loft build");
        for level in [1_u32, 2_u32] {
            let (view, info) = subd_evaluate(&cage, level, false).expect("subd_evaluate");
            assert_eq!(info["omitted_attributes"], serde_json::json!([]));
            let expected_edges = 2_usize * (1_usize << level);
            for name in ["bot", "top", "mid"] {
                let attr = view
                    .column(Level::Edge, &format!("region/{name}"))
                    .unwrap_or_else(|| panic!("missing refined edge region/{name} at level {level}"));
                let edges = attr.edges.as_ref().expect("refined edges");
                assert_eq!(edges.len(), expected_edges);
                let Values::I32(vals) = &attr.values else {
                    panic!("edge region values must be i32");
                };
                assert!(vals.iter().all(|&v| v == 1));
            }
        }
    }

    #[test]
    fn surface_shell_preserves_edge_regions_named_front_or_rim() {
        let loft_patch: Patch = serde_json::from_value(serde_json::json!({
            "kind": "loft",
            "curves": {
                "front": {"order": ["a", "b"], "controls": {"a": [0.0, 0.0, 0.0], "b": [1.0, 0.0, 0.0]}, "linear": true},
                "rim": {"order": ["a", "b"], "controls": {"a": [0.0, 1.0, 0.0], "b": [1.0, 1.0, 0.0]}, "linear": true},
            },
            "sections": {"front": 0.0, "rim": 1.0},
            "columns": [0.0, 0.5, 1.0],
            "rows": [0.0, 0.5, 1.0],
            "ruled": true,
        }))
        .expect("loft json");
        let (cage, _) = loft_patch.build().expect("loft build");
        assert!(cage.column(Level::Edge, "region/front").is_some());
        assert!(cage.column(Level::Edge, "region/rim").is_some());

        let (shell, report) = surface_shell(&cage, 0.05, None, None).expect("shell with edge region/front and rim");
        assert_eq!(report["omitted_attributes"], serde_json::json!([]));
        for label in ["front", "lining", "rim"] {
            assert!(
                shell.column(Level::Face, &format!("region/{label}")).is_some(),
                "missing face region/{label}"
            );
        }
        for edge_label in ["front", "rim"] {
            let edge_attr = shell
                .column(Level::Edge, &format!("region/{edge_label}"))
                .unwrap_or_else(|| panic!("shell overwrote edge region/{edge_label}"));
            assert!(
                !edge_attr.edges.as_ref().expect("edges").is_empty(),
                "empty edge region/{edge_label}"
            );
        }
    }

    #[test]
    fn shell_rim_charts_use_arc_length_and_displaced_thickness() {
        let cage = Mesh {
            positions: [[0., 0., 0.], [2., 0., 0.], [2., 1., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2], [0, 2, 3]].into(),
            point_ids: Some([0, 1, 2, 3].into()),
            polygon_sizes: Some([4].into()),
            uvs: Some([[0., 1.], [1., 1.], [1., 0.], [0., 0.]].into()),
            attributes: [(
                "depth".into(),
                Attribute {
                    level: Level::Point,
                    carry: Carry::Linear,
                    width: 1,
                    values: Values::F32([1., 2., 1., 1.].into()),
                    edges: None,
                },
            )]
            .into(),
            ..Mesh::default()
        };
        let (shell, _) = surface_shell(&cage, 0.125, Some("depth"), Some(vec![[0, 1]])).expect("partial rim");
        let uv = shell.uvs.as_ref().expect("UV0");
        let rim = shell.polygons().pop().expect("quad");
        let [a, b, c, d] = <[u32; 4]>::try_from(rim.corners)
            .expect("rim corners")
            .map(|p| uv[p as usize]);
        assert!((b[0] - a[0] - 2.).abs() < f32::EPSILON);
        assert!((b[1] - c[1] - 0.125).abs() < f32::EPSILON);
        assert!((a[1] - d[1] - 0.25).abs() < f32::EPSILON);
        assert!(shell.column(Level::Corner, "uv1").is_some());
    }

    #[test]
    fn subd_evaluate_emits_polygon_native_smooth_normals() {
        let pts = vec![
            [-1.0_f32, -1.0, -1.0],
            [1.0, -1.0, -1.0],
            [1.0, 1.0, -1.0],
            [-1.0, 1.0, -1.0],
            [-1.0, -1.0, 1.0],
            [1.0, -1.0, 1.0],
            [1.0, 1.0, 1.0],
            [-1.0, 1.0, 1.0],
        ];
        let quads: [[u32; 4]; 6] = [
            [0, 3, 2, 1],
            [4, 5, 6, 7],
            [0, 1, 5, 4],
            [2, 3, 7, 6],
            [1, 2, 6, 5],
            [3, 0, 4, 7],
        ];
        let tris: Vec<[u32; 3]> = quads.iter().flat_map(|&[a, b, c, d]| [[a, b, c], [a, c, d]]).collect();
        let cage = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            polygon_sizes: Some(vec![4; 6].into()),
            ..Mesh::default()
        };
        let (view, _) = subd_evaluate(&cage, 2, false).expect("subd_evaluate");
        let normals = view.normals.as_ref().expect("normals");
        let expected = kata_model::smooth_vertex_normals(&view);
        assert_eq!(normals.len(), expected.len());
        for (a, b) in normals.iter().zip(expected.iter()) {
            let dot = glam::Vec3::from(*a).dot(glam::Vec3::from(*b));
            assert!(dot > 0.999_999, "normal mismatch: {a:?} vs {b:?}");
        }
    }
}
