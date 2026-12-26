//! Modular basemodel open-loop cuff contract inspection (pure measurements, no pass/fail gates).
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3};
use kata_model::Mesh;
use serde_json::{Value, json};

use crate::Error;

struct LoopData {
    vertices: Vec<usize>,
    point_ids: Vec<u64>,
    closed: bool,
    centroid: DVec3,
    normal: DVec3,
    planarity_max_m: f64,
    planarity_rms_m: f64,
    perimeter_m: f64,
    radius_mean_m: f64,
    radius_min_m: f64,
    radius_max_m: f64,
    edge_min_m: f64,
    edge_max_m: f64,
    edge_mean_m: f64,
    edge_std_m: f64,
    midline_symmetry_error_m: Option<f64>,
    adjacent_pole_count: usize,
    adjacent_quad_fraction: f64,
}

fn flip_axis(p: DVec3, axis: usize) -> DVec3 {
    let mut arr = p.to_array();
    arr[axis] = -arr[axis];
    DVec3::from_array(arr)
}

fn symmetric_3x3_min_eigenvector(cov: DMat3) -> Option<DVec3> {
    let mut mat = [
        [cov.x_axis.x, cov.y_axis.x, cov.z_axis.x],
        [cov.x_axis.y, cov.y_axis.y, cov.z_axis.y],
        [cov.x_axis.z, cov.y_axis.z, cov.z_axis.z],
    ];
    let scale = mat[0][0].abs().max(mat[1][1].abs()).max(mat[2][2].abs());
    if !scale.is_finite() || scale <= 1e-24 {
        return None;
    }
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let diag_scale = mat[0][0].abs().max(mat[1][1].abs()).max(mat[2][2].abs()).max(1e-30);
        let pairs = [(0, 1), (0, 2), (1, 2)];
        let (row_p, col_q) = pairs
            .into_iter()
            .max_by(|&(i1, j1), &(i2, j2)| mat[i1][j1].abs().total_cmp(&mat[i2][j2].abs()))
            .expect("three pairs");
        let off = mat[row_p][col_q];
        if off.abs() <= 1e-15 * diag_scale {
            break;
        }
        let tau = (mat[col_q][col_q] - mat[row_p][row_p]) / (2.0 * off);
        let tan_a = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let cos_a = 1.0 / tan_a.hypot(1.0);
        let sin_a = tan_a * cos_a;
        let app = mat[row_p][row_p];
        let aqq = mat[col_q][col_q];
        mat[row_p][row_p] = tan_a.mul_add(-off, app);
        mat[col_q][col_q] = tan_a.mul_add(off, aqq);
        mat[row_p][col_q] = 0.0;
        mat[col_q][row_p] = 0.0;
        let rem = 3 - row_p - col_q;
        let arp = mat[rem][row_p];
        let arq = mat[rem][col_q];
        mat[rem][row_p] = cos_a.mul_add(arp, -sin_a * arq);
        mat[row_p][rem] = mat[rem][row_p];
        mat[rem][col_q] = sin_a.mul_add(arp, cos_a * arq);
        mat[col_q][rem] = mat[rem][col_q];
        for row in &mut vecs {
            let vp = row[row_p];
            let vq = row[col_q];
            row[row_p] = cos_a.mul_add(vp, -sin_a * vq);
            row[col_q] = sin_a.mul_add(vp, cos_a * vq);
        }
    }
    let min_col = (0..3)
        .min_by(|&a, &b| mat[a][a].total_cmp(&mat[b][b]))
        .expect("three eigenvalues");
    DVec3::new(vecs[0][min_col], vecs[1][min_col], vecs[2][min_col]).try_normalize()
}

fn best_fit_plane_normal(points: &[DVec3], centroid: DVec3) -> DVec3 {
    if points.len() < 3 {
        return DVec3::Y;
    }
    let mut cov = DMat3::ZERO;
    for &p in points {
        let d = p - centroid;
        cov += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
    }
    // Newell normal provides consistent winding sign for orienting the exact smallest-eigenvalue normal.
    let mut newell = DVec3::ZERO;
    for k in 0..points.len() {
        let a = points[k] - centroid;
        let b = points[(k + 1) % points.len()] - centroid;
        newell += a.cross(b);
    }
    let seed = newell.try_normalize().unwrap_or(DVec3::Y);
    let mut normal = symmetric_3x3_min_eigenvector(cov).unwrap_or(seed);
    if normal.dot(seed) < 0.0 {
        normal = -normal;
    }
    normal
}

fn mirror_error(a: &[DVec3], b: &[DVec3], axis: usize) -> (f64, f64) {
    let mut worst = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for (src, dst) in [(a, b), (b, a)] {
        for &p in src {
            let q = flip_axis(p, axis);
            let d = dst.iter().map(|&r| q.distance(r)).fold(f64::INFINITY, f64::min);
            if d.is_finite() {
                worst = worst.max(d);
                sum += d;
                count += 1;
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    (worst, mean)
}

fn nearest_error(a: &[DVec3], b: &[DVec3]) -> (f64, f64) {
    let mut worst = 0.0_f64;
    let mut sum = 0.0_f64;
    let mut count = 0_usize;
    for (src, dst) in [(a, b), (b, a)] {
        for &p in src {
            let d = dst.iter().map(|&r| p.distance(r)).fold(f64::INFINITY, f64::min);
            if d.is_finite() {
                worst = worst.max(d);
                sum += d;
                count += 1;
            }
        }
    }
    #[allow(clippy::cast_precision_loss)]
    let mean = if count > 0 { sum / count as f64 } else { 0.0 };
    (worst, mean)
}

const fn canonical_edge(a: usize, b: usize) -> (usize, usize) {
    if a < b { (a, b) } else { (b, a) }
}

struct MeshAdjacency {
    remap: Vec<usize>,
    open_edges: BTreeSet<(usize, usize)>,
    vertex_neighbors: Vec<BTreeSet<usize>>,
    vertex_faces: Vec<Vec<usize>>,
    face_sizes: Vec<usize>,
}

impl MeshAdjacency {
    fn new(mesh: &Mesh) -> Self {
        let remap: Vec<usize> = kata_lib::mesh::position_remap(&mesh.positions)
            .into_iter()
            .map(|r| r as usize)
            .collect();
        let n = mesh.positions.len();
        let mut edge_counts: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut vertex_neighbors = vec![BTreeSet::new(); n];
        let mut vertex_faces = vec![Vec::new(); n];
        let polygons = mesh.polygons();
        let mut face_sizes = Vec::with_capacity(polygons.len());
        for (fi, poly) in polygons.iter().enumerate() {
            let corners: Vec<usize> = poly.corners.iter().map(|&v| remap[v as usize]).collect();
            let k = corners.len();
            face_sizes.push(k);
            for idx in 0..k {
                let a = corners[idx];
                let b = corners[(idx + 1) % k];
                if a != b {
                    *edge_counts.entry(canonical_edge(a, b)).or_insert(0) += 1;
                    vertex_neighbors[a].insert(b);
                    vertex_neighbors[b].insert(a);
                }
                vertex_faces[a].push(fi);
            }
        }
        let open_edges: BTreeSet<_> = edge_counts
            .into_iter()
            .filter_map(|(e, count)| (count == 1).then_some(e))
            .collect();
        Self {
            remap,
            open_edges,
            vertex_neighbors,
            vertex_faces,
            face_sizes,
        }
    }
}

fn adjacent_topology(adj: &MeshAdjacency, vertices: &[usize]) -> (usize, f64) {
    let mut incident_faces = BTreeSet::new();
    let mut cuff_set = BTreeSet::new();
    for &v in vertices {
        let rv = adj.remap[v];
        cuff_set.insert(rv);
        for &fi in &adj.vertex_faces[rv] {
            incident_faces.insert(fi);
        }
    }
    let quad_faces = incident_faces.iter().filter(|&&fi| adj.face_sizes[fi] == 4).count();
    #[allow(clippy::cast_precision_loss)]
    let adjacent_quad_fraction = if incident_faces.is_empty() {
        0.0
    } else {
        quad_faces as f64 / incident_faces.len() as f64
    };
    let mut ring_neighbors = BTreeSet::new();
    for &rv in &cuff_set {
        for &nb in &adj.vertex_neighbors[rv] {
            if !cuff_set.contains(&nb) {
                ring_neighbors.insert(nb);
            }
        }
    }
    let boundary_verts: BTreeSet<usize> = adj
        .open_edges
        .iter()
        .flat_map(|&edge| <[usize; 2]>::from(edge))
        .collect();
    let adjacent_pole_count = ring_neighbors
        .into_iter()
        .filter(|v| !boundary_verts.contains(v) && adj.vertex_neighbors[*v].len() != 4)
        .count();
    (adjacent_pole_count, adjacent_quad_fraction)
}

fn measure_loop(
    mesh: &Mesh,
    adj: &MeshAdjacency,
    vertices: &[usize],
    closed: bool,
    symmetry_axis: usize,
) -> Result<LoopData, Error> {
    if vertices.len() < 2 {
        return Err(Error("cuff loop needs at least two vertices".into()));
    }
    let keys = mesh.point_keys();
    let pts: Vec<DVec3> = vertices
        .iter()
        .map(|&v| DVec3::from(mesh.positions[v].map(f64::from)))
        .collect();
    let point_ids: Vec<u64> = vertices.iter().map(|&v| keys[v]).collect();
    #[allow(clippy::cast_precision_loss)]
    let centroid = pts.iter().copied().sum::<DVec3>() / pts.len() as f64;
    let normal = best_fit_plane_normal(&pts, centroid);

    let mut planarity_max = 0.0_f64;
    let mut planarity_sq = 0.0_f64;
    let mut radius_min = f64::INFINITY;
    let mut radius_max = 0.0_f64;
    let mut radius_sum = 0.0_f64;
    for &p in &pts {
        let d = p - centroid;
        let off = d.dot(normal).abs();
        planarity_max = planarity_max.max(off);
        planarity_sq = off.mul_add(off, planarity_sq);
        let r = (d - normal * d.dot(normal)).length();
        radius_min = radius_min.min(r);
        radius_max = radius_max.max(r);
        radius_sum += r;
    }
    #[allow(clippy::cast_precision_loss)]
    let n_f = pts.len() as f64;
    let planarity_rms = (planarity_sq / n_f).sqrt();
    let radius_mean = radius_sum / n_f;

    let edge_count = if closed { pts.len() } else { pts.len() - 1 };
    let mut edge_lengths = Vec::with_capacity(edge_count);
    for k in 0..edge_count {
        edge_lengths.push(pts[k].distance(pts[(k + 1) % pts.len()]));
    }
    let perimeter: f64 = edge_lengths.iter().sum();
    let edge_min = edge_lengths.iter().copied().fold(f64::INFINITY, f64::min);
    let edge_max = edge_lengths.iter().copied().fold(0.0_f64, f64::max);
    #[allow(clippy::cast_precision_loss)]
    let edge_mean = perimeter / edge_lengths.len().max(1) as f64;
    #[allow(clippy::cast_precision_loss)]
    let edge_var =
        edge_lengths.iter().map(|&l| (l - edge_mean).powi(2)).sum::<f64>() / edge_lengths.len().max(1) as f64;
    let edge_std = edge_var.sqrt();

    let min_coord = pts.iter().map(|p| p[symmetry_axis]).fold(f64::INFINITY, f64::min);
    let max_coord = pts.iter().map(|p| p[symmetry_axis]).fold(f64::NEG_INFINITY, f64::max);
    let midline_symmetry_error_m = if min_coord < 0.0 && max_coord > 0.0 {
        Some(mirror_error(&pts, &pts, symmetry_axis).0)
    } else {
        None
    };
    let (adjacent_pole_count, adjacent_quad_fraction) = adjacent_topology(adj, vertices);

    Ok(LoopData {
        vertices: vertices.to_vec(),
        point_ids,
        closed,
        centroid,
        normal,
        planarity_max_m: planarity_max,
        planarity_rms_m: planarity_rms,
        perimeter_m: perimeter,
        radius_mean_m: radius_mean,
        radius_min_m: radius_min,
        radius_max_m: radius_max,
        edge_min_m: edge_min,
        edge_max_m: edge_max,
        edge_mean_m: edge_mean,
        edge_std_m: edge_std,
        midline_symmetry_error_m,
        adjacent_pole_count,
        adjacent_quad_fraction,
    })
}

fn loop_to_json(data: &LoopData) -> Value {
    let circularity_ratio = if data.radius_max_m > 0.0 {
        data.radius_min_m / data.radius_max_m
    } else {
        0.0
    };
    let edge_ratio = if data.edge_min_m > 0.0 {
        data.edge_max_m / data.edge_min_m
    } else {
        0.0
    };
    json!({
        "vertex_count": data.vertices.len(),
        "closed": data.closed,
        "point_ids": data.point_ids,
        "centroid_m": data.centroid.to_array(),
        "plane_normal": data.normal.to_array(),
        "planarity_max_m": data.planarity_max_m,
        "planarity_rms_m": data.planarity_rms_m,
        "perimeter_m": data.perimeter_m,
        "radius_mean_m": data.radius_mean_m,
        "radius_min_m": data.radius_min_m,
        "radius_max_m": data.radius_max_m,
        "circularity_ratio": circularity_ratio,
        "edge_length_m": {
            "min": data.edge_min_m,
            "max": data.edge_max_m,
            "mean": data.edge_mean_m,
            "std": data.edge_std_m,
            "ratio": edge_ratio,
        },
        "midline_symmetry_error_m": data.midline_symmetry_error_m,
        "adjacent_pole_count": data.adjacent_pole_count,
        "adjacent_quad_fraction": data.adjacent_quad_fraction,
    })
}

fn discover_cuffs(
    mesh: &Mesh,
    adj: &MeshAdjacency,
    joints: Option<&BTreeMap<String, [f64; 3]>>,
    symmetry_axis: usize,
) -> Result<(usize, BTreeMap<String, LoopData>), Error> {
    let raw_loops: Vec<Vec<usize>> = kata_lib::mesh::boundary_loops(&mesh.positions, &mesh.indices)
        .into_iter()
        .map(|chain| chain.into_iter().map(|v| v as usize).collect())
        .collect();
    let loop_count = raw_loops.len();
    let mut measured: Vec<LoopData> = raw_loops
        .iter()
        .map(|chain| measure_loop(mesh, adj, chain, true, symmetry_axis))
        .collect::<Result<Vec<_>, _>>()?;

    // Sort deterministically by height descending, then lateral coordinate descending.
    measured.sort_by(|a, b| {
        b.centroid
            .y
            .total_cmp(&a.centroid.y)
            .then_with(|| b.centroid[symmetry_axis].total_cmp(&a.centroid[symmetry_axis]))
    });

    let mut labeled = BTreeMap::new();
    let mut used = vec![false; measured.len()];

    if let Some(joints) = joints {
        let mesh_span = {
            let (lo, hi) = mesh
                .positions
                .iter()
                .map(|&p| DVec3::from(p.map(f64::from)))
                .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), p| (l.min(p), h.max(p)));
            if lo.is_finite() && hi.is_finite() {
                (hi - lo).max_element()
            } else {
                0.0
            }
        };
        let skel_scale = {
            let n_scale = joints.get("neck").and_then(|neck| {
                let foot_y = match (joints.get("foot.L"), joints.get("foot.R")) {
                    (Some(l), Some(r)) => Some(f64::midpoint(l[1], r[1])),
                    (Some(p), None) | (None, Some(p)) => Some(p[1]),
                    (None, None) => None,
                }?;
                let diff = (neck[1] - foot_y).abs();
                (diff > 1e-6).then_some(diff)
            });
            let (j_lo, j_hi) = joints
                .values()
                .map(|&p| DVec3::from(p))
                .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), p| (l.min(p), h.max(p)));
            let j_span = if j_lo.is_finite() && j_hi.is_finite() {
                (j_hi - j_lo).max_element()
            } else {
                0.0
            };
            n_scale.unwrap_or(if j_span > 1e-6 { j_span } else { mesh_span })
        };
        let max_dist = (0.22 * skel_scale).max(1e-3);

        let roles = [
            ("neck", "neck", 0_i8),
            ("wrist.L", "hand.L", 1_i8),
            ("wrist.R", "hand.R", -1_i8),
            ("ankle.L", "foot.L", 1_i8),
            ("ankle.R", "foot.R", -1_i8),
        ];
        for (role, joint_name, side) in roles {
            let Some(&jp) = joints.get(joint_name) else { continue };
            let jp = DVec3::from(jp);
            let best = measured
                .iter()
                .enumerate()
                .filter(|&(i, l)| {
                    if used[i] || l.centroid.distance(jp) > max_dist {
                        return false;
                    }
                    match side {
                        1 => l.midline_symmetry_error_m.is_none() && l.centroid[symmetry_axis] > 0.0,
                        -1 => l.midline_symmetry_error_m.is_none() && l.centroid[symmetry_axis] < 0.0,
                        _ => l.midline_symmetry_error_m.is_some() || l.centroid[symmetry_axis].abs() <= max_dist,
                    }
                })
                .min_by(|a, b| {
                    a.1.centroid
                        .distance_squared(jp)
                        .total_cmp(&b.1.centroid.distance_squared(jp))
                });
            if let Some((idx, _)) = best {
                used[idx] = true;
                labeled.insert(role.to_owned(), idx);
            }
        }
    }

    let mut unnamed = 0_usize;
    for (idx, &taken) in used.iter().enumerate() {
        if !taken {
            labeled.insert(format!("loop_{unnamed}"), idx);
            unnamed += 1;
        }
    }

    let mut slots: Vec<Option<LoopData>> = measured.into_iter().map(Some).collect();
    let out = labeled
        .into_iter()
        .map(|(name, idx)| (name, slots[idx].take().expect("unique index")))
        .collect();
    Ok((loop_count, out))
}

fn resolve_explicit_cuffs(
    mesh: &Mesh,
    adj: &MeshAdjacency,
    cuffs: &BTreeMap<String, Vec<usize>>,
    symmetry_axis: usize,
) -> Result<BTreeMap<String, LoopData>, Error> {
    let mut out = BTreeMap::new();
    for (name, chain) in cuffs {
        if chain.len() < 2 {
            return Err(Error(format!("cuffs[{name:?}] needs at least two vertices")));
        }
        let closed = chain.len() >= 3 && adj.remap[chain[0]] == adj.remap[*chain.last().expect("nonempty")];
        let verts: &[usize] = if closed { &chain[..chain.len() - 1] } else { chain };
        let edge_count = if closed { verts.len() } else { verts.len() - 1 };
        for k in 0..edge_count {
            let a = adj.remap[verts[k]];
            let b = adj.remap[verts[(k + 1) % verts.len()]];
            if !adj.open_edges.contains(&canonical_edge(a, b)) {
                return Err(Error(format!(
                    "cuffs[{name:?}]: edge {}-{} is not an open boundary edge",
                    mesh.point_keys()[verts[k]],
                    mesh.point_keys()[verts[(k + 1) % verts.len()]]
                )));
            }
        }
        out.insert(name.clone(), measure_loop(mesh, adj, verts, closed, symmetry_axis)?);
    }
    Ok(out)
}

fn bilateral_pairs(mesh: &Mesh, cuffs: &BTreeMap<String, LoopData>, symmetry_axis: usize) -> Value {
    let mut pairs = serde_json::Map::new();
    let mut paired = BTreeSet::new();

    // First match explicit .L/.R or _L/_R naming conventions.
    for (name, left) in cuffs {
        let (base, right_name) = if let Some(b) = name.strip_suffix(".L") {
            (b.to_owned(), format!("{b}.R"))
        } else if let Some(b) = name.strip_suffix("_L") {
            (b.to_owned(), format!("{b}_R"))
        } else {
            continue;
        };
        if let Some(right) = cuffs.get(&right_name) {
            paired.insert(name.clone());
            paired.insert(right_name.clone());
            pairs.insert(base, pair_metrics(mesh, name, left, &right_name, right, symmetry_axis));
        }
    }

    // Then pair remaining one-sided loops by closest reflected centroid.
    let remaining: Vec<(&String, &LoopData)> = cuffs
        .iter()
        .filter(|(n, d)| !paired.contains(*n) && d.midline_symmetry_error_m.is_none())
        .collect();
    let mut used = BTreeSet::new();
    for (name_a, data_a) in &remaining {
        if used.contains(*name_a) || data_a.centroid[symmetry_axis] <= 0.0 {
            continue;
        }
        let target = flip_axis(data_a.centroid, symmetry_axis);
        let best = remaining
            .iter()
            .filter(|(nb, db)| !used.contains(*nb) && db.centroid[symmetry_axis] < 0.0)
            .min_by(|x, y| {
                x.1.centroid
                    .distance_squared(target)
                    .total_cmp(&y.1.centroid.distance_squared(target))
            });
        if let Some((name_b, data_b)) = best {
            used.insert((*name_a).clone());
            used.insert((*name_b).clone());
            pairs.insert(
                format!("{name_a}__{name_b}"),
                pair_metrics(mesh, name_a, data_a, name_b, data_b, symmetry_axis),
            );
        }
    }

    Value::Object(pairs)
}

fn pair_metrics(
    mesh: &Mesh,
    left_name: &str,
    left: &LoopData,
    right_name: &str,
    right: &LoopData,
    symmetry_axis: usize,
) -> Value {
    let lp: Vec<DVec3> = left
        .vertices
        .iter()
        .map(|&v| DVec3::from(mesh.positions[v].map(f64::from)))
        .collect();
    let rp: Vec<DVec3> = right
        .vertices
        .iter()
        .map(|&v| DVec3::from(mesh.positions[v].map(f64::from)))
        .collect();
    let (mirror_max, mirror_mean) = mirror_error(&lp, &rp, symmetry_axis);
    let centroid_err = left.centroid.distance(flip_axis(right.centroid, symmetry_axis));
    let dot = left
        .normal
        .dot(flip_axis(right.normal, symmetry_axis))
        .abs()
        .clamp(0.0, 1.0);
    json!({
        "left": left_name,
        "right": right_name,
        "vertex_count_diff": left.vertices.len().abs_diff(right.vertices.len()),
        "mirror_position_max_m": mirror_max,
        "mirror_position_mean_m": mirror_mean,
        "centroid_mirror_error_m": centroid_err,
        "perimeter_diff_m": (left.perimeter_m - right.perimeter_m).abs(),
        "normal_angle_deg": dot.acos().to_degrees(),
    })
}

fn alignment_metrics(
    mesh: &Mesh,
    cuffs: &BTreeMap<String, LoopData>,
    reference: &Mesh,
    ref_cuffs: &BTreeMap<String, LoopData>,
) -> Value {
    let mut out = serde_json::Map::new();
    for (name, data) in cuffs {
        let by_name = (!name.starts_with("loop_"))
            .then(|| ref_cuffs.get(name).map(|r| (name.as_str(), r)))
            .flatten();
        let partner = by_name.or_else(|| {
            ref_cuffs
                .iter()
                .min_by(|a, b| {
                    a.1.centroid
                        .distance_squared(data.centroid)
                        .total_cmp(&b.1.centroid.distance_squared(data.centroid))
                })
                .map(|(k, v)| (k.as_str(), v))
        });
        let Some((ref_name, other)) = partner else { continue };
        let pts_a: Vec<DVec3> = data
            .vertices
            .iter()
            .map(|&v| DVec3::from(mesh.positions[v].map(f64::from)))
            .collect();
        let pts_b: Vec<DVec3> = other
            .vertices
            .iter()
            .map(|&v| DVec3::from(reference.positions[v].map(f64::from)))
            .collect();
        let (max_d, mean_d) = nearest_error(&pts_a, &pts_b);
        let dot = data.normal.dot(other.normal).abs().clamp(0.0, 1.0);
        let perimeter_ratio = if other.perimeter_m > 0.0 {
            data.perimeter_m / other.perimeter_m
        } else {
            0.0
        };
        out.insert(
            name.clone(),
            json!({
                "reference_cuff": ref_name,
                "vertex_count_diff": data.vertices.len().abs_diff(other.vertices.len()),
                "nearest_vertex_max_m": max_d,
                "nearest_vertex_mean_m": mean_d,
                "centroid_offset_m": data.centroid.distance(other.centroid),
                "perimeter_ratio": perimeter_ratio,
                "normal_angle_deg": dot.acos().to_degrees(),
            }),
        );
    }
    Value::Object(out)
}

/// Inspect open-loop cuff interface contracts on a mesh (and optional mating reference mesh).
pub fn cuff_check(
    mesh: &Mesh,
    cuffs: Option<&BTreeMap<String, Vec<usize>>>,
    reference: Option<&Mesh>,
    reference_cuffs: Option<&BTreeMap<String, Vec<usize>>>,
    joints: Option<&BTreeMap<String, [f64; 3]>>,
    symmetry_axis: usize,
) -> Result<Value, Error> {
    mesh.validate().map_err(Error)?;
    if symmetry_axis > 2 {
        return Err(Error("symmetry_axis must be 0 (x), 1 (y) or 2 (z)".into()));
    }
    let adj = MeshAdjacency::new(mesh);
    let (loop_count, measured) = match cuffs {
        Some(explicit) => {
            let total = kata_lib::mesh::boundary_loops(&mesh.positions, &mesh.indices).len();
            (total, resolve_explicit_cuffs(mesh, &adj, explicit, symmetry_axis)?)
        }
        None => discover_cuffs(mesh, &adj, joints, symmetry_axis)?,
    };

    let mut cuffs_json = serde_json::Map::new();
    for (name, data) in &measured {
        cuffs_json.insert(name.clone(), loop_to_json(data));
    }
    let pairs = bilateral_pairs(mesh, &measured, symmetry_axis);
    let mut report = json!({
        "loop_count": loop_count,
        "cuffs": cuffs_json,
        "pairs": pairs,
    });

    if let Some(ref_mesh) = reference {
        ref_mesh.validate().map_err(Error)?;
        let ref_adj = MeshAdjacency::new(ref_mesh);
        let ref_measured = match reference_cuffs {
            Some(explicit) => resolve_explicit_cuffs(ref_mesh, &ref_adj, explicit, symmetry_axis)?,
            None => discover_cuffs(ref_mesh, &ref_adj, joints, symmetry_axis)?.1,
        };
        report["alignment"] = alignment_metrics(mesh, &measured, ref_mesh, &ref_measured);
    }

    Ok(report)
}
