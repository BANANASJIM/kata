use glam::Vec3;
use kata_model::element_id;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Edge, Plan, sides};

type RimSet = BTreeSet<(usize, u32, u32)>;

const MITER_CAP: f32 = 2.0;
const EPS_SQ: f32 = 1e-10;
const WEIGHT_EPS: f32 = 1e-7;

#[derive(Clone, Copy)]
enum SectorKind {
    Interior,
    TwoRim {
        e_in: Edge,
        f_end: usize,
        e_out: Edge,
        f_start: usize,
    },
    OneRimOpen {
        e_rim: Edge,
        f_rim: usize,
        u_open: u32,
    },
}

struct Sector {
    faces: Vec<usize>,
    kind: SectorKind,
}

fn closest_barycentric(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (f32, [f32; 3]) {
    let ab = b - a;
    let ac = c - a;
    let ap = p - a;
    let d1 = ab.dot(ap);
    let d2 = ac.dot(ap);
    if d1 <= 0.0 && d2 <= 0.0 {
        return (p.distance_squared(a), [1.0, 0.0, 0.0]);
    }
    let bp = p - b;
    let d3 = ab.dot(bp);
    let d4 = ac.dot(bp);
    if d3 >= 0.0 && d4 <= d3 {
        return (p.distance_squared(b), [0.0, 1.0, 0.0]);
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        let v = d1 / (d1 - d3);
        let q = a + ab * v;
        return (p.distance_squared(q), [1.0 - v, v, 0.0]);
    }
    let cp = p - c;
    let d5 = ab.dot(cp);
    let d6 = ac.dot(cp);
    if d6 >= 0.0 && d5 <= d6 {
        return (p.distance_squared(c), [0.0, 0.0, 1.0]);
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        let w = d2 / (d2 - d6);
        let q = a + ac * w;
        return (p.distance_squared(q), [1.0 - w, 0.0, w]);
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
        let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
        let q = b + (c - b) * w;
        return (p.distance_squared(q), [0.0, 1.0 - w, w]);
    }
    let sum = va + vb + vc;
    if sum <= 0.0 || !sum.is_finite() {
        return (p.distance_squared(a), [1.0, 0.0, 0.0]);
    }
    let denom = 1.0 / sum;
    let v = vb * denom;
    let w = vc * denom;
    let u = (1.0 - v - w).max(0.0);
    let q = a * u + b * v + c * w;
    (p.distance_squared(q), [u, v, w])
}

fn edge_inward_normal(plan: &Plan<'_>, [a, b]: Edge, face_normal: Vec3) -> Vec3 {
    let dir =
        (Vec3::from(plan.old.positions[b as usize]) - Vec3::from(plan.old.positions[a as usize])).normalize_or_zero();
    face_normal.cross(dir).normalize_or_zero()
}

fn face_depth_limit(
    plan: &Plan<'_>,
    f: usize,
    v: u32,
    inward: Vec3,
    face_normal: Vec3,
    rim_set: &BTreeSet<(usize, u32, u32)>,
) -> f32 {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let mut depth = 0.0_f32;
    for &w in &plan.faces[f].corners {
        let proj = (Vec3::from(plan.old.positions[w as usize]) - pv).dot(inward);
        depth = depth.max(proj);
    }
    if depth <= 0.0 {
        return 0.0;
    }
    let has_opposing_rim = sides(&plan.faces[f].corners).any(|e| {
        if !rim_set.contains(&(f, e[0], e[1])) {
            return false;
        }
        let other_inward = edge_inward_normal(plan, e, face_normal);
        other_inward.dot(inward) < -0.1
    });
    if has_opposing_rim { 0.45 * depth } else { 0.9 * depth }
}

fn sector_normal(plan: &Plan<'_>, faces: &[usize]) -> Vec3 {
    let sum: Vec3 = faces.iter().map(|&f| plan.face_normal_area(f)).sum();
    if sum.length_squared() > EPS_SQ {
        sum.normalize()
    } else {
        Vec3::Z
    }
}

fn sector_uv_consistent(plan: &Plan<'_>, v: u32, faces: &[usize]) -> bool {
    let first_group = plan.old.corner_groups[plan.corner(faces[0], v)];
    if faces
        .iter()
        .any(|&f| plan.old.corner_groups[plan.corner(f, v)] != first_group)
    {
        return false;
    }
    for pair in faces.windows(2) {
        let (f0, f1) = (pair[0], pair[1]);
        let (shared, _) = plan.face_neighbors(f0, v);
        if plan.old.corner_groups[plan.corner(f0, shared)] != plan.old.corner_groups[plan.corner(f1, shared)] {
            return false;
        }
    }
    true
}

fn compute_point_sources(
    plan: &Plan<'_>,
    v: u32,
    sector_faces: &[usize],
    target_tangential: Vec3,
    uv_uniform: &[bool],
) -> Vec<(u32, f32)> {
    if !sector_uv_consistent(plan, v, sector_faces) {
        return vec![(v, 1.0)];
    }
    let mut best_dist = f32::INFINITY;
    let mut best_tri = [v, v, v];
    let mut best_bary = [1.0_f32, 0.0, 0.0];
    for &f in sector_faces {
        for tri in super::fan(&plan.faces[f].corners) {
            let [a, b, c] = tri.map(|i| Vec3::from(plan.old.positions[i as usize]));
            let (dist, bary) = closest_barycentric(target_tangential, a, b, c);
            if dist < best_dist {
                best_dist = dist;
                best_tri = tri;
                best_bary = bary;
            }
        }
    }
    let mut weights: Vec<(u32, f32)> = best_tri
        .into_iter()
        .zip(best_bary)
        .filter(|&(_, w)| w > WEIGHT_EPS)
        .collect();
    if weights.is_empty() {
        return vec![(v, 1.0)];
    }
    // Every contributing vertex must either belong to every face of the sector or have no UV seam.
    let safe = weights
        .iter()
        .all(|&(u, _)| uv_uniform[u as usize] || sector_faces.iter().all(|&f| plan.faces[f].corners.contains(&u)));
    if !safe {
        return vec![(v, 1.0)];
    }
    let total: f32 = weights.iter().map(|&(_, w)| w).sum();
    if total <= 0.0 || !total.is_finite() {
        return vec![(v, 1.0)];
    }
    for (_, w) in &mut weights {
        *w /= total;
    }
    weights
}

fn partition_sectors(
    plan: &Plan<'_>,
    v: u32,
    vert_faces: &[Vec<usize>],
    selected: &BTreeSet<usize>,
    rim_set: &BTreeSet<(usize, u32, u32)>,
) -> Result<Vec<Sector>, String> {
    let fan = plan.vertex_fan(v, vert_faces)?;
    let n = fan.faces.len();
    if fan.faces.iter().all(|f| selected.contains(f)) {
        if fan.closed {
            return Ok(vec![Sector {
                faces: fan.faces,
                kind: SectorKind::Interior,
            }]);
        }
        let f_start = fan.faces[0];
        let f_end = fan.faces[n - 1];
        let (_, next_u) = plan.face_neighbors(f_start, v);
        let (prev_u, _) = plan.face_neighbors(f_end, v);
        let e_out = [v, next_u];
        let e_in = [prev_u, v];
        let out_rim = rim_set.contains(&(f_start, e_out[0], e_out[1]));
        let in_rim = rim_set.contains(&(f_end, e_in[0], e_in[1]));
        let kind = match (in_rim, out_rim) {
            (false, false) => SectorKind::Interior,
            (true, true) => SectorKind::TwoRim {
                e_in,
                f_end,
                e_out,
                f_start,
            },
            (true, false) => SectorKind::OneRimOpen {
                e_rim: e_in,
                f_rim: f_end,
                u_open: next_u,
            },
            (false, true) => SectorKind::OneRimOpen {
                e_rim: e_out,
                f_rim: f_start,
                u_open: prev_u,
            },
        };
        return Ok(vec![Sector { faces: fan.faces, kind }]);
    }

    let ordered: Vec<usize> = if fan.closed {
        let first_unselected = fan
            .faces
            .iter()
            .position(|f| !selected.contains(f))
            .expect("at least one unselected face");
        let mut rotated = fan.faces;
        rotated.rotate_left(first_unselected);
        rotated
    } else {
        fan.faces
    };

    let mut sectors = Vec::new();
    let mut i = 0;
    while i < ordered.len() {
        if !selected.contains(&ordered[i]) {
            i += 1;
            continue;
        }
        let start = i;
        while i < ordered.len() && selected.contains(&ordered[i]) {
            i += 1;
        }
        let run = ordered[start..i].to_vec();
        let f_start = run[0];
        let f_end = run[run.len() - 1];
        let (_, next_u) = plan.face_neighbors(f_start, v);
        let (prev_u, _) = plan.face_neighbors(f_end, v);
        let e_out = [v, next_u];
        let e_in = [prev_u, v];
        let out_rim = rim_set.contains(&(f_start, e_out[0], e_out[1]));
        let in_rim = rim_set.contains(&(f_end, e_in[0], e_in[1]));
        let kind = match (in_rim, out_rim) {
            (true, true) => SectorKind::TwoRim {
                e_in,
                f_end,
                e_out,
                f_start,
            },
            (true, false) => SectorKind::OneRimOpen {
                e_rim: e_in,
                f_rim: f_end,
                u_open: next_u,
            },
            (false, true) => SectorKind::OneRimOpen {
                e_rim: e_out,
                f_rim: f_start,
                u_open: prev_u,
            },
            (false, false) => SectorKind::Interior,
        };
        sectors.push(Sector { faces: run, kind });
    }
    Ok(sectors)
}

fn validate_params(
    plan: &Plan<'_>,
    polygons: &[usize],
    thickness_m: f32,
    depth_m: f32,
) -> Result<BTreeSet<usize>, String> {
    if polygons.is_empty() {
        return Err("select at least one face to inset".into());
    }
    if !thickness_m.is_finite() || thickness_m < 0.0 {
        return Err("inset thickness_m must be finite and non-negative".into());
    }
    if !depth_m.is_finite() {
        return Err("inset depth_m must be finite".into());
    }
    if thickness_m == 0.0 && depth_m == 0.0 {
        return Err("inset requires non-zero thickness_m or depth_m".into());
    }
    let mut selected = BTreeSet::new();
    for &f in polygons {
        if f >= plan.faces.len() {
            return Err(format!("face index {f} is out of range"));
        }
        if !selected.insert(f) {
            return Err(format!("duplicate face {}", plan.old.face_ids[f]));
        }
    }
    Ok(selected)
}

#[derive(Clone, Copy)]
struct TwoRimSpec {
    e_in: Edge,
    f_end: usize,
    e_out: Edge,
    f_start: usize,
}

fn compute_two_rim_delta(
    plan: &Plan<'_>,
    v: u32,
    sector: &Sector,
    spec: TwoRimSpec,
    n_v: Vec3,
    thickness_m: f32,
    rim_set: &BTreeSet<(usize, u32, u32)>,
) -> Vec3 {
    if thickness_m == 0.0 {
        return Vec3::ZERO;
    }
    let n_end = plan.face_normal_area(spec.f_end).normalize_or_zero();
    let n_start = plan.face_normal_area(spec.f_start).normalize_or_zero();
    let m_in = edge_inward_normal(plan, spec.e_in, n_end);
    let m_out = edge_inward_normal(plan, spec.e_out, n_start);
    let d_in = (m_in - n_v * m_in.dot(n_v)).normalize_or_zero();
    let d_out = (m_out - n_v * m_out.dot(n_v)).normalize_or_zero();

    let limit_in = face_depth_limit(plan, spec.f_end, v, m_in, n_end, rim_set);
    let limit_out = face_depth_limit(plan, spec.f_start, v, m_out, n_start, rim_set);
    let eff_thickness = thickness_m.min(limit_in).min(limit_out);
    if eff_thickness <= 0.0 {
        return Vec3::ZERO;
    }

    let sum = d_in + d_out;
    if sum.length_squared() > EPS_SQ {
        let bisector = sum.normalize();
        let cos_half = bisector.dot(d_in).max(1e-4);
        let miter = (1.0 / cos_half).min(MITER_CAP);
        return bisector * (eff_thickness * miter);
    }

    // Degenerate 180-degree opposing rim normals: move toward average sector centroid in tangent plane.
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let mut centroid_dir = Vec3::ZERO;
    for &f in &sector.faces {
        let corners = &plan.faces[f].corners;
        let c: Vec3 = corners
            .iter()
            .map(|&u| Vec3::from(plan.old.positions[u as usize]))
            .sum::<Vec3>()
            / corners.len() as f32;
        centroid_dir += c - pv;
    }
    let tangent = (centroid_dir - n_v * centroid_dir.dot(n_v)).normalize_or_zero();
    tangent * eff_thickness
}

fn compute_one_rim_open_delta(
    plan: &Plan<'_>,
    v: u32,
    e_rim: Edge,
    f_rim: usize,
    u_open: u32,
    thickness_m: f32,
    both_ends_sliding: bool,
) -> Vec3 {
    if thickness_m == 0.0 {
        return Vec3::ZERO;
    }
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let pu = Vec3::from(plan.old.positions[u_open as usize]);
    let edge_vec = pu - pv;
    let edge_len = edge_vec.length();
    if edge_len <= 1e-12 {
        return Vec3::ZERO;
    }
    let edge_dir = edge_vec / edge_len;
    let n_rim = plan.face_normal_area(f_rim).normalize_or_zero();
    let m_rim = edge_inward_normal(plan, e_rim, n_rim);
    let proj = edge_dir.dot(m_rim);
    let raw = if proj > 1e-4 {
        (thickness_m / proj).min(thickness_m * MITER_CAP)
    } else {
        thickness_m
    };
    let cap = if both_ends_sliding { 0.45 } else { 0.9 } * edge_len;
    edge_dir * raw.min(cap)
}

fn collect_rim(
    plan: &Plan<'_>,
    selected: &BTreeSet<usize>,
    boundary: bool,
) -> Result<(Vec<(usize, Edge)>, RimSet), String> {
    let mut rim_edges = Vec::new();
    let mut rim_set = BTreeSet::new();
    for &f in selected {
        for e in sides(&plan.faces[f].corners) {
            let inc = plan.around.get(&plan.key(e)).map_or(&[][..], Vec::as_slice);
            let is_rim = match inc {
                [_] => boundary,
                &[f0, f1] => !selected.contains(&if f0 == f { f1 } else { f0 }),
                _ => return Err("non-manifold edge in inset selection".into()),
            };
            if is_rim {
                rim_edges.push((f, e));
                rim_set.insert((f, e[0], e[1]));
            }
        }
    }
    Ok((rim_edges, rim_set))
}

fn build_sector_vertex(
    plan: &mut Plan<'_>,
    v: u32,
    sector: &Sector,
    delta: Vec3,
    n_v: Vec3,
    depth_m: f32,
    uv_uniform: &[bool],
) -> (u32, u64) {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let target_tangential = pv + delta;
    let new_pos = (target_tangential + n_v * depth_m).to_array();
    let weights = compute_point_sources(plan, v, &sector.faces, target_tangential, uv_uniform);
    let min_face_id = sector
        .faces
        .iter()
        .map(|&f| plan.old.face_ids[f])
        .min()
        .expect("non-empty sector");
    let id = element_id(&[plan.step, plan.ids[v as usize], min_face_id]);
    let idx = plan.point(weights, id, new_pos);
    (idx, id)
}

pub fn inset(
    plan: &mut Plan<'_>,
    polygons: &[usize],
    thickness_m: f32,
    depth_m: f32,
    boundary: bool,
) -> Result<(), String> {
    let selected = validate_params(plan, polygons, thickness_m, depth_m)?;
    let vert_faces = plan.vertex_faces();
    let uv_uniform = plan.uv_uniform_flags(&vert_faces);
    let (rim_edges, rim_set) = collect_rim(plan, &selected, boundary)?;

    let mut touched_verts = BTreeSet::new();
    for &f in &selected {
        touched_verts.extend(plan.faces[f].corners.iter().copied());
    }

    let mut all_sectors: Vec<(u32, Vec<Sector>)> = Vec::with_capacity(touched_verts.len());
    let mut sliding_open_edges: BTreeSet<(u32, u32)> = BTreeSet::new();
    for v in touched_verts {
        let sectors = partition_sectors(plan, v, &vert_faces, &selected, &rim_set)?;
        for s in &sectors {
            if let SectorKind::OneRimOpen { u_open, .. } = s.kind {
                sliding_open_edges.insert((v, u_open));
            }
        }
        all_sectors.push((v, sectors));
    }

    let mut face_vert_map: BTreeMap<(usize, u32), u32> = BTreeMap::new();
    let mut inner_vertices: Vec<u64> = Vec::new();
    let mut interior_shifts: Vec<(u32, [f32; 3])> = Vec::new();

    for (v, sectors) in &all_sectors {
        let v = *v;
        let pv = Vec3::from(plan.old.positions[v as usize]);
        for sector in sectors {
            let n_v = sector_normal(plan, &sector.faces);
            let mapped = match sector.kind {
                SectorKind::Interior => {
                    if depth_m != 0.0 {
                        interior_shifts.push((v, (pv + n_v * depth_m).to_array()));
                    }
                    v
                }
                SectorKind::TwoRim {
                    e_in,
                    f_end,
                    e_out,
                    f_start,
                } => {
                    let spec = TwoRimSpec {
                        e_in,
                        f_end,
                        e_out,
                        f_start,
                    };
                    let delta = compute_two_rim_delta(plan, v, sector, spec, n_v, thickness_m, &rim_set);
                    let (idx, id) = build_sector_vertex(plan, v, sector, delta, n_v, depth_m, &uv_uniform);
                    inner_vertices.push(id);
                    idx
                }
                SectorKind::OneRimOpen { e_rim, f_rim, u_open } => {
                    let both_ends = sliding_open_edges.contains(&(u_open, v));
                    let delta = compute_one_rim_open_delta(plan, v, e_rim, f_rim, u_open, thickness_m, both_ends);
                    let (idx, id) = build_sector_vertex(plan, v, sector, delta, n_v, depth_m, &uv_uniform);
                    inner_vertices.push(id);
                    idx
                }
            };
            for &f in &sector.faces {
                face_vert_map.insert((f, v), mapped);
            }
        }
    }

    for (v, pos) in interior_shifts {
        plan.positions[v as usize] = pos;
    }

    let mut inner_faces = Vec::with_capacity(selected.len());
    for &f in &selected {
        plan.remove(f)?;
        let corners: Vec<u32> = plan.faces[f].corners.iter().map(|&v| face_vert_map[&(f, v)]).collect();
        inner_faces.push(plan.add_id(corners, &[f]));
    }

    let mut border_faces = Vec::with_capacity(rim_edges.len());
    for (f, [a, b]) in rim_edges {
        let a_inner = face_vert_map[&(f, a)];
        let b_inner = face_vert_map[&(f, b)];
        border_faces.push(plan.add_id(vec![a, b, b_inner, a_inner], &[f]));
    }

    plan.details = json!({
        "inner_faces": inner_faces,
        "border_faces": border_faces,
        "inner_vertices": inner_vertices,
    });
    Ok(())
}
