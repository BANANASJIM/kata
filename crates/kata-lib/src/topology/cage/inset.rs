use glam::Vec3;
use kata_model::element_id;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Edge, Plan, sides};
use super::symmetry;
use crate::project::closest_on_face;

type RimSet = BTreeSet<(usize, u32, u32)>;

const MITER_CAP: f32 = 2.0;
const EPS_SQ: f32 = 1e-10;
const WEIGHT_EPS: f32 = 1e-7;
const RIM_SHRINK_CAP: f32 = 0.9;
const MIN_AREA_FRAC: f32 = 0.005;
const BORDER_AREA_FRAC: f32 = 0.05;
const CLAMP_PASSES: usize = 8;
const CLAMP_TOL: f32 = 1e-5;

struct SectorDelta {
    delta: Vec3,
    raw_len: f32,
    sector_limit: f32,
}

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

fn compute_point_sources(
    plan: &Plan<'_>,
    v: u32,
    sector_faces: &[usize],
    target_tangential: Vec3,
    uv_uniform: &[bool],
) -> Vec<(u32, f32)> {
    if !plan.sector_uv_consistent(v, sector_faces) {
        return vec![(v, 1.0)];
    }
    let target = target_tangential.as_dvec3();
    let mut best_dist = f64::INFINITY;
    let mut best_tri = [v, v, v];
    let mut best_bary = [1.0, 0.0, 0.0];
    for &f in sector_faces {
        for tri in super::fan(&plan.faces[f].corners) {
            let corners = tri.map(|i| Vec3::from(plan.old.positions[i as usize]).as_dvec3());
            let (foot, bary) = closest_on_face(corners, target);
            let dist = foot.distance_squared(target);
            if dist < best_dist {
                best_dist = dist;
                best_tri = tri;
                best_bary = bary;
            }
        }
    }
    let mut weights: Vec<(u32, f32)> = best_tri
        .into_iter()
        .zip(best_bary.map(|w| w as f32))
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

fn clamp_delta_to_sector(
    plan: &Plan<'_>,
    v: u32,
    sector: &Sector,
    raw_delta: Vec3,
    rim_normals: &[(usize, Vec3)],
    rim_set: &RimSet,
) -> (Vec3, f32) {
    let len = raw_delta.length();
    if len <= 1e-12 {
        return (Vec3::ZERO, f32::INFINITY);
    }
    let dir = raw_delta / len;
    let mut max_len = f32::INFINITY;
    for &f in &sector.faces {
        let n_f = plan.face_normal_area(f).normalize_or_zero();
        let dir_proj = (dir - n_f * dir.dot(n_f)).normalize_or_zero();
        if dir_proj.length_squared() > EPS_SQ {
            let limit = face_depth_limit(plan, f, v, dir_proj, n_f, rim_set);
            let cos_angle = dir.dot(dir_proj);
            if cos_angle > 1e-4 && (limit > 0.0 || sector.faces.len() == 1) {
                max_len = max_len.min(limit / cos_angle);
            }
        }
    }
    for &(f, m_rim) in rim_normals {
        let proj = dir.dot(m_rim);
        if proj > 1e-4 {
            let n_f = plan.face_normal_area(f).normalize_or_zero();
            let limit = face_depth_limit(plan, f, v, m_rim, n_f, rim_set);
            max_len = max_len.min(limit / proj);
        }
    }
    let sector_limit = max_len.max(0.0);
    (dir * len.min(sector_limit).max(0.0), sector_limit)
}

fn compute_two_rim_delta(
    plan: &Plan<'_>,
    v: u32,
    sector: &Sector,
    spec: TwoRimSpec,
    n_v: Vec3,
    thickness_m: f32,
    rim_set: &RimSet,
) -> SectorDelta {
    if thickness_m == 0.0 {
        return SectorDelta {
            delta: Vec3::ZERO,
            raw_len: 0.0,
            sector_limit: f32::INFINITY,
        };
    }
    let n_end = plan.face_normal_area(spec.f_end).normalize_or_zero();
    let n_start = plan.face_normal_area(spec.f_start).normalize_or_zero();
    let m_in = edge_inward_normal(plan, spec.e_in, n_end);
    let m_out = edge_inward_normal(plan, spec.e_out, n_start);
    let d_in = (m_in - n_v * m_in.dot(n_v)).normalize_or_zero();
    let d_out = (m_out - n_v * m_out.dot(n_v)).normalize_or_zero();

    let sum = d_in + d_out;
    let raw_delta = if sum.length_squared() > EPS_SQ {
        let bisector = sum.normalize();
        let cos_half = bisector.dot(d_in).max(1e-4);
        let miter = (1.0 / cos_half).min(MITER_CAP);
        bisector * (thickness_m * miter)
    } else {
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
        tangent * thickness_m
    };

    let raw_len = raw_delta.length();
    let (delta, sector_limit) = clamp_delta_to_sector(
        plan,
        v,
        sector,
        raw_delta,
        &[(spec.f_end, m_in), (spec.f_start, m_out)],
        rim_set,
    );
    SectorDelta {
        delta,
        raw_len,
        sector_limit,
    }
}

fn positive_quad_root_below_one(c2: f32, c1: f32, c0: f32) -> Option<f32> {
    if c0 <= 0.0 {
        return Some(0.0);
    }
    let t = if c1 < 0.0 {
        let disc = c1.mul_add(c1, -4.0 * c2 * c0);
        if disc < 0.0 {
            return None;
        }
        2.0 * c0 / (-c1 + disc.sqrt())
    } else if c2 < 0.0 {
        let disc = c1.mul_add(c1, -4.0 * c2 * c0);
        (c1 + disc.sqrt()) / (-2.0 * c2)
    } else {
        return None;
    };
    (t.is_finite() && t > 0.0 && t < 1.0).then_some(t)
}

fn tri_safe_scale(p: [Vec3; 3], d: [Vec3; 3], n_f: Vec3) -> f32 {
    let e1 = p[1] - p[0];
    let e2 = p[2] - p[0];
    let c0 = e1.cross(e2).dot(n_f);
    if c0 <= EPS_SQ {
        return 1.0;
    }
    let de1 = d[1] - d[0];
    let de2 = d[2] - d[0];
    let c1 = (e1.cross(de2) + de1.cross(e2)).dot(n_f);
    let c2 = de1.cross(de2).dot(n_f);
    positive_quad_root_below_one(c2, c1, c0 * (1.0 - MIN_AREA_FRAC)).map_or(1.0, |t| (t * 0.99).clamp(0.0, 1.0))
}

fn clamp_sector_deltas(
    plan: &Plan<'_>,
    selected: &BTreeSet<usize>,
    rim_edges: &[(usize, Edge)],
    face_sector: &BTreeMap<(usize, u32), usize>,
    deltas: &mut [Vec3],
) {
    let mut scales = vec![1.0_f32; deltas.len()];
    for _ in 0..CLAMP_PASSES {
        scales.fill(1.0);
        for &(f, [a, b]) in rim_edges {
            let sa = face_sector[&(f, a)];
            let sb = face_sector[&(f, b)];
            let pa = Vec3::from(plan.old.positions[a as usize]);
            let pb = Vec3::from(plan.old.positions[b as usize]);
            let edge_vec = pb - pa;
            let len = edge_vec.length();
            if len <= 1e-12 {
                continue;
            }
            let da = deltas[sa];
            let db = deltas[sb];
            let shrink = (da - db).dot(edge_vec / len);
            let max_shrink = RIM_SHRINK_CAP * len;
            if shrink > max_shrink {
                let factor = max_shrink / shrink;
                scales[sa] = scales[sa].min(factor);
                scales[sb] = scales[sb].min(factor);
            }
            let n_f = plan.face_normal_area(f).normalize_or_zero();
            if n_f.length_squared() > EPS_SQ {
                let c2 = db.cross(da).dot(n_f);
                for c1 in [edge_vec.cross(da).dot(n_f), edge_vec.cross(db).dot(n_f)] {
                    if c1 > EPS_SQ && c1 + c2 < BORDER_AREA_FRAC * c1 && c2 < 0.0 {
                        let factor = ((1.0 - BORDER_AREA_FRAC) * c1 / -c2).clamp(0.0, 1.0);
                        scales[sa] = scales[sa].min(factor);
                        scales[sb] = scales[sb].min(factor);
                    }
                }
            }
        }
        for &f in selected {
            let corners = &plan.faces[f].corners;
            let n_f = plan.face_normal_area(f).normalize_or_zero();
            if n_f.length_squared() <= EPS_SQ {
                continue;
            }
            let mut face_scale = 1.0_f32;
            let check_tri = |[u, v, w]: [u32; 3]| {
                let p = [u, v, w].map(|idx| Vec3::from(plan.old.positions[idx as usize]));
                let d = [u, v, w].map(|idx| deltas[face_sector[&(f, idx)]]);
                tri_safe_scale(p, d, n_f)
            };
            for tri in super::fan(corners) {
                face_scale = face_scale.min(check_tri(tri));
            }
            if corners.len() >= 4 {
                let n = corners.len();
                for k in 0..n {
                    face_scale = face_scale.min(check_tri([corners[k], corners[(k + 1) % n], corners[(k + 2) % n]]));
                }
            }
            if face_scale < 1.0 {
                for &v in corners {
                    let s = face_sector[&(f, v)];
                    scales[s] = scales[s].min(face_scale);
                }
            }
        }
        let mut changed = false;
        for (delta, &scale) in deltas.iter_mut().zip(&scales) {
            if scale < 1.0 - 1e-6 {
                *delta *= scale;
                changed = true;
            }
        }
        if !changed {
            break;
        }
    }
}

fn compute_one_rim_open_delta(
    plan: &Plan<'_>,
    v: u32,
    e_rim: Edge,
    f_rim: usize,
    u_open: u32,
    thickness_m: f32,
    both_ends_sliding: bool,
) -> SectorDelta {
    if thickness_m == 0.0 {
        return SectorDelta {
            delta: Vec3::ZERO,
            raw_len: 0.0,
            sector_limit: f32::INFINITY,
        };
    }
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let pu = Vec3::from(plan.old.positions[u_open as usize]);
    let edge_vec = pu - pv;
    let edge_len = edge_vec.length();
    if edge_len <= 1e-12 {
        return SectorDelta {
            delta: Vec3::ZERO,
            raw_len: thickness_m,
            sector_limit: 0.0,
        };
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
    SectorDelta {
        delta: edge_dir * raw.min(cap),
        raw_len: raw,
        sector_limit: cap,
    }
}

fn summarize_clamp(
    entries: &[(u32, Sector, Vec3)],
    raw_deltas: &[SectorDelta],
    final_deltas: &[Vec3],
    thickness_m: f32,
) -> (usize, Option<f32>) {
    let mut clamped_vertices = 0usize;
    let mut min_max_thickness = f32::INFINITY;
    for ((_, sector, _), (raw, final_delta)) in entries.iter().zip(raw_deltas.iter().zip(final_deltas)) {
        if matches!(sector.kind, SectorKind::Interior) || raw.raw_len <= 1e-12 {
            continue;
        }
        let final_len = final_delta.length();
        let threshold = raw.raw_len * (1.0 - CLAMP_TOL);
        let final_clamped = final_len < threshold;
        let sector_clamped = raw.sector_limit < threshold;
        if final_clamped || sector_clamped {
            clamped_vertices += 1;
        }
        if raw.sector_limit.is_finite() {
            min_max_thickness = min_max_thickness.min(thickness_m * (raw.sector_limit / raw.raw_len));
        }
        if final_clamped {
            min_max_thickness = min_max_thickness.min(thickness_m * (final_len / raw.raw_len));
        }
    }
    (
        clamped_vertices,
        min_max_thickness.is_finite().then_some(min_max_thickness),
    )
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

struct SectorTable {
    entries: Vec<(u32, Sector, Vec3)>,
    face_sector: BTreeMap<(usize, u32), usize>,
    sliding_open_edges: BTreeSet<(u32, u32)>,
}

fn collect_sector_table(
    plan: &Plan<'_>,
    selected: &BTreeSet<usize>,
    vert_faces: &[Vec<usize>],
    rim_set: &RimSet,
) -> Result<SectorTable, String> {
    let mut touched_verts = BTreeSet::new();
    for &f in selected {
        touched_verts.extend(plan.faces[f].corners.iter().copied());
    }
    let mut entries = Vec::new();
    let mut face_sector = BTreeMap::new();
    let mut sliding_open_edges = BTreeSet::new();
    for v in touched_verts {
        for s in partition_sectors(plan, v, vert_faces, selected, rim_set)? {
            if let SectorKind::OneRimOpen { u_open, .. } = s.kind {
                sliding_open_edges.insert((v, u_open));
            }
            let n_v = sector_normal(plan, &s.faces);
            let idx = entries.len();
            for &f in &s.faces {
                face_sector.insert((f, v), idx);
            }
            entries.push((v, s, n_v));
        }
    }
    Ok(SectorTable {
        entries,
        face_sector,
        sliding_open_edges,
    })
}

/// The inner copy of a rim point has its attributes from wherever it slid to, which does not say its edges. An edge
/// into the selection goes on over the border quad, and one of the rim stays on the rim and, extruded, on its copy.
fn record_edge_origins(
    plan: &mut Plan<'_>,
    selected: &BTreeSet<usize>,
    rim_set: &RimSet,
    inner: &BTreeMap<(usize, u32), u32>,
    extruded: bool,
) {
    let mut origins: BTreeMap<_, BTreeSet<_>> = BTreeMap::new();
    for &f in selected {
        for [a, b] in sides(&plan.faces[f].corners) {
            let (old, rim) = (plan.key([a, b]), rim_set.contains(&(f, a, b)));
            let [a_inner, b_inner] = [a, b].map(|v| inner[&(f, v)]);
            if (a_inner, b_inner) == (a, b) {
                continue;
            }
            let across = [[a, a_inner], [b, b_inner]].into_iter().filter(|[v, copy]| v != copy);
            for edge in across.map(|edge| plan.key(edge)) {
                origins.entry(edge).or_default().extend((!rim).then_some(old));
            }
            let along = plan.key([a_inner, b_inner]);
            origins
                .entry(along)
                .or_default()
                .extend((!rim || extruded).then_some(old));
        }
    }
    plan.edge_origins = origins;
}

fn compute_sector_deltas(plan: &Plan<'_>, table: &SectorTable, thickness_m: f32, rim_set: &RimSet) -> Vec<SectorDelta> {
    table
        .entries
        .iter()
        .map(|(v, sector, n_v)| match sector.kind {
            SectorKind::Interior => SectorDelta {
                delta: Vec3::ZERO,
                raw_len: 0.0,
                sector_limit: f32::INFINITY,
            },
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
                compute_two_rim_delta(plan, *v, sector, spec, *n_v, thickness_m, rim_set)
            }
            SectorKind::OneRimOpen { e_rim, f_rim, u_open } => {
                let both_ends = table.sliding_open_edges.contains(&(u_open, *v));
                compute_one_rim_open_delta(plan, *v, e_rim, f_rim, u_open, thickness_m, both_ends)
            }
        })
        .collect()
}

fn build_inset_details(
    inner_faces: &[u64],
    border_faces: &[u64],
    inner_vertices: &[u64],
    clamped_vertices: usize,
    max_thickness_m: Option<f32>,
    thickness_m: f32,
) -> serde_json::Value {
    let mut details = json!({
        "inner_faces": inner_faces,
        "border_faces": border_faces,
        "inner_vertices": inner_vertices,
        "clamped_vertices": clamped_vertices,
        "max_thickness_m": max_thickness_m,
    });
    if clamped_vertices > 0 {
        let limit = max_thickness_m.unwrap_or(0.0);
        let msg = format!(
            "inset thickness_m ({thickness_m:.6} m) exceeded local face span at {clamped_vertices} vertex(es) \
             and was clamped; max unclamped thickness_m is {limit:.6} m"
        );
        details["warnings"] = json!([msg]);
    }
    details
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
    if rim_edges.is_empty() && depth_m == 0.0 {
        return Err(
            "inset selection has no rim edges and depth_m is 0.0; select a proper subset of faces, \
             set boundary=true on an open mesh, or provide non-zero depth_m"
                .into(),
        );
    }

    let table = collect_sector_table(plan, &selected, &vert_faces, &rim_set)?;
    let sector_deltas = compute_sector_deltas(plan, &table, thickness_m, &rim_set);
    let mut deltas: Vec<Vec3> = sector_deltas.iter().map(|s| s.delta).collect();
    if thickness_m > 0.0 {
        clamp_sector_deltas(plan, &selected, &rim_edges, &table.face_sector, &mut deltas);
    }

    let (clamped_vertices, max_thickness_m) = if thickness_m > 0.0 {
        summarize_clamp(&table.entries, &sector_deltas, &deltas, thickness_m)
    } else {
        (0, None)
    };

    let mut face_vert_map: BTreeMap<(usize, u32), u32> = BTreeMap::new();
    let mut inner_vertices: Vec<u64> = Vec::new();
    let mut interior_shifts: Vec<(u32, [f32; 3])> = Vec::new();

    for ((v, sector, n_v), delta) in table.entries.iter().zip(deltas) {
        let v = *v;
        let pv = Vec3::from(plan.old.positions[v as usize]);
        let mapped = match sector.kind {
            SectorKind::Interior => {
                if depth_m != 0.0 {
                    interior_shifts.push((v, (pv + *n_v * depth_m).to_array()));
                }
                v
            }
            SectorKind::TwoRim { .. } | SectorKind::OneRimOpen { .. } => {
                let (idx, id) = build_sector_vertex(plan, v, sector, delta, *n_v, depth_m, &uv_uniform);
                inner_vertices.push(id);
                idx
            }
        };
        for &f in &sector.faces {
            face_vert_map.insert((f, v), mapped);
        }
    }

    for (v, pos) in interior_shifts {
        plan.positions[v as usize] = pos;
    }

    record_edge_origins(plan, &selected, &rim_set, &face_vert_map, thickness_m == 0.0);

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

    plan.details = build_inset_details(
        &inner_faces,
        &border_faces,
        &inner_vertices,
        clamped_vertices,
        max_thickness_m,
        thickness_m,
    );
    Ok(())
}

pub fn inset_mirrored(
    plan: &mut Plan<'_>,
    polygons: &[usize],
    thickness_m: f32,
    depth_m: f32,
    boundary: bool,
) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    let selected = validate_params(plan, polygons, thickness_m, depth_m)?;
    let mut expanded: BTreeSet<usize> = selected;
    for &f in polygons {
        expanded.insert(sym.mirror_face[f]);
    }
    let all_polys: Vec<usize> = expanded.into_iter().collect();
    inset(plan, &all_polys, thickness_m, depth_m, boundary)
}
