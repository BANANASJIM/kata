use glam::Vec3;
use kata_model::element_id;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Edge, Plan, VertexFan, sides};
use super::strip::chain;
use super::symmetry::{self, MirrorRelation};

const MAX_EDGE_FRAC: f32 = 0.45;
const MIN_KITE_FRAC: f32 = 0.15;
const DOUBLE_KITE_MAX_FRAC: f32 = 0.30;
const TRI_MIDPOINT_MAX_FRAC: f32 = 0.30;
const EPS_SQ: f32 = 1e-10;
const CLAMP_TOL: f32 = 1e-5;

struct ClampTracker {
    clamped_vertices: usize,
    max_width_m: f32,
}

impl ClampTracker {
    const fn new() -> Self {
        Self {
            clamped_vertices: 0,
            max_width_m: f32::INFINITY,
        }
    }

    fn record(&mut self, half_width: f32, half_width_limit: f32, degenerate: bool) {
        let limit = half_width_limit.max(0.0);
        self.max_width_m = self.max_width_m.min(2.0 * limit);
        if degenerate || half_width > limit * (1.0 + CLAMP_TOL) {
            self.clamped_vertices += 1;
        }
    }
}

fn edge_side_faces(plan: &Plan<'_>, [u, v]: Edge) -> Result<(usize, usize), String> {
    let inc = plan.incident([u, v])?;
    if inc.len() != 2 {
        return Err(format!(
            "bevel requires interior edges; edge {:?} has {} incident face(s)",
            plan.stable(&[u, v]),
            inc.len()
        ));
    }
    let (f0, f1) = (inc[0], inc[1]);
    let f0_has_uv = sides(&plan.faces[f0].corners).any(|e| e == [u, v]);
    let f1_has_uv = sides(&plan.faces[f1].corners).any(|e| e == [u, v]);
    match (f0_has_uv, f1_has_uv) {
        (true, false) => Ok((f0, f1)),
        (false, true) => Ok((f1, f0)),
        _ => Err(format!(
            "inconsistent face orientation across edge {:?}",
            plan.stable(&[u, v])
        )),
    }
}

fn slice_cyclic(faces: &[usize], start_face: usize, end_face: usize) -> Result<Vec<usize>, String> {
    let n = faces.len();
    let start = faces
        .iter()
        .position(|&f| f == start_face)
        .ok_or("chain face missing from vertex fan")?;
    let mut out = Vec::new();
    for step in 0..n {
        let f = faces[(start + step) % n];
        out.push(f);
        if f == end_face {
            return Ok(out);
        }
    }
    Err("chain faces do not enclose a valid fan sector".into())
}

fn interior_sectors(
    plan: &Plan<'_>,
    v: u32,
    fan: &VertexFan,
    left_in: usize,
    right_in: usize,
    left_out: usize,
    right_out: usize,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if !fan.closed {
        return Err(format!(
            "interior chain vertex {} lies on an open mesh boundary",
            plan.ids[v as usize]
        ));
    }
    let left = slice_cyclic(&fan.faces, left_out, left_in)?;
    let right = slice_cyclic(&fan.faces, right_in, right_out)?;
    if left.len() + right.len() != fan.faces.len() {
        return Err(format!(
            "chain edges do not cleanly split vertex fan at point {}",
            plan.ids[v as usize]
        ));
    }
    Ok((left, right))
}

fn boundary_endpoint_sectors(
    fan: &VertexFan,
    left_face: usize,
    right_face: usize,
    is_start: bool,
) -> Result<(Vec<usize>, Vec<usize>), String> {
    if fan.closed {
        return Err("expected open-boundary endpoint".into());
    }
    if is_start {
        let pos_l = fan
            .faces
            .iter()
            .position(|&f| f == left_face)
            .ok_or("missing start left face")?;
        let pos_r = fan
            .faces
            .iter()
            .position(|&f| f == right_face)
            .ok_or("missing start right face")?;
        if pos_l != pos_r + 1 {
            return Err("invalid boundary fan ordering at chain start".into());
        }
        Ok((fan.faces[pos_l..].to_vec(), fan.faces[..=pos_r].to_vec()))
    } else {
        let pos_l = fan
            .faces
            .iter()
            .position(|&f| f == left_face)
            .ok_or("missing end left face")?;
        let pos_r = fan
            .faces
            .iter()
            .position(|&f| f == right_face)
            .ok_or("missing end right face")?;
        if pos_r != pos_l + 1 {
            return Err("invalid boundary fan ordering at chain end".into());
        }
        Ok((fan.faces[..=pos_l].to_vec(), fan.faces[pos_r..].to_vec()))
    }
}

fn create_boundary_flank(
    plan: &mut Plan<'_>,
    v: u32,
    sector: &[usize],
    boundary_nbr: u32,
    half_width: f32,
    uv_uniform: &[bool],
    clamp: &mut ClampTracker,
) -> u32 {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let pb = Vec3::from(plan.old.positions[boundary_nbr as usize]);
    let len = (pb - pv).length();
    let t = if len > 1e-12 {
        clamp.record(half_width, MAX_EDGE_FRAC * len, false);
        (half_width / len).clamp(0.0, MAX_EDGE_FRAC)
    } else {
        clamp.record(half_width, 0.0, true);
        0.0
    };
    let pos = pv.lerp(pb, t).to_array();
    let min_face = sector
        .iter()
        .map(|&f| plan.old.face_ids[f])
        .min()
        .expect("non-empty sector");
    let id = element_id(&[plan.step, plan.ids[v as usize], min_face]);
    let uv_safe = sector.len() == 1 || (plan.sector_uv_consistent(v, sector) && uv_uniform[boundary_nbr as usize]);
    let weights = if uv_safe && t > 0.0 {
        vec![(v, 1.0 - t), (boundary_nbr, t)]
    } else {
        vec![(v, 1.0)]
    };
    plan.point(weights, id, pos)
}

fn create_single_face_flank(
    plan: &mut Plan<'_>,
    v: u32,
    f: usize,
    id: u64,
    half_width: f32,
    clamp: &mut ClampTracker,
) -> u32 {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let corners = &plan.faces[f].corners;
    let n = corners.len();
    let k = corners.iter().position(|&c| c == v).expect("vertex in face");
    if n == 3 {
        let prev = corners[(k + 2) % 3];
        let next = corners[(k + 1) % 3];
        let mid = (Vec3::from(plan.old.positions[prev as usize]) + Vec3::from(plan.old.positions[next as usize])) * 0.5;
        let len = (mid - pv).length();
        let t = if len > 1e-12 {
            clamp.record(half_width, TRI_MIDPOINT_MAX_FRAC * len, false);
            (half_width / len).clamp(0.0, TRI_MIDPOINT_MAX_FRAC)
        } else {
            clamp.record(half_width, 0.0, true);
            0.0
        };
        let pos = pv.lerp(mid, t).to_array();
        let weights = if t > 0.0 {
            vec![(v, 1.0 - t), (prev, 0.5 * t), (next, 0.5 * t)]
        } else {
            vec![(v, 1.0)]
        };
        return plan.point(weights, id, pos);
    }
    let opp_verts: Vec<u32> = (2..n - 1).map(|offset| corners[(k + offset) % n]).collect();
    if !opp_verts.is_empty() {
        let centroid = opp_verts
            .iter()
            .map(|&u| Vec3::from(plan.old.positions[u as usize]))
            .sum::<Vec3>()
            / opp_verts.len() as f32;
        let len = (centroid - pv).length();
        let t = if len > 1e-12 {
            clamp.record(half_width, MAX_EDGE_FRAC * len / std::f32::consts::SQRT_2, false);
            (half_width * std::f32::consts::SQRT_2 / len).clamp(0.0, MAX_EDGE_FRAC)
        } else {
            clamp.record(half_width, 0.0, true);
            0.0
        };
        let pos = pv.lerp(centroid, t).to_array();
        let mut weights = vec![(v, 1.0 - t)];
        if t > 0.0 {
            let share = t / opp_verts.len() as f32;
            for u in opp_verts {
                weights.push((u, share));
            }
        }
        return plan.point(weights, id, pos);
    }
    clamp.record(half_width, 0.0, true);
    plan.point(vec![(v, 1.0)], id, pv.to_array())
}

fn create_interior_flank(
    plan: &mut Plan<'_>,
    v: u32,
    sector: &[usize],
    half_width: f32,
    uv_uniform: &[bool],
    clamp: &mut ClampTracker,
) -> u32 {
    let pv = Vec3::from(plan.old.positions[v as usize]);
    let min_face = sector
        .iter()
        .map(|&f| plan.old.face_ids[f])
        .min()
        .expect("non-empty sector");
    let id = element_id(&[plan.step, plan.ids[v as usize], min_face]);

    if sector.len() == 2 {
        let (spoke, _) = plan.face_neighbors(sector[0], v);
        let pw = Vec3::from(plan.old.positions[spoke as usize]);
        let len = (pw - pv).length();
        let t = if len > 1e-12 {
            clamp.record(half_width, MAX_EDGE_FRAC * len, false);
            (half_width / len).clamp(0.0, MAX_EDGE_FRAC)
        } else {
            clamp.record(half_width, 0.0, true);
            0.0
        };
        let pos = pv.lerp(pw, t).to_array();
        let weights = if t > 0.0 {
            vec![(v, 1.0 - t), (spoke, t)]
        } else {
            vec![(v, 1.0)]
        };
        return plan.point(weights, id, pos);
    }

    if sector.len() == 1 {
        return create_single_face_flank(plan, v, sector[0], id, half_width, clamp);
    }

    // Pole with >= 3 faces in sector: displace along average unit direction of transverse spokes.
    let spokes: Vec<u32> = sector[..sector.len() - 1]
        .iter()
        .map(|&f| plan.face_neighbors(f, v).0)
        .collect();
    let mut min_len = f32::INFINITY;
    let mut dir_sum = Vec3::ZERO;
    for &w in &spokes {
        let vec = Vec3::from(plan.old.positions[w as usize]) - pv;
        let len = vec.length();
        min_len = min_len.min(len);
        if len > 1e-12 {
            dir_sum += vec / len;
        }
    }
    let dir = if dir_sum.length_squared() > EPS_SQ {
        dir_sum.normalize()
    } else {
        Vec3::ZERO
    };
    if min_len > 1e-12 {
        clamp.record(half_width, MAX_EDGE_FRAC * min_len, false);
    } else {
        clamp.record(half_width, 0.0, true);
    }
    let dist = half_width.min(MAX_EDGE_FRAC * min_len);
    let pos = (pv + dir * dist).to_array();

    let uv_safe = plan.sector_uv_consistent(v, sector) && spokes.iter().all(|&w| uv_uniform[w as usize]);
    let weights = if uv_safe && dist > 0.0 {
        let mut rows = Vec::with_capacity(spokes.len() + 1);
        let mut sum_t = 0.0_f32;
        let cap_each = MAX_EDGE_FRAC / spokes.len() as f32;
        for &w in &spokes {
            let len = (Vec3::from(plan.old.positions[w as usize]) - pv).length();
            let t = if len > 1e-12 {
                (dist / (spokes.len() as f32 * len)).min(cap_each)
            } else {
                0.0
            };
            if t > 0.0 {
                sum_t += t;
                rows.push((w, t));
            }
        }
        rows.insert(0, (v, (1.0 - sum_t).max(0.0)));
        rows
    } else {
        vec![(v, 1.0)]
    };
    plan.point(weights, id, pos)
}

struct KiteCap {
    center: u32,
    left: u32,
    right: u32,
    left_shoulder: u32,
    right_shoulder: u32,
}

fn create_kite_cap(
    plan: &mut Plan<'_>,
    [v_end, v_adj]: Edge,
    (f_left, f_right): (usize, usize),
    half_width: f32,
    both_ends_interior: bool,
    clamp: &mut ClampTracker,
) -> Result<KiteCap, String> {
    if plan.faces[f_left].corners.len() != 4 || plan.faces[f_right].corners.len() != 4 {
        return Err("all-quad interior bevel termination requires quad end faces".into());
    }
    let p_end = Vec3::from(plan.old.positions[v_end as usize]);
    let p_adj = Vec3::from(plan.old.positions[v_adj as usize]);
    let edge_len = (p_adj - p_end).length();
    let max_t = if both_ends_interior {
        DOUBLE_KITE_MAX_FRAC
    } else {
        MAX_EDGE_FRAC
    };
    // MIN_KITE_FRAC is an intentional lower floor for interior termination, not width overflow.
    let t_c = if edge_len > 1e-12 {
        clamp.record(half_width, max_t * edge_len, false);
        (half_width / edge_len).clamp(MIN_KITE_FRAC, max_t)
    } else {
        clamp.record(half_width, 0.0, true);
        MIN_KITE_FRAC
    };

    let c_id = element_id(&[plan.step, plan.ids[v_end as usize], plan.ids[v_adj as usize], 1]);
    let center = plan.point(
        vec![(v_end, 1.0 - t_c), (v_adj, t_c)],
        c_id,
        p_end.lerp(p_adj, t_c).to_array(),
    );

    let (b_l, q_l) = face_shoulder_pair(plan, f_left, v_end, v_adj)?;
    let (b_r, q_r) = face_shoulder_pair(plan, f_right, v_end, v_adj)?;

    let left = bilinear_kite_vertex(plan, f_left, v_end, v_adj, b_l, q_l, t_c, half_width, clamp);
    let right = bilinear_kite_vertex(plan, f_right, v_end, v_adj, b_r, q_r, t_c, half_width, clamp);

    Ok(KiteCap {
        center,
        left,
        right,
        left_shoulder: b_l,
        right_shoulder: b_r,
    })
}

fn face_shoulder_pair(plan: &Plan<'_>, f: usize, v_end: u32, v_adj: u32) -> Result<(u32, u32), String> {
    let (prev_end, next_end) = plan.face_neighbors(f, v_end);
    let b = if prev_end == v_adj {
        next_end
    } else if next_end == v_adj {
        prev_end
    } else {
        return Err("terminal chain edge missing on adjacent face".into());
    };
    let (prev_adj, next_adj) = plan.face_neighbors(f, v_adj);
    let q = if prev_adj == v_end {
        next_adj
    } else if next_adj == v_end {
        prev_adj
    } else {
        return Err("terminal chain edge missing on adjacent face".into());
    };
    if b == q {
        return Err("all-quad interior bevel termination requires quad end faces".into());
    }
    Ok((b, q))
}

#[allow(clippy::too_many_arguments)]
fn bilinear_kite_vertex(
    plan: &mut Plan<'_>,
    f: usize,
    v_end: u32,
    v_adj: u32,
    b: u32,
    q: u32,
    t_c: f32,
    half_width: f32,
    clamp: &mut ClampTracker,
) -> u32 {
    let p_end = Vec3::from(plan.old.positions[v_end as usize]);
    let p_adj = Vec3::from(plan.old.positions[v_adj as usize]);
    let p_b = Vec3::from(plan.old.positions[b as usize]);
    let p_q = Vec3::from(plan.old.positions[q as usize]);

    let min_trans = (p_b - p_end).length().min((p_q - p_adj).length());
    let s = if min_trans > 1e-12 {
        clamp.record(half_width, MAX_EDGE_FRAC * min_trans, false);
        (half_width / min_trans).clamp(0.0, MAX_EDGE_FRAC)
    } else {
        clamp.record(half_width, 0.0, true);
        0.0
    };

    let w_end = (1.0 - t_c) * (1.0 - s);
    let w_adj = t_c * (1.0 - s);
    let w_b = (1.0 - t_c) * s;
    let w_q = t_c * s;
    let pos = (p_end * w_end + p_adj * w_adj + p_b * w_b + p_q * w_q).to_array();
    let id = element_id(&[plan.step, plan.ids[v_end as usize], plan.old.face_ids[f], 2]);
    let weights: Vec<(u32, f32)> = [(v_end, w_end), (v_adj, w_adj), (b, w_b), (q, w_q)]
        .into_iter()
        .filter(|&(_, w)| w > 0.0)
        .collect();
    plan.point(weights, id, pos)
}

struct BevelState {
    corner_remap: BTreeMap<(usize, u32), u32>,
    touched_faces: BTreeSet<usize>,
    flank_left: Vec<Option<u32>>,
    flank_right: Vec<Option<u32>>,
    flank_vertices: Vec<u64>,
    bevel_faces: Vec<u64>,
    clamp: ClampTracker,
}

fn split_chain_vertices(
    plan: &mut Plan<'_>,
    vertices: &[u32],
    side_faces: &[(usize, usize)],
    fans: &[VertexFan],
    closed: bool,
    half_width: f32,
    uv_uniform: &[bool],
) -> Result<BevelState, String> {
    let n_verts = vertices.len();
    let n_edges = side_faces.len();
    let start_interior = !closed && fans[0].closed;
    let end_interior = !closed && fans[n_verts - 1].closed;
    let mut state = BevelState {
        corner_remap: BTreeMap::new(),
        touched_faces: BTreeSet::new(),
        flank_left: vec![None; n_verts],
        flank_right: vec![None; n_verts],
        flank_vertices: Vec::new(),
        bevel_faces: Vec::new(),
        clamp: ClampTracker::new(),
    };

    for idx in 0..n_verts {
        let v = vertices[idx];
        let is_start = !closed && idx == 0;
        let is_end = !closed && idx == n_verts - 1;
        if (is_start && start_interior) || (is_end && end_interior) {
            continue;
        }
        let (left_sector, right_sector, v_l, v_r) = if is_start {
            let (l_f, r_f) = side_faces[0];
            let (ls, rs) = boundary_endpoint_sectors(&fans[idx], l_f, r_f, true)?;
            let (b_in, _) = plan.face_neighbors(ls[ls.len() - 1], v);
            let (_, b_out) = plan.face_neighbors(rs[0], v);
            let vl = create_boundary_flank(plan, v, &ls, b_in, half_width, uv_uniform, &mut state.clamp);
            let vr = create_boundary_flank(plan, v, &rs, b_out, half_width, uv_uniform, &mut state.clamp);
            (ls, rs, vl, vr)
        } else if is_end {
            let (l_f, r_f) = side_faces[n_edges - 1];
            let (ls, rs) = boundary_endpoint_sectors(&fans[idx], l_f, r_f, false)?;
            let (_, b_out) = plan.face_neighbors(ls[0], v);
            let (b_in, _) = plan.face_neighbors(rs[rs.len() - 1], v);
            let vl = create_boundary_flank(plan, v, &ls, b_out, half_width, uv_uniform, &mut state.clamp);
            let vr = create_boundary_flank(plan, v, &rs, b_in, half_width, uv_uniform, &mut state.clamp);
            (ls, rs, vl, vr)
        } else {
            let prev_edge = if idx == 0 { n_edges - 1 } else { idx - 1 };
            let (l_in, r_in) = side_faces[prev_edge];
            let (l_out, r_out) = side_faces[idx];
            let (ls, rs) = interior_sectors(plan, v, &fans[idx], l_in, r_in, l_out, r_out)?;
            let vl = create_interior_flank(plan, v, &ls, half_width, uv_uniform, &mut state.clamp);
            let vr = create_interior_flank(plan, v, &rs, half_width, uv_uniform, &mut state.clamp);
            (ls, rs, vl, vr)
        };

        state.flank_left[idx] = Some(v_l);
        state.flank_right[idx] = Some(v_r);
        state.flank_vertices.push(plan.ids[v_l as usize]);
        state.flank_vertices.push(plan.ids[v_r as usize]);
        for f in left_sector {
            state.corner_remap.insert((f, v), v_l);
            state.touched_faces.insert(f);
        }
        for f in right_sector {
            state.corner_remap.insert((f, v), v_r);
            state.touched_faces.insert(f);
        }
    }
    Ok(state)
}

#[allow(clippy::too_many_arguments)]
fn attach_kite_cap(
    plan: &mut Plan<'_>,
    state: &mut BevelState,
    chain_verts: &BTreeSet<u32>,
    v_end: u32,
    v_adj: u32,
    f_l: usize,
    f_r: usize,
    half_width: f32,
    single_edge_both: bool,
    is_start: bool,
) -> Result<KiteCap, String> {
    let cap = create_kite_cap(
        plan,
        [v_end, v_adj],
        (f_l, f_r),
        half_width,
        single_edge_both,
        &mut state.clamp,
    )?;
    if chain_verts.contains(&cap.left_shoulder) || chain_verts.contains(&cap.right_shoulder) {
        return Err("bevel chain folds back onto an interior endpoint's adjacent shoulder vertex".into());
    }
    state.corner_remap.insert((f_l, v_end), cap.left);
    state.corner_remap.insert((f_r, v_end), cap.right);
    state.touched_faces.insert(f_l);
    state.touched_faces.insert(f_r);
    state.flank_vertices.push(plan.ids[cap.left as usize]);
    state.flank_vertices.push(plan.ids[cap.right as usize]);
    if is_start {
        state
            .bevel_faces
            .push(plan.add_id(vec![v_end, cap.center, cap.left, cap.left_shoulder], &[f_l]));
        state
            .bevel_faces
            .push(plan.add_id(vec![cap.right_shoulder, cap.right, cap.center, v_end], &[f_r]));
    } else {
        state
            .bevel_faces
            .push(plan.add_id(vec![cap.center, v_end, cap.left_shoulder, cap.left], &[f_l]));
        state
            .bevel_faces
            .push(plan.add_id(vec![cap.right, cap.right_shoulder, v_end, cap.center], &[f_r]));
    }
    Ok(cap)
}

fn emit_strip_faces(
    plan: &mut Plan<'_>,
    state: &mut BevelState,
    vertices: &[u32],
    side_faces: &[(usize, usize)],
    start_cap: Option<&KiteCap>,
    end_cap: Option<&KiteCap>,
    segments: usize,
) {
    let n_verts = vertices.len();
    let n_edges = side_faces.len();
    for (k, &(f_l, f_r)) in side_faces.iter().enumerate() {
        let a_idx = k;
        let b_idx = (k + 1) % n_verts;
        let (a_l, a_c, a_r) = if k == 0
            && let Some(cap) = start_cap
        {
            (cap.left, cap.center, cap.right)
        } else {
            (
                state.flank_left[a_idx].expect("split start left"),
                vertices[a_idx],
                state.flank_right[a_idx].expect("split start right"),
            )
        };
        let (b_l, b_c, b_r) = if k + 1 == n_edges
            && let Some(cap) = end_cap
        {
            (cap.left, cap.center, cap.right)
        } else {
            (
                state.flank_left[b_idx].expect("split end left"),
                vertices[b_idx],
                state.flank_right[b_idx].expect("split end right"),
            )
        };
        if segments == 1 {
            state
                .bevel_faces
                .push(plan.add_id(vec![a_r, b_r, b_l, a_l], &[f_l, f_r]));
        } else {
            state.bevel_faces.push(plan.add_id(vec![a_c, b_c, b_l, a_l], &[f_l]));
            state.bevel_faces.push(plan.add_id(vec![a_r, b_r, b_c, a_c], &[f_r]));
        }
    }
}

fn build_center_vertices(
    plan: &Plan<'_>,
    vertices: &[u32],
    start_cap: Option<&KiteCap>,
    end_cap: Option<&KiteCap>,
    segments: usize,
) -> Vec<u64> {
    if segments != 2 {
        return Vec::new();
    }
    let n_verts = vertices.len();
    let mut center = Vec::with_capacity(n_verts + 2);
    center.push(plan.ids[vertices[0] as usize]);
    if let Some(cap) = start_cap {
        center.push(plan.ids[cap.center as usize]);
    }
    for &v in &vertices[1..n_verts - 1] {
        center.push(plan.ids[v as usize]);
    }
    if let Some(cap) = end_cap {
        center.push(plan.ids[cap.center as usize]);
    }
    center.push(plan.ids[vertices[n_verts - 1] as usize]);
    center
}

fn note_single_segment_seams(plan: &mut Plan<'_>, edges: &[Edge]) {
    for &e in edges {
        plan.note_seam_crossing(e);
    }
}

struct BevelOutput {
    center_vertices: Vec<u64>,
    flank_vertices: Vec<u64>,
    bevel_faces: Vec<u64>,
    clamped_vertices: usize,
    max_width_m: f32,
}

fn build_bevel_details(out: &BevelOutput, width_m: f32) -> serde_json::Value {
    let max_width_m = if out.max_width_m.is_finite() {
        out.max_width_m
    } else {
        0.0
    };
    let mut details = json!({
        "center_vertices": out.center_vertices,
        "flank_vertices": out.flank_vertices,
        "bevel_faces": out.bevel_faces,
        "clamped_vertices": out.clamped_vertices,
        "max_width_m": max_width_m,
    });
    if out.clamped_vertices > 0 {
        let msg = format!(
            "bevel width_m ({width_m:.6} m) exceeded local face span at {} vertex(es) and was clamped; \
             max unclamped width_m is {max_width_m:.6} m",
            out.clamped_vertices
        );
        details["warnings"] = json!([msg]);
    }
    details
}

fn bevel_single(
    plan: &mut Plan<'_>,
    vertices: &[u32],
    width_m: f32,
    closed: bool,
    segments: usize,
) -> Result<BevelOutput, String> {
    if !width_m.is_finite() || width_m <= 0.0 {
        return Err("bevel width_m must be finite and strictly positive".into());
    }
    if segments != 1 && segments != 2 {
        return Err(format!("bevel segments must be 1 or 2, got {segments}"));
    }
    let edges = chain(vertices, closed)?;
    let n_verts = vertices.len();
    let n_edges = edges.len();
    let half_width = 0.5 * width_m;

    let mut side_faces = Vec::with_capacity(n_edges);
    for &e in &edges {
        side_faces.push(edge_side_faces(plan, e)?);
    }
    if segments == 1 {
        note_single_segment_seams(plan, &edges);
    }

    let vert_faces = plan.vertex_faces();
    let uv_uniform = plan.uv_uniform_flags(&vert_faces);
    let mut fans = Vec::with_capacity(n_verts);
    for &v in vertices {
        fans.push(plan.vertex_fan(v, &vert_faces)?);
    }

    let start_interior = !closed && fans[0].closed;
    let end_interior = !closed && fans[n_verts - 1].closed;
    if segments == 1 && (start_interior || end_interior) {
        return Err(
            "bevel with segments=1 requires a closed loop or boundary-to-boundary open chain; \
             use segments=2 for all-quad termination at interior endpoints"
                .into(),
        );
    }

    let mut state = split_chain_vertices(plan, vertices, &side_faces, &fans, closed, half_width, &uv_uniform)?;
    let chain_verts: BTreeSet<u32> = vertices.iter().copied().collect();
    let single_edge_both = n_edges == 1 && start_interior && end_interior;

    let start_cap = if start_interior {
        let (f_l, f_r) = side_faces[0];
        Some(attach_kite_cap(
            plan,
            &mut state,
            &chain_verts,
            vertices[0],
            vertices[1],
            f_l,
            f_r,
            half_width,
            single_edge_both,
            true,
        )?)
    } else {
        None
    };

    let end_cap = if end_interior {
        let (f_l, f_r) = side_faces[n_edges - 1];
        Some(attach_kite_cap(
            plan,
            &mut state,
            &chain_verts,
            vertices[n_verts - 1],
            vertices[n_verts - 2],
            f_l,
            f_r,
            half_width,
            single_edge_both,
            false,
        )?)
    } else {
        None
    };

    for &f in &state.touched_faces {
        plan.remove(f)?;
        let remapped: Vec<u32> = plan.faces[f]
            .corners
            .iter()
            .map(|&v| state.corner_remap.get(&(f, v)).copied().unwrap_or(v))
            .collect();
        plan.add(remapped, &[f]);
    }

    emit_strip_faces(
        plan,
        &mut state,
        vertices,
        &side_faces,
        start_cap.as_ref(),
        end_cap.as_ref(),
        segments,
    );

    let center_vertices = build_center_vertices(plan, vertices, start_cap.as_ref(), end_cap.as_ref(), segments);
    Ok(BevelOutput {
        center_vertices,
        flank_vertices: state.flank_vertices,
        bevel_faces: state.bevel_faces,
        clamped_vertices: state.clamp.clamped_vertices,
        max_width_m: state.clamp.max_width_m,
    })
}

pub fn bevel(plan: &mut Plan<'_>, vertices: &[u32], width_m: f32, closed: bool, segments: usize) -> Result<(), String> {
    let out = bevel_single(plan, vertices, width_m, closed, segments)?;
    plan.details = build_bevel_details(&out, width_m);
    Ok(())
}

pub fn bevel_mirrored(
    plan: &mut Plan<'_>,
    vertices: &[u32],
    width_m: f32,
    closed: bool,
    segments: usize,
) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    let edges = chain(vertices, closed)?;
    match sym.classify_edges(plan, &edges) {
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: bevel selection partially overlaps its mirror across X=0; \
             select one side or the full symmetric chain"
                .into(),
        ),
        MirrorRelation::SelfSymmetric => bevel(plan, vertices, width_m, closed, segments),
        MirrorRelation::Disjoint => {
            let m_verts = sym.mirror_vertices(vertices);
            if !closed && vertices.len() >= 2 {
                let start_shared = vertices[0] == m_verts[0];
                let end_shared = vertices[vertices.len() - 1] == m_verts[m_verts.len() - 1];
                if start_shared && end_shared {
                    let mut combined = vertices.to_vec();
                    combined.extend(m_verts[1..m_verts.len() - 1].iter().rev().copied());
                    return bevel(plan, &combined, width_m, true, segments);
                }
                if start_shared {
                    let mut combined: Vec<u32> = m_verts[1..].iter().rev().copied().collect();
                    combined.extend_from_slice(vertices);
                    return bevel(plan, &combined, width_m, false, segments);
                }
                if end_shared {
                    let mut combined = vertices.to_vec();
                    combined.extend(m_verts[..m_verts.len() - 1].iter().rev().copied());
                    return bevel(plan, &combined, width_m, false, segments);
                }
            }
            if vertices.iter().any(|v| m_verts.contains(v)) {
                return Err("mirror=true: bevel chain shares an interior vertex with its mirror across X=0".into());
            }
            let mut out = bevel_single(plan, vertices, width_m, closed, segments)?;
            let other = bevel_single(plan, &m_verts, width_m, closed, segments)
                .map_err(|e| format!("mirror=true: mirrored bevel conflict ({e})"))?;
            out.center_vertices.extend(other.center_vertices);
            out.flank_vertices.extend(other.flank_vertices);
            out.bevel_faces.extend(other.bevel_faces);
            out.clamped_vertices += other.clamped_vertices;
            out.max_width_m = out.max_width_m.min(other.max_width_m);
            plan.details = build_bevel_details(&out, width_m);
            Ok(())
        }
    }
}
