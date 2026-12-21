use super::plan::{Plan, sides};
use super::strip::transition;
use crate::project::Projector;
use glam::Vec3;
use kata_model::{Mesh, element_id};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

// Advance both sides whenever possible. Among paths with the fewest triangles,
// minimize squared lengths of the new transverse edges.
pub(super) fn bridge(plan: &mut Plan<'_>, a: &[u32], b: &[u32], closed: bool, parents: &[usize]) {
    let m = a.len() - usize::from(!closed);
    let n = b.len() - usize::from(!closed);
    let mut cost = vec![vec![f32::INFINITY; n + 1]; m + 1];
    let mut path = vec![vec![(0, 0); n + 1]; m + 1];
    let at = |i: usize, j: usize| [a[i % a.len()], b[j % b.len()]];
    cost[0][0] = 0.;
    for i in 0..=m {
        for j in 0..=n {
            for (x, y) in [(1, 1), (usize::from(m > n), usize::from(n > m))] {
                if i < x || j < y || x + y == 0 {
                    continue;
                }
                let [p, q] = at(i, j).map(|k| Vec3::from(plan.positions[k as usize]));
                let v = cost[i - x][j - y] + p.distance_squared(q);
                if v < cost[i][j] {
                    cost[i][j] = v;
                    path[i][j] = (i - x, j - y);
                }
            }
        }
    }
    let (mut i, mut j) = (m, n);
    while i + j > 0 {
        let (x, y) = path[i][j];
        let [p, q] = at(x, y);
        let [r, s] = at(i, j);
        let mut face = vec![p];
        if i != x {
            face.push(r);
        }
        if j != y {
            face.push(s);
        }
        face.push(q);
        plan.add(face, &[parents[x % m]]);
        (i, j) = (x, y);
    }
}

pub(super) fn non_adjacent_slots(len: usize, count: usize, closed: bool, offset: Option<usize>) -> Vec<bool> {
    let mut slots = vec![false; len];
    if count == 0 {
        return slots;
    }
    if closed {
        let off = offset.unwrap_or(0);
        for j in 0..count {
            slots[(off + (j * len) / count) % len] = true;
        }
    } else if count == 1 {
        let pos = offset.map_or((len - 1) / 2, |o| o % len);
        slots[pos] = true;
    } else {
        let slack = len - (2 * count - 1);
        let margin = slack / (count + 1);
        let inner = slack - 2 * margin;
        for j in 0..count {
            let pos = margin + 2 * j + (j * inner) / (count - 1);
            slots[pos] = true;
        }
    }
    slots
}

fn forward_short_params(short_len: usize, layer_slots: &[Vec<bool>]) -> Vec<Vec<f32>> {
    let sl = short_len as f32;
    let mut params: Vec<Vec<f32>> = Vec::with_capacity(layer_slots.len() + 1);
    params.push((0..short_len).map(|i| i as f32).collect());
    for slots in layer_slots {
        let prev = params.last().expect("previous ring params");
        let n = prev.len();
        let mut next = Vec::with_capacity(n + 2 * slots.iter().filter(|&&b| b).count());
        for (i, &is_trans) in slots.iter().enumerate() {
            let p0 = prev[i];
            let p1 = if i + 1 < n { prev[i + 1] } else { prev[0] + sl };
            let span = if p1 >= p0 { p1 - p0 } else { p1 + sl - p0 };
            next.push(p0);
            if is_trans {
                next.push((p0 + span / 3.0) % sl);
                next.push((p0 + 2.0 * span / 3.0) % sl);
            }
        }
        params.push(next);
    }
    params
}

fn wrap_index(value: f32, n: usize) -> usize {
    let wrapped = value.rem_euclid(n as f32);
    // `rem_euclid` is guaranteed non-negative and `< n`.
    #[allow(clippy::cast_sign_loss)]
    let idx = wrapped.floor() as usize;
    idx % n
}

fn sample_poly_index(ring: &[u32], param: f32) -> [(u32, f32); 2] {
    let n = ring.len();
    let wrapped = param.rem_euclid(n as f32);
    let idx = wrap_index(wrapped, n);
    let frac = (wrapped - wrapped.floor()).clamp(0.0, 1.0);
    [(ring[idx], 1.0 - frac), (ring[(idx + 1) % n], frac)]
}

fn closest_poly_param(plan: &Plan<'_>, ring: &[u32], target: Vec3) -> f32 {
    let n = ring.len();
    let mut best_dist_sq = f32::INFINITY;
    let mut best_param = 0.0f32;
    for i in 0..n {
        let a = Vec3::from(plan.positions[ring[i] as usize]);
        let b = Vec3::from(plan.positions[ring[(i + 1) % n] as usize]);
        let ab = b - a;
        let len_sq = ab.length_squared();
        let t = if len_sq > 0.0 {
            ((target - a).dot(ab) / len_sq).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let proj = a + ab * t;
        let d2 = target.distance_squared(proj);
        if d2 < best_dist_sq {
            best_dist_sq = d2;
            best_param = (i as f32 + t) % (n as f32);
        }
    }
    best_param
}

fn eval_poly_index(plan: &Plan<'_>, ring: &[u32], param: f32) -> Vec3 {
    let [s0, s1] = sample_poly_index(ring, param);
    Vec3::from(plan.positions[s0.0 as usize]) * s0.1 + Vec3::from(plan.positions[s1.0 as usize]) * s1.1
}

// Project a point on `short` onto the closed polyline `long`. At corners of `short`, averaging the
// forward cyclic projections of equal-length before/after offsets lands on the matching corner of
// `long` instead of collapsing onto a single wall.
fn project_short_to_long(plan: &Plan<'_>, short: &[u32], long: &[u32], s_param: f32) -> f32 {
    let ll = long.len() as f32;
    let n = short.len();
    let frac = (s_param - s_param.round()).abs();
    if frac < 1e-3 {
        let i = wrap_index(s_param.round(), n);
        let cur = Vec3::from(plan.positions[short[i] as usize]);
        let prev = Vec3::from(plan.positions[short[(i + n - 1) % n] as usize]);
        let next = Vec3::from(plan.positions[short[(i + 1) % n] as usize]);
        let d_prev = prev - cur;
        let d_next = next - cur;
        let len_prev = d_prev.length();
        let len_next = d_next.length();
        if len_prev > 0.0 && len_next > 0.0 {
            let step = 0.05 * len_prev.min(len_next);
            let p_prev = cur + d_prev * (step / len_prev);
            let p_next = cur + d_next * (step / len_next);
            let t_prev = closest_poly_param(plan, long, p_prev);
            let t_next = closest_poly_param(plan, long, p_next);
            let delta = (t_next - t_prev).rem_euclid(ll);
            if delta <= ll * 0.5 {
                return 0.5f32.mul_add(delta, t_prev).rem_euclid(ll);
            }
        }
    }
    closest_poly_param(plan, long, eval_poly_index(plan, short, s_param))
}

fn closed_ray_cost(plan: &Plan<'_>, short: &[u32], long: &[u32], short_params: &[f32], shift: usize) -> f32 {
    let ll = long.len();
    short_params
        .iter()
        .enumerate()
        .map(|(j, &param)| {
            let p = eval_poly_index(plan, short, param);
            let q = Vec3::from(plan.positions[long[(j + shift) % ll] as usize]);
            p.distance_squared(q)
        })
        .sum()
}

fn best_shift_for_params(plan: &Plan<'_>, short: &[u32], long: &[u32], short_params: &[f32]) -> (usize, f32) {
    (0..long.len())
        .map(|shift| (shift, closed_ray_cost(plan, short, long, short_params, shift)))
        .min_by(|a, b| a.1.total_cmp(&b.1))
        .unwrap_or((0, 0.0))
}

fn sample_ring(plan: &Plan<'_>, ring: &[u32], closed: bool, u: f32) -> [(u32, f32); 2] {
    let edges = ring.len() - usize::from(!closed);
    let path: Vec<_> = if closed {
        ring.iter().copied().chain(std::iter::once(ring[0])).collect()
    } else {
        ring.to_vec()
    };
    let ends = crate::polyline::arc_lengths(&path, |p, q| {
        Vec3::from(plan.positions[p as usize]).distance(plan.positions[q as usize].into())
    });
    let total = ends[edges];
    if total <= 0.0 {
        let pos = u.clamp(0.0, 1.0) * edges as f32;
        let idx = (0..edges).rfind(|&k| k as f32 <= pos).unwrap_or(0);
        return [(ring[idx], 1.0), (ring[(idx + 1) % ring.len()], 0.0)];
    }
    let target = (u.clamp(0.0, 1.0)) * total;
    let k = (ends.partition_point(|&e| e <= target).saturating_sub(1)).min(edges - 1);
    let span = ends[k + 1] - ends[k];
    let frac = if span > 0.0 {
        ((target - ends[k]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    [(path[k], 1.0 - frac), (path[k + 1], frac)]
}

fn emit_layer(
    plan: &mut Plan<'_>,
    short: &[u32],
    long: &[u32],
    closed: bool,
    a_is_long: bool,
    parents: &[usize],
    slots: &[bool],
) {
    let cs = short.len() - usize::from(!closed);
    let long_at = |idx: usize| long[idx % long.len()];
    let mut li = 0usize;
    for (si, &is_trans) in slots.iter().enumerate() {
        let parent = parents[(si * parents.len()) / cs];
        let r = short[si];
        let s = short[(si + 1) % short.len()];
        if is_trans {
            let [p, u, v, q] = [0, 1, 2, 3].map(|d| long_at(li + d));
            if a_is_long {
                transition(plan, parent, [p, q, s, r], u, v);
            } else {
                transition(plan, parent, [q, p, r, s], v, u);
            }
            li += 3;
        } else {
            let p = long_at(li);
            let q = long_at(li + 1);
            if a_is_long {
                plan.add(vec![p, q, s, r], &[parent]);
            } else {
                plan.add(vec![r, s, q, p], &[parent]);
            }
            li += 1;
        }
    }
}

fn emit_open_arch(plan: &mut Plan<'_>, short: &[u32], long: &[u32], a_is_long: bool, parents: &[usize]) {
    let s_edges = short.len() - 1;
    let l_edges = long.len() - 1;
    let k = (l_edges - s_edges) / 2;
    let seed = element_id(&[
        plan.step,
        plan.ids[short[0] as usize],
        plan.ids[short[s_edges] as usize],
        plan.ids[long[0] as usize],
        plan.ids[long[l_edges] as usize],
    ]);

    let mut rows: Vec<Vec<u32>> = Vec::with_capacity(k + 1);
    rows.push(short.to_vec());
    for r in 0..k {
        let alpha = (r + 1) as f32 / (k + 1) as f32;
        let mut row = Vec::with_capacity(s_edges + 1);
        for i in 0..=s_edges {
            let id = element_id(&[seed, r as u64, i as u64]);
            let v = if i == 0 {
                plan.blend(
                    &[(short[0], 1.0 - alpha), (long[k], alpha * 0.5), (long[r], alpha * 0.5)],
                    id,
                )
            } else if i == s_edges {
                plan.blend(
                    &[
                        (short[s_edges], 1.0 - alpha),
                        (long[k + s_edges], alpha * 0.5),
                        (long[l_edges - r], alpha * 0.5),
                    ],
                    id,
                )
            } else {
                plan.blend(&[(short[i], 1.0 - alpha), (long[k + i], alpha)], id)
            };
            row.push(v);
        }
        rows.push(row);
    }

    let mut emit = |mut quad: Vec<u32>, parent: usize| {
        if !a_is_long {
            quad.reverse();
        }
        plan.add(quad, &[parent]);
    };
    let last_parent = parents[parents.len() - 1];
    for r in 0..k {
        let prev = &rows[r];
        let cur = &rows[r + 1];
        emit(vec![long[r], long[r + 1], cur[0], prev[0]], parents[0]);
        emit(
            vec![long[l_edges - 1 - r], long[l_edges - r], prev[s_edges], cur[s_edges]],
            last_parent,
        );
        for i in 0..s_edges {
            let parent = parents[(i * parents.len()) / s_edges];
            emit(vec![prev[i], cur[i], cur[i + 1], prev[i + 1]], parent);
        }
    }
    let inner = &rows[k];
    for i in 0..s_edges {
        let parent = parents[(i * parents.len()) / s_edges];
        emit(vec![long[k + i], long[k + i + 1], inner[i + 1], inner[i]], parent);
    }
}

// Emit a 1:1 buffer strip along `short` sharing `long`'s endpoints (avoiding T-junctions
// on partial interior chains), then expand into an arch so `short` endpoints take only 1 quad.
fn emit_buffered_open_arch(plan: &mut Plan<'_>, short: &[u32], long: &[u32], a_is_long: bool, parents: &[usize]) {
    let s = short.len() - 1;
    let l = long.len() - 1;
    let k = (l - s) / 2;
    let seed = element_id(&[
        plan.step,
        plan.ids[short[0] as usize],
        plan.ids[short[s] as usize],
        plan.ids[long[0] as usize],
        plan.ids[long[l] as usize],
        u64::from_le_bytes(*b"buf_arch"),
    ]);

    let t_b = 1.0 / (k + 2) as f32;
    let mut buf = Vec::with_capacity(s + 1);
    buf.push(long[0]);
    for (i, &sv) in short.iter().enumerate().take(s).skip(1) {
        let u = i as f32 / s as f32;
        let [l0, l1] = sample_ring(plan, long, false, u);
        let id = element_id(&[seed, 0, i as u64]);
        buf.push(plan.blend(&[(sv, 1.0 - t_b), (l0.0, t_b * l0.1), (l1.0, t_b * l1.1)], id));
    }
    buf.push(long[l]);

    let emit = |plan: &mut Plan<'_>, mut quad: Vec<u32>, parent: usize| {
        if !a_is_long {
            quad.reverse();
        }
        plan.add(quad, &[parent]);
    };
    let last_parent = parents[parents.len() - 1];
    for i in 0..s {
        let parent = parents[(i * parents.len()) / s];
        emit(plan, vec![buf[i], buf[i + 1], short[i + 1], short[i]], parent);
    }

    let long_inner = &long[1..l];
    let a_b = k as f32 / (k + 1) as f32;
    let a_2 = 0.3 * (1.0 - a_b);
    let a_1 = 0.7 * (1.0 - a_b);
    let a_mid = 0.85 * a_b;
    let mut mid = Vec::with_capacity(s + 1);
    for i in 0..=s {
        let id = element_id(&[seed, 1, i as u64]);
        let v = if i == 0 {
            plan.blend(&[(long[1], a_1), (long[2], a_2), (buf[1], a_b)], id)
        } else if i == s {
            plan.blend(&[(long[l - 1], a_1), (long[l - 2], a_2), (buf[s - 1], a_b)], id)
        } else {
            let u = i as f32 / s as f32;
            let [l0, l1] = sample_ring(plan, long_inner, false, u);
            let [b0, b1] = if s == 2 {
                [(buf[1], 1.0), (buf[1], 0.0)]
            } else {
                sample_ring(plan, &buf[1..s], false, u)
            };
            plan.blend(
                &[
                    (l0.0, (1.0 - a_mid) * l0.1),
                    (l1.0, (1.0 - a_mid) * l1.1),
                    (b0.0, a_mid * b0.1),
                    (b1.0, a_mid * b1.1),
                ],
                id,
            )
        };
        mid.push(v);
    }

    emit(plan, vec![long[0], long[1], mid[0], buf[1]], parents[0]);
    emit(plan, vec![long[l - 1], long[l], buf[s - 1], mid[s]], last_parent);
    if s == 2 {
        emit(plan, vec![mid[0], mid[1], mid[2], buf[1]], parents[parents.len() / 2]);
    } else {
        let mut slots = vec![false; s - 2];
        slots[(s - 2) / 2] = true;
        emit_layer(plan, &buf[1..s], &mid, false, a_is_long, parents, &slots);
    }

    if k == 1 {
        for i in 0..s {
            let parent = parents[(i * parents.len()) / s];
            emit(plan, vec![long_inner[i], long_inner[i + 1], mid[i + 1], mid[i]], parent);
        }
    } else {
        emit_open_arch(plan, &mid, long_inner, a_is_long, parents);
    }
}

fn optimize_closed_layers(
    plan: &Plan<'_>,
    short: &[u32],
    long: &[u32],
    counts: &[usize],
    slot_offset: Option<usize>,
) -> (Vec<Vec<bool>>, Vec<Vec<f32>>, usize) {
    let short_edges = short.len();
    let layers = counts.len() - 1;
    let mut layer_slots: Vec<Vec<bool>> = (0..layers)
        .map(|r| {
            let t = (counts[r + 1] - counts[r]) / 2;
            let offset = if r == 0 { slot_offset } else { Some(r % 2) };
            non_adjacent_slots(counts[r], t, true, offset)
        })
        .collect();

    let mut s_params = forward_short_params(short_edges, &layer_slots);
    let (mut best_shift, mut best_cost) = best_shift_for_params(plan, short, long, &s_params[layers]);

    // When the caller did not pin layer-0 slots, optimize transition offsets per layer so
    // transitions align with the sides where `long` actually has extra edges (avoiding corner folds).
    for _pass in 0..2 {
        let mut improved = false;
        for r in 0..layers {
            let t = (counts[r + 1] - counts[r]) / 2;
            if t == 0 || (r == 0 && slot_offset.is_some()) {
                continue;
            }
            let mut best_layer = layer_slots[r].clone();
            for cand_off in 0..counts[r] {
                layer_slots[r] = non_adjacent_slots(counts[r], t, true, Some(cand_off));
                let cand_params = forward_short_params(short_edges, &layer_slots);
                let (shift, cost) = best_shift_for_params(plan, short, long, &cand_params[layers]);
                if cost + 1e-6 < best_cost {
                    best_cost = cost;
                    best_shift = shift;
                    best_layer.clone_from(&layer_slots[r]);
                    s_params = cand_params;
                    improved = true;
                }
            }
            layer_slots[r] = best_layer;
        }
        if !improved {
            break;
        }
    }
    (layer_slots, s_params, best_shift)
}

/// Bridge two polylines or closed loops using 100% quad transitions without valence >= 6 poles.
pub(super) fn bridge_quad(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    closed: bool,
    parents: &[usize],
    slot_offset: Option<usize>,
    buffer_short: bool,
) -> Result<(), String> {
    let m = a.len() - usize::from(!closed);
    let n = b.len() - usize::from(!closed);
    if closed && (m < 3 || n < 3) {
        return Err("all_quad closed bridge requires rings with at least 3 edges".into());
    }
    if !closed && (m < 1 || n < 1) {
        return Err("all_quad open bridge requires chains with at least 1 edge".into());
    }
    if !(m + n).is_multiple_of(2) {
        return Err(format!(
            "all_quad bridge requires matching boundary parity (got {m} vs {n} edges)"
        ));
    }
    if m == n {
        let slots = vec![false; m];
        if closed {
            let short_params: Vec<f32> = (0..m).map(|i| i as f32).collect();
            let (shift, _) = best_shift_for_params(plan, b, a, &short_params);
            let mut aligned_a = a.to_vec();
            aligned_a.rotate_left(shift);
            emit_layer(plan, b, &aligned_a, true, true, parents, &slots);
        } else {
            emit_layer(plan, b, a, false, true, parents, &slots);
        }
        return Ok(());
    }

    let a_is_long = m > n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    let long_edges = m.max(n);
    let short_edges = m.min(n);
    let diff_pairs = (long_edges - short_edges) / 2;

    if !closed {
        if buffer_short && short_edges >= 2 {
            emit_buffered_open_arch(plan, short, long, a_is_long, parents);
        } else if !buffer_short && diff_pairs <= short_edges.div_ceil(2) {
            let slots = non_adjacent_slots(short_edges, diff_pairs, false, slot_offset);
            emit_layer(plan, short, long, false, a_is_long, parents, &slots);
        } else {
            emit_open_arch(plan, short, long, a_is_long, parents);
        }
        return Ok(());
    }

    let mut counts = vec![short_edges];
    if buffer_short {
        counts.push(short_edges);
    }
    while *counts.last().expect("ring count") < long_edges {
        let cur = *counts.last().expect("ring count");
        let max_t = cur / 2;
        let need_t = (long_edges - cur) / 2;
        counts.push(cur + 2 * need_t.min(max_t));
    }

    let layers = counts.len() - 1;
    let (layer_slots, s_params, best_shift) = optimize_closed_layers(plan, short, long, &counts, slot_offset);
    let mut aligned_long = long.to_vec();
    aligned_long.rotate_left(best_shift);

    let seed = element_id(&[
        plan.step,
        plan.ids[short[0] as usize],
        plan.ids[aligned_long[0] as usize],
        u64::from(a_is_long),
        u64::from(buffer_short),
    ]);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(counts.len());
    rings.push(short.to_vec());
    for (r, &count) in counts.iter().enumerate().take(layers).skip(1) {
        let alpha = r as f32 / layers as f32;
        let mut ring = Vec::with_capacity(count);
        for (i, &sp) in s_params[r].iter().enumerate().take(count) {
            let lp = project_short_to_long(plan, short, &aligned_long, sp);
            let [s0, s1] = sample_poly_index(short, sp);
            let [l0, l1] = sample_poly_index(&aligned_long, lp);
            let weights = [
                (s0.0, (1.0 - alpha) * s0.1),
                (s1.0, (1.0 - alpha) * s1.1),
                (l0.0, alpha * l0.1),
                (l1.0, alpha * l1.1),
            ];
            let id = element_id(&[seed, r as u64, i as u64]);
            ring.push(plan.blend(&weights, id));
        }
        rings.push(ring);
    }
    rings.push(aligned_long);

    for (r, slots) in layer_slots.iter().enumerate() {
        emit_layer(plan, &rings[r], &rings[r + 1], true, a_is_long, parents, slots);
    }
    Ok(())
}

fn boundary(polys: &[Vec<u32>], internal: impl Fn([u32; 2]) -> Result<(), String>) -> Result<Vec<u32>, String> {
    let mut edges = BTreeSet::new();
    for poly in polys {
        for [a, b] in sides(poly) {
            if edges.remove(&[b, a]) {
                internal([a, b])?;
            } else {
                edges.insert([a, b]);
            }
        }
    }
    let mut next: BTreeMap<_, _> = edges.iter().copied().map(Into::into).collect();
    let mut row = vec![*next.keys().next().ok_or("patch has no border")?];
    while let Some(i) = next.remove(row.last().expect("first vertex")) {
        if i == row[0] && edges.len() == row.len() {
            return Ok(row);
        }
        row.push(i);
    }
    Err("give a consistently wound patch with one simple border, clear of UV seams".into())
}

fn selection(plan: &Plan<'_>, ids: &[usize]) -> Result<Vec<Vec<u32>>, String> {
    if ids.is_empty() {
        return Err("select polygons".into());
    }
    ids.iter()
        .map(|&i| {
            plan.faces
                .get(i)
                .map(|p| p.corners.clone())
                .ok_or_else(|| format!("no polygon {i}"))
        })
        .collect()
}

pub fn replace(
    plan: &mut Plan<'_>,
    ids: &[usize],
    points: &[[f32; 3]],
    faces: &[Vec<u32>],
    all_quad: bool,
) -> Result<(), String> {
    let old = selection(plan, ids)?;
    let outer = boundary(&old, |edge| plan.check_seam(edge))?;
    if faces
        .iter()
        .any(|f| f.len() < 3 || f.iter().any(|&i| i as usize >= points.len()))
    {
        return Err("invalid template polygon".into());
    }
    let inner = boundary(faces, |_| Ok(()))?;
    if all_quad && !(outer.len() + inner.len()).is_multiple_of(2) {
        return Err(format!(
            "all_quad patch_replace requires matching boundary parity (hole has {} edges, patch has {} edges)",
            outer.len(),
            inner.len()
        ));
    }
    let mut source = Mesh {
        positions: plan.old.positions.clone().into(),
        ..Mesh::default()
    };
    let mut owners = Vec::new();
    let mut tris = Vec::new();
    for &i in ids {
        plan.remove(i)?;
        for tri in super::fan(&plan.faces[i].corners) {
            tris.push(tri);
            owners.push(i);
        }
    }
    source.indices = tris.into();
    let proj = Projector::new(&source, None)?;
    let step = element_id(&[plan.step, plan.old.face_ids[ids[0]]]);
    let map: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let hit = proj.closest(p).anchor;
            let rows = source.indices[hit.face as usize]
                .into_iter()
                .zip(hit.barycentric)
                .collect();
            plan.point(rows, element_id(&[step, i as u64]), p)
        })
        .collect();
    for f in faces {
        let p: Vec3 = f.iter().map(|&i| Vec3::from(points[i as usize])).sum::<Vec3>() / f.len() as f32;
        let parent = owners[proj.closest(p.to_array()).anchor.face as usize];
        plan.add(f.iter().map(|&i| map[i as usize]).collect(), &[parent]);
    }
    let mut rim: Vec<_> = inner.iter().map(|&i| map[i as usize]).collect();
    let start = Vec3::from(plan.positions[outer[0] as usize]);
    let distance = |v: u32| start.distance_squared(plan.positions[v as usize].into());
    let k = (0..rim.len())
        .min_by(|&i, &j| distance(rim[i]).total_cmp(&distance(rim[j])))
        .expect("closed rim");
    rim.rotate_left(k);
    let parents: Vec<_> = sides(&outer)
        .map(|e| {
            *ids.iter()
                .find(|&&i| sides(&plan.faces[i].corners).any(|p| p == e))
                .expect("boundary face")
        })
        .collect();
    if all_quad {
        let buffer_short = match outer.len().cmp(&rim.len()) {
            std::cmp::Ordering::Less => outer.iter().any(|&v| plan.remaining_faces(v) >= 3),
            std::cmp::Ordering::Greater => inner
                .iter()
                .any(|&v| faces.iter().filter(|f| f.contains(&v)).count() >= 3),
            std::cmp::Ordering::Equal => false,
        };
        bridge_quad(plan, &outer, &rim, true, &parents, None, buffer_short)?;
    } else {
        bridge(plan, &outer, &rim, true, &parents);
    }
    Ok(())
}

pub fn layer(plan: &mut Plan<'_>, ids: &[usize], offset: [f32; 3]) -> Result<(), String> {
    let polys = selection(plan, ids)?;
    let name = plan.region.as_ref().expect("layer region");
    let step = element_id(&[plan.step, element_id(&name.bytes().map(u64::from).collect::<Vec<_>>())]);
    let mut map = BTreeMap::new();
    let selected: BTreeSet<_> = polys.iter().flatten().copied().collect();
    for i in selected {
        let p = Vec3::from(plan.positions[i as usize]) + Vec3::from(offset);
        let id = element_id(&[step, plan.ids[i as usize]]);
        map.insert(i, plan.point(vec![(i, 1.)], id, p.to_array()));
    }
    for (&i, poly) in ids.iter().zip(&polys) {
        plan.add(poly.iter().map(|v| map[v]).collect(), &[i]);
    }
    plan.details["copies"] = json!(
        map.into_iter()
            .map(|(a, b)| [plan.ids[a as usize], plan.ids[b as usize]])
            .collect::<Vec<_>>()
    );
    Ok(())
}
