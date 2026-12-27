use super::plan::{Plan, sides};
use super::strip::transition;
use super::symmetry::{self, MirrorRelation, SymmetryMap};
use crate::project::Projector;
use glam::{DVec3, Vec3};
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

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum OpenBridgeSymmetry {
    None,
    ReverseSlots,
    Palindromic,
}

/// Place `count` non-adjacent slots palindromically (`slots[i] == slots[len - 1 - i]`) on an open chain.
pub(super) fn palindromic_non_adjacent_slots(len: usize, count: usize) -> Option<Vec<bool>> {
    let mut slots = vec![false; len];
    if count == 0 {
        return Some(slots);
    }
    let has_center = count % 2 == 1;
    if has_center && len.is_multiple_of(2) {
        return None;
    }
    let half_count = count / 2;
    let usable_prefix = if has_center || len.is_multiple_of(2) {
        (len / 2).saturating_sub(1)
    } else {
        len / 2
    };
    if half_count > usable_prefix.div_ceil(2) {
        return None;
    }
    if has_center {
        slots[len / 2] = true;
    }
    if half_count > 0 {
        let prefix = non_adjacent_slots(usable_prefix, half_count, false, None);
        for (i, &is_trans) in prefix.iter().enumerate() {
            if is_trans {
                slots[i] = true;
                slots[len - 1 - i] = true;
            }
        }
    }
    Some(slots)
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
fn emit_buffered_open_arch(
    plan: &mut Plan<'_>,
    short: &[u32],
    long: &[u32],
    a_is_long: bool,
    parents: &[usize],
    sym: OpenBridgeSymmetry,
) {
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
    } else if sym == OpenBridgeSymmetry::Palindromic && (s - 2).is_multiple_of(2) {
        emit_open_arch(plan, &buf[1..s], &mid, a_is_long, parents);
    } else {
        let mut slots = vec![false; s - 2];
        let pos = if sym == OpenBridgeSymmetry::ReverseSlots {
            (s - 2) - 1 - (s - 2) / 2
        } else {
            (s - 2) / 2
        };
        slots[pos] = true;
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

#[allow(clippy::too_many_arguments)]
fn emit_closed_layers(
    plan: &mut Plan<'_>,
    short: &[u32],
    long: &[u32],
    a_is_long: bool,
    parents: &[usize],
    layer_slots: &[Vec<bool>],
    best_shift: usize,
    buffer_short: bool,
) {
    let short_edges = short.len();
    let s_params = forward_short_params(short_edges, layer_slots);
    let layers = layer_slots.len();
    let mut aligned_long = long.to_vec();
    aligned_long.rotate_left(best_shift);

    let seed = element_id(&[
        plan.step,
        plan.ids[short[0] as usize],
        plan.ids[aligned_long[0] as usize],
        u64::from(a_is_long),
        u64::from(buffer_short),
    ]);
    let mut rings: Vec<Vec<u32>> = Vec::with_capacity(layers + 1);
    rings.push(short.to_vec());
    for (r, params) in s_params.iter().enumerate().take(layers).skip(1) {
        let alpha = r as f32 / layers as f32;
        let mut ring = Vec::with_capacity(params.len());
        for (i, &sp) in params.iter().enumerate() {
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
}

fn ring_mirror_edges(plan: &Plan<'_>, ring: &[u32]) -> Result<Vec<usize>, String> {
    let n = ring.len();
    if n < 3 {
        return Err("symmetric closed bridge requires at least 3 edges".into());
    }
    let pts: Vec<DVec3> = ring
        .iter()
        .map(|&v| {
            let p = plan.positions[v as usize];
            DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]))
        })
        .collect();
    let mut lo = DVec3::splat(f64::INFINITY);
    let mut hi = DVec3::splat(f64::NEG_INFINITY);
    for &p in &pts {
        lo = lo.min(p);
        hi = hi.max(p);
    }
    let span = (hi - lo).max_element();
    let tol = symmetry::MAX_MIRROR_GAP_M
        .min(span * symmetry::RELATIVE_MIRROR_GAP)
        .max(1e-6);
    let mut mv = vec![usize::MAX; n];
    for (i, &p) in pts.iter().enumerate() {
        let target = DVec3::new(-p.x, p.y, p.z);
        let best = pts
            .iter()
            .enumerate()
            .map(|(j, &q)| (j, (q - target).abs().max_element()))
            .filter(|&(_, d)| d <= tol)
            .min_by(|a, b| a.1.total_cmp(&b.1));
        mv[i] = best
            .ok_or_else(|| "mirror=true: closed loop is not X=0 symmetric".to_string())?
            .0;
    }
    for i in 0..n {
        if mv[mv[i]] != i {
            return Err("mirror=true: closed loop reflection is not a valid involution".into());
        }
        if (mv[(i + 1) % n] + 1) % n != mv[i] {
            return Err("mirror=true: closed loop does not reflect cleanly across X=0".into());
        }
    }
    Ok((0..n).map(|i| mv[(i + 1) % n]).collect())
}

fn expand_mirror_edges(mirror_edge: &[usize], slots: &[bool]) -> Vec<usize> {
    let mut offsets = Vec::with_capacity(mirror_edge.len());
    let mut cur = 0usize;
    for &is_trans in slots {
        offsets.push(cur);
        cur += if is_trans { 3 } else { 1 };
    }
    let mut next = vec![0usize; cur];
    for (i, &is_trans) in slots.iter().enumerate() {
        let mi = mirror_edge[i];
        let a = offsets[i];
        let b = offsets[mi];
        if is_trans {
            next[a] = b + 2;
            next[a + 1] = b + 1;
            next[a + 2] = b;
        } else {
            next[a] = b;
        }
    }
    next
}

fn pick_non_adjacent_in_run(avail: &[usize], count: usize, ring_len: usize) -> Option<Vec<usize>> {
    if count == 0 {
        return Some(Vec::new());
    }
    let are_adj = |a: usize, b: usize| (a + 1) % ring_len == b || (b + 1) % ring_len == a;
    let mut runs: Vec<Vec<usize>> = Vec::new();
    for &e in avail {
        if let Some(last_run) = runs.last_mut()
            && are_adj(*last_run.last().expect("run"), e)
        {
            last_run.push(e);
            continue;
        }
        runs.push(vec![e]);
    }
    if runs.len() == 1 && count <= runs[0].len().div_ceil(2) {
        let mask = non_adjacent_slots(runs[0].len(), count, false, None);
        return Some(
            runs[0]
                .iter()
                .zip(mask)
                .filter_map(|(&e, take)| take.then_some(e))
                .collect(),
        );
    }
    let mut picked = Vec::with_capacity(count);
    for &e in avail {
        if picked.last().is_none_or(|&prev| !are_adj(prev, e)) {
            picked.push(e);
            if picked.len() == count {
                return Some(picked);
            }
        }
    }
    None
}

fn symmetric_closed_slots(
    len: usize,
    count: usize,
    mirror_edge: &[usize],
    forbidden_verts: Option<&[bool]>,
) -> Option<Vec<bool>> {
    if count == 0 {
        return Some(vec![false; len]);
    }
    let edge_forbidden = |e: usize| forbidden_verts.is_some_and(|fv| fv[e] || fv[(e + 1) % len]);
    let are_adj = |a: usize, b: usize| (a + 1) % len == b || (b + 1) % len == a;
    let fixed: Vec<usize> = (0..len).filter(|&i| mirror_edge[i] == i).collect();
    if count % 2 == 1 && fixed.is_empty() {
        return None;
    }

    // Walk one symmetric half of the loop in cyclic order.
    let start = if let Some(&f0) = fixed.first() {
        (f0 + 1) % len
    } else {
        (0..len).find(|&i| mirror_edge[i] == (i + len - 1) % len)?
    };
    let mut half = Vec::new();
    let mut seen = vec![false; len];
    for step in 0..len {
        let e = (start + step) % len;
        if mirror_edge[e] == e || seen[mirror_edge[e]] {
            break;
        }
        seen[e] = true;
        half.push(e);
    }

    // Build candidate subsets of fixed edges (0, 1, or 2 edges).
    let mut subsets: Vec<Vec<usize>> = vec![Vec::new()];
    for &f in &fixed {
        if !edge_forbidden(f) {
            subsets.push(vec![f]);
        }
    }
    if fixed.len() == 2 && !edge_forbidden(fixed[0]) && !edge_forbidden(fixed[1]) && !are_adj(fixed[0], fixed[1]) {
        subsets.push(vec![fixed[0], fixed[1]]);
    }

    for subset in subsets {
        if subset.len() > count || !(count - subset.len()).is_multiple_of(2) {
            continue;
        }
        let p_pick = (count - subset.len()) / 2;
        let avail: Vec<usize> = half
            .iter()
            .copied()
            .filter(|&e| {
                !edge_forbidden(e)
                    && !are_adj(e, mirror_edge[e])
                    && subset.iter().all(|&f| !are_adj(e, f) && !are_adj(mirror_edge[e], f))
            })
            .collect();
        if let Some(picked_pairs) = pick_non_adjacent_in_run(&avail, p_pick, len) {
            let mut slots = vec![false; len];
            for &f in &subset {
                slots[f] = true;
            }
            for e in picked_pairs {
                slots[e] = true;
                slots[mirror_edge[e]] = true;
            }
            return Some(slots);
        }
    }
    None
}

fn best_symmetric_closed_shift(
    plan: &Plan<'_>,
    short: &[u32],
    long: &[u32],
    short_params: &[f32],
    final_mirror: &[usize],
    long_mirror: &[usize],
) -> Result<usize, String> {
    let ll = long.len();
    let valid_shifts: Vec<usize> = (0..ll)
        .filter(|&shift| (0..ll).all(|e| long_mirror[(e + shift) % ll] == (final_mirror[e] + shift) % ll))
        .collect();
    if valid_shifts.is_empty() {
        return Err("mirror=true: closed loop boundary alignment cannot preserve X=0 symmetry".into());
    }
    Ok(valid_shifts
        .into_iter()
        .min_by(|&s1, &s2| {
            closed_ray_cost(plan, short, long, short_params, s1).total_cmp(&closed_ray_cost(
                plan,
                short,
                long,
                short_params,
                s2,
            ))
        })
        .expect("non-empty shifts"))
}

fn plan_symmetric_closed_layers(
    short_len: usize,
    long_len: usize,
    short_mirror: &[usize],
    forbidden_verts: Option<&[bool]>,
    buffer_short: bool,
) -> Option<(Vec<Vec<bool>>, Vec<usize>)> {
    let has_fixed = (0..short_len).any(|i| short_mirror[i] == i);
    let mut layer_slots: Vec<Vec<bool>> = Vec::new();
    let mut cur_mirror = short_mirror.to_vec();
    if buffer_short {
        layer_slots.push(vec![false; short_len]);
    }
    let mut cur_len = short_len;
    while cur_len < long_len {
        let need_t = (long_len - cur_len) / 2;
        let max_t = (cur_len / 2).min(need_t);
        let forbidden = if layer_slots.is_empty() { forbidden_verts } else { None };
        let mut chosen: Option<Vec<bool>> = None;
        let step = if has_fixed { 1 } else { 2 };
        let start_t = if has_fixed { max_t } else { max_t - (max_t % 2) };
        let mut t = start_t;
        while t >= step {
            if let Some(slots) = symmetric_closed_slots(cur_len, t, &cur_mirror, forbidden) {
                chosen = Some(slots);
                break;
            }
            if t < step * 2 {
                break;
            }
            t -= step;
        }
        let slots = chosen?;
        cur_mirror = expand_mirror_edges(&cur_mirror, &slots);
        cur_len = cur_mirror.len();
        layer_slots.push(slots);
    }
    Some((layer_slots, cur_mirror))
}

/// Bridge two X=0 symmetric closed loops while strictly preserving bilateral symmetry.
pub(super) fn bridge_quad_symmetric_closed(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    parents: &[usize],
    forbidden_short_verts: Option<&[bool]>,
    force_buffer: bool,
) -> Result<Option<Vec<bool>>, String> {
    let m = a.len();
    let n = b.len();
    if m < 3 || n < 3 {
        return Err("all_quad closed bridge requires rings with at least 3 edges".into());
    }
    if !(m + n).is_multiple_of(2) {
        return Err(format!(
            "all_quad bridge requires matching boundary parity (got {m} vs {n} edges)"
        ));
    }
    let a_is_long = m >= n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    let short_mirror = ring_mirror_edges(plan, short)?;
    let long_mirror = ring_mirror_edges(plan, long)?;
    let short_fixed = (0..short.len()).filter(|&i| short_mirror[i] == i).count();
    let long_fixed = (0..long.len()).filter(|&i| long_mirror[i] == i).count();
    if short_fixed != long_fixed {
        return Err(
            "mirror=true: closed loop midline alignment changed across X=0; cannot bridge symmetrically with quads"
                .into(),
        );
    }
    if m == n {
        let slots = vec![false; m];
        let short_params: Vec<f32> = (0..m).map(|i| i as f32).collect();
        let shift = best_symmetric_closed_shift(plan, short, long, &short_params, &short_mirror, &long_mirror)?;
        let mut aligned_long = long.to_vec();
        aligned_long.rotate_left(shift);
        emit_layer(plan, short, &aligned_long, true, true, parents, &slots);
        return Ok(None);
    }
    let diff_pairs = (long.len() - short.len()) / 2;
    if short_fixed == 0 && !diff_pairs.is_multiple_of(2) {
        return Err(format!(
            "mirror=true: all_quad closed bridge on a loop with no midline-straddling edges requires an even \
             number of transitions (count change divisible by 4, got {} -> {})",
            short.len(),
            long.len()
        ));
    }

    let (layer_slots, final_mirror, used_buffer) = if force_buffer {
        let (ls, fm) =
            plan_symmetric_closed_layers(short.len(), long.len(), &short_mirror, None, true).ok_or_else(|| {
                format!(
                    "mirror=true: cannot build symmetric all_quad closed transition ({} -> {} edges)",
                    short.len(),
                    long.len()
                )
            })?;
        (ls, fm, true)
    } else if let Some((ls, fm)) =
        plan_symmetric_closed_layers(short.len(), long.len(), &short_mirror, forbidden_short_verts, false)
    {
        (ls, fm, false)
    } else if forbidden_short_verts.is_some()
        && let Some((ls, fm)) = plan_symmetric_closed_layers(short.len(), long.len(), &short_mirror, None, true)
    {
        (ls, fm, true)
    } else {
        return Err(format!(
            "mirror=true: cannot build symmetric all_quad closed transition ({} -> {} edges)",
            short.len(),
            long.len()
        ));
    };

    let s_params = forward_short_params(short.len(), &layer_slots);
    let shift = best_symmetric_closed_shift(
        plan,
        short,
        long,
        &s_params[layer_slots.len()],
        &final_mirror,
        &long_mirror,
    )?;
    emit_closed_layers(plan, short, long, a_is_long, parents, &layer_slots, shift, used_buffer);

    if used_buffer {
        Ok(None)
    } else {
        let mut used = vec![false; short.len()];
        for (i, &is_trans) in layer_slots[0].iter().enumerate() {
            if is_trans {
                used[i] = true;
                used[(i + 1) % short.len()] = true;
            }
        }
        Ok(Some(used))
    }
}

/// Bridge two closed loops using explicit precomputed layer slots (e.g., exact mirror of primary side).
pub(super) fn bridge_quad_closed_explicit(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    parents: &[usize],
    layer_slots: &[Vec<bool>],
    buffer_short: bool,
) -> Result<(), String> {
    let m = a.len();
    let n = b.len();
    if m < 3 || n < 3 {
        return Err("all_quad closed bridge requires rings with at least 3 edges".into());
    }
    if !(m + n).is_multiple_of(2) {
        return Err(format!(
            "all_quad bridge requires matching boundary parity (got {m} vs {n} edges)"
        ));
    }
    if m == n {
        let slots = vec![false; m];
        let short_params: Vec<f32> = (0..m).map(|i| i as f32).collect();
        let (shift, _) = best_shift_for_params(plan, b, a, &short_params);
        let mut aligned_a = a.to_vec();
        aligned_a.rotate_left(shift);
        emit_layer(plan, b, &aligned_a, true, true, parents, &slots);
        return Ok(());
    }
    let a_is_long = m > n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    let s_params = forward_short_params(short.len(), layer_slots);
    let (best_shift, _) = best_shift_for_params(plan, short, long, &s_params[layer_slots.len()]);
    emit_closed_layers(
        plan,
        short,
        long,
        a_is_long,
        parents,
        layer_slots,
        best_shift,
        buffer_short,
    );
    Ok(())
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
) -> Result<Vec<Vec<bool>>, String> {
    bridge_quad_with_sym(
        plan,
        a,
        b,
        closed,
        parents,
        slot_offset,
        buffer_short,
        OpenBridgeSymmetry::None,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn bridge_quad_with_sym(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    closed: bool,
    parents: &[usize],
    slot_offset: Option<usize>,
    buffer_short: bool,
    open_sym: OpenBridgeSymmetry,
) -> Result<Vec<Vec<bool>>, String> {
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
        return Ok(Vec::new());
    }

    let a_is_long = m > n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    let long_edges = m.max(n);
    let short_edges = m.min(n);
    let diff_pairs = (long_edges - short_edges) / 2;

    if !closed {
        if buffer_short && short_edges >= 2 {
            emit_buffered_open_arch(plan, short, long, a_is_long, parents, open_sym);
        } else if open_sym == OpenBridgeSymmetry::Palindromic {
            if !buffer_short && let Some(slots) = palindromic_non_adjacent_slots(short_edges, diff_pairs) {
                emit_layer(plan, short, long, false, a_is_long, parents, &slots);
            } else {
                emit_open_arch(plan, short, long, a_is_long, parents);
            }
        } else if !buffer_short && diff_pairs <= short_edges.div_ceil(2) {
            let mut slots = non_adjacent_slots(short_edges, diff_pairs, false, slot_offset);
            if open_sym == OpenBridgeSymmetry::ReverseSlots {
                slots.reverse();
            }
            emit_layer(plan, short, long, false, a_is_long, parents, &slots);
        } else {
            emit_open_arch(plan, short, long, a_is_long, parents);
        }
        return Ok(Vec::new());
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

    let (layer_slots, _, best_shift) = optimize_closed_layers(plan, short, long, &counts, slot_offset);
    emit_closed_layers(
        plan,
        short,
        long,
        a_is_long,
        parents,
        &layer_slots,
        best_shift,
        buffer_short,
    );
    Ok(layer_slots)
}

fn boundary(polys: &[Vec<u32>], mut internal: impl FnMut([u32; 2]) -> Result<(), String>) -> Result<Vec<u32>, String> {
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
    Err("give a consistently wound patch with one simple border".into())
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

fn bridge_quad_closed_recorded(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    parents: &[usize],
    buffer_short: bool,
) -> Result<(Vec<Vec<bool>>, usize), String> {
    let m = a.len();
    let n = b.len();
    if m < 3 || n < 3 {
        return Err("all_quad closed bridge requires rings with at least 3 edges".into());
    }
    if !(m + n).is_multiple_of(2) {
        return Err(format!(
            "all_quad bridge requires matching boundary parity (got {m} vs {n} edges)"
        ));
    }
    if m == n {
        let slots = vec![false; m];
        let short_params: Vec<f32> = (0..m).map(|i| i as f32).collect();
        let (shift, _) = best_shift_for_params(plan, b, a, &short_params);
        let mut aligned_a = a.to_vec();
        aligned_a.rotate_left(shift);
        emit_layer(plan, b, &aligned_a, true, true, parents, &slots);
        return Ok((Vec::new(), shift));
    }
    let a_is_long = m > n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    let long_edges = m.max(n);
    let short_edges = m.min(n);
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
    let (layer_slots, _, best_shift) = optimize_closed_layers(plan, short, long, &counts, None);
    emit_closed_layers(
        plan,
        short,
        long,
        a_is_long,
        parents,
        &layer_slots,
        best_shift,
        buffer_short,
    );
    Ok((layer_slots, best_shift))
}

fn bridge_quad_closed_with_shift(
    plan: &mut Plan<'_>,
    a: &[u32],
    b: &[u32],
    parents: &[usize],
    layer_slots: &[Vec<bool>],
    shift: usize,
    buffer_short: bool,
) -> Result<(), String> {
    let m = a.len();
    let n = b.len();
    if m < 3 || n < 3 {
        return Err("all_quad closed bridge requires rings with at least 3 edges".into());
    }
    if !(m + n).is_multiple_of(2) {
        return Err(format!(
            "all_quad bridge requires matching boundary parity (got {m} vs {n} edges)"
        ));
    }
    if m == n {
        let slots = vec![false; m];
        let mut aligned_a = a.to_vec();
        aligned_a.rotate_left(shift % m);
        emit_layer(plan, b, &aligned_a, true, true, parents, &slots);
        return Ok(());
    }
    let a_is_long = m > n;
    let (long, short) = if a_is_long { (a, b) } else { (b, a) };
    emit_closed_layers(
        plan,
        short,
        long,
        a_is_long,
        parents,
        layer_slots,
        shift % long.len(),
        buffer_short,
    );
    Ok(())
}

struct RecordedReplaceBridge {
    outer_start: u32,
    rim_start_patch_idx: u32,
    layer_slots: Vec<Vec<bool>>,
    best_shift: usize,
    buffer_short: bool,
}

enum ReplaceMode<'a> {
    Plain,
    SelfSymmetric,
    DisjointPrimary {
        record: &'a mut Option<RecordedReplaceBridge>,
    },
    DisjointMirror {
        primary: &'a RecordedReplaceBridge,
        sym: &'a SymmetryMap,
    },
}

pub fn replace(
    plan: &mut Plan<'_>,
    ids: &[usize],
    points: &[[f32; 3]],
    faces: &[Vec<u32>],
    all_quad: bool,
) -> Result<(), String> {
    replace_impl(plan, ids, points, faces, all_quad, ReplaceMode::Plain)
}

fn replace_impl(
    plan: &mut Plan<'_>,
    ids: &[usize],
    points: &[[f32; 3]],
    faces: &[Vec<u32>],
    all_quad: bool,
    mode: ReplaceMode<'_>,
) -> Result<(), String> {
    let old = selection(plan, ids)?;
    let mut internal_edges = Vec::new();
    let mut outer = boundary(&old, |edge| {
        internal_edges.push(edge);
        Ok(())
    })?;
    if let ReplaceMode::DisjointMirror { primary, sym } = &mode {
        let target_outer = sym.mirror_vert[primary.outer_start as usize];
        if let Some(pos) = outer.iter().position(|&v| v == target_outer) {
            outer.rotate_left(pos);
        }
    }
    for edge in internal_edges {
        plan.note_seam_crossing(edge);
    }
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
    let k = if let ReplaceMode::DisjointMirror { primary, .. } = &mode {
        let target_rim = map[primary.rim_start_patch_idx as usize];
        rim.iter().position(|&v| v == target_rim).unwrap_or(0)
    } else {
        let start = Vec3::from(plan.positions[outer[0] as usize]);
        let distance = |v: u32| start.distance_squared(plan.positions[v as usize].into());
        (0..rim.len())
            .min_by(|&i, &j| distance(rim[i]).total_cmp(&distance(rim[j])))
            .expect("closed rim")
    };
    rim.rotate_left(k);
    let parents: Vec<_> = sides(&outer)
        .map(|e| {
            *ids.iter()
                .find(|&&i| sides(&plan.faces[i].corners).any(|p| p == e))
                .expect("boundary face")
        })
        .collect();
    if all_quad {
        let buffer_short = if let ReplaceMode::DisjointMirror { primary, .. } = &mode {
            primary.buffer_short
        } else {
            match outer.len().cmp(&rim.len()) {
                std::cmp::Ordering::Less => outer.iter().any(|&v| plan.remaining_faces(v) >= 3),
                std::cmp::Ordering::Greater => inner
                    .iter()
                    .any(|&v| faces.iter().filter(|f| f.contains(&v)).count() >= 3),
                std::cmp::Ordering::Equal => false,
            }
        };
        bridge_replace_quad(plan, &outer, &rim, inner[k], &parents, buffer_short, mode)?;
    } else {
        bridge(plan, &outer, &rim, true, &parents);
    }
    Ok(())
}

fn bridge_replace_quad(
    plan: &mut Plan<'_>,
    outer: &[u32],
    rim: &[u32],
    rim_start_patch_idx: u32,
    parents: &[usize],
    buffer_short: bool,
    mode: ReplaceMode<'_>,
) -> Result<(), String> {
    match mode {
        ReplaceMode::Plain => {
            bridge_quad(plan, outer, rim, true, parents, None, buffer_short)?;
        }
        ReplaceMode::SelfSymmetric => {
            bridge_quad_symmetric_closed(plan, outer, rim, parents, None, buffer_short)?;
        }
        ReplaceMode::DisjointPrimary { record } => {
            let (layer_slots, best_shift) = bridge_quad_closed_recorded(plan, outer, rim, parents, buffer_short)?;
            *record = Some(RecordedReplaceBridge {
                outer_start: outer[0],
                rim_start_patch_idx,
                layer_slots,
                best_shift,
                buffer_short,
            });
        }
        ReplaceMode::DisjointMirror { primary, .. } => {
            let rev_slots: Vec<Vec<bool>> = primary
                .layer_slots
                .iter()
                .map(|slots| slots.iter().rev().copied().collect())
                .collect();
            let long_len = outer.len().max(rim.len());
            let mirror_shift = (long_len - (primary.best_shift % long_len)) % long_len;
            bridge_quad_closed_with_shift(plan, outer, rim, parents, &rev_slots, mirror_shift, buffer_short)?;
        }
    }
    Ok(())
}

pub fn replace_mirrored(
    plan: &mut Plan<'_>,
    ids: &[usize],
    points: &[[f32; 3]],
    faces: &[Vec<u32>],
    all_quad: bool,
) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    selection(plan, ids)?;
    match sym.classify_faces(ids) {
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: patch_replace selection partially overlaps its mirror across X=0; \
             select one side or a symmetric midline region"
                .into(),
        ),
        MirrorRelation::SelfSymmetric => {
            let pts: Vec<DVec3> = points
                .iter()
                .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
                .collect();
            if symmetry::detect_x_symmetry_dvec3(&pts, faces).is_none() {
                return Err("mirror=true: patch replacing a midline region must be X=0 symmetric".into());
            }
            replace_impl(plan, ids, points, faces, all_quad, ReplaceMode::SelfSymmetric)
        }
        MirrorRelation::Disjoint => {
            let m_ids = sym.mirror_faces(ids);
            let m_points: Vec<[f32; 3]> = points.iter().map(|&[x, y, z]| [-x, y, z]).collect();
            let m_faces: Vec<Vec<u32>> = faces
                .iter()
                .map(|f| {
                    let mut r = f.clone();
                    r.reverse();
                    r
                })
                .collect();
            let mut record = None;
            replace_impl(
                plan,
                ids,
                points,
                faces,
                all_quad,
                if all_quad {
                    ReplaceMode::DisjointPrimary { record: &mut record }
                } else {
                    ReplaceMode::Plain
                },
            )?;
            if let Some(primary) = record.as_ref() {
                replace_impl(
                    plan,
                    &m_ids,
                    &m_points,
                    &m_faces,
                    all_quad,
                    ReplaceMode::DisjointMirror { primary, sym: &sym },
                )
            } else {
                replace(plan, &m_ids, &m_points, &m_faces, all_quad)
            }
        }
    }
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

pub fn layer_mirrored(plan: &mut Plan<'_>, ids: &[usize], offset: [f32; 3]) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    selection(plan, ids)?;
    match sym.classify_faces(ids) {
        MirrorRelation::SelfSymmetric => {
            if offset[0].abs() > 1e-4 {
                return Err("mirror=true: non-zero X offset on a midline surface_layer breaks X=0 symmetry".into());
            }
            layer(plan, ids, [0.0, offset[1], offset[2]])
        }
        MirrorRelation::PartialOverlap => {
            if offset[0].abs() > 1e-4 {
                return Err(
                    "mirror=true: non-zero X offset on an overlapping midline surface_layer breaks X=0 symmetry".into(),
                );
            }
            let mut expanded: BTreeSet<usize> = ids.iter().copied().collect();
            expanded.extend(sym.mirror_faces(ids));
            let all_ids: Vec<usize> = expanded.into_iter().collect();
            layer(plan, &all_ids, [0.0, offset[1], offset[2]])
        }
        MirrorRelation::Disjoint => {
            let m_ids = sym.mirror_faces(ids);
            let polys_a = selection(plan, ids)?;
            let polys_b = selection(plan, &m_ids)?;
            let name = plan.region.as_ref().expect("layer region");
            let step = element_id(&[plan.step, element_id(&name.bytes().map(u64::from).collect::<Vec<_>>())]);
            let verts_a: BTreeSet<u32> = polys_a.iter().flatten().copied().collect();
            let verts_b: BTreeSet<u32> = polys_b.iter().flatten().copied().collect();
            if !verts_a.is_disjoint(&verts_b) && offset[0].abs() > 1e-4 {
                return Err(
                    "mirror=true: surface_layer faces touching X=0 cannot apply non-zero X offset symmetrically".into(),
                );
            }
            let mut map = BTreeMap::new();
            for &i in &verts_a {
                let off = if verts_b.contains(&i) {
                    [0.0, offset[1], offset[2]]
                } else {
                    offset
                };
                let p = Vec3::from(plan.positions[i as usize]) + Vec3::from(off);
                let id = element_id(&[step, plan.ids[i as usize]]);
                map.insert(i, plan.point(vec![(i, 1.)], id, p.to_array()));
            }
            let m_off = [-offset[0], offset[1], offset[2]];
            for &i in &verts_b {
                map.entry(i).or_insert_with(|| {
                    let p = Vec3::from(plan.positions[i as usize]) + Vec3::from(m_off);
                    let id = element_id(&[step, plan.ids[i as usize]]);
                    plan.point(vec![(i, 1.)], id, p.to_array())
                });
            }
            for (&i, poly) in ids.iter().zip(&polys_a) {
                plan.add(poly.iter().map(|v| map[v]).collect(), &[i]);
            }
            for (&i, poly) in m_ids.iter().zip(&polys_b) {
                plan.add(poly.iter().map(|v| map[v]).collect(), &[i]);
            }
            plan.details["copies"] = json!(
                map.into_iter()
                    .map(|(a, b)| [plan.ids[a as usize], plan.ids[b as usize]])
                    .collect::<Vec<_>>()
            );
            Ok(())
        }
    }
}
