use super::bridge::{
    OpenBridgeSymmetry, bridge, bridge_quad, bridge_quad_closed_explicit, bridge_quad_symmetric_closed,
    bridge_quad_with_sym, non_adjacent_slots,
};
use super::plan::{Edge, Plan, sides};
use super::strip::{chain, transition};
use super::symmetry::{self, MirrorRelation};
use glam::Vec3;
use serde_json::json;

fn side(plan: &Plan<'_>, edge: Edge) -> Result<Option<(usize, Vec<u32>)>, String> {
    for &i in plan.incident(edge)? {
        let mut face = plan.faces[i].corners.clone();
        let slot = sides(&face).position(|e| e == edge);
        if let Some(j) = slot {
            face.rotate_left(j);
            return Ok(Some((i, face[2..].to_vec())));
        }
    }
    Ok(None)
}

// At an interior row vertex, include the fan between successive edge faces.
fn connect(plan: &mut Plan<'_>, row: &mut Vec<u32>, at: u32, stop: u32) -> Result<(), String> {
    while let Some(&v) = row.last()
        && v != stop
    {
        plan.note_seam_crossing([v, at]);
        let (i, path) = side(plan, [v, at])?.ok_or("row breaks at a boundary or seam")?;
        plan.remove(i)?;
        row.extend(path);
    }
    Ok(())
}

fn adjacent(plan: &mut Plan<'_>, edges: &[Edge], closed: bool) -> Result<(Vec<u32>, Vec<usize>), String> {
    let mut row = Vec::new();
    let mut parents = Vec::new();
    for &edge in edges {
        if let Some((i, path)) = side(plan, edge)? {
            plan.remove(i)?;
            let end = *path.last().expect("polygon");
            if !row.is_empty() {
                plan.note_seam_crossing([end, edge[0]]);
            }
            connect(plan, &mut row, edge[0], end)?;
            row.pop();
            row.extend(path.iter().rev());
            parents.push(i);
        }
    }
    if !row.is_empty() {
        if parents.len() != edges.len() {
            return Err("incomplete strip".into());
        }
        if closed && row.len() > 1 {
            let start = row[0];
            plan.note_seam_crossing([start, edges[0][0]]);
            connect(plan, &mut row, edges[0][0], start)?;
            row.pop();
        }
    }
    Ok((row, parents))
}

fn transition_ring(plan: &mut Plan<'_>, a: &[u32], b: &[u32], k: usize, parents: &[usize]) -> Result<(), String> {
    let n = a.len().min(b.len());
    if a.len().abs_diff(b.len()) != 2 || n < 3 {
        return Err("transition requires two extra edges between loops".into());
    }
    let (long, short) = if a.len() > n { (a, b) } else { (b, a) };
    let midpoint = |row: &[u32], i: usize| {
        let position = |j: usize| Vec3::from(plan.positions[row[j % row.len()] as usize]);
        (position(i) + position(i + 1)) * 0.5
    };
    let center = midpoint(short, k);
    let cost = |i: usize| center.distance_squared(midpoint(long, i));
    let j = (0..long.len())
        .min_by(|&i, &l| cost(i).total_cmp(&cost(l)))
        .expect("loop");
    let at = |i: usize| long[(j + i) % long.len()];
    let [p, u, v, q] = [long.len() - 1, 0, 1, 2].map(at);
    let [r, s] = [short[k], short[(k + 1) % n]];
    if a.len() > n {
        transition(plan, parents[k], [p, q, s, r], u, v);
    } else {
        transition(plan, parents[k], [q, p, r, s], v, u);
    }
    for i in 1..n {
        let t = (k + i) % n;
        let mut face = vec![at(i + 1), at(i + 2), short[(t + 1) % n], short[t]];
        if a.len() == n {
            face.reverse();
        }
        plan.add(face, &[parents[t]]);
    }
    Ok(())
}

pub(super) fn validate(plan: &mut Plan<'_>, edges: &[Edge]) -> Result<(), String> {
    for &e in edges {
        plan.incident(e)?;
        plan.note_seam_crossing(e);
    }
    Ok(())
}

fn sample_points(
    plan: &mut Plan<'_>,
    row: &[u32],
    edges: &[Edge],
    count: usize,
    closed: bool,
) -> Result<Vec<u32>, String> {
    validate(plan, edges)?;
    let path: Vec<_> = std::iter::once(row[0]).chain(edges.iter().map(|e| e[1])).collect();
    let ends = crate::polyline::arc_lengths(&path, |a, b| {
        Vec3::from(plan.positions[a as usize]).distance(plan.positions[b as usize].into())
    });
    if ends.windows(2).any(|p| p[1] <= p[0]) {
        return Err("row contains collapsed edges".into());
    }
    let mut samples = Vec::new();
    let n = count - usize::from(!closed);
    for i in 0..n {
        let t = ends[edges.len()] * (i as f32 / n as f32);
        let k = ends.partition_point(|&e| e <= t) - 1;
        let vertex = if t.to_bits() == ends[k].to_bits() {
            row[k]
        } else {
            plan.split(edges[k], (t - ends[k]) / (ends[k + 1] - ends[k]), i as u64)
        };
        samples.push(vertex);
    }
    if !closed {
        samples.push(row[row.len() - 1]);
    }
    Ok(samples)
}

fn sample_points_symmetric_type2(
    plan: &mut Plan<'_>,
    row: &[u32],
    edges: &[Edge],
    count: usize,
) -> Result<Vec<u32>, String> {
    validate(plan, edges)?;
    let path: Vec<_> = std::iter::once(row[0]).chain(edges.iter().map(|e| e[1])).collect();
    let ends = crate::polyline::arc_lengths(&path, |a, b| {
        Vec3::from(plan.positions[a as usize]).distance(plan.positions[b as usize].into())
    });
    if ends.windows(2).any(|p| p[1] <= p[0]) {
        return Err("row contains collapsed edges".into());
    }
    let m = edges.len();
    let total = ends[m];
    let mid0 = ends[1] * 0.5;
    let mut samples = Vec::with_capacity(count);
    for i in 0..count {
        let s = total.mul_add((i as f32 + 0.5) / count as f32, mid0).rem_euclid(total);
        let k = (ends.partition_point(|&e| e <= s).saturating_sub(1)).min(m - 1);
        let span = ends[k + 1] - ends[k];
        let frac = ((s - ends[k]) / span).clamp(0.0, 1.0);
        let vertex = if frac <= 1e-6 {
            row[k]
        } else if frac >= 1.0 - 1e-6 {
            row[(k + 1) % m]
        } else {
            plan.split(edges[k], frac, i as u64)
        };
        samples.push(vertex);
    }
    Ok(samples)
}

type RecordedClosedSide = (Vec<Vec<bool>>, bool);

enum RebuildMirror {
    None,
    MirroredTwin { closed_layers: Vec<RecordedClosedSide> },
    SelfMidline,
    SelfTransverse,
}

#[allow(clippy::too_many_arguments)]
fn resample_self_symmetric(
    plan: &mut Plan<'_>,
    sym: &symmetry::SymmetryMap,
    row: &[u32],
    edges: Vec<Edge>,
    count: usize,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
) -> Result<(), String> {
    if let Some(k) = transition {
        let Some(&e) = edges.get(k) else {
            return Err("transition index out of range".into());
        };
        if plan.key(sym.mirror_edge(e)) != plan.key(e) {
            return Err(
                "mirror=true: single off-midline transition on a self-symmetric loop breaks X=0 symmetry".into(),
            );
        }
    }
    if row.iter().all(|&v| sym.is_midline_vertex(v)) {
        let samples = sample_points(plan, row, &edges, count, closed)?;
        rebuild_impl(
            plan,
            edges,
            samples,
            closed,
            transition,
            all_quad,
            &RebuildMirror::SelfMidline,
        )?;
        return Ok(());
    }
    if !closed {
        let samples = sample_points(plan, row, &edges, count, false)?;
        rebuild_impl(
            plan,
            edges,
            samples,
            false,
            transition,
            all_quad,
            &RebuildMirror::SelfTransverse,
        )?;
        return Ok(());
    }
    let m = row.len();
    let mid_verts: Vec<usize> = (0..m).filter(|&i| sym.is_midline_vertex(row[i])).collect();
    let mid_edges: Vec<usize> = (0..m)
        .filter(|&i| plan.key(sym.mirror_edge(edges[i])) == plan.key(edges[i]))
        .collect();
    let (rot_edges, rot_transition, samples) = if let Some(&shift) = mid_verts.first() {
        let mut r_row = row.to_vec();
        r_row.rotate_left(shift);
        let r_edges = chain(&r_row, true)?;
        let r_trans = transition.map(|k| (k + m - shift) % m);
        let samples = sample_points(plan, &r_row, &r_edges, count, true)?;
        (r_edges, r_trans, samples)
    } else if let Some(&shift) = mid_edges.first() {
        let mut r_row = row.to_vec();
        r_row.rotate_left(shift);
        let r_edges = chain(&r_row, true)?;
        let r_trans = transition.map(|k| (k + m - shift) % m);
        let samples = sample_points_symmetric_type2(plan, &r_row, &r_edges, count)?;
        (r_edges, r_trans, samples)
    } else {
        return Err("mirror=true: self-symmetric closed loop has no X=0 midline crossing".into());
    };
    rebuild_impl(
        plan,
        rot_edges,
        samples,
        true,
        rot_transition,
        all_quad,
        &RebuildMirror::SelfTransverse,
    )?;
    Ok(())
}

pub fn resample(
    plan: &mut Plan<'_>,
    row: &[u32],
    count: usize,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
) -> Result<(), String> {
    if !closed && transition.is_some() {
        return Err("transition requires a closed ring".into());
    }
    let edges = chain(row, closed)?;
    if count < if closed { 3 } else { 2 } {
        return Err("too few samples for this row".into());
    }
    let samples = sample_points(plan, row, &edges, count, closed)?;
    rebuild_impl(plan, edges, samples, closed, transition, all_quad, &RebuildMirror::None)?;
    Ok(())
}

pub fn resample_mirrored(
    plan: &mut Plan<'_>,
    row: &[u32],
    count: usize,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
) -> Result<(), String> {
    if !closed && transition.is_some() {
        return Err("transition requires a closed ring".into());
    }
    if count < if closed { 3 } else { 2 } {
        return Err("too few samples for this row".into());
    }
    let sym = symmetry::require_x_symmetry(plan)?;
    let edges = chain(row, closed)?;
    match sym.classify_edges(plan, &edges) {
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: resample selection partially overlaps its mirror across X=0; \
             select one side or the full symmetric chain"
                .into(),
        ),
        MirrorRelation::SelfSymmetric => {
            resample_self_symmetric(plan, &sym, row, edges, count, closed, transition, all_quad)
        }
        MirrorRelation::Disjoint => {
            let m_row = sym.mirror_vertices(row);
            let m_edges = chain(&m_row, closed)?;
            let samples_a = sample_points(plan, row, &edges, count, closed)?;
            let recorded_layers = rebuild_impl(
                plan,
                edges,
                samples_a,
                closed,
                transition,
                all_quad,
                &RebuildMirror::None,
            )?;
            let primary_row = plan.row.clone();
            let mirrored_layers: Vec<RecordedClosedSide> = recorded_layers
                .into_iter()
                .map(|(layers, buf)| {
                    let rev = layers
                        .into_iter()
                        .map(|mut slots| {
                            slots.reverse();
                            slots
                        })
                        .collect();
                    (rev, buf)
                })
                .collect();
            let samples_b = sample_points(plan, &m_row, &m_edges, count, closed)?;
            rebuild_impl(
                plan,
                m_edges,
                samples_b,
                closed,
                transition,
                all_quad,
                &RebuildMirror::MirroredTwin {
                    closed_layers: mirrored_layers,
                },
            )
            .map_err(|err| format!("mirror=true: mirrored resample conflict ({err})"))?;
            let mirror_row = plan.row.clone();
            plan.row = primary_row;
            plan.details["mirror_row"] = json!(plan.stable(&mirror_row));
            plan.details["mirror_source_row"] = json!(
                m_row
                    .iter()
                    .map(|&v| plan.old.point_ids[v as usize])
                    .collect::<Vec<_>>()
            );
            Ok(())
        }
    }
}

fn closed_slot_vertices(len: usize, count: usize, offset: Option<usize>) -> Vec<bool> {
    let slots = non_adjacent_slots(len, count, true, offset);
    let mut used = vec![false; len];
    for (i, &is_trans) in slots.iter().enumerate() {
        if is_trans {
            used[i] = true;
            used[(i + 1) % len] = true;
        }
    }
    used
}

// Find a closed-loop side-2 offset whose transition slots share no vertices with side 1.
// On side 2, `samples[1..]` was reversed, so slot `j` covers original vertices `(len - j) % len`
// and `(len - 1 - j) % len`. Falls back to `buffer_short = true` when no disjoint shift exists.
fn closed_side2_plan(
    len: usize,
    diff_pairs: usize,
    side1_verts: &[bool],
    preferred_rev: usize,
) -> (Option<usize>, bool) {
    let t = diff_pairs.min(len / 2);
    if t == 0 {
        return (None, false);
    }
    for delta in 0..len {
        let cand = (preferred_rev + delta) % len;
        let slots = non_adjacent_slots(len, t, true, Some(cand));
        let disjoint = slots
            .iter()
            .enumerate()
            .all(|(j, &is_trans)| !is_trans || (!side1_verts[(len - j) % len] && !side1_verts[(len - 1 - j) % len]));
        if disjoint {
            return (Some(cand), false);
        }
    }
    (None, true)
}

const fn open_all_quad_plan(
    sample_edges: usize,
    neighbor_edges: usize,
    opposite: bool,
    endpoint_crowded: bool,
) -> (Option<usize>, bool) {
    let shrinking = sample_edges < neighbor_edges;
    let diff_pairs = sample_edges.abs_diff(neighbor_edges) / 2;
    if diff_pairs == 0 {
        return (None, false);
    }
    if !shrinking {
        return (None, false);
    }
    if endpoint_crowded {
        return (None, true);
    }
    if diff_pairs == 1 && sample_edges >= 3 {
        // On reversed samples, slot 0 maps to the opposite end from side 1's slot 0.
        return (Some(0), false);
    }
    if !opposite {
        return (None, false);
    }
    (None, true)
}

#[allow(clippy::too_many_arguments)]
fn rebuild_transition_side(
    plan: &mut Plan<'_>,
    side_samples: &[u32],
    neighbor: &[u32],
    sources: &[usize],
    k: usize,
    reverse: bool,
    opposite: bool,
    all_quad: bool,
    side1_verts: &mut Option<Vec<bool>>,
) -> Result<(), String> {
    let count = side_samples.len();
    let len = count.min(neighbor.len());
    if k >= len {
        return Err("transition needs an index on the shorter ring".into());
    }
    let shrinking = count < neighbor.len();
    let single_step = count.abs_diff(neighbor.len()) == 2;
    if !all_quad {
        // A shrinking row would put both transitions on the same two
        // vertices, turning a pair of 5-poles into 6-poles.
        let shifted = if opposite && shrinking { (k + len / 2) % len } else { k };
        let offset = if reverse { len - 1 - shifted } else { shifted };
        return transition_ring(plan, side_samples, neighbor, offset, sources);
    }

    let diff_pairs = count.abs_diff(neighbor.len()) / 2;
    let (slot_offset, buffer_short) = if !opposite {
        let offset = if reverse { len - 1 - k } else { k };
        if shrinking && diff_pairs > 0 {
            let t = if single_step { 1 } else { diff_pairs.min(len / 2) };
            *side1_verts = Some(closed_slot_vertices(len, t, Some(offset)));
        }
        (Some(offset), false)
    } else if shrinking
        && diff_pairs > 0
        && let Some(used) = side1_verts.as_deref()
    {
        let t = diff_pairs.min(len / 2);
        let shift = (len / (2 * t)).max(2);
        let preferred_rev = (len - 1 - (k + shift) % len) % len;
        closed_side2_plan(len, diff_pairs, used, preferred_rev)
    } else {
        let offset = if reverse { len - 1 - k } else { k };
        (Some(offset), false)
    };

    if single_step && !buffer_short {
        let offset = slot_offset.unwrap_or((len - 1 - (k + len / 2) % len) % len);
        transition_ring(plan, side_samples, neighbor, offset, sources)
    } else {
        bridge_quad(plan, side_samples, neighbor, true, sources, slot_offset, buffer_short).map(|_| ())
    }
}

pub(super) fn rebuild(
    plan: &mut Plan<'_>,
    edges: Vec<Edge>,
    samples: Vec<u32>,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
) -> Result<(), String> {
    rebuild_impl(plan, edges, samples, closed, transition, all_quad, &RebuildMirror::None)?;
    Ok(())
}

#[allow(clippy::too_many_lines)]
fn rebuild_impl(
    plan: &mut Plan<'_>,
    mut edges: Vec<Edge>,
    mut samples: Vec<u32>,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
    mirror_mode: &RebuildMirror,
) -> Result<Vec<RecordedClosedSide>, String> {
    let count = samples.len();
    let n = count - usize::from(!closed);
    plan.row.clone_from(&samples);

    // Remove both adjacent strips first so `plan.remaining_faces` reflects external valence accurately.
    let mut sides_data = Vec::with_capacity(2);
    for reverse in [false, true] {
        if reverse {
            edges.reverse();
            for e in &mut edges {
                e.reverse();
            }
            samples[usize::from(closed)..].reverse();
        }
        let (neighbor, parents) = adjacent(plan, &edges, closed)?;
        if !neighbor.is_empty() {
            sides_data.push((reverse, samples.clone(), neighbor, parents));
        }
    }
    if matches!(mirror_mode, RebuildMirror::MirroredTwin { .. }) && sides_data.len() == 2 {
        sides_data.reverse();
    }

    let endpoint_crowded = !closed
        && (plan.remaining_faces(plan.row[0]) >= 2
            || plan.remaining_faces(*plan.row.last().expect("open endpoint")) >= 2);
    let mut side1_verts: Option<Vec<bool>> = None;
    let mut side1_midline_layers: Option<RecordedClosedSide> = None;
    let mut recorded_closed: Vec<RecordedClosedSide> = Vec::new();
    let mut opposite = false;

    for (side_idx, (reverse, side_samples, neighbor, parents)) in sides_data.into_iter().enumerate() {
        let sources: Vec<_> = (0..n).map(|i| parents[i * parents.len() / n]).collect();
        if let Some(k) = transition {
            rebuild_transition_side(
                plan,
                &side_samples,
                &neighbor,
                &sources,
                k,
                reverse,
                opposite,
                all_quad,
                &mut side1_verts,
            )?;
            opposite = true;
        } else if all_quad {
            if neighbor.len() == 1 {
                return Err("all_quad resample cannot bridge to a single apex vertex".into());
            }
            let neighbor_edges = neighbor.len() - usize::from(!closed);
            let shrinking = n < neighbor_edges;
            match (closed, mirror_mode) {
                (true, RebuildMirror::SelfTransverse) => {
                    let forbidden_rev = if opposite && shrinking {
                        side1_verts
                            .as_deref()
                            .map(|used| (0..n).map(|j| used[(n - j) % n]).collect::<Vec<_>>())
                    } else {
                        None
                    };
                    let used = bridge_quad_symmetric_closed(
                        plan,
                        &side_samples,
                        &neighbor,
                        &sources,
                        forbidden_rev.as_deref(),
                        false,
                    )?;
                    if !opposite && shrinking {
                        side1_verts = used;
                    }
                }
                (true, RebuildMirror::MirroredTwin { closed_layers }) if side_idx < closed_layers.len() => {
                    let (ref layer_slots, buf) = closed_layers[side_idx];
                    bridge_quad_closed_explicit(plan, &side_samples, &neighbor, &sources, layer_slots, buf)?;
                }
                (true, RebuildMirror::SelfMidline) => {
                    if !opposite {
                        let buffer_short = shrinking && n.abs_diff(neighbor_edges) >= 2;
                        let layers = bridge_quad(plan, &side_samples, &neighbor, true, &sources, None, buffer_short)?;
                        let rev_layers: Vec<Vec<bool>> = layers
                            .into_iter()
                            .map(|mut slots| {
                                slots.reverse();
                                slots
                            })
                            .collect();
                        side1_midline_layers = Some((rev_layers, buffer_short));
                    } else if let Some((ref rev_layers, buf)) = side1_midline_layers {
                        bridge_quad_closed_explicit(plan, &side_samples, &neighbor, &sources, rev_layers, buf)?;
                    }
                }
                (true, _) => {
                    let diff_pairs = n.abs_diff(neighbor_edges) / 2;
                    let (slot_offset, buffer_short) = if !opposite {
                        if shrinking && diff_pairs > 0 {
                            side1_verts = Some(closed_slot_vertices(n, diff_pairs.min(n / 2), Some(0)));
                            (Some(0), false)
                        } else {
                            (None, false)
                        }
                    } else if shrinking
                        && diff_pairs > 0
                        && let Some(used) = &side1_verts
                    {
                        let t = diff_pairs.min(n / 2);
                        let shift = (n / (2 * t)).max(2);
                        let preferred_rev = (n - 1 - shift % n) % n;
                        closed_side2_plan(n, diff_pairs, used, preferred_rev)
                    } else {
                        (None, false)
                    };
                    let layers = bridge_quad(
                        plan,
                        &side_samples,
                        &neighbor,
                        true,
                        &sources,
                        slot_offset,
                        buffer_short,
                    )?;
                    recorded_closed.push((layers, buffer_short));
                }
                (false, RebuildMirror::SelfTransverse) => {
                    let buffer_short = shrinking && (endpoint_crowded || opposite);
                    bridge_quad_with_sym(
                        plan,
                        &side_samples,
                        &neighbor,
                        false,
                        &sources,
                        None,
                        buffer_short,
                        OpenBridgeSymmetry::Palindromic,
                    )?;
                }
                (false, RebuildMirror::SelfMidline) => {
                    let buffer_short = shrinking && (n >= 2);
                    let open_sym = if opposite {
                        OpenBridgeSymmetry::ReverseSlots
                    } else {
                        OpenBridgeSymmetry::None
                    };
                    bridge_quad_with_sym(
                        plan,
                        &side_samples,
                        &neighbor,
                        false,
                        &sources,
                        None,
                        buffer_short,
                        open_sym,
                    )?;
                }
                (false, RebuildMirror::MirroredTwin { .. }) => {
                    let (slot_offset, buffer_short) = open_all_quad_plan(n, neighbor_edges, opposite, endpoint_crowded);
                    bridge_quad_with_sym(
                        plan,
                        &side_samples,
                        &neighbor,
                        false,
                        &sources,
                        slot_offset,
                        buffer_short,
                        OpenBridgeSymmetry::ReverseSlots,
                    )?;
                }
                (false, RebuildMirror::None) => {
                    let (slot_offset, buffer_short) = open_all_quad_plan(n, neighbor_edges, opposite, endpoint_crowded);
                    bridge_quad_with_sym(
                        plan,
                        &side_samples,
                        &neighbor,
                        false,
                        &sources,
                        slot_offset,
                        buffer_short,
                        OpenBridgeSymmetry::None,
                    )?;
                }
            }
            opposite = true;
        } else if neighbor.len() == 1 {
            for (i, [a, b]) in sides(&side_samples).take(n).enumerate() {
                plan.add(vec![a, b, neighbor[0]], &[sources[i]]);
            }
        } else {
            bridge(plan, &side_samples, &neighbor, closed, &sources);
        }
    }
    Ok(recorded_closed)
}
