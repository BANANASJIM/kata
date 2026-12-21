use super::bridge::{bridge, bridge_quad, non_adjacent_slots};
use super::plan::{Edge, Plan, sides};
use super::strip::{chain, transition};
use glam::Vec3;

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
        plan.check_seam([v, at])?;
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
                plan.check_seam([end, edge[0]])?;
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
            plan.check_seam([start, edges[0][0]])?;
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

pub(super) fn validate(plan: &Plan<'_>, edges: &[Edge]) -> Result<(), String> {
    for &e in edges {
        plan.check_seam(e)?;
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
    rebuild(plan, edges, samples, closed, transition, all_quad)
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
    if !shrinking || diff_pairs == 0 {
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
        bridge_quad(plan, side_samples, neighbor, true, sources, slot_offset, buffer_short)
    }
}

pub(super) fn rebuild(
    plan: &mut Plan<'_>,
    mut edges: Vec<Edge>,
    mut samples: Vec<u32>,
    closed: bool,
    transition: Option<usize>,
    all_quad: bool,
) -> Result<(), String> {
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

    let endpoint_crowded = !closed
        && (plan.remaining_faces(plan.row[0]) >= 2
            || plan.remaining_faces(*plan.row.last().expect("open endpoint")) >= 2);
    let mut side1_verts: Option<Vec<bool>> = None;
    let mut opposite = false;

    for (reverse, side_samples, neighbor, parents) in sides_data {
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
            let (slot_offset, buffer_short) = if closed {
                let shrinking = n < neighbor_edges;
                let diff_pairs = n.abs_diff(neighbor_edges) / 2;
                if !opposite {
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
                }
            } else {
                open_all_quad_plan(n, neighbor_edges, opposite, endpoint_crowded)
            };
            bridge_quad(
                plan,
                &side_samples,
                &neighbor,
                closed,
                &sources,
                slot_offset,
                buffer_short,
            )?;
            opposite = true;
        } else if neighbor.len() == 1 {
            for (i, [a, b]) in sides(&side_samples).take(n).enumerate() {
                plan.add(vec![a, b, neighbor[0]], &[sources[i]]);
            }
        } else {
            bridge(plan, &side_samples, &neighbor, closed, &sources);
        }
    }
    Ok(())
}
