use glam::Vec3;
use kata_model::element_id;
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

use super::floor::{Floor, floor};
use super::plan::{Edge, Key, Plan, sides};
use super::symmetry::{self, MirrorRelation};

fn oriented(plan: &Plan<'_>, face: usize, edge: Edge) -> Result<[u32; 4], String> {
    let id = plan.old.face_ids[face];
    let mut q: [u32; 4] = plan.faces[face]
        .corners
        .as_slice()
        .try_into()
        .map_err(|_| format!("polygon {id} is not a quad"))?;
    let i = sides(&q)
        .position(|e| plan.key(e) == plan.key(edge))
        .ok_or_else(|| format!("missing edge {:?} on polygon {id}", plan.stable(&edge)))?;
    q.rotate_left(i);
    Ok(q)
}

pub(super) fn transition(plan: &mut Plan<'_>, face: usize, [a, b, c, d]: [u32; 4], u: u32, v: u32) {
    let [p, q] = [([a, b, c, d], u, v), ([b, a, d, c], v, u)].map(|([i, j, k, l], m, n)| {
        let weights = [(m, 0.5), (l, 1. / 3.), (k, 1. / 6.)];
        let id = element_id(&[
            plan.step,
            plan.old.face_ids[face],
            plan.ids[i as usize],
            plan.ids[j as usize],
            plan.ids[m as usize],
            plan.ids[n as usize],
        ]);
        plan.blend(&weights, id)
    });
    for row in [[a, u, p, d], [u, v, q, p], [v, b, c, q], [d, p, q, c]] {
        plan.add(row.to_vec(), &[face]);
    }
}

pub fn insert(plan: &mut Plan<'_>, seeds: &[Edge], fraction: f32, stops: &[usize]) -> Result<(), String> {
    if seeds.is_empty() || !(0. < fraction && fraction < 1.) {
        return Err("give seed edges and a fraction strictly between 0 and 1".into());
    }
    let mut cuts = BTreeMap::new();
    let mut remaining: BTreeSet<_> = stops.iter().copied().collect();
    let mut traces = Vec::new();
    for &seed in seeds {
        let mut pending = vec![seed];
        let mut seen = BTreeSet::new();
        let mut trace = Vec::new();
        while let Some(edge) = pending.pop() {
            for face in plan.incident(edge)?.to_owned() {
                if !seen.insert(face) {
                    continue;
                }
                let [a, b, c, d] = oriented(plan, face, edge)?;
                plan.remove(face)?;
                let reverse = plan.ids[a as usize] != plan.ids[edge[0] as usize];
                let mut cut = |mut e: Edge, plan: &mut Plan<'_>| {
                    if reverse {
                        e.reverse();
                    }
                    let mut chain = cuts
                        .entry(e)
                        .or_insert_with(|| {
                            let ts = if stops.is_empty() {
                                vec![fraction]
                            } else {
                                vec![1. / 3., 2. / 3.]
                            };
                            let mut chain = vec![e[0]];
                            for (k, t) in ts.into_iter().enumerate() {
                                chain.push(plan.split(e, t, k as u64));
                            }
                            chain.push(e[1]);
                            chain
                        })
                        .clone();
                    if reverse {
                        chain.reverse();
                    }
                    chain
                };
                let top = cut([a, b], plan);
                if remaining.remove(&face) {
                    transition(plan, face, [a, b, c, d], top[1], top[2]);
                } else {
                    let bottom = cut([d, c], plan);
                    for (p, q) in top.windows(2).zip(bottom.windows(2)) {
                        plan.add(vec![p[0], p[1], q[1], q[0]], &[face]);
                    }
                    trace.push([
                        plan.old.face_ids[face],
                        plan.ids[top[1] as usize],
                        plan.ids[bottom[1] as usize],
                    ]);
                    pending.push(if reverse { [c, d] } else { [d, c] });
                }
            }
        }
        traces.push(trace);
    }
    if !remaining.is_empty() {
        let ids: Vec<_> = remaining.into_iter().map(|i| plan.old.face_ids[i]).collect();
        return Err(format!("unreached transition polygons {ids:?}"));
    }
    plan.details = json!({"strips":traces,"splits":cuts.values().map(|r|plan.stable(r)).collect::<Vec<_>>()});
    Ok(())
}

pub fn trace_strip(
    plan: &Plan<'_>,
    seed: Edge,
    stops: &BTreeSet<usize>,
) -> Result<(BTreeSet<usize>, BTreeMap<Key, Edge>), String> {
    let mut pending = vec![seed];
    let mut visited = BTreeSet::new();
    let mut cut_dirs = BTreeMap::new();
    cut_dirs.insert(plan.key(seed), seed);
    while let Some(edge) = pending.pop() {
        for &face in plan.incident(edge)? {
            if !visited.insert(face) {
                continue;
            }
            let [a, b, c, d] = oriented(plan, face, edge)?;
            let reverse = plan.ids[a as usize] != plan.ids[edge[0] as usize];
            let oriented_top = if reverse { [b, a] } else { [a, b] };
            cut_dirs.entry(plan.key(oriented_top)).or_insert(oriented_top);
            if !stops.contains(&face) {
                let next = if reverse { [c, d] } else { [d, c] };
                cut_dirs.entry(plan.key(next)).or_insert(next);
                pending.push(next);
            }
        }
    }
    Ok((visited, cut_dirs))
}

pub fn insert_mirrored(plan: &mut Plan<'_>, seeds: &[Edge], fraction: f32, stops: &[usize]) -> Result<(), String> {
    if seeds.is_empty() || !(0. < fraction && fraction < 1.) {
        return Err("give seed edges and a fraction strictly between 0 and 1".into());
    }
    let sym = symmetry::require_x_symmetry(plan)?;
    let mut stop_set: BTreeSet<usize> = stops.iter().copied().collect();
    for &f in stops {
        if f >= plan.faces.len() {
            return Err(format!("stop face index {f} is out of range"));
        }
        stop_set.insert(sym.mirror_face[f]);
    }
    let is_half = (fraction - 0.5).abs() <= 1e-6;
    let mut final_seeds: Vec<Edge> = Vec::new();
    let mut covered_edges: BTreeSet<Key> = BTreeSet::new();
    for &seed in seeds {
        let seed_key = plan.key(seed);
        if covered_edges.contains(&seed_key) {
            continue;
        }
        let m_seed = sym.mirror_edge(seed);
        let m_key = plan.key(m_seed);
        let (faces_a, dirs_a) = trace_strip(plan, seed, &stop_set)?;
        if let Some(&cut_dir_at_m) = dirs_a.get(&m_key) {
            // The mirrored edge lies on the same quad strip.
            let same_dir = cut_dir_at_m == m_seed;
            if !same_dir && !is_half && stops.is_empty() {
                return Err(format!(
                    "mirror=true: cannot make an asymmetric single-ring cut at fraction={fraction} across X=0"
                ));
            }
            covered_edges.extend(dirs_a.keys().copied());
            final_seeds.push(seed);
        } else {
            let (faces_b, dirs_b) = trace_strip(plan, m_seed, &stop_set)?;
            if !faces_a.is_disjoint(&faces_b) {
                return Err("mirror=true: mirrored strips overlap asymmetrically across X=0".into());
            }
            covered_edges.extend(dirs_a.keys().copied());
            covered_edges.extend(dirs_b.keys().copied());
            final_seeds.push(seed);
            final_seeds.push(m_seed);
        }
    }
    let all_stops: Vec<usize> = stop_set.into_iter().collect();
    insert(plan, &final_seeds, fraction, &all_stops)
}

pub fn remove(plan: &mut Plan<'_>, vertices: &[u32], closed: bool) -> Result<(), String> {
    for e in chain(vertices, closed)? {
        plan.note_seam_crossing(e);
        let &[i, j] = plan.incident(e)? else {
            return Err("remove a row between two quad strips".into());
        };
        let [_, _, c, d] = oriented(plan, i, e)?;
        let [_, _, p, q] = oriented(plan, j, e)?;
        plan.remove(i)?;
        plan.remove(j)?;
        plan.add(vec![p, q, c, d], &[i, j]);
    }
    Ok(())
}

pub fn remove_mirrored(plan: &mut Plan<'_>, vertices: &[u32], closed: bool) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    let edges = chain(vertices, closed)?;
    match sym.classify_edges(plan, &edges) {
        MirrorRelation::SelfSymmetric => remove(plan, vertices, closed),
        MirrorRelation::Disjoint => {
            let m_verts = sym.mirror_vertices(vertices);
            remove(plan, vertices, closed)?;
            remove(plan, &m_verts, closed).map_err(|err| format!("mirror=true: mirrored ring_remove conflict ({err})"))
        }
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: ring_remove selection partially overlaps its mirror across X=0; \
             select one side or the full symmetric loop"
                .into(),
        ),
    }
}

pub fn chain(vertices: &[u32], closed: bool) -> Result<Vec<Edge>, String> {
    if vertices.len() < if closed { 3 } else { 2 } || vertices.iter().collect::<BTreeSet<_>>().len() != vertices.len() {
        return Err("give distinct vertices in order, omitting the repeated endpoint".into());
    }
    Ok(sides(vertices).take(vertices.len() - usize::from(!closed)).collect())
}

/// Quads across the last ring, wound with the faces around it. Attributes run in from the opening as positions do.
fn lay_floor(plan: &mut Plan<'_>, opening: &[u32], ring: &[u32], patches: &[(usize, bool)]) -> Result<(), String> {
    let at: Vec<_> = ring.iter().map(|&i| Vec3::from(plan.positions[i as usize])).collect();
    let Floor { quads, weights, folded } = floor(&at)?;
    let ids = plan.stable(ring);
    let mut rows = ring.to_vec();
    let mut nearest: Vec<usize> = (0..ring.len()).collect();
    for (k, shares) in weights.iter().enumerate() {
        let p: Vec3 = shares.iter().zip(&at).map(|(w, p)| *p * *w).sum();
        let id = element_id(&[&[plan.step], ids.as_slice(), &[k as u64]].concat());
        let sources = opening.iter().copied().zip(shares.iter().copied()).collect();
        rows.push(plan.fresh_point(sources, id, p.to_array()));
        nearest.push((0..ring.len()).fold(0, |best, i| if shares[i] > shares[best] { i } else { best }));
    }
    let mut laid = Vec::new();
    for quad in quads {
        let (patch, reverse) = patches[nearest[quad[0]]];
        let mut face = quad.map(|i| rows[i]).to_vec();
        if reverse {
            face.reverse();
        }
        laid.push(plan.add_id(face, &[patch]));
    }
    plan.details["folded_face_ids"] = json!(folded.iter().map(|&i| laid[i]).collect::<Vec<_>>());
    Ok(())
}

fn roll_single(
    plan: &mut Plan<'_>,
    vertices: &[u32],
    offsets: &[Vec<[f32; 3]>],
    close: bool,
) -> Result<(Vec<Vec<u64>>, Vec<u64>), String> {
    let edges = chain(vertices, true)?;
    let mut patches = Vec::new();
    for &edge in &edges {
        let &[i] = plan.incident(edge)? else {
            return Err("roll a boundary loop".into());
        };
        let reverse = sides(&plan.faces[i].corners)
            .any(|e| plan.key(e) == plan.key(edge) && plan.ids[e[0] as usize] == plan.ids[edge[0] as usize]);
        patches.push((i, reverse));
    }
    if offsets.is_empty() && !close {
        return Err("supply one or more rows, or close the opening".into());
    }
    let mut rows = vec![vertices.to_vec()];
    for (r, offset) in offsets.iter().enumerate() {
        if offset.len() != 1 && offset.len() != vertices.len() {
            return Err("give one vector or one per boundary vertex in each offset row".into());
        }
        let next: Vec<_> = vertices
            .iter()
            .enumerate()
            .map(|(k, &i)| {
                let p = Vec3::from(plan.positions[i as usize]) + Vec3::from(offset[k % offset.len()]);
                let id = element_id(&[plan.step, plan.ids[i as usize], r as u64]);
                plan.fresh_point(vec![(i, 1.)], id, p.to_array())
            })
            .collect();
        let prev = &rows[r];
        for (k, &(i, reverse)) in patches.iter().enumerate() {
            let j = (k + 1) % prev.len();
            let mut q = vec![prev[k], prev[j], next[j], next[k]];
            if reverse {
                q.reverse();
            }
            plan.add(q, &[i]);
        }
        rows.push(next);
    }
    let mut folded = Vec::new();
    if close {
        lay_floor(plan, vertices, &rows[offsets.len()], &patches)?;
        if let Some(arr) = plan
            .details
            .get("folded_face_ids")
            .and_then(serde_json::Value::as_array)
        {
            folded.extend(arr.iter().filter_map(serde_json::Value::as_u64));
        }
    }
    Ok((rows.iter().map(|r| plan.stable(r)).collect(), folded))
}

pub fn roll(plan: &mut Plan<'_>, vertices: &[u32], offsets: &[Vec<[f32; 3]>], close: bool) -> Result<(), String> {
    let (rows, folded) = roll_single(plan, vertices, offsets, close)?;
    plan.details["rows"] = json!(rows);
    if close {
        plan.details["folded_face_ids"] = json!(folded);
    }
    Ok(())
}

pub fn roll_mirrored(
    plan: &mut Plan<'_>,
    vertices: &[u32],
    offsets: &[Vec<[f32; 3]>],
    close: bool,
) -> Result<(), String> {
    let sym = symmetry::require_x_symmetry(plan)?;
    let edges = chain(vertices, true)?;
    match sym.classify_edges(plan, &edges) {
        MirrorRelation::PartialOverlap => Err(
            "mirror=true: roll_in opening partially overlaps its mirror across X=0; \
             select one side or a symmetric midline opening"
                .into(),
        ),
        MirrorRelation::SelfSymmetric => {
            let mut checked_offsets = offsets.to_vec();
            let pos_index: BTreeMap<u32, usize> = vertices.iter().copied().enumerate().map(|(k, v)| (v, k)).collect();
            for row in &mut checked_offsets {
                if row.len() == 1 {
                    if row[0][0].abs() > 1e-4 {
                        return Err(
                            "mirror=true: non-zero X offset on a self-symmetric opening breaks X=0 symmetry".into(),
                        );
                    }
                    row[0][0] = 0.0;
                } else if row.len() == vertices.len() {
                    for (k, &v) in vertices.iter().enumerate() {
                        let mv = sym.mirror_vert[v as usize];
                        let &mk = pos_index
                            .get(&mv)
                            .ok_or("mirror vertex missing from self-symmetric opening")?;
                        let a = row[k];
                        let b = [-row[mk][0], row[mk][1], row[mk][2]];
                        if (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()) > 1e-4 {
                            return Err("mirror=true: asymmetric per-vertex offsets on a self-symmetric opening".into());
                        }
                    }
                }
            }
            roll(plan, vertices, &checked_offsets, close)
        }
        MirrorRelation::Disjoint => {
            let m_verts = sym.mirror_vertices(vertices);
            let m_offsets: Vec<Vec<[f32; 3]>> = offsets
                .iter()
                .map(|row| row.iter().map(|&[x, y, z]| [-x, y, z]).collect())
                .collect();
            let (rows_a, mut folded) = roll_single(plan, vertices, offsets, close)?;
            let (rows_b, folded_b) = roll_single(plan, &m_verts, &m_offsets, close)?;
            folded.extend(folded_b);
            plan.details["rows"] = json!(rows_a);
            plan.details["mirror_rows"] = json!(rows_b);
            if close {
                plan.details["folded_face_ids"] = json!(folded);
            }
            Ok(())
        }
    }
}
