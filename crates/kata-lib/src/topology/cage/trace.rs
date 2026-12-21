use serde_json::{Value, json};
use std::collections::{BTreeSet, HashSet};

use super::plan::{Edge, Key, Plan, sides};

fn build_vertex_topology(plan: &Plan<'_>) -> (Vec<Vec<usize>>, Vec<BTreeSet<u32>>) {
    let n = plan.positions.len();
    let mut vert_faces = vec![Vec::new(); n];
    let mut vert_neighbors = vec![BTreeSet::new(); n];
    for (f_idx, poly) in plan.faces.iter().enumerate() {
        for &v in &poly.corners {
            vert_faces[v as usize].push(f_idx);
        }
        for [a, b] in sides(&poly.corners) {
            vert_neighbors[a as usize].insert(b);
            vert_neighbors[b as usize].insert(a);
        }
    }
    (vert_faces, vert_neighbors)
}

fn face_neighbors_of(corners: &[u32], v: u32) -> Option<[u32; 2]> {
    let n = corners.len();
    let pos = corners.iter().position(|&c| c == v)?;
    Some([corners[(pos + n - 1) % n], corners[(pos + 1) % n]])
}

fn step_loop(
    plan: &Plan<'_>,
    vert_faces: &[Vec<usize>],
    vert_neighbors: &[BTreeSet<u32>],
    prev: u32,
    curr: u32,
) -> Option<u32> {
    let inc = plan.around.get(&plan.key([prev, curr]))?;
    let neighbors = &vert_neighbors[curr as usize];
    let faces = &vert_faces[curr as usize];
    if inc.len() == 2 {
        if neighbors.len() != 4 || faces.len() != 4 {
            return None;
        }
        if neighbors
            .iter()
            .any(|&nbr| plan.around.get(&plan.key([curr, nbr])).map_or(0, Vec::len) != 2)
        {
            return None;
        }
        let f1 = inc[0];
        let f2 = inc[1];
        if f1 == f2 {
            return None;
        }
        let n1 = face_neighbors_of(&plan.faces[f1].corners, curr)?;
        let n2 = face_neighbors_of(&plan.faces[f2].corners, curr)?;
        let side1 = if n1[0] == prev {
            n1[1]
        } else if n1[1] == prev {
            n1[0]
        } else {
            return None;
        };
        let side2 = if n2[0] == prev {
            n2[1]
        } else if n2[1] == prev {
            n2[0]
        } else {
            return None;
        };
        if side1 == side2 {
            return None;
        }
        let next = neighbors
            .iter()
            .copied()
            .find(|&nbr| nbr != prev && nbr != side1 && nbr != side2)?;
        let next_inc = plan.around.get(&plan.key([curr, next]))?;
        if next_inc.len() != 2 || next_inc.contains(&f1) || next_inc.contains(&f2) {
            return None;
        }
        Some(next)
    } else if inc.len() == 1 {
        if neighbors.len() != 3 || faces.len() != 2 {
            return None;
        }
        let mut boundary_neighbors = Vec::new();
        let mut interior_count = 0usize;
        for &nbr in neighbors {
            match plan.around.get(&plan.key([curr, nbr])).map_or(0, Vec::len) {
                1 => boundary_neighbors.push(nbr),
                2 => interior_count += 1,
                _ => return None,
            }
        }
        if boundary_neighbors.len() != 2 || interior_count != 1 {
            return None;
        }
        boundary_neighbors.into_iter().find(|&nbr| nbr != prev)
    } else {
        None
    }
}

fn trace_edge_loop(plan: &Plan<'_>, edge: Edge) -> Value {
    let (vert_faces, vert_neighbors) = build_vertex_topology(plan);
    let [u, v] = edge;
    let mut visited_edges: HashSet<Key> = HashSet::new();
    visited_edges.insert(plan.key(edge));

    let mut fwd = vec![u, v];
    let mut prev = u;
    let mut curr = v;
    while let Some(next) = step_loop(plan, &vert_faces, &vert_neighbors, prev, curr) {
        if next == u && step_loop(plan, &vert_faces, &vert_neighbors, curr, u) == Some(v) {
            return json!({
                "mode": "loop",
                "point_ids": plan.stable(&fwd),
                "closed": true,
            });
        }
        if !visited_edges.insert(plan.key([curr, next])) {
            break;
        }
        fwd.push(next);
        prev = curr;
        curr = next;
    }

    let mut bwd = Vec::new();
    prev = v;
    curr = u;
    while let Some(next) = step_loop(plan, &vert_faces, &vert_neighbors, prev, curr) {
        if !visited_edges.insert(plan.key([curr, next])) {
            break;
        }
        bwd.push(next);
        prev = curr;
        curr = next;
    }
    bwd.reverse();
    bwd.extend(fwd);
    json!({
        "mode": "loop",
        "point_ids": plan.stable(&bwd),
        "closed": false,
    })
}

fn opposite_quad_edge(plan: &Plan<'_>, face: usize, edge: Edge) -> Option<Edge> {
    let corners = &plan.faces[face].corners;
    if corners.len() != 4 {
        return None;
    }
    for k in 0..4 {
        let a = corners[k];
        let b = corners[(k + 1) % 4];
        let opp_a = corners[(k + 3) % 4];
        let opp_b = corners[(k + 2) % 4];
        if a == edge[0] && b == edge[1] {
            return Some([opp_a, opp_b]);
        }
        if a == edge[1] && b == edge[0] {
            return Some([opp_b, opp_a]);
        }
    }
    None
}

fn face_has_directed_edge(corners: &[u32], edge: Edge) -> bool {
    sides(corners).any(|e| e == edge)
}

fn walk_ring(
    plan: &Plan<'_>,
    start_edge: Edge,
    first_face: usize,
    seed_key: Key,
    visited_faces: &mut BTreeSet<usize>,
) -> (Vec<Edge>, Vec<usize>, bool) {
    let mut edges = Vec::new();
    let mut faces = Vec::new();
    let mut cur_edge = start_edge;
    let mut cur_face = first_face;
    loop {
        if !visited_faces.insert(cur_face) {
            break;
        }
        let Some(next_edge) = opposite_quad_edge(plan, cur_face, cur_edge) else {
            visited_faces.remove(&cur_face);
            break;
        };
        faces.push(cur_face);
        let next_key = plan.key(next_edge);
        if next_key == seed_key {
            return (edges, faces, true);
        }
        edges.push(next_edge);
        let Some(inc) = plan.around.get(&next_key) else {
            break;
        };
        if inc.len() != 2 {
            break;
        }
        let other = if inc[0] == cur_face { inc[1] } else { inc[0] };
        cur_face = other;
        cur_edge = next_edge;
    }
    (edges, faces, false)
}

fn trace_face_ring(plan: &Plan<'_>, edge: Edge) -> Result<Value, String> {
    let inc = plan.incident(edge)?;
    let stable_edge = |e: Edge| [plan.ids[e[0] as usize], plan.ids[e[1] as usize]];
    if inc.len() > 2 {
        return Ok(json!({
            "mode": "ring",
            "edges": [stable_edge(edge)],
            "face_ids": Vec::<u64>::new(),
            "closed": false,
        }));
    }
    let (fwd_face, bwd_face) = match *inc {
        [only] => (Some(only), None),
        [f0, f1] => {
            if face_has_directed_edge(&plan.faces[f0].corners, edge) {
                (Some(f0), Some(f1))
            } else if face_has_directed_edge(&plan.faces[f1].corners, edge) {
                (Some(f1), Some(f0))
            } else {
                (Some(f0), Some(f1))
            }
        }
        _ => (None, None),
    };
    let seed_key = plan.key(edge);
    let mut visited_faces = BTreeSet::new();
    let (fwd_edges, fwd_faces, closed) = fwd_face.map_or_else(
        || (Vec::new(), Vec::new(), false),
        |f| walk_ring(plan, edge, f, seed_key, &mut visited_faces),
    );
    if closed {
        let mut all_edges = Vec::with_capacity(1 + fwd_edges.len());
        all_edges.push(stable_edge(edge));
        all_edges.extend(fwd_edges.into_iter().map(stable_edge));
        let face_ids: Vec<u64> = fwd_faces.into_iter().map(|f| plan.old.face_ids[f]).collect();
        return Ok(json!({
            "mode": "ring",
            "edges": all_edges,
            "face_ids": face_ids,
            "closed": true,
        }));
    }
    let (mut bwd_edges, mut bwd_faces, _) = bwd_face.map_or_else(
        || (Vec::new(), Vec::new(), false),
        |f| walk_ring(plan, edge, f, seed_key, &mut visited_faces),
    );
    bwd_edges.reverse();
    bwd_faces.reverse();
    let mut all_edges = Vec::with_capacity(bwd_edges.len() + 1 + fwd_edges.len());
    all_edges.extend(bwd_edges.into_iter().map(stable_edge));
    all_edges.push(stable_edge(edge));
    all_edges.extend(fwd_edges.into_iter().map(stable_edge));
    let mut face_ids = Vec::with_capacity(bwd_faces.len() + fwd_faces.len());
    face_ids.extend(bwd_faces.into_iter().map(|f| plan.old.face_ids[f]));
    face_ids.extend(fwd_faces.into_iter().map(|f| plan.old.face_ids[f]));
    Ok(json!({
        "mode": "ring",
        "edges": all_edges,
        "face_ids": face_ids,
        "closed": false,
    }))
}

pub fn trace_loop(plan: &Plan<'_>, edge: Edge, mode: &str) -> Result<Value, String> {
    if edge[0] == edge[1] {
        return Err("seed edge endpoints must be distinct".into());
    }
    plan.incident(edge)?;
    match mode {
        "loop" => Ok(trace_edge_loop(plan, edge)),
        "ring" => trace_face_ring(plan, edge),
        _ => Err(format!("unknown mode {mode:?}; expected 'loop' or 'ring'")),
    }
}
