use crate::subd::crease::POLICY;
use glam::{DVec3, Vec3};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::plan::{Key, Plan, sides};

const DEGENERATE_LEN: f64 = 1e-12;

fn quad_quality(positions: &[[f32; 3]], corners: &[u32]) -> (f64, f64) {
    let pts: [DVec3; 4] = [0, 1, 2, 3].map(|k| DVec3::from(positions[corners[k] as usize].map(f64::from)));
    let lens: [f64; 4] = [0, 1, 2, 3].map(|k| (pts[(k + 1) % 4] - pts[k]).length());
    let max_len = lens.iter().copied().fold(0.0_f64, f64::max);
    let min_len = lens.iter().copied().fold(f64::INFINITY, f64::min);
    let aspect = if max_len <= DEGENERATE_LEN {
        1.0
    } else {
        max_len / min_len.max(DEGENERATE_LEN)
    };

    let mut max_skew = 0.0_f64;
    for k in 0..4 {
        let u = pts[(k + 1) % 4] - pts[k];
        let v = pts[(k + 3) % 4] - pts[k];
        let lu = u.length();
        let lv = v.length();
        let skew = if lu <= DEGENERATE_LEN || lv <= DEGENERATE_LEN {
            90.0
        } else {
            let cos_theta = (u.dot(v) / (lu * lv)).clamp(-1.0, 1.0);
            (cos_theta.acos().to_degrees() - 90.0).abs()
        };
        max_skew = max_skew.max(skew);
    }
    (aspect, max_skew)
}

#[allow(clippy::cast_sign_loss)]
fn percentile(sorted: &[f64], p: f64) -> f64 {
    let last = sorted.len() - 1;
    let pos = (p * last as f64).clamp(0.0, last as f64);
    let lo = (pos.floor() as usize).min(last);
    let hi = (pos.ceil() as usize).min(last);
    let frac = pos - lo as f64;
    sorted[lo].mul_add(1.0 - frac, sorted[hi] * frac)
}

fn detect_flipped_faces(plan: &Plan<'_>) -> Vec<u64> {
    let n_faces = plan.faces.len();
    if n_faces == 0 {
        return Vec::new();
    }
    let mut edge_halves: BTreeMap<Key, Vec<(usize, u32, u32)>> = BTreeMap::new();
    for (f_idx, poly) in plan.faces.iter().enumerate() {
        for [a, b] in sides(&poly.corners) {
            edge_halves.entry(plan.key([a, b])).or_default().push((f_idx, a, b));
        }
    }
    let mut adj: Vec<Vec<(usize, bool)>> = vec![Vec::new(); n_faces];
    for entries in edge_halves.values() {
        if let &[(f0, a0, b0), (f1, a1, b1)] = entries.as_slice()
            && f0 != f1
        {
            let same_dir = a0 == a1 && b0 == b1;
            adj[f0].push((f1, same_dir));
            adj[f1].push((f0, same_dir));
        }
    }
    let mut sign = vec![0i8; n_faces];
    let mut flipped = BTreeSet::new();
    for seed in 0..n_faces {
        if sign[seed] != 0 {
            continue;
        }
        sign[seed] = 1;
        let mut queue = VecDeque::from([seed]);
        let mut pos = vec![seed];
        let mut neg = Vec::new();
        let mut conflicts = Vec::new();
        while let Some(f) = queue.pop_front() {
            let sf = sign[f];
            for &(g, same_dir) in &adj[f] {
                let expected = if same_dir { -sf } else { sf };
                if sign[g] == 0 {
                    sign[g] = expected;
                    if expected > 0 {
                        pos.push(g);
                    } else {
                        neg.push(g);
                    }
                    queue.push_back(g);
                } else if sign[g] != expected {
                    conflicts.push(g);
                }
            }
        }
        if !neg.is_empty() {
            let minority = if neg.len() <= pos.len() { &neg } else { &pos };
            for &f in minority {
                flipped.insert(plan.old.face_ids[f]);
            }
        }
        for f in conflicts {
            flipped.insert(plan.old.face_ids[f]);
        }
    }
    flipped.into_iter().collect()
}

fn has_bad_vertex_fan(plan: &Plan<'_>) -> bool {
    let n_verts = plan.positions.len();
    let mut corners: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_verts];
    let mut neighbors: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); n_verts];
    let mut boundary_neighbors: Vec<Vec<u32>> = vec![Vec::new(); n_verts];
    for (f_idx, poly) in plan.faces.iter().enumerate() {
        for (k, &v) in poly.corners.iter().enumerate() {
            corners[v as usize].push((f_idx, k));
        }
        for [a, b] in sides(&poly.corners) {
            neighbors[a as usize].insert(b);
            neighbors[b as usize].insert(a);
        }
    }
    for (&[id_a, id_b], inc) in &plan.around {
        if inc.len() == 1 {
            let f = &plan.faces[inc[0]];
            if let Some([a, b]) = sides(&f.corners).find(|&e| plan.key(e) == [id_a, id_b]) {
                boundary_neighbors[a as usize].push(b);
                boundary_neighbors[b as usize].push(a);
            }
        }
    }
    for v in 0..n_verts {
        if neighbors[v].is_empty() {
            continue;
        }
        let mut link = BTreeMap::new();
        for &(f_idx, k) in &corners[v] {
            let face = &plan.faces[f_idx].corners;
            let n = face.len();
            if link.insert(face[(k + n - 1) % n], face[(k + 1) % n]).is_some() {
                return true;
            }
        }
        let mut cur = match boundary_neighbors[v].as_slice() {
            [] if neighbors[v].len() >= 3 => *neighbors[v].iter().next().expect("non-empty neighbors"),
            &[a, b] => {
                if link.contains_key(&a) {
                    a
                } else {
                    b
                }
            }
            _ => return true,
        };
        while let Some(next) = link.remove(&cur) {
            cur = next;
        }
        if !link.is_empty() {
            return true;
        }
    }
    false
}

fn collect_poles(
    plan: &Plan<'_>,
    adj: &BTreeMap<u64, BTreeSet<u64>>,
    boundary_verts: &BTreeSet<u64>,
    vert_faces: &BTreeMap<u64, Vec<usize>>,
) -> (Vec<Value>, BTreeSet<usize>) {
    let id_to_row: BTreeMap<u64, usize> = plan.ids.iter().copied().enumerate().map(|(r, id)| (id, r)).collect();
    let has_regions = !plan.old.face_regions.is_empty();
    let mut poles = Vec::new();
    let mut valence = BTreeSet::new();
    for (&id, n) in adj {
        if !boundary_verts.contains(&id) {
            valence.insert(n.len());
            if n.len() != 4 {
                let row = id_to_row[&id];
                let mut entry = json!({"point_id": id, "valence": n.len(), "at_m": plan.positions[row]});
                if has_regions {
                    let touched = vert_faces.get(&id).map_or(&[][..], Vec::as_slice);
                    let regions: Vec<&str> = plan
                        .old
                        .face_regions
                        .iter()
                        .filter_map(|(name, mask)| {
                            touched
                                .iter()
                                .any(|&f| mask.get(f).copied().unwrap_or(false))
                                .then_some(name.as_str())
                        })
                        .collect();
                    entry["regions"] = json!(regions);
                }
                poles.push(entry);
            }
        }
    }
    (poles, valence)
}

fn collect_loops(adj: &BTreeMap<u64, BTreeSet<u64>>, mut boundary_out: BTreeMap<u64, Vec<u64>>) -> Vec<Value> {
    let mut loops = Vec::new();
    while let Some(&first) = boundary_out.keys().next() {
        let mut ring = vec![first];
        let mut ring_set = BTreeSet::from([first]);
        let mut i = first;
        while let Some(next_list) = boundary_out.get_mut(&i) {
            let j = next_list.remove(0);
            if next_list.is_empty() {
                boundary_out.remove(&i);
            }
            if j == first || !ring_set.insert(j) {
                break;
            }
            ring.push(j);
            i = j;
        }
        let mut seen: BTreeSet<_> = ring.iter().copied().collect();
        let mut current = seen.clone();
        let mut clean = 0;
        loop {
            let next: BTreeSet<_> = current
                .iter()
                .flat_map(|k| &adj[k])
                .copied()
                .filter(|i| !seen.contains(i))
                .collect();
            if next.len() != ring.len() || next.iter().any(|i| adj[i].len() != 4) {
                break;
            }
            clean += 1;
            seen.extend(&next);
            current = next;
        }
        loops.push(json!({"open_loop_verts": ring.len(), "point_ids": ring, "clean_rings": clean}));
    }
    loops
}

struct FaceStats {
    tri_count: usize,
    quad_count: usize,
    ngon_count: usize,
    non_quad_face_ids: Vec<u64>,
    quad_aspects: Vec<f64>,
    quad_skew_max: f64,
    quad_area: f32,
    total_area: f32,
}

fn collect_face_stats(plan: &Plan<'_>) -> FaceStats {
    let mut stats = FaceStats {
        tri_count: 0,
        quad_count: 0,
        ngon_count: 0,
        non_quad_face_ids: Vec::new(),
        quad_aspects: Vec::new(),
        quad_skew_max: 0.0,
        quad_area: 0.0,
        total_area: 0.0,
    };
    for (f_idx, poly) in plan.faces.iter().enumerate() {
        let size = poly.corners.len();
        match size {
            3 => {
                stats.tri_count += 1;
                stats.non_quad_face_ids.push(plan.old.face_ids[f_idx]);
            }
            4 => {
                stats.quad_count += 1;
                let (aspect, skew) = quad_quality(&plan.positions, &poly.corners);
                stats.quad_aspects.push(aspect);
                stats.quad_skew_max = stats.quad_skew_max.max(skew);
            }
            _ => {
                stats.ngon_count += 1;
                stats.non_quad_face_ids.push(plan.old.face_ids[f_idx]);
            }
        }
        for t in super::fan(&poly.corners) {
            let [a, b, c] = t.map(|i| Vec3::from(plan.positions[i as usize]));
            let area = (b - a).cross(c - a).length();
            stats.total_area += area;
            if size == 4 {
                stats.quad_area += area;
            }
        }
    }
    stats
}

pub fn metrics(plan: &Plan<'_>) -> Value {
    let has_regions = !plan.old.face_regions.is_empty();
    let mut vert_faces: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
    let mut adj = BTreeMap::<u64, BTreeSet<u64>>::new();
    let mut boundary_out = BTreeMap::<u64, Vec<u64>>::new();
    let mut boundary_verts = BTreeSet::<u64>::new();
    let mut tri = BTreeMap::<u64, BTreeSet<u64>>::new();

    for (f_idx, poly) in plan.faces.iter().enumerate() {
        if has_regions {
            for &v in &poly.corners {
                vert_faces.entry(plan.ids[v as usize]).or_default().push(f_idx);
            }
        }
        for [i, j] in sides(&poly.corners) {
            let [a, b] = [i, j].map(|v| plan.ids[v as usize]);
            adj.entry(a).or_default().insert(b);
            adj.entry(b).or_default().insert(a);
            if plan.around[&plan.key([i, j])].len() == 1 {
                boundary_out.entry(a).or_default().push(b);
                boundary_verts.insert(a);
                boundary_verts.insert(b);
            }
        }
        for t in super::fan(&poly.corners) {
            for [i, j] in sides(&t) {
                let [a, b] = [i, j].map(|v| plan.ids[v as usize]);
                tri.entry(a).or_default().insert(b);
                tri.entry(b).or_default().insert(a);
            }
        }
    }

    let mut stats = collect_face_stats(plan);
    let non_manifold_edges: Vec<[u64; 2]> = plan
        .around
        .iter()
        .filter_map(|(&edge, inc)| (inc.len() > 2).then_some(edge))
        .collect();
    let flipped_faces = detect_flipped_faces(plan);
    let valid = !plan.faces.is_empty()
        && non_manifold_edges.is_empty()
        && flipped_faces.is_empty()
        && !has_bad_vertex_fan(plan);

    let (poles, valence) = collect_poles(plan, &adj, &boundary_verts, &vert_faces);
    let loops = collect_loops(&adj, boundary_out);
    let max_valence = adj.values().map(BTreeSet::len).max().unwrap_or(0);
    let (quad_aspect_p95, quad_aspect_max, quad_skew_max_deg) = if stats.quad_aspects.is_empty() {
        (Value::Null, Value::Null, Value::Null)
    } else {
        stats.quad_aspects.sort_by(f64::total_cmp);
        (
            json!(percentile(&stats.quad_aspects, 0.95)),
            json!(stats.quad_aspects[stats.quad_aspects.len() - 1]),
            json!(stats.quad_skew_max),
        )
    };
    let quad_ratio = if stats.total_area > 0.0 {
        stats.quad_area / stats.total_area
    } else {
        0.0
    };

    json!({
        "points": adj.len(),
        "polygons": plan.faces.len(),
        "loops": loops,
        "pole_sites": poles,
        "valence_set": valence,
        "quad_ratio": quad_ratio,
        "fan_verts": tri.values().filter(|n| n.len() >= POLICY.fan_valence).count(),
        "valid": valid,
        "non_manifold_edges": non_manifold_edges,
        "flipped_faces": flipped_faces,
        "tri_count": stats.tri_count,
        "quad_count": stats.quad_count,
        "ngon_count": stats.ngon_count,
        "non_quad_face_ids": stats.non_quad_face_ids,
        "max_valence": max_valence,
        "quad_aspect_p95": quad_aspect_p95,
        "quad_aspect_max": quad_aspect_max,
        "quad_skew_max_deg": quad_skew_max_deg,
    })
}
