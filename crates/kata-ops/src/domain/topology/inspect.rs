use glam::Vec3;
use kata_lib::subd::crease::POLICY;
use kata_model::Mesh;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::plan::{Plan, sides};

pub fn metrics(mesh: &Mesh) -> Value {
    let plan = Plan::new(mesh, "");
    let mut adj = BTreeMap::<_, Vec<_>>::new();
    let mut boundary = BTreeMap::new();
    let mut tri = BTreeMap::<_, BTreeSet<_>>::new();
    let mut quads = 0.;
    let mut total = 0.;
    for poly in &plan.faces {
        for [i, j] in sides(&poly.corners) {
            let [a, b] = [i, j].map(|v| plan.ids[v as usize]);
            adj.entry(a).or_default().push(b);
            if plan.around[&plan.key([i, j])].len() == 1 {
                boundary.insert(a, b);
                adj.entry(b).or_default().push(a);
            }
        }
        for k in poly.triangles.clone() {
            let t = mesh.indices[k];
            for [i, j] in sides(&t) {
                let [a, b] = [i, j].map(|v| plan.ids[v as usize]);
                tri.entry(a).or_default().insert(b);
                tri.entry(b).or_default().insert(a);
            }
            let [a, b, c] = t.map(|i| Vec3::from(mesh.positions[i as usize]));
            let area = (b - a).cross(c - a).length();
            total += area;
            if poly.corners.len() == 4 {
                quads += area;
            }
        }
    }
    let mut poles = Vec::new();
    let mut valence = BTreeSet::new();
    for (&id, n) in &adj {
        if !boundary.contains_key(&id) {
            valence.insert(n.len());
            if n.len() != 4 {
                let row = plan.ids.iter().position(|&k| k == id).expect("mesh point");
                poles.push(json!({"point_id":id,"vertex":row,"valence":n.len(),"at_m":mesh.positions[row]}));
            }
        }
    }
    let mut loops = Vec::new();
    while let Some(&first) = boundary.keys().next() {
        let mut ring = vec![first];
        let mut i = first;
        while let Some(j) = boundary.remove(&i) {
            if j == first {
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
        loops.push(json!({"open_loop_verts":ring.len(),"point_ids":ring,"clean_rings":clean}));
    }
    json!({"points":adj.len(),"polygons":plan.faces.len(),"loops":loops,"pole_sites":poles,"valence_set":valence,
        "quad_ratio":quads/total,"fan_verts":tri.values().filter(|n|n.len()>=POLICY.fan_valence).count()})
}
