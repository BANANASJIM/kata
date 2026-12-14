//! Measure the final bind mesh. A changed tessellation does not move a retained material point.
use std::collections::{BTreeMap, BTreeSet, HashMap};

use glam::Vec3;
use kata_model::{Diff, MM_PER_M, Mesh, PartTree};
use serde::Serialize;
use serde_json::{Value, json};

#[derive(Clone, Debug, Default, Serialize)]
pub struct Scope {
    pub parts: BTreeMap<String, Value>,
    pub rebuilt: Vec<String>,
    pub kept: Vec<String>,
    pub masked: BTreeMap<String, Vec<String>>,
    pub invalidated: BTreeMap<String, Vec<u64>>,
    pub unknown_edits: BTreeMap<String, Vec<u64>>,
    pub blocked: BTreeMap<String, String>,
}

#[derive(Default, Serialize)]
struct Motion {
    matched: usize,
    moved: usize,
    max_mm: Option<f64>,
    point_id: Option<u64>,
}

impl Motion {
    fn sample(&mut self, id: u64, p: [f32; 3], q: [f32; 3]) {
        let mm = Vec3::from(p).as_dvec3().distance(Vec3::from(q).as_dvec3()) * f64::from(MM_PER_M);
        self.matched += 1;
        self.moved += usize::from(mm > 0.);
        if mm > self.max_mm.unwrap_or_default()
            || (Some(mm) == self.max_mm && self.point_id.is_some_and(|best| id < best))
        {
            self.point_id = Some(id);
        }
        self.max_mm = Some(self.max_mm.unwrap_or_default().max(mm));
    }
}

fn unique(mesh: &Mesh) -> Option<HashMap<u64, [f32; 3]>> {
    let mut points = HashMap::with_capacity(mesh.positions.len());
    for (&id, &p) in mesh.point_keys().iter().zip(mesh.positions.iter()) {
        // Split UV rows may share an ID. Divergent copies have no unique displacement.
        if points
            .insert(id, p)
            .is_some_and(|other| Vec3::from(other) != Vec3::from(p))
        {
            return None;
        }
    }
    Some(points)
}

fn motion(old: &Mesh, new: &Mesh) -> Option<Value> {
    let mut m = Motion::default();
    let (basis, removed, added) = if old.point_ids.is_some() && new.point_ids.is_some() {
        let a = unique(old)?;
        let b = unique(new)?;
        for (&id, &p) in &a {
            if let Some(&q) = b.get(&id) {
                m.sample(id, p, q);
            }
        }
        ("point_id", a.len() - m.matched, b.len() - m.matched)
    } else if old.point_ids == new.point_ids
        && old.positions.len() == new.positions.len()
        && old.indices == new.indices
        && old.polygon_sizes == new.polygon_sizes
    {
        for ((&p, &q), &id) in old
            .positions
            .iter()
            .zip(new.positions.iter())
            .zip(old.point_keys().iter())
        {
            m.sample(id, p, q);
        }
        ("row", 0, 0)
    } else {
        return None;
    };
    let mut result = json!(m);
    result["basis"] = json!(basis);
    result["removed"] = json!(removed);
    result["added"] = json!(added);
    Some(result)
}

pub fn measure(diff: &Diff, before: &PartTree, after: &PartTree) -> BTreeMap<String, Value> {
    let groups: BTreeSet<_> = diff
        .created
        .iter()
        .chain(&diff.changed)
        .chain(&diff.removed)
        .filter_map(|field| field.split_once('/').map(|(name, _)| name))
        .collect();
    let mut parts = BTreeMap::new();
    for path in before.parts.keys().chain(after.parts.keys()) {
        if !groups.contains(path.as_str()) || parts.contains_key(path.as_str()) {
            continue;
        }
        let old = before.parts.get(path);
        let new = after.parts.get(path);
        let counts = |m: &Mesh| json!({"vertices":m.positions.len(),"polygons":m.polygon_count()});
        let change = old.zip(new).and_then(|(a, b)| motion(a, b));
        let step = new.and_then(|m| {
            m.recipe
                .len()
                .checked_sub(1)
                .map(|i| crate::recipe::replay::lineage(m, i))
        });
        parts.insert(
            path.to_string(),
            json!({"before":old.map(counts),"after":new.map(counts),"motion":change,"step":step}),
        );
    }
    parts
}
