use std::collections::BTreeSet;
use std::path::Path;

use glam::Vec3;
use kata_lib::gltf;
use kata_model::{PartTree, interpolated_percentile};
use serde_json::{Value, json};

fn geometry(tree: &PartTree) -> String {
    crate::core::diff::digest(tree.parts.iter().flat_map(|(path, mesh)| {
        [
            path.as_str().as_bytes(),
            bytemuck::cast_slice(&mesh.positions),
            bytemuck::cast_slice(&mesh.indices),
        ]
    }))
}

pub(super) fn describe(file: &Path, bytes: &[u8]) -> Option<Value> {
    let (new, _) = gltf::read(bytes, None).ok()?;
    let mut result = json!({"geometry": geometry(&new)});
    let Ok(old) = std::fs::read(file) else {
        return Some(result);
    };
    let (old, _) = gltf::read(&old, None).ok()?;
    let mut layers = BTreeSet::new();
    let mut distances = Vec::new();
    let mut peak = 0.0;
    let mut location = None;
    for path in old
        .parts
        .keys()
        .chain(new.parts.keys().filter(|path| !old.parts.contains_key(*path)))
    {
        let (Some(a), Some(b)) = (old.parts.get(path), new.parts.get(path)) else {
            layers.insert(path.as_str());
            continue;
        };
        if a.positions != b.positions || a.indices != b.indices {
            layers.insert(path.as_str());
        }
        // Reindexed or remeshed parts cannot be compared by row.
        if a.indices != b.indices || a.point_ids != b.point_ids || a.positions.len() != b.positions.len() {
            result["partial"] = json!(true);
            continue;
        }
        for (&from, &to) in a.positions.iter().zip(b.positions.iter()) {
            let mm = f64::from(Vec3::from(from).distance(to.into())) * 1000.0;
            distances.push(mm);
            if mm > peak {
                peak = mm;
                location = Some(to);
            }
        }
    }
    result["layers"] = json!(layers);
    if !distances.is_empty() {
        result["max_mm"] = json!(peak);
        result["p95_mm"] = json!(interpolated_percentile(&distances, 95.0));
        result["peak"] = json!(location);
    }
    Some(result)
}
