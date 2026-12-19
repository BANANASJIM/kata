use crate::Rows;
use glam::Vec3;
use kata_kernel::field::referenced;
use kata_model::Mesh;

// Split seam rows with the same ID share a vertex. Coincident points with different IDs
// can belong to separate shells.
#[must_use]
pub fn components(mesh: &Mesh, twins: &[u32]) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); twins.len()];
    if mesh.indices.is_empty() {
        for [a, b] in kata_kernel::field::curve_edges(mesh) {
            neighbors[a].push(b);
            neighbors[b].push(a);
        }
    }
    for face in mesh.indices.iter() {
        let [a, b, c] = face.map(|i| twins[i as usize] as usize);
        neighbors[a].push(b);
        neighbors[b].push(c);
        neighbors[c].push(a);
    }
    let mut shells = Vec::new();
    for seed in 0..neighbors.len() {
        if neighbors[seed].is_empty() {
            continue;
        }
        let mut rows = Vec::new();
        let mut stack = vec![seed];
        while let Some(i) = stack.pop() {
            if !neighbors[i].is_empty() {
                rows.push(i);
                stack.append(&mut neighbors[i]);
            }
        }
        shells.push(rows);
    }
    shells
}

pub fn labels(fixed_ids: &[u64], mesh: &Mesh, lookup: &Rows) -> Result<(Vec<u32>, Vec<bool>), String> {
    let used = referenced(mesh);
    let mut twins = vec![0; mesh.positions.len()];
    for (id, rows) in lookup {
        let first = rows.iter().copied().find(|&i| used[i]).unwrap_or(rows[0]);
        for &i in rows {
            if used[i] && Vec3::from(mesh.positions[i]) != Vec3::from(mesh.positions[first]) {
                return Err(format!("separated seam rows for point ID {id}"));
            }
            twins[i] = u32::try_from(first).map_err(|e| e.to_string())?;
        }
    }
    let mut fixed = vec![false; twins.len()];
    for id in fixed_ids {
        let rows = lookup
            .get(id)
            .ok_or_else(|| format!("no point ID {id}. Select fixed IDs from character.part(path).point_ids"))?;
        let first = twins[rows[0]] as usize;
        if !used[first] {
            return Err(format!("fixed point ID {id} is unused. Select points on the surface"));
        }
        if std::mem::replace(&mut fixed[first], true) {
            return Err(format!("repeated fixed point ID {id}. Use distinct IDs"));
        }
    }
    Ok((twins, fixed))
}
