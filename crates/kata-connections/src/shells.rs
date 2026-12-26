use crate::Rows;
use glam::Vec3;
use kata_kernel::field::referenced;
use kata_model::{Level, Mesh, Values};
use std::collections::{BTreeMap, BTreeSet};

// Split seam rows with the same ID share a vertex. Coincident points with different IDs
// can belong to separate shells.
#[must_use]
pub fn components(mesh: &Mesh, twins: &[u32]) -> Vec<Vec<usize>> {
    let mut neighbors = vec![Vec::new(); twins.len()];
    if mesh.indices.is_empty() {
        for [a, b] in kata_kernel::field::curve_edges(mesh) {
            let [ga, gb] = [twins[a] as usize, twins[b] as usize];
            if ga != gb {
                neighbors[ga].push(gb);
                neighbors[gb].push(ga);
            }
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

pub fn grouped_shells(mesh: &Mesh, twins: &[u32], group_attr: Option<&str>) -> Result<Vec<Vec<usize>>, String> {
    let Some(attr_name) = group_attr else {
        return Ok(components(mesh, twins));
    };
    if attr_name.trim().is_empty() {
        return Err("group_attr must be a non-empty attribute name".into());
    }
    let attr = mesh
        .attributes
        .get(attr_name)
        .ok_or_else(|| format!("unknown group_attr {attr_name:?} on driven geometry"))?;
    if attr.width != 1 {
        return Err(format!(
            "group_attr {attr_name:?} must have width 1, got {}",
            attr.width
        ));
    }
    let Values::I32(vals) = &attr.values else {
        return Err(format!(
            "group_attr {attr_name:?} must be an integer attribute, got {}",
            attr.values.type_name()
        ));
    };
    let used = referenced(mesh);
    let mut by_group: BTreeMap<i32, BTreeSet<usize>> = BTreeMap::new();
    match attr.level {
        Level::Point => {
            if vals.len() != mesh.positions.len() {
                return Err(format!(
                    "point group_attr {attr_name:?} length {} does not match point count {}",
                    vals.len(),
                    mesh.positions.len()
                ));
            }
            let mut seen_group: BTreeMap<usize, i32> = BTreeMap::new();
            for (i, &g) in vals.iter().enumerate() {
                if !used[i] {
                    continue;
                }
                let twin = twins[i] as usize;
                if let Some(&prev) = seen_group.get(&twin)
                    && prev != g
                {
                    return Err(format!(
                        "point group_attr {attr_name:?} disagrees across seam copies of vertex {twin}: {prev} vs {g}"
                    ));
                }
                seen_group.insert(twin, g);
                by_group.entry(g).or_default().insert(twin);
            }
        }
        Level::Face => {
            let polygons = mesh.polygons();
            if vals.len() != polygons.len() {
                return Err(format!(
                    "face group_attr {attr_name:?} length {} does not match face count {}",
                    vals.len(),
                    polygons.len()
                ));
            }
            let mut votes: BTreeMap<usize, BTreeMap<i32, usize>> = BTreeMap::new();
            for (poly, &g) in polygons.iter().zip(vals.iter()) {
                for &corner in &poly.corners {
                    let twin = twins[corner as usize] as usize;
                    *votes.entry(twin).or_default().entry(g).or_insert(0) += 1;
                }
            }
            for (twin, counts) in votes {
                let (&best_group, _) = counts
                    .iter()
                    .max_by(|(ga, ca), (gb, cb)| ca.cmp(cb).then_with(|| gb.cmp(ga)))
                    .expect("non-empty vote map");
                by_group.entry(best_group).or_default().insert(twin);
            }
        }
        other => {
            return Err(format!(
                "group_attr {attr_name:?} must be a point or face attribute, got {other:?}"
            ));
        }
    }
    Ok(by_group.into_values().map(|set| set.into_iter().collect()).collect())
}

/// Counts polygons whose corners span more than one rigid shell/group.
#[must_use]
pub fn count_split_faces(mesh: &Mesh, twins: &[u32], shell_of: &[Option<usize>]) -> usize {
    mesh.polygons()
        .iter()
        .filter(|poly| {
            let mut first: Option<usize> = None;
            for &corner in &poly.corners {
                let Some(shell) = shell_of[twins[corner as usize] as usize] else {
                    continue;
                };
                match first {
                    None => first = Some(shell),
                    Some(prev) if prev != shell => return true,
                    _ => {}
                }
            }
            false
        })
        .count()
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

pub fn component_maps(comps: &[Vec<usize>], n_verts: usize) -> (Vec<usize>, Vec<usize>) {
    let mut comp_of = vec![0_usize; n_verts];
    let mut local_of = vec![0_usize; n_verts];
    for (c_idx, comp) in comps.iter().enumerate() {
        for (loc, &sub_v) in comp.iter().enumerate() {
            comp_of[sub_v] = c_idx;
            local_of[sub_v] = loc;
        }
    }
    (comp_of, local_of)
}
