use glam::DVec3;
use kata_lib::intersect::{Surface, intersecting_faces, self_intersecting_faces, surface};
use serde_json::{Value, json};
use std::collections::BTreeMap;

use super::contact::Wedge;

type Face = [usize; 3];

pub fn boundary(cells: impl Iterator<Item = [usize; 4]>) -> Result<Vec<Face>, String> {
    let mut sides = BTreeMap::new();
    for cell in cells {
        let [a, b, c, d] = cell;
        for mut face in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
            let [i, j, k] = face;
            let winding = (i < j) ^ (j < k) ^ (k < i);
            face.sort_unstable();
            if let Some(previous) = sides.insert(face, Some(winding)) {
                if previous != Some(!winding) {
                    return Err(format!("multiple cells on the same side of face {face:?}"));
                }
                sides.insert(face, None);
            }
        }
    }
    Ok(sides
        .into_iter()
        .filter_map(|([i, j, k], side)| side.map(|odd| if odd { [i, k, j] } else { [i, j, k] }))
        .collect())
}

fn mesh(x: &[DVec3], faces: &[Face]) -> Result<Surface, String> {
    let p: Vec<_> = x.iter().map(|v| v.as_vec3().to_array()).collect();
    let indices: Vec<_> = faces
        .iter()
        .map(|f| f.map(|i| u32::try_from(i).expect("mesh index")))
        .collect();
    surface(&p, &indices).ok_or_else(|| "cannot build boundary for crossing test".into())
}

fn crossings(mesh: &Surface, faces: &[Face]) -> Vec<[Face; 2]> {
    self_intersecting_faces(mesh, 0.)
        .crossing
        .into_iter()
        .map(|pair| pair.map(|i| faces[i as usize]))
        .collect()
}

pub fn geometry(
    x: &[DVec3],
    outer: &[Face],
    wedges: &[Wedge],
    skin: &[DVec3],
    faces: &[Face],
    rigid: &BTreeMap<String, Vec<Face>>,
) -> Result<Value, String> {
    let tissue = crossings(&mesh(x, outer)?, outer);
    let shell = mesh(skin, faces)?;
    let skin = crossings(&shell, faces);
    let mut hits = BTreeMap::new();
    for (name, triangles) in rigid {
        let solid = mesh(x, triangles)?;
        let pairs: Vec<_> = intersecting_faces(&shell, &solid, 0.)
            .crossing
            .into_iter()
            .map(|[i, j]| [faces[i as usize], triangles[j as usize]])
            .collect();
        if !pairs.is_empty() {
            hits.insert(name, pairs);
        }
    }
    let heights: Vec<_> = wedges.iter().map(|w| w.height(x)).collect();
    let valid = hits.is_empty() && tissue.is_empty() && skin.is_empty() && heights.iter().all(|&h| h > 0.);
    Ok(json!({
        "valid":valid,"rigid_crossings":hits, "tissue_crossings":tissue, "skin_crossings":skin,
        "wedges":wedges.iter().map(|w| w.ids).collect::<Vec<_>>(),
        "heights_m":heights,
    }))
}

/// A fully prescribed cell spanning several drivers cannot relax when they separate.
pub fn pin_spans(system: &super::System, load: &super::Load) -> Value {
    use std::collections::BTreeSet;
    let mut group = vec![None; system.nodes.len()];
    for (name, pins) in &load.pins {
        for &(node, _) in pins {
            group[node] = Some(name);
        }
    }
    let mut edges = BTreeSet::new();
    let mut locked = BTreeMap::new();
    for (name, block) in &system.blocks {
        let mut cells = Vec::new();
        for (i, nodes) in block.cells.iter().enumerate() {
            let mut spans = false;
            for (j, &a) in nodes.iter().enumerate() {
                if group[a].is_none() {
                    continue;
                }
                for &b in &nodes[..j] {
                    if group[b].is_some() && group[a] != group[b] {
                        spans = true;
                        edges.insert(kata_lib::topology::edge_key(a, b));
                    }
                }
            }
            if spans && nodes.iter().all(|&node| group[node].is_some()) {
                cells.push(i);
            }
        }
        if !cells.is_empty() {
            locked.insert(name, cells);
        }
    }
    json!({"edges":edges,"locked_cells":locked})
}
