//! The largest island of a part, for an imported skin that also holds detached lashes, teeth or other overlays.
use std::collections::BTreeMap;

use kata_model::{Mesh, PartTree, SemanticPath};

use crate::{Error, input};

pub(super) struct Isolated {
    pub tree: PartTree,
    /// The original triangle of each kept one, per part.
    pub source: BTreeMap<SemanticPath, Vec<u32>>,
}

const fn root(parents: &mut [u32], mut v: u32) -> u32 {
    while parents[v as usize] != v {
        parents[v as usize] = parents[parents[v as usize] as usize];
        v = parents[v as usize];
    }
    v
}

/// The triangles of the island with the most of them, connected by vertex index so that welding cannot join
/// the skin to the overlays. A tie goes to the island with the lowest vertex.
fn largest(indices: &[[u32; 3]]) -> Result<Vec<u32>, Error> {
    let vertices = indices.iter().flatten().max().map_or(0, |&top| top as usize + 1);
    if vertices == 0 {
        return Err(input("select a face part with triangles"));
    }
    let mut parents: Vec<u32> = (0..).take(vertices).collect();
    for tri in indices {
        let top = tri.map(|v| root(&mut parents, v));
        let low = top[0].min(top[1]).min(top[2]);
        for r in top {
            parents[r as usize] = low;
        }
    }
    let islands: Vec<u32> = indices.iter().map(|tri| root(&mut parents, tri[0])).collect();
    let mut sizes: BTreeMap<u32, usize> = BTreeMap::new();
    for island in &islands {
        *sizes.entry(*island).or_default() += 1;
    }
    let best = sizes
        .iter()
        .fold(
            (0, 0),
            |top, (&island, &size)| if size > top.1 { (island, size) } else { top },
        )
        .0;
    Ok((0..)
        .zip(&islands)
        .filter(|&(_, &i)| i == best)
        .map(|(face, _)| face)
        .collect())
}

fn keep(mesh: &Mesh, faces: &[u32]) -> Mesh {
    let lookup: BTreeMap<u32, u32> = (0..).zip(faces).map(|(new, &old)| (old, new)).collect();
    let landmarks = mesh
        .landmarks
        .iter()
        .filter_map(|(name, anchor)| {
            lookup
                .get(&anchor.face)
                .map(|&face| (name.clone(), kata_model::Anchor { face, ..*anchor }))
        })
        .collect();
    // Only this temporary triangle subset loses the original polygon grouping.
    Mesh {
        indices: faces
            .iter()
            .map(|&f| mesh.indices[f as usize])
            .collect::<Vec<_>>()
            .into(),
        polygon_sizes: None,
        face_ids: None,
        regions: BTreeMap::new(),
        landmarks,
        ..mesh.clone()
    }
}

pub(super) fn isolate(tree: &PartTree, paths: &[SemanticPath]) -> Result<Isolated, Error> {
    let mut kept = tree.clone();
    let mut source = BTreeMap::new();
    for path in paths {
        let mesh = &tree.parts[path];
        let faces = largest(&mesh.indices)?;
        kept.parts.insert(path.clone(), keep(mesh, &faces));
        source.insert(path.clone(), faces);
    }
    Ok(Isolated { tree: kept, source })
}
