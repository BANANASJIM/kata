use std::collections::BTreeMap;

use kata_lib::mesh::boundary_loops;
use kata_model::{Mesh, Values};

use super::design::Boundary;
use crate::{Error, input};

type Loops = Vec<Vec<u64>>;

pub fn collect(mesh: &Mesh, standard: &Boundary) -> Result<BTreeMap<String, Loops>, Error> {
    let Some(Values::I32(module)) = mesh.attributes.get("body.module").map(|a| &a.values) else {
        return Err(input("Missing body.module, rebuild the body from its recipe"));
    };
    let mut patches = BTreeMap::<_, Vec<_>>::new();
    for (faces, &owner) in mesh.indices.as_chunks::<2>().0.iter().zip(module.iter()) {
        patches.entry(owner).or_default().extend_from_slice(faces);
    }
    let ids = mesh.point_keys();
    let mut borders = BTreeMap::<_, BTreeMap<_, _>>::new();
    for (owner, faces) in patches {
        for rim in boundary_loops(&mesh.positions, &faces) {
            let ordered: Vec<_> = rim.iter().map(|&i| ids[i as usize]).collect();
            let mut key = ordered.clone();
            key.sort_unstable();
            borders.entry(key).or_default().insert(owner, ordered);
        }
    }
    let mut seams = BTreeMap::new();
    for (name, [first, second]) in &standard.seams {
        let left = standard.modules[first].id;
        let other = standard.modules.get(second);
        let loops: Loops = borders
            .values()
            .filter(|rims| other.map_or_else(|| rims.len() == 1, |m| rims.contains_key(&m.id)))
            .filter_map(|rims| rims.get(&left).cloned())
            .collect();
        if loops.is_empty() {
            return Err(input(format!("Missing body seam {name}")));
        }
        seams.insert(name.clone(), loops);
    }
    Ok(seams)
}
