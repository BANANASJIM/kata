//! Copy the outer stations onto a lining, with the bordering face as each rim's parent.
use kata_kernel::resample::{Placement, Stencil, resample};
use kata_lib::intersect::{self_intersecting_faces, surface};
use kata_lib::panels::thicken;
use kata_model::{Attribute, Level, Mesh, area_normals, element_id};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

fn inner(id: u64) -> u64 {
    element_id(&[id])
}

// Only the two walls inherit lines. A rim diagonal is a new edge even
// though its two endpoints descend from the ends of a marked edge.
fn wall_edges(column: &Attribute) -> Attribute {
    let old = column.edges.as_ref().expect("edge column");
    let rows: Vec<_> = (0..old.len()).chain(0..old.len()).collect();
    let edges = old.iter().copied().chain(old.iter().map(|edge| {
        let mut pair = edge.map(inner);
        pair.sort_unstable();
        pair
    }));
    Attribute {
        edges: Some(edges.collect()),
        values: column.values.select(column.width, &rows),
        ..column.clone()
    }
}

// Subdividing a return adds points partway into its narrowing gap. Back
// off only the intersecting cells, keeping all copies of a station together.
fn fit_lining(positions: &mut [[f32; 3]], faces: &[[u32; 3]], twin: &[u32], ids: &[u64]) -> Result<(), String> {
    let n = twin.len();
    loop {
        let target = surface(positions, faces).ok_or("shell needs a surface with triangles")?;
        let hits = self_intersecting_faces(&target, 0.).crossing;
        let points: BTreeSet<_> = hits
            .iter()
            .flatten()
            .flat_map(|&i| faces[i as usize])
            .filter_map(|v| (v as usize).checked_sub(n))
            .map(|i| twin[i] as usize)
            .collect();
        if points.is_empty() {
            return Ok(());
        }
        for i in points {
            let outer = positions[i];
            let inner = positions[n + i];
            let next = std::array::from_fn(|j| outer[j].midpoint(inner[j]));
            let bits = next.map(f32::to_bits);
            if bits == outer.map(f32::to_bits) || bits == inner.map(f32::to_bits) {
                return Err(format!(
                    "no room for a lining at point {}, inspect the folds and spacing",
                    ids[i]
                ));
            }
            positions[n + i] = next;
        }
        for (i, &j) in twin.iter().enumerate() {
            positions[n + i] = positions[n + j as usize];
        }
    }
}

pub fn shell(mesh: &Mesh, thickness: f32) -> Result<Mesh, String> {
    if thickness == 0. {
        return Ok(mesh.clone());
    }
    let ids = mesh.point_keys();
    let mut leaders = BTreeMap::new();
    let twin: Vec<_> = (0_u32..)
        .zip(ids.iter())
        .map(|(i, &id)| *leaders.entry(id).or_insert(i))
        .collect();
    let mut positions = mesh.positions.to_vec();
    let mut indices = mesh.indices.to_vec();
    let mut regions = mesh.regions.clone();
    let faces = mesh.face_keys();
    let polygons = mesh.triangle_polygons();
    let mut parents = thicken(&mut positions, &mut indices, &mut regions, &twin, thickness, |i| {
        faces[polygons[i] as usize]
    })?;
    // The reversed lining fans share the original fan root. Reverse each
    // fan's triangle order too so its corners still form one polygon.
    let polygon_sizes = mesh.polygon_sizes.as_ref().map(|sizes| {
        let mut start = mesh.indices.len();
        for &size in sizes.iter() {
            let end = start + size as usize - 2;
            indices[start..end].reverse();
            parents[start..end].reverse();
            start = end;
        }
        let mut output = sizes.to_vec();
        output.extend_from_within(..);
        output.resize(output.len() + indices.len() - start, 3);
        output.into()
    });
    fit_lining(&mut positions, &indices, &twin, &ids)?;
    let mut source = mesh.clone();
    source.attributes.retain(|_, column| column.level != Level::Edge);
    let mut rows: Vec<_> = (0_u32..).take(ids.len()).map(|i| vec![(i, 1.)]).collect();
    rows.extend_from_within(..);
    let mut point_ids: Vec<_> = ids.iter().copied().chain(ids.iter().copied().map(inner)).collect();
    // A rim has its own shading corners, independent of the walls' normals.
    for face in &mut indices[2 * mesh.indices.len()..] {
        for corner in face {
            let i = *corner as usize;
            *corner = u32::try_from(rows.len()).map_err(|e| e.to_string())?;
            rows.push(rows[i].clone());
            point_ids.push(point_ids[i]);
            positions.push(positions[i]);
        }
    }
    let stencil = Stencil {
        placement: Some(Placement {
            positions: positions.into(),
            point_ids: point_ids.into(),
        }),
        rows,
        indices: indices.into(),
        parents,
        polygon_sizes,
        ..Stencil::default()
    };
    let mut result = resample(&source, &stencil)?.mesh;
    let generated = result.face_ids.as_mut().expect("shell derives face IDs");
    Arc::make_mut(generated)[..faces.len()].copy_from_slice(&faces);
    for key in ["lining", "rim"] {
        result
            .regions
            .insert(key.into(), regions.remove(key).expect("shell region"));
    }
    for (name, column) in &mesh.attributes {
        if column.level == Level::Edge {
            result.attributes.insert(name.clone(), wall_edges(column));
        }
    }
    let mut normals = area_normals(&result.positions, &result.indices);
    if let Some(outer) = &mesh.normals {
        Arc::make_mut(&mut normals)[..ids.len()].copy_from_slice(outer);
    }
    result.normals = Some(normals);
    Ok(result)
}
