//! A thin lens behind a drawn sheet. The outside, rails and cut stay put.
//! Separate vertex copies keep shading discontinuous across the knife edges.
use std::collections::BTreeMap;

use glam::Vec3;
use kata_lib::panels::{Chart, Layout, sheet_normals};
use kata_model::{Column, HAIR_FLOW, Mesh, Values};

use super::{Id, Lock, Point};

fn extend<T: Copy>(column: &mut Column<T>, extra: &[T]) {
    *column = [column.as_ref(), extra].concat().into();
}

fn index(i: usize) -> Result<u32, String> {
    u32::try_from(i).map_err(|_| "too many inner wall vertices or faces".into())
}

fn offset(rows: &mut [Point], columns: u16, thickness: f32) {
    let stride = usize::from(columns);
    let last = rows.len() / stride - 1;
    let centers: Vec<_> = rows
        .chunks_exact(stride)
        .map(|r| (Vec3::from(r[0]) + Vec3::from(r[stride - 1])) * 0.5)
        .collect();
    // Stop at the outer cut. Leave the root open for embedding in the cap.
    for (i, row) in rows.chunks_exact_mut(stride).take(last).enumerate() {
        let down = centers[i + 1] - centers[i.saturating_sub(1)];
        let across = Vec3::from(row[stride - 1]) - Vec3::from(row[0]);
        let depth = thickness.min(0.25 * across.length());
        let inset = down.cross(across).normalize_or_zero() * depth;
        for j in 1..columns - 1 {
            let u = f32::from(j) / f32::from(columns - 1);
            let point = &mut row[usize::from(j)];
            *point = (Vec3::from(*point) - inset * (4. * u * (1. - u))).to_array();
        }
    }
}

// All outer charts remain a contiguous prefix, including when toggling a wall
// during hair_edit. Each inner chart has the same indexing and UVs as its front.
pub(super) fn append(
    mesh: &mut Mesh,
    charts: &Layout,
    locks: &BTreeMap<Id, Lock>,
    columns: u16,
) -> Result<Layout, String> {
    let mut inner = Layout::new();
    let mut positions = Vec::new();
    let mut faces = Vec::new();
    let mut uvs = Vec::new();
    let mut flow = Vec::new();
    let base = index(mesh.positions.len())?;
    for (id, chart) in charts {
        let thickness = locks[id].thickness;
        if thickness == 0. {
            continue;
        }
        let start = positions.len();
        let range = chart.start..chart.start + chart.rows * chart.columns;
        positions.extend_from_slice(&mesh.positions[range.clone()]);
        offset(&mut positions[start..], columns, thickness);
        uvs.extend_from_slice(&mesh.uvs.as_ref().expect("sheet UVs")[range.clone()]);
        let sheet_flow = mesh.attributes[HAIR_FLOW].as_floats().expect("sheet flow is floats");
        flow.extend_from_slice(&sheet_flow[2 * range.start..2 * range.end]);
        inner.insert(
            id.clone(),
            Chart {
                start: mesh.positions.len() + start,
                ..*chart
            },
        );
        let region = mesh.regions.get_mut(&id.to_string()).expect("sheet region");
        let first = index(mesh.indices.len() + faces.len())?;
        let src = index(chart.start)?;
        let dst = index(start)?;
        index(mesh.positions.len() + positions.len())?;
        for &face in region.iter() {
            let [a, b, c] = mesh.indices[face as usize].map(|v| v - src + dst);
            faces.push([c, b, a]);
        }
        let end = index(mesh.indices.len() + faces.len())?;
        extend(region, &(first..end).collect::<Vec<_>>());
    }
    if !positions.is_empty() {
        let (normals, _) = sheet_normals(&positions, &faces);
        extend(mesh.normals.as_mut().expect("sheet normals"), &normals);
        for v in faces.as_flattened_mut() {
            *v += base;
        }
        extend(&mut mesh.indices, &faces);
        extend(&mut mesh.positions, &positions);
        extend(mesh.uvs.as_mut().expect("sheet UVs"), &uvs);
        if let Values::F32(values) = &mut mesh.attributes.get_mut(HAIR_FLOW).expect("sheet flow").values {
            extend(values, &flow);
        }
    }
    Ok(inner)
}
