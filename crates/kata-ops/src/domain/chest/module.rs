//! The module mesh: the skin's faces under the footprint, with their points, IDs and skin data, and its boundary loop.
use std::collections::BTreeMap;

use kata_lib::mesh::boundary_loops;
use kata_model::{Attribute, Column, Mesh, SkinRows};

pub const SEAM_COLUMN: &str = "chest.seam";

pub struct Cut {
    /// The skin's faces, still at the skin's positions.
    pub mesh: Mesh,
    /// Skin row of each module point.
    pub rows: Vec<usize>,
    /// Module points on the boundary, in loop order.
    pub seam: Vec<u32>,
    pub closed: bool,
}

pub fn cut(skin: &Mesh, faces: &[u32]) -> Cut {
    let mut local = BTreeMap::new();
    let mut rows = Vec::new();
    let triangles: Vec<[u32; 3]> = faces
        .iter()
        .map(|&f| {
            skin.indices[f as usize].map(|v| {
                *local.entry(v).or_insert_with(|| {
                    rows.push(v as usize);
                    u32::try_from(rows.len() - 1).expect("points fit u32")
                })
            })
        })
        .collect();
    let positions: Vec<[f32; 3]> = rows.iter().map(|&v| skin.positions[v]).collect();
    let loops = boundary_loops(&positions, &triangles);
    let seam = loops.first().cloned().unwrap_or_default();
    let mut order = vec![-1.0_f32; rows.len()];
    for (n, &i) in (0_u16..).zip(&seam) {
        order[i as usize] = f32::from(n);
    }
    let keys = skin.point_keys();
    let face_keys = skin.face_keys();
    let mesh = Mesh {
        positions: positions.into(),
        indices: triangles.into(),
        polygon_sizes: None,
        point_ids: Some(rows.iter().map(|&v| keys[v]).collect::<Vec<_>>().into()),
        face_ids: Some(faces.iter().map(|&f| face_keys[f as usize]).collect::<Vec<_>>().into()),
        normals: None,
        uvs: skin.uvs.as_ref().map(|uvs| pick(uvs, &rows)),
        joints: skin.joints.as_ref().map(|j| pick_rows(j, &rows)),
        weights: skin.weights.as_ref().map(|w| pick_rows(w, &rows)),
        attributes: BTreeMap::from([(SEAM_COLUMN.to_owned(), Attribute::floats(1, order))]),
        morphs: Vec::new(),
        regions: BTreeMap::new(),
        landmarks: BTreeMap::new(),
        ..skin.clone()
    };
    Cut {
        mesh,
        rows,
        seam,
        closed: loops.len() == 1,
    }
}

fn pick<T: Copy>(column: &Column<T>, rows: &[usize]) -> Column<T> {
    rows.iter().map(|&v| column[v]).collect::<Vec<_>>().into()
}

fn pick_rows<T: Copy>(skin: &SkinRows<T>, rows: &[usize]) -> SkinRows<T> {
    let values: Vec<T> = rows
        .iter()
        .flat_map(|&v| skin.get(v).unwrap_or_default().iter().copied())
        .collect();
    SkinRows {
        width: skin.width,
        values: values.into(),
    }
}
