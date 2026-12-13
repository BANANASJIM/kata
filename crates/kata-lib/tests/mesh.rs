use std::collections::BTreeMap;

use kata_lib::mesh::{boundary_loops, vertex_normals, weld};
use kata_model::Mesh;

const TOLERANCE: f32 = 1e-6;

fn seamed(lift: f32) -> Mesh {
    Mesh {
        positions: [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 1.0, lift],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, 0.0],
        ]
        .into(),
        indices: [[0, 1, 2], [4, 5, 3]].into(),
        uvs: Some([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [0.5, 1.0], [1.0, 0.5]].into()),
        ..Mesh::default()
    }
}

#[test]
fn weld_merges_equal_positions_and_counts_what_differed() {
    let (welded, remap, report) = weld(&seamed(0.0));
    assert_eq!(&*remap, [0, 1, 2, 3, 2, 1]);
    assert_eq!(&*welded.indices, [[0, 1, 2], [2, 1, 3]]);
    assert_eq!(
        welded.uvs.as_deref(),
        Some(&[[0.0, 0.0], [1.0, 0.0], [0.0, 1.0], [1.0, 1.0]][..])
    );
    assert_eq!(report.vertices, [6, 4]);
    assert_eq!(report.differing, BTreeMap::from([("uvs".to_owned(), 2)]));
    assert_eq!(report.degenerate_faces, 0);
}

#[test]
fn boundary_loops_follow_winding_and_ignore_uv_seams() {
    let mesh = seamed(0.0);
    assert_eq!(boundary_loops(&mesh.positions, &mesh.indices), [vec![0, 1, 3, 2]]);
    let tetrahedron = [[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    let closed = [[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]];
    assert_eq!(boundary_loops(&tetrahedron, &closed), Vec::<Vec<u32>>::new());
}

#[test]
fn vertex_normals_are_smooth_across_uv_seams() {
    let flat = seamed(0.0);
    let normals = vertex_normals(&flat.positions, &flat.indices);
    assert!(
        normals
            .iter()
            .all(|&[x, y, z]| x.abs() + y.abs() + (z - 1.0).abs() < TOLERANCE),
        "{normals:?}"
    );
    let folded = seamed(1.0);
    let normals = vertex_normals(&folded.positions, &folded.indices);
    assert_eq!(normals[1], normals[5]);
    assert_eq!(normals[2], normals[4]);
    assert!((normals[0][2] - 1.0).abs() < TOLERANCE, "{normals:?}");
    assert!(normals[1][2] < 1.0 - TOLERANCE, "{normals:?}");
}

#[test]
fn boundaries_ignore_triangle_order_and_recover_inconsistent_winding() {
    let mesh = seamed(0.0);
    for faces in [[[4, 5, 3], [0, 1, 2]], [[0, 1, 2], [4, 3, 5]]] {
        assert_eq!(boundary_loops(&mesh.positions, &faces), [vec![0, 1, 3, 2]]);
    }
}

#[test]
fn boundaries_reject_branches_and_open_chains() {
    let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [2., 1., 0.]];
    // Two rims share a vertex. Neither is a simple boundary component.
    assert_eq!(boundary_loops(&points, &[[0, 1, 2], [0, 3, 4]]), Vec::<Vec<u32>>::new());
    // Three surfaces meet along the same edge.
    assert_eq!(
        boundary_loops(&points, &[[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
        Vec::<Vec<u32>>::new()
    );
}
