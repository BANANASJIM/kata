use kata_lib::mesh::{boundary_loops, vertex_normals};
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
fn boundaries_split_bowtie_vertices_and_reject_nonmanifold_edges() {
    let points = [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.], [2., 1., 0.]];
    // Two rims meet at a bow-tie vertex; each manifold fan yields its own loop.
    assert_eq!(
        boundary_loops(&points, &[[0, 1, 2], [0, 3, 4]]),
        vec![vec![0, 1, 2], vec![0, 3, 4]]
    );
    // Multi-face bow-tie fan with a UV-seam duplicate at the shared vertex.
    let uv_points = [
        [0., 0., 0.],
        [1., 0., 0.],
        [1., 1., 0.],
        [0., 1., 0.],
        [0., 0., 0.],
        [-1., 0., 0.],
        [0., -1., 0.],
    ];
    assert_eq!(
        boundary_loops(&uv_points, &[[0, 1, 2], [0, 2, 3], [4, 5, 6]]),
        vec![vec![0, 1, 2, 3], vec![0, 5, 6]]
    );
    // Three surfaces meet along the same edge.
    assert_eq!(
        boundary_loops(&points, &[[0, 1, 2], [1, 0, 3], [0, 1, 4]]),
        Vec::<Vec<u32>>::new()
    );

    // A 3x3 quad grid with a double-sided fin [1, 5, k], [5, 1, k] on interior edge 1-5 still keeps its outer rim.
    let mut grid_pts: Vec<[f32; 3]> = (0_u8..16).map(|i| [f32::from(i % 4), f32::from(i / 4), 0.0]).collect();
    grid_pts.push([1.0, 0.5, 1.0]); // vertex 16 = k
    let mut grid_tris = Vec::new();
    for r in 0..3u32 {
        for c in 0..3u32 {
            let i = r * 4 + c;
            grid_tris.push([i, i + 1, i + 5]);
            grid_tris.push([i, i + 5, i + 4]);
        }
    }
    grid_tris.push([1, 5, 16]);
    grid_tris.push([5, 1, 16]);
    assert_eq!(
        boundary_loops(&grid_pts, &grid_tris),
        vec![vec![0, 1, 2, 3, 7, 11, 15, 14, 13, 12, 8, 4]]
    );
}
