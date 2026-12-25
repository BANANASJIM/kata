use kata_kernel::curves::{Graph, Relaxation};
use kata_model::Mesh;

const fn settings(smooth: usize) -> Relaxation {
    Relaxation {
        smooth,
        min_area_ratio: 0.25,
        iterations: 8,
    }
}

fn triangle() -> Mesh {
    Mesh {
        positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
        indices: [[0, 1, 2]].into(),
        ..Mesh::default()
    }
}

#[test]
fn area_projection_only_moves_unpinned_vertices() {
    let mesh = triangle();
    let mut shifts = vec![[0.; 3], [0., 0.5, 0.], [0., -2., 0.]];
    let initial = shifts.clone();
    Graph::new(&mesh).relax(&mesh, &mut shifts, &[true, true, false], &settings(0));
    assert_eq!(&shifts[..2], &initial[..2]);
    assert!((0.5_f32.mul_add(-shifts[2][0], 1. + shifts[2][1]) - 0.25).abs() < 1e-6);
}

#[test]
fn relaxation_respects_fixed_and_moving_pins() {
    let mesh = triangle();
    let mut shifts = vec![[0.; 3], [0., 0., 0.5], [0., 0., 1.]];
    Graph::new(&mesh).relax(&mesh, &mut shifts, &[true, true, false], &settings(3));
    assert_eq!(shifts, [[0.; 3], [0., 0., 0.5], [0., 0., 0.25]]);
}

#[test]
fn a_corner_across_from_two_that_meet_is_not_thrown_away() {
    let mesh = triangle();
    // The pinned corners come together, so no place of the free one gives the triangle its area back.
    let mut shifts = vec![[0.; 3], [-0.9999, 0., 0.], [0., 0., 0.]];
    Graph::new(&mesh).relax(&mesh, &mut shifts, &[true, true, false], &settings(0));
    assert!(shifts[2].iter().all(|d| d.abs() < 1.), "{:?}", shifts[2]);
}
