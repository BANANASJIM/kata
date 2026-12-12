use kata_lib::intersect::{intersecting_faces, surface};

const FLAT: [[f32; 3]; 3] = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];

fn upright(height: f32) -> [[f32; 3]; 3] {
    [
        [0.0, height - 0.5, -0.5],
        [0.0, height - 0.5, 0.5],
        [0.0, height + 0.5, 0.0],
    ]
}

#[test]
fn finds_exactly_the_crossing_triangle_pairs() {
    let floor = surface(&FLAT, &[[0, 1, 2]]).expect("faces");
    let [crossing, above] = [0.0, 0.6].map(upright);
    let positions: Vec<_> = crossing.into_iter().chain(above).collect();
    let posts = surface(&positions, &[[0, 1, 2], [3, 4, 5]]).expect("faces");
    assert_eq!(intersecting_faces(&floor, &posts), vec![[0, 0]]);
    assert!(surface(&FLAT, &[]).is_none());
}
