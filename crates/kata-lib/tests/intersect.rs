use kata_lib::intersect::{Hits, intersecting_faces, self_intersecting_faces, surface};

const FLAT: [[f32; 3]; 3] = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
const FAN: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0]];
const WING: [[f32; 3]; 2] = [[1.0, -1.0, 0.0], [1.0, 1.0, 0.0]];

fn upright(height: f32) -> [[f32; 3]; 3] {
    [
        [0.0, height - 0.5, -0.5],
        [0.0, height - 0.5, 0.5],
        [0.0, height + 0.5, 0.0],
    ]
}

fn crossing(pairs: &[[u32; 2]]) -> Hits {
    Hits {
        crossing: pairs.to_vec(),
        touching: Vec::new(),
    }
}

fn touching(pairs: &[[u32; 2]]) -> Hits {
    Hits {
        crossing: Vec::new(),
        touching: pairs.to_vec(),
    }
}

#[test]
fn finds_exactly_the_crossing_triangle_pairs() {
    let floor = surface(&FLAT, &[[0, 1, 2]]).expect("faces");
    let [through, above] = [0.0, 0.6].map(upright);
    let positions: Vec<_> = through.into_iter().chain(above).collect();
    let posts = surface(&positions, &[[0, 1, 2], [3, 4, 5]]).expect("faces");
    assert_eq!(intersecting_faces(&floor, &posts, 0.0), crossing(&[[0, 0]]));
    assert!(surface(&FLAT, &[]).is_none());
}

#[test]
fn faces_crossing_less_deep_than_touch_are_touching() {
    let tilted = [[-0.5, -0.001, -0.2], [0.5, 0.001, -0.2], [0.0, 0.001, 0.3]];
    let both = surface(&[FLAT, tilted].concat(), &[[0, 1, 2], [3, 4, 5]]).expect("faces");
    assert_eq!(self_intersecting_faces(&both, 0.0), crossing(&[[0, 1]]));
    assert_eq!(self_intersecting_faces(&both, 0.002), touching(&[[0, 1]]));
}

#[test]
fn a_shared_corner_does_not_make_a_deep_crossing_touch_whether_or_not_the_index_is_shared() {
    let seam: Vec<_> = FAN.into_iter().chain([FAN[0]]).chain(WING).collect();
    let seam = surface(&seam, &[[0, 1, 2], [3, 4, 5]]).expect("faces");
    let shared: Vec<_> = FAN.into_iter().chain(WING).collect();
    let shared = surface(&shared, &[[0, 1, 2], [0, 3, 4]]).expect("faces");
    for mesh in [&seam, &shared] {
        assert_eq!(self_intersecting_faces(mesh, 0.01), crossing(&[[0, 1]]));
    }
}

#[test]
fn faces_sharing_an_edge_do_not_cross() {
    let hinge = [[0.0, 0.0, -1.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.9, 0.01, 0.0]];
    let folded = surface(&hinge, &[[0, 1, 2], [0, 1, 3]]).expect("faces");
    assert_eq!(self_intersecting_faces(&folded, 0.0), Hits::default());
}
