use kata_lib::intersect::{Hits, intersecting_faces, self_intersecting_faces, surface};

const FLAT: [[f32; 3]; 3] = [[-1.0, 0.0, -1.0], [1.0, 0.0, -1.0], [0.0, 0.0, 1.0]];
const FAN: [[f32; 3]; 3] = [[0.0, 0.0, 0.0], [2.0, 0.0, -1.0], [2.0, 0.0, 1.0]];
const WING: [[f32; 3]; 2] = [[3.0, -1.0, 0.0], [3.0, 1.0, 0.0]];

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
fn faces_crossing_where_their_corners_meet_are_touching() {
    let fold = |apex: [f32; 3]| {
        let positions: Vec<_> = FAN.into_iter().chain([apex]).chain(WING).collect();
        surface(&positions, &[[0, 1, 2], [3, 4, 5]]).expect("faces")
    };
    let seam = fold([0.0; 3]);
    assert_eq!(self_intersecting_faces(&seam, 0.0), touching(&[[0, 1]]));
    let near = fold([-0.001, 0.0, 0.0]);
    assert_eq!(self_intersecting_faces(&near, 0.0), crossing(&[[0, 1]]));
    assert_eq!(self_intersecting_faces(&near, 0.002), touching(&[[0, 1]]));
}

#[test]
fn faces_sharing_a_vertex_are_not_tested_against_each_other() {
    let positions: Vec<_> = FAN.into_iter().chain(WING).collect();
    let shared = surface(&positions, &[[0, 1, 2], [0, 3, 4]]).expect("faces");
    assert_eq!(self_intersecting_faces(&shared, 0.0), Hits::default());
}
