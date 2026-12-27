use kata_lib::intersect::{
    Hits, SegmentHits, intersecting_faces, intersection_segments, self_intersecting_faces, surface,
};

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

const TRI: [[u32; 3]; 1] = [[0, 1, 2]];

fn contacts(a: &[[f32; 3]], b: &[[f32; 3]]) -> SegmentHits {
    let mut hits = intersection_segments(&[(a, &TRI, &[0]), (b, &TRI, &[0])], &[(0, 1)]);
    hits.pop().map_or_default(|(_, _, hits)| hits)
}

#[test]
fn segments_distinguish_interior_boundary_and_point_contacts() {
    use kata_lib::intersect::SegmentKind::{Cross, Edge};

    let crossing = contacts(&FLAT, &upright(0.0));
    let hit = &crossing.segments[0];
    assert_eq!(hit.kind, Cross);
    assert_eq!(hit.p0, [0.0, 0.0, -0.25]);
    assert_eq!(hit.p1, [0.0, 0.0, 0.25]);
    assert!((crossing.cross_length - 0.5).abs() < f64::EPSILON);

    let edge = contacts(&FLAT, &upright(0.5));
    assert_eq!(edge.segments[0].kind, Edge);
    assert_eq!(edge.segments[0].p0, [0.0, 0.0, -0.5]);
    assert_eq!(edge.segments[0].p1, [0.0, 0.0, 0.5]);
    assert!(edge.cross_length.abs() < f64::EPSILON);

    let point = contacts(&FLAT, &upright(-0.5));
    assert_eq!(
        point,
        SegmentHits {
            points: vec![[0, 0]],
            ..SegmentHits::default()
        }
    );
    assert_eq!(contacts(&FLAT, &upright(0.500_001)), SegmentHits::default());
}

#[test]
fn coplanar_area_edge_and_point_are_distinct() {
    use kata_lib::intersect::SegmentKind::Edge;

    let overlap = [[-0.5, 0.0, -1.5], [0.5, 0.0, -1.5], [0.0, 0.0, 0.5]];
    for other in [
        &FLAT,
        &overlap,
        &[[0.0, 0.0, 0.5], [0.25, 0.0, -0.5], [-0.25, 0.0, -0.5]],
    ] {
        let hits = contacts(&FLAT, other);
        assert_eq!(
            hits,
            SegmentHits {
                coplanar: vec![[0, 0]],
                ..SegmentHits::default()
            }
        );
    }

    let outside = [[-2.0, 0.0, -1.0], [-0.5, 0.0, -1.0], [0.0, 0.0, -2.0]];
    let hits = contacts(&FLAT, &outside);
    assert_eq!(hits.coplanar, Vec::<[u32; 2]>::new());
    assert_eq!(hits.segments[0].kind, Edge);
    assert_eq!(hits.segments[0].p0, [-1.0, 0.0, -1.0]);
    assert_eq!(hits.segments[0].p1, [-0.5, 0.0, -1.0]);

    let tip = [[0.0, 0.0, 1.0], [0.5, 0.0, 2.0], [-0.5, 0.0, 2.0]];
    assert_eq!(contacts(&FLAT, &tip).points, [[0, 0]]);
    let miss = [[0.0, 0.0, 1.001], [2.0, 0.0, -1.0], [0.6, 0.0, 1.0]];
    assert_eq!(contacts(&FLAT, &miss), SegmentHits::default());
}

#[test]
fn only_a_shared_polygon_diagonal_is_promoted() {
    use kata_lib::intersect::SegmentKind::{Cross, Edge};

    let quad = [[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0], [-1.0, 0.0, 0.0]];
    let fan = [[0, 1, 2], [0, 2, 3]];
    let upright = upright(0.0);
    for (parents, kind, length) in [([0, 0], Cross, 0.5), ([0, 1], Edge, 0.0)] {
        let results = intersection_segments(&[(&quad, &fan, &parents), (&upright, &TRI, &[0])], &[(1, 0), (0, 1)]);
        let [(0, 1, hits)] = results.as_slice() else {
            panic!("expected one ordered mesh pair");
        };
        assert_eq!(hits.segments.len(), 2);
        assert!(hits.segments.iter().all(|hit| hit.kind == kind));
        assert!((hits.cross_length - length).abs() < f64::EPSILON);
    }
}

#[test]
fn crossing_union_counts_partial_duplicates_and_preserves_distinct_lines() {
    let horizontal = [[-6.0, 0.0, -6.0], [6.0, 0.0, -6.0], [0.0, 0.0, 6.0]];
    let rows = [(0.0, 0.0), (0.0, 0.0), (0.0, 0.75), (0.0, 2.0), (1.0, 0.0)];
    let vertical: Vec<_> = rows
        .into_iter()
        .flat_map(|(x, z)| [[x, -1.0, z - 1.0], [x, -1.0, z + 1.0], [x, 1.0, z]])
        .collect();
    let triangles = [[0, 1, 2], [3, 4, 5], [6, 7, 8], [9, 10, 11], [12, 13, 14]];
    let results = intersection_segments(
        &[(&horizontal, &TRI, &[0]), (&vertical, &triangles, &[0, 1, 2, 3, 4])],
        &[(0, 1)],
    );
    let hits = &results[0].2;
    assert_eq!(hits.segments.len(), 5);
    assert!((hits.cross_length - 3.75).abs() < f64::EPSILON);
}

#[test]
fn coincident_section_endpoints_from_two_edges_are_a_point() {
    let a = [[0.0, -1.0, 0.0], [1.0, 2.0, 0.0], [-1.0, 2.0, 0.0]];
    let b = [[0.0, 0.0, -2.0], [1.0, 0.0, 4.0], [2.0, 0.0, -2.0]];
    let point = contacts(&a, &b);
    assert_eq!(
        point,
        SegmentHits {
            points: vec![[0, 0]],
            ..SegmentHits::default()
        }
    );

    let nudged = b.map(|[x, y, z]| [x + f32::EPSILON, y, z]);
    assert_eq!(contacts(&a, &nudged), SegmentHits::default());
}

#[test]
fn crossing_union_merges_tiny_segment_preceding_long_tilted_overlap() {
    let plane_a = [[-10.0, -3.0, -5.0], [10.0, 4.0, -5.0], [0.0, 2.0, 10.0]];
    let strip_on_x_eq_z = |t0: f32, t1: f32| [[t0, -5.0, t0], [t1, -5.0, t1], [t0, 5.0, t0]];
    let tiny = strip_on_x_eq_z(0.0, 1e-6);
    let long = strip_on_x_eq_z(2e-7, 5.0);
    let both: Vec<_> = tiny.into_iter().chain(long).collect();
    let single = &intersection_segments(&[(&plane_a, &TRI, &[0]), (&long, &TRI, &[0])], &[(0, 1)])[0].2;
    let tiny_len = intersection_segments(&[(&plane_a, &TRI, &[0]), (&tiny, &TRI, &[0])], &[(0, 1)])[0]
        .2
        .cross_length;
    let combined = &intersection_segments(
        &[(&plane_a, &TRI, &[0]), (&both, &[[0, 1, 2], [3, 4, 5]], &[0, 1])],
        &[(0, 1)],
    )[0]
    .2;
    assert_eq!(combined.segments.len(), 2);
    assert!(tiny_len > 0.0);
    assert!(combined.cross_length < tiny_len.mul_add(0.75, single.cross_length));
}
