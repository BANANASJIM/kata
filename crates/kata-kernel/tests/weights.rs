use kata_kernel::weights::{pack, pack_row};

const TOLERANCE: f32 = 1e-6;

#[test]
fn weights_are_summed_ranked_limited_and_normalized() {
    let rows = [
        ([0, 1, 2, 3], [0.1, 0.4, 0.3, 0.2]),
        ([1, 1, 2, 0], [0.2, 0.2, 0.5, 0.1]),
    ];
    let wanted = [
        ([1, 2, 0, 0], [0.4 / 0.7, 0.3 / 0.7, 0.0, 0.0]),
        ([2, 1, 0, 0], [0.5 / 0.9, 0.4 / 0.9, 0.0, 0.0]),
    ];
    for ((joints, weights), (slots, shares)) in rows.into_iter().zip(wanted) {
        let skin = pack_row(joints.into_iter().zip(weights), 2).expect("limit");
        assert_eq!(skin.joints, slots);
        for (got, want) in skin.weights.iter().zip(shares) {
            assert!((got - want).abs() < TOLERANCE, "{skin:?}");
        }
    }
    let (joints, weights) = pack(&[0.0, 2.0, 0.0, 6.0, 0.0, 0.0], 6, 4).expect("pack");
    assert_eq!(
        (&*joints, &*weights),
        (&[[3, 1, 0, 0]][..], &[[0.75, 0.25, 0.0, 0.0]][..])
    );
    let error = pack_row([], 5).expect_err("limit").to_string();
    assert!(error.contains("packing operation accepts 1 to 4 influences"), "{error}");
}

#[test]
fn merges_before_limiting_with_deterministic_ties() {
    let skin = pack_row(
        [(4, 0.125), (5, 0.125), (3, 0.25), (4, 0.125), (2, 0.125), (1, 0.25)],
        4,
    )
    .expect("weights");
    assert_eq!(skin.joints, [1, 3, 4, 2]);
    assert!((skin.dropped - 0.125).abs() <= f32::EPSILON);
    assert!((skin.weights.iter().sum::<f32>() - 1.0).abs() <= f32::EPSILON);
    assert!((skin.weights[0] - 2.0 / 7.0).abs() <= f32::EPSILON);
}

#[test]
fn retains_unweighted_rows_and_reports_loss() {
    let skin = pack_row([(1, 0.0)], 4).expect("unweighted row");
    assert_eq!(skin.weights, [0.0; 4]);
    assert_eq!(skin.dropped, 1.0);
}
