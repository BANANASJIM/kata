use kata_kernel::weights::{limit, merged, pack, pack_row};

const TOLERANCE: f32 = 1e-6;

#[test]
fn weights_are_summed_ranked_limited_and_normalized() {
    let (joints, weights) = limit(
        &[[0, 1, 2, 3], [1, 1, 2, 0], [0; 4]],
        &[[0.1, 0.4, 0.3, 0.2], [0.2, 0.2, 0.5, 0.1], [0.0; 4]],
        2,
    )
    .expect("limit");
    assert_eq!(&*joints, [[1, 2, 0, 0], [2, 1, 0, 0], [0; 4]]);
    for (got, want) in weights
        .iter()
        .flatten()
        .zip([0.4 / 0.7, 0.3 / 0.7, 0.0, 0.0, 0.5 / 0.9, 0.4 / 0.9])
    {
        assert!((got - want).abs() < TOLERANCE, "{weights:?}");
    }
    assert_eq!(weights[2], [0.0; 4]);
    let (joints, weights) = pack(&[0.0, 2.0, 0.0, 6.0, 0.0, 0.0], 6, 4).expect("pack");
    assert_eq!(
        (&*joints, &*weights),
        (&[[3, 1, 0, 0]][..], &[[0.75, 0.25, 0.0, 0.0]][..])
    );
    let error = limit(&[], &[], 5).expect_err("limit").to_string();
    assert!(error.contains("packing operation accepts 1 to 4 influences"), "{error}");
}

#[test]
fn merged_sums_repeated_joints_and_pads_with_joint_zero() {
    assert_eq!(
        merged([3, 5, 3, 9], [0.25, 0.5, 0.25, 0.0]),
        ([3, 5, 0, 0], [0.5, 0.5, 0.0, 0.0])
    );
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
