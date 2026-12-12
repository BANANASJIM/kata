use kata_kernel::weights::{limit, merged, pack};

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
    assert!(error.contains("a vertex holds 1 to 4 influences"), "{error}");
}

#[test]
fn merged_sums_repeated_joints_and_pads_with_joint_zero() {
    assert_eq!(
        merged([3, 5, 3, 9], [0.25, 0.5, 0.25, 0.0]),
        ([3, 5, 0, 0], [0.5, 0.5, 0.0, 0.0])
    );
}
