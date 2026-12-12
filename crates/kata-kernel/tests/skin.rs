use kata_kernel::weights::pack_row;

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
