use kata_kernel::skin::blend;

#[test]
fn merges_before_limiting_with_deterministic_ties() {
    let skin = blend([(4, 0.125), (5, 0.125), (3, 0.25), (4, 0.125), (2, 0.125), (1, 0.25)]).expect("weights");
    assert_eq!(skin.joints, [1, 3, 4, 2]);
    assert!((skin.dropped - 0.125).abs() <= f32::EPSILON);
    assert!((skin.weights.iter().sum::<f32>() - 1.0).abs() <= f32::EPSILON);
    assert!((skin.weights[0] - 2.0 / 7.0).abs() <= f32::EPSILON);
}

#[test]
fn rejects_undefined_blends() {
    for weight in [0.0, -1.0, f32::NAN, f32::INFINITY] {
        assert!(blend([(1, weight)]).is_err());
    }
}
