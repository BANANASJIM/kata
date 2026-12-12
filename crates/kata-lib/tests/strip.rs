use kata_lib::strip::Strip;

#[test]
fn continuation_needs_a_matching_previous_row() {
    let mut strip = Strip::default();
    let row = [[0.0; 3]; 2];
    assert!(strip.row(&row, 0.0, false).is_err());
    strip.row(&row, 0.0, true).expect("first row");
    assert!(strip.row(&[[0.0; 3]; 3], 1.0, false).is_err());
    strip.row(&row, 1.0, false).expect("matching row");
    assert_eq!(strip.indices, [[0, 2, 1], [1, 2, 3]]);
}
