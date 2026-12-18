use kata_model::closest;

#[test]
fn the_closest_name_is_one_containing_it_then_the_fewest_edits() {
    assert_eq!(closest("hair", ["hair.bangs", "hair.tail"]), Some("hair.tail"));
    assert_eq!(closest("shadow_bais", ["rim", "shadow_bias"]), Some("shadow_bias"));
    assert_eq!(closest("hair.fringe", ["body", "hair.tail"]), None);
    assert_eq!(closest("", ["body"]), None);
}
