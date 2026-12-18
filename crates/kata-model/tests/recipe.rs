use kata_model::Step;
use kata_model::recipe::{describe, parse};
use serde_json::json;

#[test]
fn steps_read_and_write_as_one_list() {
    let mut edit = Step::new("edit", json!({"normals": "kept"}));
    edit.id = Some("edit#1".into());
    edit.stash = json!({"ids": [7]});
    let steps = vec![Step::new("agent", json!({})).into(), edit.into()];
    let listed = describe(&steps);
    assert_eq!(listed[0], json!({"op": "agent", "params": {}}));
    assert_eq!(listed[1]["id"], "edit#1");
    assert_eq!(parse(&listed).expect("parses"), steps);
    assert_eq!(describe(&[]), json!([]));
    assert!(parse(&json!({"op": "agent", "params": {}})).is_err());
    assert_eq!(steps[0].name(0), "agent#0");
}
