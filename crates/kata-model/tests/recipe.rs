use kata_model::recipe::{describe, flatten, parse};
use kata_model::{Source, Step};
use serde_json::json;

#[test]
fn nested_sources_of_old_files_read_as_steps() {
    let old: Source = serde_json::from_value(json!({
        "op": "layer_bind",
        "params": {"path": "ink", "layer": {"driver": "face"}, "on": {
            "op": "sculpt",
            "params": {"layers": [], "on": {"op": "deform", "params": {"field": null, "on": null}}, "rest": {}},
        }, "paint": {"a": 1}},
    }))
    .expect("a source");
    let steps = flatten(&old);
    let ops: Vec<_> = steps.iter().map(|step| step.op.as_str()).collect();
    assert_eq!(ops, ["deform", "sculpt", "layer_bind"]);
    assert_eq!(steps[0].params, json!({"field": null, "on": null}));
    assert_eq!(steps[1].params, json!({"layers": [], "rest": {}}));
    assert_eq!(
        steps[2].params,
        json!({"path": "ink", "layer": {"driver": "face"}, "paint": {"a": 1}})
    );
}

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
