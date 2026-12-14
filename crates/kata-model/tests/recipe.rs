use kata_model::recipe::{describe, flatten, nest, parse};
use kata_model::{Source, Step};
use serde_json::json;

fn source(value: serde_json::Value) -> Source {
    serde_json::from_value(value).expect("a source")
}

#[test]
fn nested_sources_flatten_to_steps_and_nest_back_unchanged() {
    let old = source(json!({
        "op": "layer_bind",
        "params": {"path": "ink", "layer": {"driver": "face"}, "on": {
            "op": "sculpt",
            "params": {"layers": [], "on": {"op": "deform", "params": {"field": null, "on": null}}, "rest": {}},
        }, "paint": {"a": 1}},
    }));
    let steps = flatten(&old);
    let ops: Vec<_> = steps.iter().map(|step| step.op.as_str()).collect();
    assert_eq!(ops, ["deform", "sculpt", "layer_bind"]);
    assert_eq!(steps[0].params, json!({"field": null, "on": null}));
    assert!(steps[1].params.get("on").is_none());
    let back = nest(&steps).expect("legacy steps nest");
    assert_eq!(
        serde_json::to_string(&back).unwrap_or_default(),
        serde_json::to_string(&old).unwrap_or_default()
    );
    assert_eq!(parse(&describe(&steps)).expect("parses"), steps);
}

#[test]
fn a_step_old_files_cannot_hold_turns_the_recipe_into_a_list() {
    let mut steps = flatten(&source(json!({"op": "agent", "params": {}})));
    let mut edit = Step::new("edit", json!({"normals": "kept"}));
    edit.id = Some("edit#1".into());
    edit.stash = json!({"ids": [7]});
    steps.push(edit.into());
    assert!(nest(&steps).is_none());
    let listed = describe(&steps);
    assert_eq!(listed[1]["id"], "edit#1");
    assert_eq!(parse(&listed).expect("parses"), steps);
    assert_eq!(steps[1].name(1), "edit#1");
    assert_eq!(steps[0].name(0), "agent#0");
}
