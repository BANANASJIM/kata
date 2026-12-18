use std::collections::BTreeSet;

use kata_model::{EDIT_TY, Ty};
use kata_ops::{ERRORS, ops};

fn mutates(op: &kata_model::OpSpec) -> bool {
    op.returns == EDIT_TY || (op.method && op.returns == Ty::Value("Character"))
}

#[test]
fn every_op_declares_its_types_units_changes_and_errors() {
    let codes: BTreeSet<&str> = ERRORS.iter().map(|(code, _)| *code).collect();
    let mut names = BTreeSet::new();
    let mut gaps = Vec::new();
    for op in ops() {
        assert!(names.insert(op.name), "{} is listed twice", op.name);
        if !op.returns.declared() {
            gaps.push(format!("{} returns no declared type", op.name));
        }
        if mutates(op) && op.footprint.changes.is_empty() {
            gaps.push(format!(
                "{} returns a modified character but declares no changes",
                op.name
            ));
        }
        gaps.extend(
            op.errors
                .iter()
                .filter(|code| !codes.contains(*code))
                .map(|code| format!("{} names unknown error code {code}", op.name)),
        );
        for param in op.params {
            if !param.ty.declared() {
                gaps.push(format!("{}.{} has no declared type", op.name, param.name));
            }
            if param.ty.numeric() && param.unit.is_none() {
                gaps.push(format!("{}.{} is numeric and has no unit", op.name, param.name));
            }
        }
    }
    assert!(gaps.is_empty(), "{}", gaps.join("\n"));
}

#[test]
fn spec_by_name_is_one_compact_op_and_the_catalog_lists_them_all() {
    let catalog = kata_ops::spec(None).expect("catalog");
    assert_eq!(catalog["ops"].as_object().expect("ops").len(), ops().count());
    let deform = kata_ops::spec(Some("deform")).expect("deform");
    assert!(deform["signature"].as_str().expect("signature").ends_with("-> Edit"));
    assert_eq!(deform["input_schema"]["required"], serde_json::json!(["character"]));
    let error = kata_ops::spec(Some("deforn")).expect_err("a typo");
    let problem = error.problem();
    assert_eq!(
        (problem.code, problem.target.as_deref()),
        ("unknown_name", Some("deforn"))
    );
    assert_eq!(problem.suggestion.as_deref(), Some("did you mean deform?"));
    let far = kata_ops::spec(Some("zzzzzz")).expect_err("no op is close");
    assert_eq!(far.problem().suggestion.as_deref(), Some("kata.spec()"));
}
