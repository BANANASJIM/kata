//! The joint-only subset of `VRMC_node_constraint`.
use std::collections::BTreeMap;

use kata_model::{
    Report,
    driver::{AimAxis, Axis, Driver},
};
use serde::Deserialize;
use serde_json::{Value, json};

pub const NAME: &str = "VRMC_node_constraint";

#[must_use]
pub fn encode(source: usize, driver: &Driver) -> Value {
    let rule = match (driver.roll, driver.aim) {
        (Some(axis), _) => json!({"roll":{"source":source,"weight":driver.weight,"rollAxis":axis}}),
        (None, Some(axis)) => json!({"aim":{"source":source,"weight":driver.weight,"aimAxis":axis}}),
        (None, None) => json!({"rotation":{"source":source,"weight":driver.weight}}),
    };
    json!({"specVersion":"1.0","constraint":rule})
}

#[derive(Deserialize)]
struct Rule {
    source: u64,
    weight: Option<f32>,
}

fn decode(value: &Value, joints: &BTreeMap<u64, String>) -> Option<Driver> {
    if value["specVersion"] != "1.0" {
        return None;
    }
    let constraint = value["constraint"].as_object()?;
    let (rule, roll, aim) = if let Some(rule) = constraint.get("roll") {
        (rule, Some(Axis::deserialize(&rule["rollAxis"]).ok()?), None)
    } else if let Some(rule) = constraint.get("aim") {
        (rule, None, Some(AimAxis::deserialize(&rule["aimAxis"]).ok()?))
    } else {
        (constraint.get("rotation")?, None, None)
    };
    let rule = Rule::deserialize(rule).ok()?;
    Some(Driver {
        source: joints.get(&rule.source)?.clone(),
        weight: rule.weight.unwrap_or(1.),
        roll,
        aim,
    })
}

pub(crate) fn read(
    root: &Value,
    joints: &BTreeMap<u64, String>,
    drivers: &mut BTreeMap<String, Driver>,
    report: &mut Report,
) {
    for (i, node) in (0u64..).zip(root["nodes"].as_array().into_iter().flatten()) {
        let Some(rule) = node["extensions"].get(NAME) else {
            continue;
        };
        if let (Some(target), Some(driver)) = (joints.get(&i), decode(rule, joints)) {
            drivers.insert(target.clone(), driver);
        } else {
            report.losses.push(format!(
                "dropped {NAME} at node {i}: only joint roll, aim and rotation 1.0 are supported"
            ));
        }
    }
}
