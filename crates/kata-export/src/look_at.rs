use std::collections::BTreeMap;

use glam::Vec3;
use kata_kernel::{joint_positions, matrix, world_matrices};
use kata_model::PartTree;
use serde_json::{Value, json};

use crate::{Kind, Manifest, Profile, entry, profile::RangeMap};

/// `VRMC_vrm.lookAt` from the eye joints, or from the gaze expressions when an eye joint is missing.
pub fn look_at(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    expressions: &Value,
    manifest: &mut Manifest,
) -> Option<Value> {
    let rules = &profile.look_at;
    let joint = |bone: &String| humanoid.get(bone).copied();
    let [left, right] = &rules.eyes;
    if let (Some(skeleton), Some(head), Some(left), Some(right)) =
        (&tree.skeleton, joint(&rules.head), joint(left), joint(right))
    {
        let positions = joint_positions(skeleton);
        let between = positions[left].midpoint(positions[right]);
        let offset: Vec3 = matrix(&world_matrices(skeleton)[head])
            .inverse()
            .transform_point3(between);
        let mut written = ranges("bone", &rules.bone);
        written["offsetFromHeadBone"] = json!(offset.to_array());
        entry(
            manifest,
            Kind::Converted,
            "lookAt",
            "the eye joints turn the gaze, which starts midway between them",
        );
        return Some(written);
    }
    rules
        .expressions
        .iter()
        .any(|name| expressions["preset"][name]["morphTargetBinds"].is_array())
        .then(|| {
            entry(
                manifest,
                Kind::Defaulted,
                "lookAt",
                "gaze expressions turn the gaze; without both eye joints each viewer picks where it starts",
            );
            ranges("expression", &rules.expression)
        })
}

fn ranges(kind: &str, range: &RangeMap) -> Value {
    json!({
        "type": kind,
        "rangeMapHorizontalInner": range,
        "rangeMapHorizontalOuter": range,
        "rangeMapVerticalDown": range,
        "rangeMapVerticalUp": range,
    })
}
