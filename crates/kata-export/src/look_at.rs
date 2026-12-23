use std::collections::BTreeMap;

use kata_kernel::{inverted, joint_positions, matrix, world_matrices};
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
        let offset = inverted(matrix(&world_matrices(skeleton)[head]))
            .map(|to_head| to_head.transform_point3(between))
            .filter(|offset| offset.is_finite());
        let mut written = ranges("bone", &rules.bone);
        let (mut kind, mut note) = (
            Kind::Suspect,
            "the eye joints turn the gaze; the head joint's world matrix has no inverse to place its start with, so \
             each viewer picks one",
        );
        if let Some(offset) = offset {
            written["offsetFromHeadBone"] = json!(offset.to_array());
            (kind, note) = (
                Kind::Converted,
                "the eye joints turn the gaze, which starts midway between them",
            );
        }
        entry(manifest, kind, "lookAt", note);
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

#[cfg(test)]
mod tests {
    use glam::Mat4;
    use kata_kernel::rows;
    use kata_model::Skeleton;

    use super::*;

    #[test]
    fn a_head_without_an_inverse_gets_no_offset() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        let [left, right] = profile.look_at.eyes.clone();
        let humanoid = BTreeMap::from([(profile.look_at.head.clone(), 0), (left, 1), (right, 2)]);
        for (scale, offset) in [
            (1.0, json!([0.0_f32, 0.5_f32, 0.0_f32])),
            (0.0, Value::Null),
            (f32::NAN, Value::Null),
        ] {
            let tree = PartTree {
                skeleton: Some(Skeleton {
                    names: ["head".into(), "eye.L".into(), "eye.R".into()].into(),
                    parents: [-1, 0, 0].into(),
                    translations: [[0.0, 1.0, 0.0], [0.25, 0.5, 0.0], [-0.25, 0.5, 0.0]].into(),
                    rotations: [[0.0, 0.0, 0.0, 1.0]; 3].into(),
                    scales: [[scale; 3], [1.0; 3], [1.0; 3]].into(),
                    bind_reference: None,
                    inverse_binds: [rows(Mat4::IDENTITY); 3].into(),
                }),
                ..PartTree::default()
            };
            let mut manifest = Manifest::new();
            let written = look_at(&tree, &profile, &humanoid, &json!({}), &mut manifest).expect("eye joints");
            assert_eq!(written["type"], "bone");
            assert_eq!(written.get("offsetFromHeadBone").is_some(), offset.is_array());
            assert_eq!(written["offsetFromHeadBone"], offset);
            assert_eq!(matches!(manifest[0].kind, Kind::Suspect), offset.is_null());
        }
    }
}
