use std::collections::BTreeMap;

use kata_kernel::{inverted, joint_positions, matrix, world_matrices};
use kata_model::PartTree;
use serde_json::{Value, json};

use crate::{Error, Kind, Manifest, Profile, entry, profile::RangeMap};

/// `VRMC_vrm.lookAt` from the eye joints, or from the gaze expressions when an eye joint is missing.
pub fn look_at(
    tree: &PartTree,
    profile: &Profile,
    humanoid: &BTreeMap<String, usize>,
    expressions: &Value,
    manifest: &mut Manifest,
) -> Result<Option<Value>, Error> {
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
        return Ok(Some(written));
    }
    if rules.bone_override {
        return Err(Error::Input(
            "look_at_output_scale requires both eye joints in mapping".into(),
        ));
    }
    Ok(rules
        .expressions
        .iter()
        .any(|name| expressions["preset"][name]["morphTargetBinds"].is_array())
        .then(|| {
            entry(
                manifest,
                Kind::Defaulted,
                "lookAt",
                "gaze expressions turn the gaze; without both eye joints no eye turn range applies and each viewer \
                 picks where the gaze starts",
            );
            ranges("expression", &rules.expression)
        }))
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

    fn eyed(scale: f32) -> PartTree {
        PartTree {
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
        }
    }

    fn eye_joints(profile: &Profile) -> BTreeMap<String, usize> {
        let [left, right] = profile.look_at.eyes.clone();
        BTreeMap::from([(profile.look_at.head.clone(), 0), (left, 1), (right, 2)])
    }

    #[test]
    fn the_output_scale_reaches_every_range_and_defaults_to_the_profile() {
        let vrm1 = || Profile::builtin("vrm1").expect("vrm1");
        let wide = vrm1().with_look_at_output_scale(25.0).expect("in range");
        for (profile, scale) in [(vrm1(), 10.0), (wide, 25.0)] {
            let humanoid = eye_joints(&profile);
            let written = look_at(&eyed(1.0), &profile, &humanoid, &json!({}), &mut Manifest::new())
                .expect("valid")
                .expect("eyes");
            for range in ["HorizontalInner", "HorizontalOuter", "VerticalDown", "VerticalUp"] {
                let want = json!({"inputMaxValue": 90.0, "outputScale": scale});
                assert_eq!(written[format!("rangeMap{range}")], want);
            }
        }
        assert!(vrm1().with_look_at_output_scale(90.0).is_ok());
        for bad in [0.0, -1.0, 90.1, f32::NAN, f32::INFINITY] {
            let error = vrm1().with_look_at_output_scale(bad).expect_err("out of range");
            assert!(error.to_string().contains("look_at_output_scale"), "{error}");
        }
    }

    #[test]
    fn a_set_output_scale_needs_both_eye_joints() {
        let vrm1 = || Profile::builtin("vrm1").expect("vrm1");
        let set = vrm1().with_look_at_output_scale(25.0).expect("in range");
        let both = eye_joints(&set);
        let gaze = json!({"preset": {"lookUp": {"morphTargetBinds": []}}});
        for missing in [&set.look_at.eyes[..], &set.look_at.eyes[..1], &set.look_at.eyes[1..]] {
            let mut humanoid = both.clone();
            humanoid.retain(|bone, _| !missing.contains(bone));
            for (expressions, kind) in [(&json!({}), None), (&gaze, Some("expression"))] {
                let write = |profile| look_at(&eyed(1.0), profile, &humanoid, expressions, &mut Manifest::new());
                let error = write(&set).expect_err("no eye joints");
                assert!(matches!(&error, Error::Input(_)), "{error}");
                assert!(
                    error
                        .to_string()
                        .contains("look_at_output_scale requires both eye joints")
                );
                let written = write(&vrm1()).expect("the profile's own scale");
                assert_eq!(written.as_ref().map(|found| found["type"].as_str()), kind.map(Some));
            }
        }
    }

    #[test]
    fn a_head_without_an_inverse_gets_no_offset() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        let humanoid = eye_joints(&profile);
        for (scale, offset) in [
            (1.0, json!([0.0_f32, 0.5_f32, 0.0_f32])),
            (0.0, Value::Null),
            (f32::NAN, Value::Null),
        ] {
            let mut manifest = Manifest::new();
            let written = look_at(&eyed(scale), &profile, &humanoid, &json!({}), &mut manifest)
                .expect("valid")
                .expect("eye joints");
            assert_eq!(written["type"], "bone");
            assert_eq!(written.get("offsetFromHeadBone").is_some(), offset.is_array());
            assert_eq!(written["offsetFromHeadBone"], offset);
            assert_eq!(matches!(manifest[0].kind, Kind::Suspect), offset.is_null());
        }
    }
}
