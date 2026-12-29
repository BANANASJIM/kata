use std::collections::BTreeMap;

use kata_kernel::{Turn, inverted, joint_positions, matrix, world_matrices};
use kata_model::{PartTree, SemanticPath};
use serde::Deserialize;
use serde_json::{Value, json};

use crate::{Error, Kind, Manifest, Profile, entry, gaze, gaze_clearance, humanoid::edge, invalid};

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum LookAtMode {
    #[default]
    Auto,
    Bone,
    Expression,
}

#[derive(Default, Deserialize)]
pub struct Gaze {
    pub lids: Vec<SemanticPath>,
    pub mode: LookAtMode,
    pub ranges: Option<BTreeMap<String, f64>>,
    pub imported: Option<Value>,
    pub turns: BTreeMap<String, BTreeMap<String, Turn>>,
}

type Humanoid = BTreeMap<String, usize>;

impl Gaze {
    /// Bake after rest conversion, while the eye pivots and the surface regions are still available.
    pub fn prepare(
        &self,
        tree: &mut PartTree,
        profile: &Profile,
        humanoid: &mut Humanoid,
        source: &gaze::Source,
        manifest: &mut Manifest,
    ) -> Result<Option<Value>, Error> {
        let rules = &profile.look_at;
        let presets = &edge(profile)?.presets;
        let names = rules
            .expressions
            .each_ref()
            .map(|name| presets.get(name).map_or(name.as_str(), String::as_str));
        let eyes = rules.eyes.iter().all(|bone| humanoid.contains_key(bone));
        let bound = |tree: &PartTree, name: &str| {
            tree.mapping
                .expressions
                .get(name)
                .is_some_and(|rows| rows.iter().any(|b| b.weight != 0.))
        };
        let coupled = names.iter().any(|&name| {
            bound(tree, name)
                && self
                    .turns
                    .get(name)
                    .is_some_and(|joints| joints.values().any(|turn| turn.degrees != 0.))
        });
        let imported = self.imported.as_ref().or(source.tree.look_at.as_ref());
        let expression = match self.mode {
            LookAtMode::Expression => true,
            LookAtMode::Bone => false,
            LookAtMode::Auto => {
                !rules.bone_override
                    && match imported.and_then(|look| look["type"].as_str()) {
                        Some("expression") => true,
                        Some("bone") => false,
                        _ => coupled || (!eyes && names.iter().any(|&name| bound(tree, name))),
                    }
            }
        };
        if expression {
            if rules.bone_override {
                return invalid("look_at_output_scale cannot be used with look_at='expression'".into());
            }
            for (name, preset) in names.iter().zip(&rules.expressions) {
                if let Some(joints) = self.turns.get(*name) {
                    gaze::bake(tree, name, preset, joints, source, manifest)?;
                }
            }
            if !names.iter().any(|&name| bound(tree, name)) {
                return invalid(
                    "look_at='expression' needs a gaze morph bind or turns that move exported points".into(),
                );
            }
            gaze_clearance::check(tree, names, &self.lids, manifest)?;
        } else {
            if !eyes {
                if rules.bone_override {
                    return invalid("look_at_output_scale requires both eye joints in mapping".into());
                }
                if self.mode == LookAtMode::Bone {
                    return invalid("look_at='bone' requires both eye joints in mapping".into());
                }
                return Ok(None);
            }
            if coupled || rules.bone_override && !self.turns.is_empty() {
                entry(
                    manifest,
                    Kind::Defaulted,
                    "lookAt",
                    "bone gaze does not drive the gaze morphs",
                );
            }
        }
        let mut written = self.ranges(profile, names, expression, imported)?;
        if let Some(origin) = imported.and_then(|look| look.get("offsetFromHeadBone")) {
            written["offsetFromHeadBone"] = json!(
                <[f64; 3]>::deserialize(origin)
                    .map_err(|err| Error::Input(format!("look_at.offsetFromHeadBone: {err}")))?
            );
        } else {
            offset(tree, profile, humanoid, &mut written, manifest);
        }
        if expression {
            omit_eyes(humanoid, &rules.eyes, manifest);
        }
        Ok(Some(written))
    }

    fn ranges(
        &self,
        profile: &Profile,
        [up, down, left, right]: [&str; 4],
        expression: bool,
        imported: Option<&Value>,
    ) -> Result<Value, Error> {
        const MAX_DEGREES: f64 = 180.;
        let rules = &profile.look_at;
        let (kind, default) = if expression {
            ("expression", &rules.expression)
        } else {
            ("bone", &rules.bone)
        };
        let saved = imported.filter(|look| look.get("type").and_then(Value::as_str).unwrap_or("bone") == kind);
        let mut written = json!({"type": kind});
        for (direction, key, names) in [
            ("horizontal_inner", "rangeMapHorizontalInner", &[left, right][..]),
            ("horizontal_outer", "rangeMapHorizontalOuter", &[left, right][..]),
            ("vertical_up", "rangeMapVerticalUp", &[up][..]),
            ("vertical_down", "rangeMapVerticalDown", &[down][..]),
        ] {
            let previous = saved.and_then(|look| look.get(key));
            let input = self
                .ranges
                .as_ref()
                .and_then(|ranges| ranges.get(direction).copied())
                .or_else(|| previous.and_then(|map| map["inputMaxValue"].as_f64()));
            let degrees = input.unwrap_or_else(|| {
                let turn = names
                    .iter()
                    .filter_map(|name| self.turns.get(*name))
                    .flat_map(|joints| joints.values())
                    .map(|turn| f64::from(turn.degrees.abs()))
                    .fold(0., f64::max);
                if expression && turn > 0. {
                    turn.min(MAX_DEGREES)
                } else {
                    f64::from(default.input_max_value)
                }
            });
            if !(degrees > 0. && degrees <= MAX_DEGREES) {
                return invalid(format!(
                    "look_at_ranges {direction} must be above 0 and at most {MAX_DEGREES} degrees, got {degrees}"
                ));
            }
            let scale = previous
                .filter(|_| !rules.bone_override)
                .and_then(|map| map["outputScale"].as_f64())
                .unwrap_or_else(|| f64::from(default.output_scale));
            written[key] = json!({"inputMaxValue": degrees, "outputScale": scale});
        }
        Ok(written)
    }
}

fn omit_eyes(humanoid: &mut Humanoid, eyes: &[String; 2], manifest: &mut Manifest) {
    let omitted: Vec<_> = eyes
        .iter()
        .filter_map(|bone| humanoid.remove(bone).map(|_| bone.as_str()))
        .collect();
    if !omitted.is_empty() {
        entry(
            manifest,
            Kind::Converted,
            "humanBones",
            format!(
                "expression gaze omits {} from humanBones to avoid a second turn, keeping their skin nodes",
                omitted.join(", ")
            ),
        );
    }
}

fn offset(tree: &PartTree, profile: &Profile, humanoid: &Humanoid, written: &mut Value, manifest: &mut Manifest) {
    let rules = &profile.look_at;
    let locate = || {
        let skeleton = tree.skeleton.as_ref()?;
        let head = *humanoid.get(&rules.head)?;
        let [left, right] = rules.eyes.each_ref().map(|bone| humanoid.get(bone).copied());
        let positions = joint_positions(skeleton);
        let between = positions[left?].midpoint(positions[right?]);
        inverted(matrix(&world_matrices(skeleton)[head])).map(|to_head| to_head.transform_point3(between))
    };
    if let Some(offset) = locate().filter(|offset| offset.is_finite()) {
        written["offsetFromHeadBone"] = json!(offset.to_array());
        entry(
            manifest,
            Kind::Converted,
            "lookAt",
            "gaze starts midway between the eye joints",
        );
    } else {
        let kind = if rules.eyes.iter().all(|bone| humanoid.contains_key(bone)) {
            Kind::Suspect
        } else {
            Kind::Defaulted
        };
        entry(
            manifest,
            kind,
            "lookAt",
            "no eye midpoint in head space, the viewer chooses the gaze origin",
        );
    }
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
            let mut humanoid = eye_joints(&profile);
            let written = Gaze::default()
                .prepare(
                    &mut eyed(1.0),
                    &profile,
                    &mut humanoid,
                    &gaze::Source::default(),
                    &mut Manifest::new(),
                )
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
        let mut gaze = eyed(1.0);
        gaze.mapping.expressions.insert(
            "eye.look_up".into(),
            vec![kata_model::MorphBind {
                part: "part".parse().expect("path"),
                morph: "up".into(),
                weight: 1.0,
            }],
        );
        for missing in [&set.look_at.eyes[..], &set.look_at.eyes[..1], &set.look_at.eyes[1..]] {
            let mut humanoid = both.clone();
            humanoid.retain(|bone, _| !missing.contains(bone));
            for (tree, kind) in [(eyed(1.0), None), (gaze.clone(), Some("expression"))] {
                let write = |profile| {
                    Gaze::default().prepare(
                        &mut tree.clone(),
                        profile,
                        &mut humanoid.clone(),
                        &gaze::Source::default(),
                        &mut Manifest::new(),
                    )
                };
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
        let mut humanoid = eye_joints(&profile);
        for (scale, offset) in [
            (1.0, json!([0.0_f32, 0.5_f32, 0.0_f32])),
            (0.0, Value::Null),
            (f32::NAN, Value::Null),
        ] {
            let mut manifest = Manifest::new();
            let written = Gaze::default()
                .prepare(
                    &mut eyed(scale),
                    &profile,
                    &mut humanoid,
                    &gaze::Source::default(),
                    &mut manifest,
                )
                .expect("valid")
                .expect("eye joints");
            assert_eq!(written["type"], "bone");
            assert_eq!(written.get("offsetFromHeadBone").is_some(), offset.is_array());
            assert_eq!(written["offsetFromHeadBone"], offset);
            assert_eq!(matches!(manifest[0].kind, Kind::Suspect), offset.is_null());
        }
    }

    #[test]
    fn each_vertical_range_uses_its_own_turn_and_both_horizontal_ranges_cover_the_wider_turn() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        let mut gaze = Gaze::default();
        let names = ["up", "down", "left", "right"];
        for (name, degrees) in names.into_iter().zip([-12., 20., 17., -23.]) {
            gaze.turns.insert(
                name.into(),
                BTreeMap::from([(
                    "pivot".into(),
                    Turn {
                        axis: [1., 0., 0.],
                        degrees,
                    },
                )]),
            );
        }
        let ranges = gaze.ranges(&profile, names, true, None).expect("ranges");
        for (direction, input) in [
            ("VerticalUp", 12.),
            ("VerticalDown", 20.),
            ("HorizontalOuter", 23.),
            ("HorizontalInner", 23.),
        ] {
            assert_eq!(
                ranges[format!("rangeMap{direction}")],
                json!({"inputMaxValue":input, "outputScale":1.})
            );
        }
        gaze.ranges = Some(BTreeMap::from([("vertical_up".into(), 17.)]));
        let partial = gaze.ranges(&profile, names, true, None).expect("override");
        assert_eq!(partial["rangeMapVerticalUp"]["inputMaxValue"], 17.);
        assert_eq!(partial["rangeMapVerticalDown"], ranges["rangeMapVerticalDown"]);
    }

    #[test]
    fn partial_ranges_preserve_imported_directions_and_omitted_type_defaults_to_bone() {
        let profile = Profile::builtin("vrm1").expect("vrm1");
        let names = ["up", "down", "left", "right"];
        let imported = json!({
            "rangeMapHorizontalInner": {"inputMaxValue": 18., "outputScale": 11.},
            "rangeMapHorizontalOuter": {"inputMaxValue": 20., "outputScale": 12.},
            "rangeMapVerticalUp": {"inputMaxValue": 15., "outputScale": 13.},
            "rangeMapVerticalDown": {"inputMaxValue": 12., "outputScale": 14.},
        });
        let partial = Gaze {
            ranges: Some(BTreeMap::from([("vertical_up".into(), 25.)])),
            ..Gaze::default()
        };
        let bone = partial.ranges(&profile, names, false, Some(&imported)).expect("bone");
        assert_eq!(
            bone["rangeMapVerticalUp"],
            json!({"inputMaxValue": 25., "outputScale": 13.})
        );
        assert_eq!(bone["rangeMapHorizontalInner"], imported["rangeMapHorizontalInner"]);
        assert_eq!(bone["rangeMapHorizontalOuter"], imported["rangeMapHorizontalOuter"]);
        assert_eq!(bone["rangeMapVerticalDown"], imported["rangeMapVerticalDown"]);

        let expression = Gaze::default()
            .ranges(&profile, names, true, Some(&imported))
            .expect("expression");
        for key in ["HorizontalInner", "HorizontalOuter", "VerticalUp", "VerticalDown"] {
            assert_eq!(
                expression[format!("rangeMap{key}")],
                json!({"inputMaxValue": 90., "outputScale": 1.})
            );
        }

        let mut imported_expr = imported;
        imported_expr["type"] = json!("expression");
        let partial_expr = partial
            .ranges(&profile, names, true, Some(&imported_expr))
            .expect("partial expression");
        assert_eq!(
            partial_expr["rangeMapVerticalUp"],
            json!({"inputMaxValue": 25., "outputScale": 13.})
        );
        assert_eq!(
            partial_expr["rangeMapHorizontalInner"],
            imported_expr["rangeMapHorizontalInner"]
        );
        assert_eq!(
            partial_expr["rangeMapVerticalDown"],
            imported_expr["rangeMapVerticalDown"]
        );
    }

    #[test]
    fn a_coupled_turn_is_baked_in_bind_space_and_keeps_the_head_local_origin() {
        use kata_model::{Mesh, Morph, MorphBind};

        let profile = Profile::builtin("vrm1").expect("vrm1");
        let mut humanoid = eye_joints(&profile);
        let mut tree = eyed(2.);
        let skeleton = tree.skeleton.as_mut().expect("skeleton");
        skeleton.rotations = [
            glam::Quat::from_rotation_y(0.5).to_array(),
            [0., 0., 0., 1.],
            [0., 0., 0., 1.],
        ]
        .into();
        let path: SemanticPath = "panel".parse().expect("part");
        let morph = Morph {
            positions: [[0.0, 0.0, 0.1]; 3].into(),
            normals: None,
        };
        tree.parts.insert(
            path.clone(),
            Mesh {
                positions: [[0., 0., 0.], [0.5, 0., 0.], [0., 0.5, 0.]].into(),
                indices: [[0, 1, 2]].into(),
                joints: Some(vec![[1, 0]; 3].into()),
                weights: Some(vec![[1., 0.], [0.5, 0.5], [0., 1.]].into()),
                morphs: vec![("correction".into(), morph)],
                ..Mesh::default()
            },
        );
        let name = "eye.look_up";
        let bind = MorphBind {
            part: path.clone(),
            morph: "correction".into(),
            weight: -0.5,
        };
        let turns = BTreeMap::from([(
            "eye.L".into(),
            Turn {
                axis: [-1., 0., 0.],
                degrees: 20.,
            },
        )]);
        tree.mapping.expressions.insert(name.into(), vec![bind.clone()]);
        let authored = kata_kernel::Pose {
            joints: turns.clone(),
            morphs: vec![bind],
            ..kata_kernel::Pose::default()
        };
        let expected = kata_kernel::pose(&tree, &authored, None).expect("pose");
        let gaze = Gaze {
            turns: BTreeMap::from([(name.into(), turns)]),
            ..Gaze::default()
        };
        let source = gaze::Source {
            tree: tree.clone(),
            ..gaze::Source::default()
        };
        let written = gaze
            .prepare(&mut tree, &profile, &mut humanoid, &source, &mut Manifest::new())
            .expect("valid")
            .expect("gaze");
        assert_eq!(written["type"], "expression");
        let origin: [f32; 3] = serde_json::from_value(written["offsetFromHeadBone"].clone()).expect("origin");
        assert!((glam::Vec3::from(origin) - glam::Vec3::Y * 0.5).length() < 1e-6);
        assert_eq!(humanoid, BTreeMap::from([("head".into(), 0)]));
        let binds = &tree.mapping.expressions[name];
        assert_eq!(binds.len(), 1);
        assert_eq!(binds[0].morph, "_vrm.lookUp");
        let baked = kata_kernel::Pose {
            morphs: binds.clone(),
            ..kata_kernel::Pose::default()
        };
        let actual = kata_kernel::pose(&tree, &baked, None).expect("pose");
        let got = kata_kernel::evaluate(&actual).expect("skin");
        let want = kata_kernel::evaluate(&expected).expect("skin");
        for (&a, &b) in got[&path].iter().zip(want[&path].iter()) {
            assert!(
                (glam::Vec3::from(a) - glam::Vec3::from(b)).length() < 1e-6,
                "{a:?} vs {b:?}"
            );
        }
    }
}
