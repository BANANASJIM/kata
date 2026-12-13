use std::collections::BTreeMap;

use kata_check::{Error, Kind, Limits, Measure, Pose, PoseSet, Report, check};
use kata_kernel::Turn;
use kata_model::{
    AllowedContact, Mapping, Mesh, Morph, MorphBind, PartTree, Relations, RigidAttachment, SemanticPath, Skeleton,
};

fn path(text: &str) -> SemanticPath {
    text.parse().expect(text)
}

fn quad(corners: [[f32; 3]; 4], joint: Option<u16>) -> Mesh {
    Mesh {
        positions: corners.into(),
        indices: [[0, 1, 2], [2, 1, 3]].into(),
        joints: joint.map(|joint| [[joint, 0, 0, 0]; 4].into()),
        weights: joint.map(|_| [[1.0, 0.0, 0.0, 0.0]; 4].into()),
        ..Mesh::default()
    }
}

const HIP_UP: [[f32; 4]; 4] = [
    [1.0, 0.0, 0.0, 0.0],
    [0.0, 1.0, 0.0, -1.0],
    [0.0, 0.0, 1.0, 0.0],
    [0.0, 0.0, 0.0, 1.0],
];

fn rig() -> PartTree {
    let skeleton = Skeleton {
        names: ["hips".into(), "thigh".into(), "ribbon".into()].into(),
        parents: [-1, 0, 0].into(),
        translations: [[0.0, 1.0, 0.0], [0.0; 3], [0.0; 3]].into(),
        rotations: [[0.0, 0.0, 0.0, 1.0]; 3].into(),
        scales: [[1.0; 3]; 3].into(),
        bind_reference: None,
        inverse_binds: [HIP_UP; 3].into(),
    };
    let skirt = Mesh {
        regions: BTreeMap::from([("front".into(), [0u32, 1].into())]),
        ..quad(
            [[-0.5, 0.7, 0.3], [0.5, 0.7, 0.3], [-0.5, 0.7, 0.6], [0.5, 0.7, 0.6]],
            None,
        )
    };
    let leg = quad(
        [[-0.1, 1.0, 0.0], [0.1, 1.0, 0.0], [-0.1, 0.2, 0.0], [0.1, 0.2, 0.0]],
        Some(1),
    );
    let pad = Mesh {
        regions: BTreeMap::from([("base".into(), [0u32].into())]),
        ..quad(
            [[0.3, 1.0, -0.1], [0.4, 1.0, -0.1], [0.3, 1.0, 0.0], [0.4, 1.0, 0.0]],
            Some(2),
        )
    };
    PartTree {
        parts: BTreeMap::from([
            (path("coat.skirt"), skirt),
            (path("body.leg"), leg),
            (path("coat.pad"), pad),
        ]),
        skeleton: Some(skeleton),
        ..PartTree::default()
    }
}

fn pin(z: f32) -> Mesh {
    quad([[-0.1, 0.9, z], [0.1, 0.9, z], [-0.1, 0.5, z], [0.1, 0.5, z]], None)
}

fn turn(joint: &str, axis: [f32; 3], degrees: f32) -> (String, Turn) {
    (joint.into(), Turn { axis, degrees })
}

fn poses(poses: impl IntoIterator<Item = (&'static str, Vec<(String, Turn)>)>) -> PoseSet {
    PoseSet {
        schema: 2,
        poses: poses
            .into_iter()
            .map(|(name, joints)| Pose {
                name: name.into(),
                joints: joints.into_iter().collect(),
                ..Pose::default()
            })
            .collect(),
    }
}

fn rest() -> PoseSet {
    poses([("rest", vec![])])
}

fn with(tree: &PartTree, part: &str, mesh: Mesh) -> PartTree {
    let mut tree = tree.clone();
    tree.parts.insert(path(part), mesh);
    tree
}

fn limits(touch: f32) -> Limits {
    Limits {
        touch,
        self_contact: Vec::new(),
        rank: vec![Measure::Size, Measure::Poses, Measure::Count],
    }
}

fn run(tree: &PartTree, poses: &PoseSet, relations: &Relations, baseline: Option<&Report>) -> Report {
    check(tree, poses, None, relations, &limits(0.0), baseline).expect("valid pose set")
}

#[test]
fn locates_a_known_intersecting_pair() {
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let report = run(&tree, &rest(), &Relations::default(), None);
    assert_eq!(report.problems, 1, "{report:#?}");
    let finding = &report.findings[0];
    assert_eq!((finding.kind, &finding.pose), (Kind::Intersection, &"rest".to_owned()));
    assert_eq!(
        (&finding.a.path, &finding.b.path),
        (&"coat.pin".to_owned(), &"coat.skirt".to_owned())
    );
    assert_eq!(
        (finding.a.faces.clone(), finding.b.faces.clone()),
        (vec![[0, 1]], vec![[0, 1]])
    );
    assert_eq!(finding.b.regions, vec!["front".to_owned()]);
    let expected = [0.0, 0.7, 0.45];
    assert!(
        finding.at.iter().zip(expected).all(|(a, e)| (a - e).abs() < 1e-5),
        "{:?}",
        finding.at
    );
    assert_eq!((report.coverage.part_pairs, report.coverage.self_checks), (6, 4));
}

#[test]
fn allowed_contacts_are_counted_apart_from_intersections() {
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let relations = Relations {
        allowed_contacts: vec![AllowedContact {
            a: path("coat.skirt"),
            b: path("coat.pin"),
        }],
        ..Relations::default()
    };
    let report = run(&tree, &rest(), &relations, None);
    assert_eq!((report.problems, report.findings[0].kind), (0, Kind::Contact));
}

#[test]
fn a_pose_dependent_failure_appears_only_at_its_angles() {
    let flex = |name, degrees| (name, vec![turn("thigh", [1.0, 0.0, 0.0], degrees)]);
    let sweep = poses([
        flex("squat_30", -30.0),
        flex("squat_60", -60.0),
        flex("squat_90", -90.0),
    ]);
    let report = run(&rig(), &sweep, &Relations::default(), None);
    let failing: Vec<_> = report.findings.iter().map(|f| (f.pose.as_str(), f.kind)).collect();
    assert_eq!(failing, vec![("squat_60", Kind::Intersection)]);
    assert_eq!(report.findings[0].a.joints, vec!["thigh".to_owned()]);
    assert_eq!(report.coverage.poses, ["squat_30", "squat_60", "squat_90"]);
    assert_eq!(
        report.coverage.unturned_joints,
        ["hips".to_owned(), "ribbon".to_owned()]
    );
}

#[test]
fn a_rigid_attachment_drifting_from_its_joint_is_detached() {
    let relations = |joint: &str, region: Option<&str>| Relations {
        rigid_attachments: vec![RigidAttachment {
            part: path("coat.pad"),
            region: region.map(Into::into),
            joint: joint.into(),
            tolerance: 0.001,
        }],
        ..Relations::default()
    };
    let swing = poses([
        ("rest", vec![]),
        ("kick", vec![turn("thigh", [1.0, 0.0, 0.0], -60.0)]),
        ("flutter", vec![turn("ribbon", [0.0, 0.0, 1.0], 30.0)]),
    ]);
    let report = run(&rig(), &swing, &relations("hips", None), None);
    let detached: Vec<_> = report.findings.iter().filter(|f| f.kind == Kind::Detached).collect();
    assert_eq!(detached.len(), 1, "{report:#?}");
    let finding = detached[0];
    assert_eq!(
        (finding.pose.as_str(), &finding.a.path, &finding.b.path),
        ("flutter", &"coat.pad".to_owned(), &"hips".to_owned())
    );
    assert_eq!((finding.count, &finding.a.joints), (4, &vec!["ribbon".to_owned()]));
    assert!(finding.size > 0.1, "{}", finding.size);
    let base = run(&rig(), &swing, &relations("hips", Some("base")), None);
    let scoped = base
        .findings
        .iter()
        .find(|f| f.kind == Kind::Detached)
        .expect("base drifts");
    assert_eq!((scoped.count, &scoped.a.regions), (3, &vec!["base".to_owned()]));
    let mut both = relations("hips", None);
    both.rigid_attachments
        .extend(relations("hips", Some("base")).rigid_attachments);
    let delta = run(&rig(), &swing, &both, Some(&report)).delta.expect("delta");
    let keys: Vec<_> = delta
        .changes
        .iter()
        .map(|c| (c.region.as_deref(), c.before, c.after))
        .collect();
    assert_eq!(keys, [(Some("base"), 0, 3)]);
    assert!(
        run(&rig(), &swing, &relations("ribbon", None), None)
            .findings
            .iter()
            .all(|f| f.kind != Kind::Detached)
    );
}

#[test]
fn baseline_delta_reports_increase_and_decrease_per_pair() {
    let before = with(&rig(), "coat.pin", pin(0.45));
    let belt = quad(
        [[-0.3, 0.5, -0.2], [0.3, 0.5, -0.2], [-0.3, 0.5, 0.2], [0.3, 0.5, 0.2]],
        None,
    );
    let after = with(&with(&before, "coat.pin", pin(-0.5)), "coat.belt", belt);
    let baseline = run(&before, &rest(), &Relations::default(), None);
    let baseline: Report =
        serde_json::from_str(&serde_json::to_string(&baseline).expect("serializes")).expect("parses");
    let report = run(&after, &rest(), &Relations::default(), Some(&baseline));
    let delta = report.delta.expect("baseline given");
    let changes: Vec<_> = delta
        .changes
        .iter()
        .map(|c| (c.a.as_str(), c.b.as_str(), c.before > c.after))
        .collect();
    assert_eq!(
        changes,
        vec![("body.leg", "coat.belt", false), ("coat.pin", "coat.skirt", true)]
    );
    assert_eq!(
        (delta.increased, delta.decreased, delta.poses),
        (1, 1, vec!["rest".to_owned()])
    );
}

#[test]
fn coverage_lists_what_was_not_checked() {
    let unknown = poses([("rest", vec![]), ("wave", vec![turn("hand", [0.0, 0.0, 1.0], 30.0)])]);
    let relations = Relations {
        rigid_attachments: vec![RigidAttachment {
            part: path("coat.epaulet"),
            region: None,
            joint: "hips".into(),
            tolerance: 0.001,
        }],
        ..Relations::default()
    };
    let tree = with(&rig(), "coat.empty", Mesh::default());
    let coverage = run(&tree, &unknown, &relations, None).coverage;
    assert_eq!(coverage.poses, ["rest"]);
    assert_eq!(coverage.skipped_poses[0].what, "wave");
    assert!(
        coverage.skipped_poses[0].reason.contains("hand"),
        "{:?}",
        coverage.skipped_poses
    );
    assert_eq!(coverage.skipped_parts[0].what, "coat.empty");
    assert!(coverage.skipped_relations[0].what.contains("coat.epaulet"));
    assert_eq!(coverage.relations, Relations::default());
}

#[test]
fn humanoid_bones_resolve_through_the_mapping_and_skip_without_it() {
    let squat = PoseSet {
        schema: 2,
        poses: vec![Pose {
            name: "squat_60".into(),
            bones: BTreeMap::from([(
                "leftUpperLeg".into(),
                Turn {
                    axis: [1.0, 0.0, 0.0],
                    degrees: -60.0,
                },
            )]),
            ..Pose::default()
        }],
    };
    let mapping = Mapping {
        bones: BTreeMap::from([("leftUpperLeg".into(), "thigh".into())]),
        ..Mapping::default()
    };
    let mapped = check(
        &rig(),
        &squat,
        Some(&mapping),
        &Relations::default(),
        &limits(0.0),
        None,
    )
    .expect("valid");
    assert_eq!((mapped.problems, mapped.defaults.len()), (1, 0));
    let bare = check(&rig(), &squat, None, &Relations::default(), &limits(0.0), None).expect("valid");
    assert_eq!(bare.coverage.poses, Vec::<String>::new());
    assert!(bare.coverage.skipped_poses[0].reason.contains("bone leftUpperLeg"));
    assert!(bare.defaults[0].starts_with("no mapping given"), "{:?}", bare.defaults);
}

#[test]
fn unusable_relations_are_listed_as_skipped() {
    let relations = Relations {
        allowed_contacts: vec![AllowedContact {
            a: path("coat.cape"),
            b: path("body"),
        }],
        rigid_attachments: vec![RigidAttachment {
            part: path("coat.pad"),
            region: Some("empty".into()),
            joint: "hips".into(),
            tolerance: 0.001,
        }],
        ..Relations::default()
    };
    let tree = with(
        &rig(),
        "coat.pad",
        Mesh {
            regions: BTreeMap::from([("empty".into(), [].into())]),
            ..rig().parts[&path("coat.pad")].clone()
        },
    );
    let coverage = run(&tree, &rest(), &relations, None).coverage;
    let skipped: Vec<_> = coverage.skipped_relations.iter().map(|s| s.what.as_str()).collect();
    assert_eq!(
        skipped,
        [
            "allowed contact of coat.cape and body",
            "rigid attachment of coat.pad to hips"
        ]
    );
}

#[test]
fn malformed_pose_sets_are_rejected() {
    let bad = poses([("tilt", vec![turn("thigh", [0.0; 3], 30.0)])]);
    let error = check(&rig(), &bad, None, &Relations::default(), &limits(0.0), None).expect_err("zero axis");
    assert!(matches!(error, Error::Turn(_)), "{error}");
    let twice = PoseSet {
        poses: [rest().poses[0].clone(), rest().poses[0].clone()].into(),
        ..rest()
    };
    let error = check(&rig(), &twice, None, &Relations::default(), &limits(0.0), None).expect_err("duplicate");
    assert_eq!(error.to_string(), "pose rest appears twice; pose names must be unique");
}

#[test]
fn the_same_input_gives_the_same_report() {
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let flex = |name, degrees| (name, vec![turn("thigh", [1.0, 0.0, 0.0], degrees)]);
    let sweep = poses([flex("squat_30", -30.0), flex("squat_60", -60.0)]);
    let [first, second] =
        [(); 2].map(|()| serde_json::to_string(&run(&tree, &sweep, &Relations::default(), None)).expect("serializes"));
    assert_eq!(first, second);
}

#[test]
fn findings_flatten_to_rows_and_changed_inputs_show_in_the_delta() {
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let report = run(&tree, &rest(), &Relations::default(), None);
    let row = serde_json::to_value(report.findings[0].row()).expect("serializes");
    assert!(
        row.as_object()
            .expect("object")
            .values()
            .all(|cell| !cell.is_array() && !cell.is_object())
    );
    assert_eq!((&row["a_faces"], &row["b_regions"]), (&"0-1".into(), &"front".into()));
    let flex = poses([
        ("rest", vec![]),
        ("squat_60", vec![turn("thigh", [1.0, 0.0, 0.0], -60.0)]),
    ]);
    let delta = run(&tree, &flex, &Relations::default(), Some(&report))
        .delta
        .expect("delta");
    assert_eq!(
        (delta.changed_inputs, delta.poses),
        (vec!["poses".to_owned()], vec!["rest".to_owned()])
    );
}

fn lower(name: &str, drops: [f32; 3]) -> (String, Morph) {
    let delta: Vec<[f32; 3]> = [0.0; 3]
        .into_iter()
        .chain(drops)
        .map(|drop| [0.0, -drop, 0.0])
        .collect();
    (
        name.into(),
        Morph {
            positions: delta.into(),
            normals: None,
        },
    )
}

fn lids() -> Mesh {
    Mesh {
        positions: [
            [-1.0, -5.0, -1.0],
            [1.0, -5.0, -1.0],
            [0.0, -5.0, 1.0],
            [-0.5, -4.000_01, -0.2],
            [0.5, -3.999_99, -0.2],
            [0.0, -3.999_99, 0.3],
        ]
        .into(),
        indices: [[0, 1, 2], [3, 4, 5]].into(),
        morphs: vec![lower("frown", [1.3, 0.7, 0.7]), lower("close", [1.0; 3])],
        ..Mesh::default()
    }
}

fn expressions(names: &[(&str, &str, &str)]) -> (PoseSet, Mapping) {
    let poses = names
        .iter()
        .map(|&(expression, _, _)| Pose {
            name: expression.into(),
            expressions: BTreeMap::from([(expression.into(), 1.0)]),
            ..Pose::default()
        })
        .collect();
    let mapping = Mapping {
        expressions: names
            .iter()
            .map(|&(expression, part, morph)| {
                let bind = MorphBind {
                    part: path(part),
                    morph: morph.into(),
                    weight: 1.0,
                };
                (expression.into(), vec![bind])
            })
            .collect(),
        ..Mapping::default()
    };
    (PoseSet { schema: 2, poses }, mapping)
}

#[test]
fn a_morph_folding_one_part_is_a_self_intersection_and_a_closed_seam_only_touches() {
    let tree = with(&rig(), "face.lids", lids());
    let (poses, mapping) = expressions(&[("frown", "face.lids", "frown"), ("blink", "face.lids", "close")]);
    let run = |touch| {
        check(
            &tree,
            &poses,
            Some(&mapping),
            &Relations::default(),
            &limits(touch),
            None,
        )
        .expect("valid")
    };
    let found = |report: &Report| -> Vec<_> {
        report
            .findings
            .iter()
            .map(|f| (f.pose.clone(), f.kind, f.a.path.clone(), f.b.path.clone(), f.count))
            .collect()
    };
    let lid = |pose: &str, kind| (pose.to_owned(), kind, "face.lids".to_owned(), "face.lids".to_owned(), 1);
    let report = run(0.000_1);
    assert_eq!(
        found(&report),
        [lid("frown", Kind::Intersection), lid("blink", Kind::Touch)]
    );
    assert_eq!((report.problems, report.inputs.touch), (1, 0.000_1));
    let strict = run(0.0);
    assert_eq!(
        found(&strict),
        [lid("frown", Kind::Intersection), lid("blink", Kind::Intersection)]
    );
    let before = run(0.000_1);
    let delta = check(
        &tree,
        &poses,
        Some(&mapping),
        &Relations::default(),
        &limits(0.0),
        Some(&before),
    )
    .expect("valid")
    .delta
    .expect("baseline");
    assert_eq!(
        (delta.increased, delta.touch_decreased, delta.changed_inputs),
        (1, 1, vec!["touch".to_owned()])
    );
}

#[test]
fn a_baseline_of_another_schema_is_refused_with_what_to_do() {
    let old = Report {
        schema: 2,
        ..run(&rig(), &rest(), &Relations::default(), None)
    };
    let error = check(&rig(), &rest(), None, &Relations::default(), &limits(0.0), Some(&old)).expect_err("old schema");
    assert!(error.to_string().contains("baseline character itself"), "{error}");
}

#[test]
fn an_attachment_moved_by_its_own_morph_is_not_detached() {
    let lift = Morph {
        positions: [[0.0, 0.1, 0.0]; 4].into(),
        normals: None,
    };
    let mut tree = rig();
    tree.parts
        .get_mut(&path("coat.pad"))
        .expect("pad")
        .morphs
        .push(("lift".into(), lift));
    let (mut poses, mapping) = expressions(&[("lift", "coat.pad", "lift")]);
    poses.poses.push(Pose {
        name: "flutter".into(),
        joints: BTreeMap::from([turn("ribbon", [0.0, 0.0, 1.0], 30.0)]),
        ..poses.poses[0].clone()
    });
    let relations = Relations {
        rigid_attachments: vec![RigidAttachment {
            part: path("coat.pad"),
            region: None,
            joint: "hips".into(),
            tolerance: 0.001,
        }],
        ..Relations::default()
    };
    let report = check(&tree, &poses, Some(&mapping), &relations, &limits(0.0), None).expect("valid");
    let detached: Vec<_> = report
        .findings
        .iter()
        .filter(|f| f.kind == Kind::Detached)
        .map(|f| f.pose.as_str())
        .collect();
    assert_eq!(detached, ["flutter"]);
}

#[test]
fn issues_group_poses_rank_by_data_and_part_sources_mark_self_contact() {
    let flex = |name, degrees| (name, vec![turn("thigh", [1.0, 0.0, 0.0], degrees)]);
    let sweep = poses([("rest", vec![]), flex("squat_60", -60.0)]);
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let report = run(&tree, &sweep, &Relations::default(), None);
    let pin_issue = report
        .issues
        .iter()
        .find(|issue| issue.a.path == "coat.pin")
        .expect("pin crosses the skirt");
    assert_eq!(
        (
            pin_issue.poses.len(),
            pin_issue.rest,
            report.coverage.neutral.as_deref()
        ),
        (2, Some(pin_issue.poses["rest"]), Some("rest"))
    );
    assert_eq!(report.totals.issues.values().sum::<usize>(), report.issues.len());

    let folded = Mesh {
        source: Some(
            kata_model::Source {
                op: "hair_cards".into(),
                params: serde_json::Value::Null,
            }
            .into(),
        ),
        ..lids()
    };
    let (frown, mapping) = expressions(&[("frown", "face.lids", "frown")]);
    let tree = with(&rig(), "face.lids", folded);
    let run = |self_contact: Vec<String>| {
        let limits = Limits {
            self_contact,
            ..limits(0.0)
        };
        check(&tree, &frown, Some(&mapping), &Relations::default(), &limits, None).expect("valid")
    };
    assert_eq!(run(Vec::new()).problems, 1);
    let marked = run(vec!["hair_cards".into()]);
    assert_eq!((marked.problems, marked.issues[0].kind), (0, Kind::Contact));
}

#[test]
fn a_baseline_that_lists_only_some_issues_is_refused() {
    let tree = with(&rig(), "coat.pin", pin(0.45));
    let report = Report {
        omitted: 2,
        ..run(&tree, &rest(), &Relations::default(), None)
    };
    let error = check(&tree, &rest(), None, &Relations::default(), &limits(0.0), Some(&report)).expect_err("partial");
    assert!(error.to_string().contains("top 0"), "{error}");
}
