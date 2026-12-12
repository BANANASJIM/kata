use std::collections::BTreeMap;

use kata_check::{Kind, PoseSet, Report, check, default_poses};
use kata_kernel::{Pose, Turn};
use kata_model::{AllowedContact, Mesh, PartTree, Relations, RigidAttachment, SemanticPath, Skeleton};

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
        names: [path("hips"), path("thigh"), path("ribbon")].into(),
        parents: [-1, 0, 0].into(),
        translations: [[0.0, 1.0, 0.0], [0.0; 3], [0.0; 3]].into(),
        rotations: [[0.0, 0.0, 0.0, 1.0]; 3].into(),
        scales: [[1.0; 3]; 3].into(),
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

fn turn(joint: &str, axis: [f32; 3], degrees: f32) -> (SemanticPath, Turn) {
    (path(joint), Turn { axis, degrees })
}

fn poses(poses: impl IntoIterator<Item = (&'static str, Vec<(SemanticPath, Turn)>)>) -> PoseSet {
    PoseSet {
        schema: 1,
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

fn run(tree: &PartTree, poses: &PoseSet, relations: &Relations, baseline: Option<&Report>) -> Report {
    check(tree, poses, relations, baseline).expect("valid pose set")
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
        (&path("coat.pin"), &path("coat.skirt"))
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
    assert_eq!(report.coverage.part_pairs, 6);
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
    assert_eq!(report.findings[0].a.joints, vec![path("thigh")]);
    assert_eq!(report.coverage.poses, ["squat_30", "squat_60", "squat_90"]);
    assert_eq!(report.coverage.unturned_joints, [path("hips"), path("ribbon")]);
}

#[test]
fn a_rigid_attachment_drifting_from_its_joint_is_detached() {
    let relations = |joint, region: Option<&str>| Relations {
        rigid_attachments: vec![RigidAttachment {
            part: path("coat.pad"),
            region: region.map(Into::into),
            joint: path(joint),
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
        ("flutter", &path("coat.pad"), &path("hips"))
    );
    assert_eq!((finding.count, &finding.a.joints), (4, &vec![path("ribbon")]));
    assert!(finding.size > 0.1, "{}", finding.size);
    let base = run(&rig(), &swing, &relations("hips", Some("base")), None);
    let scoped = base
        .findings
        .iter()
        .find(|f| f.kind == Kind::Detached)
        .expect("base drifts");
    assert_eq!((scoped.count, &scoped.a.regions), (3, &vec!["base".to_owned()]));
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
            joint: path("hips"),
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
fn the_bundled_pose_set_parses_and_names_poses_once() {
    let poses = default_poses();
    let report = check(&PartTree::default(), &poses, &Relations::default(), None).expect("valid");
    assert_eq!(report.coverage.poses, ["rest"]);
    assert_eq!(report.coverage.skipped_poses.len(), poses.poses.len() - 1);
    let twice = PoseSet {
        poses: [poses.poses[0].clone(), poses.poses[0].clone()].into(),
        ..poses
    };
    let error = check(&PartTree::default(), &twice, &Relations::default(), None).expect_err("duplicate");
    assert_eq!(error.to_string(), "pose rest appears twice; pose names must be unique");
}
