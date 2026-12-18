use std::collections::{BTreeMap, BTreeSet};

use kata_model::{Anchor, Mesh, Morph, PartTree, SemanticPath, Skeleton};
use serde_json::{Value, json};

use super::{Request, data, generate};
use crate::recipe::replay::{self, Replayed};
use crate::{parse, with_part};

const RING: usize = 12;
const ALL: [&str; 9] = [
    "cornea",
    "iris",
    "pupil",
    "highlight",
    "sclera",
    "lid",
    "lid_shadow",
    "lashes",
    "line",
];

fn path(name: &str) -> SemanticPath {
    parse(name).expect("a path")
}

fn anchor(indices: &[[u32; 3]], vertex: u32) -> Anchor {
    let (face, corners) = indices
        .iter()
        .enumerate()
        .find(|(_, t)| t.contains(&vertex))
        .expect("a face at the vertex");
    Anchor {
        face: u32::try_from(face).expect("small"),
        barycentric: corners.map(|v| f32::from(u8::from(v == vertex))),
    }
}

/// Two elliptical openings in a curved sheet, mirrored about x = 0, with a blink morph and one-joint skin.
fn head() -> PartTree {
    let (mut positions, mut indices) = (Vec::new(), Vec::new());
    let mut marks = Vec::new();
    let mut shut = Vec::new();
    for (side, center) in [("L", 0.03_f32), ("R", -0.03)] {
        let first = u32::try_from(positions.len()).expect("small");
        for scale in [1.0_f32, 2.5] {
            for k in 0..RING {
                let angle = std::f32::consts::TAU * k as f32 / RING as f32;
                let (x, y) = (center + 0.015 * scale * angle.cos(), 1.5 + 0.008 * scale * angle.sin());
                positions.push([x, y, 0.02 - 0.2 * x * x]);
                shut.push([0., if scale == 1. { -0.008 * angle.sin() } else { 0. }, 0.]);
            }
        }
        for k in 0..RING as u32 {
            let next = (k + 1) % RING as u32;
            let (a, b, c, d) = (
                first + k,
                first + next,
                first + RING as u32 + next,
                first + RING as u32 + k,
            );
            indices.extend(if side == "L" {
                [[a, b, c], [a, c, d]]
            } else {
                [[a, b, d], [b, c, d]]
            });
        }
        let corner = |angle: usize| first + u32::try_from(angle * RING / 2).expect("small");
        // The inner corner is on the nose side.
        let (inner, outer) = if side == "L" {
            (corner(1), corner(0))
        } else {
            (corner(0), corner(1))
        };
        marks.push((format!("eye.{side}.inner"), inner));
        marks.push((format!("eye.{side}.outer"), outer));
    }
    let count = positions.len();
    let landmarks: BTreeMap<_, _> = marks.into_iter().map(|(name, v)| (name, anchor(&indices, v))).collect();
    let face = Mesh {
        positions: positions.into(),
        indices: indices.into(),
        joints: Some(vec![[0; 4]; count].into()),
        weights: Some(vec![[1., 0., 0., 0.]; count].into()),
        morphs: vec![(
            "eye.blink".into(),
            Morph {
                positions: shut.into(),
                normals: None,
            },
        )],
        landmarks,
        ..Mesh::default()
    };
    let names = ["head", "eye.L", "eye.R"].map(String::from);
    let skeleton = Skeleton {
        names: names.to_vec().into(),
        parents: vec![-1, 0, 0].into(),
        translations: vec![[0.; 3]; 3].into(),
        rotations: vec![[0., 0., 0., 1.]; 3].into(),
        scales: vec![[1.; 3]; 3].into(),
        inverse_binds: vec![[[1., 0., 0., 0.], [0., 1., 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]]; 3].into(),
        bind_reference: None,
    };
    PartTree {
        parts: BTreeMap::from([(path("head.face"), face)]),
        skeleton: Some(skeleton),
        ..PartTree::default()
    }
}

fn moving_white() -> PartTree {
    let request = Request {
        design: Some(json!({"anatomy":null})),
        ..Request::default()
    };
    generate(&head(), &request, &data().expect("design")).expect("layers").0
}

fn start() -> Value {
    super::data::presets()
        .expect("presets")
        .remove("eyes/start")
        .expect("start eye")
        .design
}

fn started() -> Request {
    Request {
        design: Some(start()),
        ..Request::default()
    }
}

fn made() -> PartTree {
    generate(&head(), &started(), &data().expect("design"))
        .expect("layers")
        .0
}

fn mesh<'a>(tree: &'a PartTree, role: &str) -> &'a Mesh {
    &tree.parts[&path(&format!("eye.{role}"))]
}

#[test]
fn every_layer_is_a_part_with_a_region_per_eye() {
    let tree = made();
    for role in ALL {
        let part = mesh(&tree, role);
        part.validate().expect("a valid part");
        assert_eq!(part.material.as_deref(), Some(format!("eyes.{role}").as_str()));
        assert!(tree.materials.contains_key(&format!("eyes.{role}")));
        let [l, r] = ["L", "R"].map(|side| &part.regions[&format!("eye.{side}.{role}")]);
        assert_eq!(l.len() + r.len(), part.indices.len());
        assert!(l.iter().all(|t| !r.contains(t)));
    }
    let iris = mesh(&tree, "iris");
    let [n, k] = super::data::data().expect("eyes").disk.iris;
    assert_eq!(
        (iris.positions.len(), iris.indices.len()),
        (2 * (1 + n * k), 2 * (n + n * (k - 1) * 2))
    );
    assert!(iris.landmarks.contains_key("eye.R.iris.center"));
    assert!(!mesh(&tree, "lid").landmarks.contains_key("eye.R.lid.center"));
}

#[test]
fn a_mirrored_head_gets_mirrored_sockets_and_ink() {
    // Optics share one front-view frame across both eyes, so only the rest mirrors point by point.
    let tree = made();
    for role in ALL
        .into_iter()
        .filter(|role| !["iris", "pupil", "highlight", "sclera", "cornea"].contains(role))
    {
        let part = mesh(&tree, role);
        let half = part.positions.len() / 2;
        for (l, r) in part.positions[..half].iter().zip(&part.positions[half..]) {
            assert!(
                (l[0] + r[0]).abs() < 1e-5 && (l[1] - r[1]).abs() < 1e-5 && (l[2] - r[2]).abs() < 1e-5,
                "{role} {l:?} {r:?}"
            );
        }
    }
}

#[test]
fn optics_turn_with_the_eyes_and_the_rest_follows_the_face() {
    let tree = moving_white();
    let joints = |role: &str| mesh(&tree, role).joints.as_ref().expect("skin")[0][0];
    assert_eq!((joints("iris"), joints("sclera"), joints("lashes")), (1, 1, 0));
    let iris = mesh(&tree, "iris");
    let right = iris
        .joints
        .as_ref()
        .expect("skin")
        .iter()
        .next_back()
        .expect("a vertex")[0];
    assert_eq!(right, 2);
    for (side, _) in super::opening::SIDES {
        for key in super::motion::yaw_controls(side)
            .into_iter()
            .chain([format!("retract.{side}")])
        {
            assert!(iris.morphs.iter().any(|(name, _)| name == &key));
        }
    }
    let lashes = mesh(&tree, "lashes");
    let blink = &lashes
        .morphs
        .iter()
        .find(|(name, _)| name == "eye.blink")
        .expect("carried morph")
        .1;
    assert!(blink.positions.iter().any(|d| d[1] != 0.));
}

#[test]
fn groups_rewrite_only_their_layers_and_drop_what_the_design_no_longer_makes() {
    let tree = made();
    let request = Request {
        groups: Some(vec!["optics".into()]),
        design: Some(json!({"glints": [], "iris_width": 0.5})),
        ..Request::default()
    };
    let (next, _, _, _) = generate(&tree, &request, &data().expect("design")).expect("optics");
    assert!(!next.parts.contains_key(&path("eye.highlight")));
    assert_eq!(mesh(&next, "sclera"), mesh(&tree, "sclera"));
    assert_ne!(mesh(&next, "iris").positions, mesh(&tree, "iris").positions);
    let step = mesh(&next, "iris").top().expect("a step");
    assert_eq!(step.params["design"]["iris_width"], json!(0.5));
    assert_eq!(step.params["path"], json!("eye.iris"));
}

#[test]
fn bad_requests_name_the_problem() {
    let ask = |request: Request| {
        generate(&head(), &request, &data().expect("design"))
            .expect_err("an error")
            .to_string()
    };
    let design = |patch: Value| {
        let mut design = start();
        crate::recipe::replay::merge(&mut design, &patch);
        Request {
            design: Some(design),
            ..Request::default()
        }
    };
    assert!(ask(design(json!({"iris_width": 0}))).contains("iris_width"));
    assert!(ask(design(json!({"iris_hue": 1}))).contains("iris_hue"));
    assert!(ask(design(json!({"glints": [{"x": 0, "y": 0, "rx": 0, "ry": 1}]}))).contains("glints"));
    let groups = Request {
        groups: Some(vec!["shape".into()]),
        ..Request::default()
    };
    assert!(ask(groups).contains("shape"));
    let mut tree = head();
    let face = tree.parts.get_mut(&path("head.face")).expect("face");
    face.landmarks.remove("eye.R.outer");
    let error = generate(&tree, &started(), &data().expect("design"))
        .expect_err("an error")
        .to_string();
    assert!(error.contains("eye.R.outer"));
}

fn replayed(tree: PartTree) -> PartTree {
    let mut report = Replayed::default();
    replay::downstream(tree, BTreeSet::from([path("head.face")]), &mut report).expect("replay")
}

fn raised(tree: &PartTree, by: f32) -> PartTree {
    let mut tree = tree.clone();
    let face = tree.parts.get_mut(&path("head.face")).expect("face");
    face.positions = face.positions.iter().map(|p| [p[0], p[1], p[2] + by]).collect();
    tree
}

#[test]
fn the_steps_read_the_face_so_a_revised_head_rebuilds_the_layers() {
    let tree = made();
    for role in ALL {
        let step = mesh(&tree, role).top().expect("a step");
        assert_eq!(replay::reads(step), vec![path("head.face")]);
    }
    let after = replayed(raised(&tree, 0.01));
    for role in ALL {
        let (before, now) = (mesh(&tree, role), mesh(&after, role));
        let moved = before
            .positions
            .iter()
            .zip(now.positions.iter())
            .map(|(a, b)| b[2] - a[2]);
        assert!(moved.clone().all(|d| d > 0.0099), "{role}");
        assert_eq!(now.recipe.len(), 1);
    }
    let direct = generate(&raised(&tree, 0.01), &Request::default(), &data().expect("design"))
        .expect("layers")
        .0;
    assert_eq!(mesh(&after, "lashes").positions, mesh(&direct, "lashes").positions);
}

#[test]
fn a_hand_edit_survives_a_revised_head() {
    let tree = made();
    let mut edited = mesh(&tree, "lashes").clone();
    let mut moved = edited.positions.to_vec();
    moved[3][1] += 0.002;
    edited.positions = moved.into();
    let hand = with_part(&tree, "eye.lashes", edited).expect("an edit layer");
    assert_eq!(mesh(&hand, "lashes").recipe.len(), 2);
    let after = replayed(raised(&hand, 0.01));
    let direct = generate(&raised(&hand, 0.01), &Request::default(), &data().expect("design"))
        .expect("rebuild")
        .0;
    let plain = generate(&raised(&tree, 0.01), &Request::default(), &data().expect("design"))
        .expect("layers")
        .0;
    let (now, base) = (mesh(&after, "lashes"), mesh(&plain, "lashes"));
    assert!((now.positions[3][1] - base.positions[3][1] - 0.002).abs() < 1e-6);
    assert_eq!(now.positions[4], base.positions[4]);
    assert_eq!(mesh(&direct, "lashes").positions, now.positions);
}

#[test]
fn upper_lashes_roll_with_the_lid_without_losing_thickness() {
    let tree = made();
    let data = super::data::data().expect("eyes");
    let lashes = mesh(&tree, "lashes");
    let front = data.ribbon.samples / 2;
    let back = front + data.ribbon.samples * data.ribbon.rows.len();
    let axis = |positions: &[[f32; 3]]| glam::Vec3::from(positions[front]) - glam::Vec3::from(positions[back]);
    let original = axis(&lashes.positions);
    let blink = |name: &str| {
        let morph = &lashes.morphs.iter().find(|(key, _)| key == name).expect("blink").1;
        original + axis(&morph.positions)
    };
    let closed = blink("eye.blink");
    assert!(closed.y < original.y);
    assert!((original.length() - closed.length()).abs() < 1e-7);
    assert_eq!(closed, blink("eye.blink.L"));
    assert_eq!(original, blink("eye.blink.R"));
}

#[test]
fn the_raised_liner_reaches_back_to_the_skin() {
    let tree = made();
    let data = super::data::data().expect("eyes");
    let d = data.construct(Some(&start())).expect("start design");
    let lashes = mesh(&tree, "lashes");
    let columns = data.ribbon.samples;
    let rows = data.ribbon.rows.len();
    let front = (rows - 1) * columns + columns / 2;
    let back = front + rows * columns;
    let depth = lashes.positions[front][2] - lashes.positions[back][2];
    let socket = mesh(&tree, "lid");
    let width = socket.positions[..RING].iter().map(|p| p[0]).fold(f32::MIN, f32::max)
        - socket.positions[..RING].iter().map(|p| p[0]).fold(f32::MAX, f32::min);
    assert!(f64::from(depth / width) > d.liner * data.ribbon.sweep);
}

#[test]
fn a_saved_white_without_edit_identity_uses_the_previous_topology() {
    let tree = moving_white();
    let mut white = mesh(&tree, "sclera").clone();
    let mut moved = white.positions.to_vec();
    moved[3][1] += 0.002;
    white.positions = moved.into();
    let mut saved = with_part(&tree, "eye.sclera", white).expect("an edit layer");
    let steps = &mut saved.parts.get_mut(&path("eye.sclera")).expect("white").recipe;
    for step in steps {
        let step = std::sync::Arc::make_mut(step);
        step.before = None;
        if let Some(obj) = step.stash.as_object_mut() {
            obj.remove("identity");
        }
    }
    let (other, report) = super::setup::install(
        &saved,
        "head.face",
        Some(&json!({"anatomy":{"lid_radius":1.2,"iris_slope":[0,0]}})),
        &data().expect("design"),
    )
    .expect("switch");
    assert_eq!(report.orphans(), 1);
    let (back, report) = super::setup::install(
        &other,
        "head.face",
        Some(&json!({"anatomy":null})),
        &data().expect("design"),
    )
    .expect("switch back");
    assert_eq!(report.orphans(), 0);
    assert_eq!(mesh(&back, "sclera").positions, mesh(&saved, "sclera").positions);
}

#[test]
fn eye_steps_from_an_earlier_op_version_stop_replaying_and_say_why() {
    let tree = made();
    for (part, op) in [("head.face", super::RIG.name), ("eye.iris", super::SPEC.name)] {
        let mut step = tree.parts[&path(part)].step(op).expect("a step").clone();
        assert!(replay::available(&step).is_some());
        step.version -= 1;
        assert!(replay::available(&step).is_none());
        assert!(replay::reason(&step).contains("earlier version"), "{op}");
    }
}
