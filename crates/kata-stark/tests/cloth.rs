use kata_stark::{
    AttachmentGroup, AttachmentKind, Body, Config, ContactParams, CrossLink, Hinge, Kind, PinGroup, Request, Segment,
    TriRest, solve,
};

fn panel() -> Body {
    let rest = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
    Body {
        kind: Kind::Membrane,
        start: rest.clone(),
        target: rest.clone(),
        rest,
        triangles: vec![[0, 1, 2], [0, 3, 1]],
        contact_triangles: vec![],
        surface_points: 4,
        thickness_m: 0.001,
        density: 0.,
        moduli: [10., 20.],
        surface_moduli: [0., 0.],
        bending_nm: 0.,
        tets: vec![],
        shape: vec![],
        volume: vec![],
        cell_moduli: vec![],
        pin_groups: vec![PinGroup {
            points: vec![0, 1, 2],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-6,
        }],
        guide_n_m: 0.,
        proximal_n_m: 0.,
        loads: vec![],
        tri_rest: vec![
            TriRest {
                dm_inv: [1., 0., 0., 1.],
                area: 0.5,
            };
            2
        ],
        segments: vec![],
        hinges: vec![Hinge {
            verts: [0, 1, 2, 3],
            rest_angle: 0.,
            edge_over_height: 1.,
            stiffness: 1.,
        }],
    }
}

fn scene() -> Request {
    Request {
        bodies: vec![panel()],
        iterations: 100,
        tolerance_n: 1e-6,
        gravity: [0., 0., 0.],
        contact: ContactParams::default(),
        attachments: vec![],
        links: vec![],
        pairs: vec![],
        pair_friction: vec![],
    }
}

#[derive(serde::Deserialize)]
struct Settings {
    stark: Config,
}
fn settings() -> Settings {
    serde_json::from_str(include_str!("../../../assets/soft_solve.json")).expect("solver settings")
}
fn equilibrium(request: &Request) -> Vec<Vec<[f64; 3]>> {
    let settings = settings();
    let reply = solve(request, &settings.stark).expect("Stark solve");
    assert!(reply.converged, "{reply:?}");
    reply.positions
}

#[test]
fn flat_and_pressed_hinges_use_the_panel_metric() {
    let mut r = scene();
    r.bodies[0].rest[3][1] = -1.5;
    assert!((equilibrium(&r)[0][3][1] + 1.).abs() < 1e-6);
    r.bodies[0].hinges[0].rest_angle = 0.4;
    assert!((equilibrium(&r)[0][3][2] + 0.4_f64.sin()).abs() < 1e-5);
}

#[test]
fn slack_thread_and_bidirectional_yarn() {
    let mut r = scene();
    r.bodies[0].segments.push(Segment {
        a: 0,
        b: 3,
        rest_m: 1.2,
        stiffness_n_m: 100.,
        tension_only: true,
    });
    assert!((equilibrium(&r)[0][3][1] + 1.).abs() < 1e-6);
    r.bodies[0].segments[0].tension_only = false;
    assert!(equilibrium(&r)[0][3][1] < -1.1);
    r.bodies[0].segments[0].tension_only = true;
    r.bodies[0].segments[0].rest_m = 0.8;
    assert!(equilibrium(&r)[0][3][1] > -0.9);
}

#[test]
fn attachments_close_separated_stations() {
    let mut r = scene();
    let mut other = panel();
    for p in other.start.iter_mut().chain(&mut other.target) {
        p[1] -= 0.05;
    }
    r.bodies.push(other);
    r.attachments.push(AttachmentGroup {
        body_a: 0,
        body_b: 1,
        kind: AttachmentKind::PointPoint,
        points_a: vec![3],
        targets_b: vec![3],
        bary_b: vec![],
        stiffness_n_m: 1e6,
        tolerance_m: 1e-5,
    });
    let x = equilibrium(&r);
    assert!((x[0][3][1] - x[1][3][1]).abs() < 1e-5);
}

#[test]
fn friction_is_indexed_by_declared_contact() {
    let mut r = scene();
    r.pair_friction.push(0.3);
    assert!(solve(&r, &settings().stark).is_err());
    r.pairs.push([0, 0]);
    assert!((equilibrium(&r)[0][3][1] + 1.).abs() < 1e-6);
}

fn rejects(change: impl FnOnce(&mut Request), reason: &str) {
    let mut request = scene();
    change(&mut request);
    let error = solve(&request, &settings().stark).expect_err("invalid request");
    assert!(error.to_string().contains(reason), "{error}");
}

#[test]
fn nonfinite_cloth_fields_are_rejected_before_launch() {
    for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
        rejects(|r| r.bodies[0].tri_rest[0].area = bad, "rest area");
        rejects(|r| r.bodies[0].tri_rest[0].dm_inv[2] = bad, "inverse");
        for (rest_m, stiffness_n_m) in [(bad, 1.), (1., bad)] {
            rejects(
                |r| {
                    r.bodies[0].segments.push(Segment {
                        a: 0,
                        b: 1,
                        rest_m,
                        stiffness_n_m,
                        tension_only: false,
                    });
                },
                "segment",
            );
        }
        rejects(|r| r.bodies[0].hinges[0].edge_over_height = bad, "hinge");
        rejects(|r| r.bodies[0].hinges[0].stiffness = bad, "hinge");
        rejects(|r| r.bodies[0].hinges[0].rest_angle = bad, "hinge");
        for (stiffness_n_m, tolerance_m) in [(bad, 1.), (1., bad)] {
            rejects(
                |r| {
                    r.attachments.push(AttachmentGroup {
                        body_a: 0,
                        body_b: 0,
                        kind: AttachmentKind::PointPoint,
                        points_a: vec![0],
                        targets_b: vec![3],
                        bary_b: vec![],
                        stiffness_n_m,
                        tolerance_m,
                    });
                },
                "attachment",
            );
        }
        rejects(
            |r| {
                r.pairs.push([0, 0]);
                r.pair_friction.push(bad);
            },
            "friction",
        );
    }
}

#[test]
fn invalid_contact_and_singular_hinges_are_rejected_before_launch() {
    for pair in [[1, 0], [0, u32::MAX]] {
        rejects(|r| r.pairs.push(pair), "contact pair");
    }
    for verts in [[0, 0, 2, 3], [0, 1, 1, 3], [0, 1, 2, 0], [0, 1, 2, 2], [0, 1, 2, 4]] {
        rejects(|r| r.bodies[0].hinges[0].verts = verts, "hinge");
    }
    for angle in [std::f64::consts::PI, -std::f64::consts::PI, 4.] {
        rejects(|r| r.bodies[0].hinges[0].rest_angle = angle, "hinge");
    }
}

#[test]
fn composite_layers_require_compatible_bodies_and_indices() {
    rejects(|r| r.bodies[0].kind = Kind::Pinned, "soft body");
    rejects(|r| r.bodies[0].surface_moduli = [10., 20.], "surface_moduli");
    rejects(|r| r.bodies[0].cell_moduli = vec![[100., 300.]], "cell_moduli");
    rejects(
        |r| {
            r.bodies[0].segments.push(Segment {
                a: 0,
                b: 4,
                rest_m: 1.,
                stiffness_n_m: 1.,
                tension_only: true,
            });
        },
        "segment",
    );
}

fn solid() -> Request {
    let mut request = scene();
    let body = &mut request.bodies[0];
    body.kind = Kind::Solid;
    body.rest[3] = [0., 0., 1.];
    body.start.clone_from(&body.rest);
    body.target.clone_from(&body.rest);
    body.triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    body.tets = vec![[0, 1, 2, 3]];
    body.shape = vec![[1., 0., 0., 0., 1., 0., 0., 0., 1.]];
    body.volume = vec![1. / 6.];
    body.tri_rest.clear();
    body.hinges.clear();
    request
}

#[test]
fn cell_moduli_override_the_uniform_material() {
    let mut request = solid();
    request.bodies[0].loads.push((3, [0., 0., -1.]));
    let soft = equilibrium(&request)[0][3][2];
    let stiff = [100., 200.];
    request.bodies[0].cell_moduli = vec![stiff];
    let overridden = equilibrium(&request)[0][3][2];
    assert!(overridden > soft);
    request.bodies[0].cell_moduli.clear();
    request.bodies[0].moduli = stiff;
    assert!((equilibrium(&request)[0][3][2] - overridden).abs() < 1e-6);
}

#[test]
fn explicit_hinge_bends_a_solid_without_a_membrane() {
    let mut request = solid();
    request.bodies[0].hinges.push(Hinge {
        verts: [0, 1, 2, 3],
        rest_angle: -1.,
        edge_over_height: 1.,
        stiffness: 1.,
    });
    assert!(equilibrium(&request)[0][3][1] < -0.01);
}

#[test]
fn point_triangle_attachment_cross_link_and_gravity_work_together() {
    // Soft solid hanging under gravity, with a PT attachment to a pinned triangle and a cross-link.
    let mut request = solid();
    request.gravity = [0., 0., -9.81];
    request.bodies[0].density = 5.0;
    let base_z = equilibrium(&request)[0][3][2];
    assert!(base_z < 1.0 - 1e-3);

    let support_pts = vec![[0., -1., 1.2], [1., -1., 1.2], [0., 1., 1.2]];
    let support = Body {
        kind: Kind::Pinned,
        tri_rest: vec![],
        segments: vec![],
        hinges: vec![],
        rest: support_pts.clone(),
        start: support_pts.clone(),
        target: support_pts,
        triangles: vec![[0, 1, 2]],
        contact_triangles: vec![],
        surface_points: 3,
        thickness_m: 0.,
        density: 0.,
        moduli: [0., 0.],
        surface_moduli: [0., 0.],
        bending_nm: 0.,
        tets: vec![],
        shape: vec![],
        volume: vec![],
        cell_moduli: vec![],
        pin_groups: vec![PinGroup {
            points: vec![0, 1, 2],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-6,
        }],
        guide_n_m: 0.,
        proximal_n_m: 0.,
        loads: vec![],
    };
    request.bodies.push(support);
    request.links.push(CrossLink {
        body_a: 0,
        node_a: 3,
        body_b: 1,
        node_b: 0,
        rest_m: 0.5,
        stiffness_n_m: 20.,
        tension_only: true,
    });
    let lifted_z = equilibrium(&request)[0][3][2];
    assert!(lifted_z > base_z);

    request.links.clear();
    request.attachments.push(AttachmentGroup {
        body_a: 0,
        body_b: 1,
        kind: AttachmentKind::PointTriangle,
        points_a: vec![3],
        targets_b: vec![0, 1, 2],
        bary_b: vec![0.25, 0.25, 0.5],
        stiffness_n_m: 1e5,
        tolerance_m: 1e-4,
    });
    let attached = equilibrium(&request)[0][3];
    // Target point: 0.25*[0,-1,1.2] + 0.25*[1,-1,1.2] + 0.5*[0,1,1.2] = [0.25, 0.0, 1.2].
    assert!((attached[0] - 0.25).abs() < 2e-4);
    assert!(attached[1].abs() < 2e-4);
    assert!((attached[2] - 1.2).abs() < 2e-4);
}
