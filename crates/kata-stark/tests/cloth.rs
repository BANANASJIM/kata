use kata_physics::{
    AttachmentGroup, AttachmentKind, Body, Config, ContactParams, CrossLink, Hinge, Kind, PinGroup, Problem, Segment,
    Solver, TriRest,
};
use kata_stark::{Stark, solve};

fn panel() -> Body {
    let rest = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
    Body {
        kind: Kind::Soft,
        start: rest.clone(),
        target: rest.clone(),
        rest,
        triangles: vec![[0, 1, 2], [0, 3, 1]],
        contact_triangles: vec![],
        surface_points: 4,
        thickness_m: 0.001,
        volume_density: 0.,
        surface_density: 0.,
        solid_moduli: [0., 0.],
        membrane_moduli: [10., 20.],
        bending_nm: 0.,
        bending_scale: vec![],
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

fn scene() -> Problem {
    Problem {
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
    solver: Config,
}
fn settings() -> Settings {
    serde_json::from_str(include_str!("../../../assets/soft_solve.json")).expect("solver settings")
}
fn equilibrium(problem: &Problem) -> Vec<Vec<[f64; 3]>> {
    let settings = settings();
    let reply = Stark.solve(problem, &settings.solver).expect("solver run");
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
    assert!(solve(&r, &settings().solver).is_err());
    r.pairs.push([0, 0]);
    assert!((equilibrium(&r)[0][3][1] + 1.).abs() < 1e-6);
}

fn rejects(change: impl FnOnce(&mut Problem), reason: &str) {
    let mut problem = scene();
    change(&mut problem);
    let error = solve(&problem, &settings().solver).expect_err("invalid problem");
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
    rejects(|r| r.bodies[0].solid_moduli = [10., 20.], "tets");
    rejects(|r| r.bodies[0].cell_moduli = vec![[100., 300.]], "tets");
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

fn solid() -> Problem {
    let mut problem = scene();
    let body = &mut problem.bodies[0];
    body.kind = Kind::Soft;
    body.rest[3] = [0., 0., 1.];
    body.start.clone_from(&body.rest);
    body.target.clone_from(&body.rest);
    body.triangles = vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]];
    body.tets = vec![[0, 1, 2, 3]];
    body.shape = vec![[1., 0., 0., 0., 1., 0., 0., 0., 1.]];
    body.volume = vec![1. / 6.];
    body.solid_moduli = [10., 20.];
    body.membrane_moduli = [0., 0.];
    body.tri_rest.clear();
    body.hinges.clear();
    problem
}

#[test]
fn cell_moduli_override_the_uniform_material() {
    let mut problem = solid();
    problem.bodies[0].loads.push((3, [0., 0., -1.]));
    let soft = equilibrium(&problem)[0][3][2];
    let stiff = [100., 200.];
    problem.bodies[0].cell_moduli = vec![stiff];
    let overridden = equilibrium(&problem)[0][3][2];
    assert!(overridden > soft);
    problem.bodies[0].cell_moduli.clear();
    problem.bodies[0].solid_moduli = stiff;
    assert!((equilibrium(&problem)[0][3][2] - overridden).abs() < 1e-6);
}

#[test]
fn explicit_hinge_bends_a_solid_without_a_membrane() {
    let mut problem = solid();
    problem.bodies[0].hinges.push(Hinge {
        verts: [0, 1, 2, 3],
        rest_angle: -1.,
        edge_over_height: 1.,
        stiffness: 1.,
    });
    assert!(equilibrium(&problem)[0][3][1] < -0.01);
}

#[test]
fn composite_tet_membrane_and_cable_body_solves_stably() {
    // One shared-vertex body combining 3D tet volume + 2D surface membrane + 1D tension-only cable
    // plus both volume_density and surface_density under gravity.
    let mut base = solid();
    base.gravity = [0., 0., -9.81];
    base.bodies[0].volume_density = 5.0;
    let tet_only_z = equilibrium(&base)[0][3][2];

    let mut with_membrane = base.clone();
    with_membrane.bodies[0].membrane_moduli = [25., 50.];
    let tet_membrane_z = equilibrium(&with_membrane)[0][3][2];
    assert!(
        tet_membrane_z > tet_only_z + 1e-4,
        "2D surface membrane should stiffen 3D tet sag: {tet_membrane_z} vs {tet_only_z}"
    );

    // Adding surface_density adds gravitational weight on the same shared vertices without doubling loads.
    let mut with_surface_mass = with_membrane.clone();
    with_surface_mass.bodies[0].surface_density = 2.0;
    let heavier_z = equilibrium(&with_surface_mass)[0][3][2];
    assert!(
        heavier_z < tet_membrane_z - 1e-4,
        "surface_density should increase sag: {heavier_z} vs {tet_membrane_z}"
    );

    // Adding a taut 1D cable along edge (0, 3) pulls apex vertex 3 down further on the same shared mesh.
    let mut full_composite = with_surface_mass;
    full_composite.bodies[0].segments.push(Segment {
        a: 0,
        b: 3,
        rest_m: 0.7,
        stiffness_n_m: 40.,
        tension_only: true,
    });
    let composite_z = equilibrium(&full_composite)[0][3][2];
    assert!(
        composite_z < heavier_z - 1e-2,
        "taut 1D cable should pull apex down: {composite_z} vs {heavier_z}"
    );
}

#[test]
fn pure_cable_body_without_tets_or_triangles_solves_stably() {
    let rest = vec![[0., 0., 0.], [1., 0., 0.]];
    let cable = Body {
        kind: Kind::Soft,
        rest: rest.clone(),
        start: rest.clone(),
        target: rest,
        triangles: vec![],
        contact_triangles: vec![],
        surface_points: 0,
        thickness_m: 0.,
        volume_density: 0.,
        surface_density: 0.,
        solid_moduli: [0., 0.],
        cell_moduli: vec![],
        membrane_moduli: [0., 0.],
        tri_rest: vec![],
        bending_nm: 0.,
        bending_scale: vec![],
        tets: vec![],
        shape: vec![],
        volume: vec![],
        segments: vec![Segment {
            a: 0,
            b: 1,
            rest_m: 1.0,
            stiffness_n_m: 100.0,
            tension_only: false,
        }],
        hinges: vec![],
        pin_groups: vec![PinGroup {
            points: vec![0],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-6,
        }],
        guide_n_m: 0.,
        proximal_n_m: 0.,
        loads: vec![(1, [10.0, 0.0, 0.0])],
    };
    let problem = Problem {
        bodies: vec![cable],
        iterations: 100,
        tolerance_n: 1e-6,
        gravity: [0., 0., 0.],
        contact: ContactParams::default(),
        attachments: vec![],
        links: vec![],
        pairs: vec![],
        pair_friction: vec![],
    };
    let x = equilibrium(&problem);
    // Hookean spring F = k * (l - rest) => 10 = 100 * (l - 1.0) => l = 1.1.
    assert!((x[0][1][0] - 1.1).abs() < 1e-5, "cable tip x was {}", x[0][1][0]);
}

#[test]
fn point_triangle_attachment_cross_link_and_gravity_work_together() {
    // Soft solid hanging under gravity, with a PT attachment to a pinned triangle and a cross-link.
    let mut problem = solid();
    problem.gravity = [0., 0., -9.81];
    problem.bodies[0].volume_density = 5.0;
    let base_z = equilibrium(&problem)[0][3][2];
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
        volume_density: 0.,
        surface_density: 0.,
        solid_moduli: [0., 0.],
        membrane_moduli: [0., 0.],
        bending_nm: 0.,
        bending_scale: vec![],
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
    problem.bodies.push(support);
    problem.links.push(CrossLink {
        body_a: 0,
        node_a: 3,
        body_b: 1,
        node_b: 0,
        rest_m: 0.5,
        stiffness_n_m: 20.,
        tension_only: true,
    });
    let lifted_z = equilibrium(&problem)[0][3][2];
    assert!(lifted_z > base_z);

    problem.links.clear();
    problem.attachments.push(AttachmentGroup {
        body_a: 0,
        body_b: 1,
        kind: AttachmentKind::PointTriangle,
        points_a: vec![3],
        targets_b: vec![0, 1, 2],
        bary_b: vec![0.25, 0.25, 0.5],
        stiffness_n_m: 1e5,
        tolerance_m: 1e-4,
    });
    let attached = equilibrium(&problem)[0][3];
    // Target point: 0.25*[0,-1,1.2] + 0.25*[1,-1,1.2] + 0.5*[0,1,1.2] = [0.25, 0.0, 1.2].
    assert!((attached[0] - 0.25).abs() < 2e-4);
    assert!(attached[1].abs() < 2e-4);
    assert!((attached[2] - 1.2).abs() < 2e-4);
}

const ARM: f64 = 0.12;
const FOLD_WEIGHT: f64 = 6. * 0.3 / (0.2 + ARM);

fn folded_panel(angle: f64) -> Problem {
    let mut problem = scene();
    let b = &mut problem.bodies[0];
    b.rest = vec![
        [0., 0., 0.],
        [0.3, 0., 0.],
        [0.05, 0.2, 0.],
        [0.1, -ARM * angle.cos(), -ARM * angle.sin()],
    ];
    b.start.clone_from(&b.rest);
    b.target.clone_from(&b.rest);
    b.tri_rest.clear();
    b.hinges.clear();
    b.bending_nm = 1e-2;
    problem
}

fn same_equilibrium(a: &Problem, b: &Problem) {
    let x = equilibrium(a);
    let y = equilibrium(b);
    for (p, q) in x[0].iter().flatten().zip(y[0].iter().flatten()) {
        assert!((p - q).abs() < 1e-10, "{x:?} vs {y:?}");
    }
}

#[test]
fn spatial_bending_averages_only_the_edge_endpoints() {
    let mut scalar = folded_panel(0.);
    scalar.bodies[0].loads.push((3, [0., 0., -1e-3]));
    let mut scaled = scalar.clone();
    scaled.bodies[0].bending_scale = vec![1.; 4];
    assert_eq!(equilibrium(&scalar), equilibrium(&scaled));
    scaled.bodies[0].bending_scale = vec![0., 0.5, 12., 13.];
    scalar.bodies[0].bending_nm *= 0.25;
    same_equilibrium(&scalar, &scaled);
    assert!(scaled.required_capabilities().spatial_bending);

    let mut mirrored = folded_panel(0.35);
    mirrored.bodies[0].start[3][2] *= -1.;
    mirrored.bodies[0].bending_scale = vec![0., 0., 1., 1.];
    let mut free = mirrored.clone();
    free.bodies[0].bending_nm = 0.;
    free.bodies[0].bending_scale.clear();
    assert_eq!(equilibrium(&free), equilibrium(&mirrored));
}

#[test]
fn spatial_bending_rejects_invalid_scales_before_launch() {
    for scales in [vec![-1.; 4], vec![f64::NAN; 4], vec![f64::INFINITY; 4], vec![1.; 3]] {
        let mut problem = folded_panel(0.);
        problem.bodies[0].bending_scale = scales;
        let err = problem.validate().expect_err("bad scale");
        assert!(err.to_string().contains("bending_scale"));
    }
}

#[test]
fn signed_bending_recovers_from_snap_through_mirror() {
    for angle in [0.35, -0.35] {
        let mut problem = folded_panel(angle);
        // Reflection preserves every edge length and reverses only the fold.
        problem.bodies[0].start[3][2] *= -1.;
        let tip = equilibrium(&problem)[0][3];
        assert!((tip[2] - problem.bodies[0].rest[3][2]).abs() < 1e-5, "{tip:?}");
    }
}

#[test]
fn flat_and_nearly_reversed_folds_match_small_angle_torque() {
    let almost_pi = std::f64::consts::PI - 1e-8;
    for (angle, load) in [(0., -1e-3), (almost_pi, -1e-3), (-almost_pi, 1e-3)] {
        for stiffness in [1e-2, 1e-1] {
            let mut problem = folded_panel(angle);
            let b = &mut problem.bodies[0];
            b.bending_nm = stiffness;
            b.loads.push((3, [0., 0., load]));
            let reply = solve(&problem, &settings().solver).expect("solver run");
            assert!(reply.converged && reply.newton_steps < 25, "{reply:?}");
            assert_eq!(reply.retries, 0);
            // F * arm = dE/dtheta = 2 * stiffness * weight * delta_theta.
            let expected = ARM * load * ARM / (2. * stiffness * FOLD_WEIGHT);
            let tip = reply.positions[0][3];
            let rest = problem.bodies[0].rest[3];
            assert!(tip[1] * rest[1] > 0., "{tip:?}");
            let actual = tip[2] - rest[2];
            assert!((actual / expected - 1.).abs() < 0.01, "{actual} vs {expected}");
        }
    }
}

#[test]
fn folded_panel_matches_an_explicit_shell_hinge() {
    let mut problem = folded_panel(0.25);
    problem.bodies[0].loads.push((3, [0., 0., 5e-3]));
    let mut explicit = problem.clone();
    explicit.bodies[0].hinges.push(Hinge {
        verts: [0, 1, 2, 3],
        rest_angle: 0.25,
        edge_over_height: FOLD_WEIGHT,
        stiffness: problem.bodies[0].bending_nm,
    });
    explicit.bodies[0].bending_nm = 0.;
    same_equilibrium(&problem, &explicit);
    explicit.bodies[0].bending_nm = 1.;
    same_equilibrium(&problem, &explicit);
}

#[test]
fn panel_bending_uses_the_material_edge_and_area() {
    let mut problem = scene();
    let b = &mut problem.bodies[0];
    b.rest[1][0] = 2.;
    b.rest[3][1] = -1.5;
    // The shared edge is the difference of the two material columns on the first face.
    b.triangles[0] = [2, 0, 1];
    b.tri_rest[0].dm_inv = [-1., -1., 1., 0.];
    b.tri_rest[1].dm_inv = [0., -1., 1., 0.];
    b.hinges[0].edge_over_height = 3.;
    b.loads.push((3, [0., 0., -0.05]));
    let mut implicit = problem.clone();
    implicit.bodies[0].hinges.clear();
    implicit.bodies[0].bending_nm = 1.;
    same_equilibrium(&problem, &implicit);
}

#[test]
fn panel_bending_requires_an_invertible_metric() {
    let mut problem = scene();
    let b = &mut problem.bodies[0];
    b.rest = vec![[0., 0., 0.], [0.2, 0., 0.], [0., 0.2, 0.], [0., -0.16, -0.12]];
    b.start.clone_from(&b.rest);
    b.start[3][2] *= -1.;
    b.target.clone_from(&b.rest);
    b.membrane_moduli = [40., 80.];
    b.hinges.clear();
    b.tri_rest = [[5., 0., 0., 5.], [0., -5., 5., 0.]]
        .into_iter()
        .map(|dm_inv| TriRest { dm_inv, area: 0.02 })
        .collect();
    assert!((equilibrium(&problem)[0][3][2] - 0.12).abs() < 1e-5);
    problem.bodies[0].bending_nm = 0.01;
    assert!((equilibrium(&problem)[0][3][2] + 0.12).abs() < 1e-5);

    for singular in [[5.; 4], [5., 0., 0., 0.], [0.; 4]] {
        problem.bodies[0].tri_rest[0].dm_inv = singular;
        invalid_bending(&problem, "body 0: panel 0 requires an invertible dm_inv");
    }
}

#[test]
fn solid_bending_matches_all_six_tetrahedron_hinges() {
    for moduli in [[0., 0.], [10., 20.]] {
        let mut problem = solid();
        problem.bodies[0].membrane_moduli = moduli;
        problem.bodies[0].loads.push((3, [0., -2., -1.]));
        let unbent = equilibrium(&problem)[0][3];
        let k = 2e-2;
        let mut explicit = problem.clone();
        // Three unit edges meet orthogonal faces. The other three border the equilateral face.
        for verts in [[0, 1, 3, 2], [0, 2, 1, 3], [0, 3, 2, 1]] {
            explicit.bodies[0].hinges.push(Hinge {
                verts,
                rest_angle: std::f64::consts::FRAC_PI_2,
                edge_over_height: 3.,
                stiffness: k,
            });
        }
        for verts in [[1, 2, 3, 0], [1, 3, 0, 2], [2, 3, 1, 0]] {
            explicit.bodies[0].hinges.push(Hinge {
                verts,
                rest_angle: (-1. / 3_f64.sqrt()).acos(),
                edge_over_height: 12. / (1. + 3_f64.sqrt()),
                stiffness: k,
            });
        }
        problem.bodies[0].bending_nm = k;
        assert!((equilibrium(&problem)[0][3][1] - unbent[1]).abs() > 1e-4);
        same_equilibrium(&problem, &explicit);
    }
}

fn guided_panel() -> Problem {
    let mut problem = scene();
    let b = &mut problem.bodies[0];
    b.tri_rest.clear();
    b.hinges.clear();
    b.membrane_moduli = [0., 0.];
    b.bending_nm = 1.;
    b.guide_n_m = 1.;
    b.loads.push((3, [0., 0., -0.01]));
    problem
}

#[test]
fn singular_rest_hinges_are_skipped_and_singular_starts_are_rejected() {
    for (i, point) in [(1, [0., 0., 0.]), (3, [0.5, 0., 0.]), (3, [0.5, 1., 0.])] {
        let mut problem = guided_panel();
        problem.bodies[0].rest[i] = point;
        // With no rest hinge, only the unit guide spring resists the load.
        assert!((equilibrium(&problem)[0][3][2] + 0.01).abs() < 1e-6);

        let mut invalid = guided_panel();
        invalid.bodies[0].start[i] = point;
        let error = solve(&invalid, &settings().solver).expect_err("singular starting fold");
        assert!(error.to_string().contains("Initial state is not valid"), "{error}");
    }
}

fn invalid_bending(problem: &Problem, reason: &str) {
    let error = solve(problem, &settings().solver).expect_err(reason);
    assert!(
        matches!(error, kata_physics::Error::Invalid(ref message) if message.contains(reason)),
        "{error}"
    );
}

#[test]
fn implicit_bending_rejects_inconsistent_winding() {
    let mut problem = guided_panel();
    problem.bodies[0].triangles[1] = [0, 1, 3];
    invalid_bending(&problem, "inconsistent face winding");
}

#[test]
fn rejects_unrepresentable_bending_coefficients() {
    let reason = "effective bending coefficient";
    let mut implicit = guided_panel();
    implicit.bodies[0].bending_nm = 1e308;
    invalid_bending(&implicit, reason);

    for (stiffness, weight) in [(1e308, 3.), (1e-300, 1e-100)] {
        let mut explicit = scene();
        let hinge = &mut explicit.bodies[0].hinges[0];
        hinge.stiffness = stiffness;
        hinge.edge_over_height = weight;
        invalid_bending(&explicit, reason);
    }
}

#[test]
fn manifold_edges_still_bend_next_to_a_non_manifold_edge() {
    let mut problem = guided_panel();
    let b = &mut problem.bodies[0];
    b.triangles = vec![[0, 1, 2], [0, 3, 1], [0, 1, 4], [1, 3, 5]];
    b.surface_points = 6;
    b.rest.extend([[0., 0., 1.], [1., -1., 0.]]);
    b.start.clone_from(&b.rest);
    b.target.clone_from(&b.rest);
    b.pin_groups[0].points.push(4);
    b.loads.push((5, [0., 0., -0.02]));
    let mut explicit = problem.clone();
    explicit.bodies[0].bending_nm = 0.;
    explicit.bodies[0].hinges.push(Hinge {
        verts: [1, 3, 5, 0],
        rest_angle: 0.,
        edge_over_height: 6.,
        stiffness: 1.,
    });
    same_equilibrium(&problem, &explicit);
}
