use kata_stark::{Body, Config, Hinge, Kind, Request, SeamGroup, Segment, TriRest, solve};

fn panel() -> Body {
    let rest = vec![[0., 0., 0.], [1., 0., 0.], [0., 1., 0.], [0., -1., 0.]];
    Body {
        kind: Kind::Membrane,
        start: rest.clone(),
        target: rest.clone(),
        rest,
        triangles: vec![[0, 1, 2], [0, 3, 1]],
        surface_points: 4,
        thickness_m: 0.001,
        moduli: [10., 20.],
        bending_nm: 0.,
        tets: vec![],
        shape: vec![],
        volume: vec![],
        fixed: vec![0, 1, 2],
        guide_n_m: 0.,
        loads: vec![],
        tri_rest: vec![
            TriRest {
                dm_inv: [1., 0., 0., 1.],
                area: 0.5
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
        seams: vec![],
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
    r.seams.push(SeamGroup {
        body_a: 0,
        body_b: 1,
        pairs: vec![[3, 3]],
        stiffness: 1e6,
        tolerance: 1e-5,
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
