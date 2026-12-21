//! Single physics solver registry and capability-based backend dispatch; swapping or adding backends
//! touches only this file.
use kata_physics::{Capabilities, Config, Error, Problem, Reply, Solver};
use std::env;

const BACKEND_ENV: &str = "KATA_PHYSICS_BACKEND";

static BACKENDS: &[&dyn Solver] = &[&kata_uipc::Uipc, &kata_stark::Stark];

fn select<'a>(
    backends: &[&'a dyn Solver],
    required: &Capabilities,
    preference: Option<&str>,
) -> Result<&'a dyn Solver, Error> {
    let pref = preference.map(str::trim).filter(|s| !s.is_empty());
    if pref.is_none_or(|s| s.eq_ignore_ascii_case("auto")) {
        for &backend in backends {
            if backend.capabilities().satisfies(required) && backend.available() {
                return Ok(backend);
            }
        }
        let names: Vec<_> = backends.iter().map(|b| b.name()).collect();
        return Err(Error::Unavailable(format!(
            "no available physics backend supports the required capabilities (checked: {})",
            names.join(", ")
        )));
    }

    let wanted = pref.unwrap_or_default();
    let Some(&backend) = backends
        .iter()
        .find(|backend| backend.name().eq_ignore_ascii_case(wanted))
    else {
        let names: Vec<_> = backends.iter().map(|b| b.name()).collect();
        return Err(Error::Invalid(format!(
            "unknown physics backend {wanted:?}; available backends: {}",
            names.join(", ")
        )));
    };

    let missing = backend.capabilities().missing(required);
    if !missing.is_empty() {
        return Err(Error::Invalid(format!(
            "physics backend {:?} cannot solve this problem: missing required capabilities [{}]",
            backend.name(),
            missing.join(", ")
        )));
    }
    if !backend.available() {
        return Err(Error::Unavailable(format!(
            "physics backend {:?} was explicitly requested via {BACKEND_ENV} but is not available in this environment",
            backend.name()
        )));
    }
    Ok(backend)
}

pub fn solve(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    let required = problem.required_capabilities();
    let preference = env::var(BACKEND_ENV).ok();
    let backend = select(BACKENDS, &required, preference.as_deref())?;
    backend.solve(problem, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_physics::{AttachmentGroup, AttachmentKind, BackendMeta, Body, ContactParams, Kind, PinGroup};

    struct MockSolver {
        name: &'static str,
        available: bool,
        caps: Capabilities,
    }

    impl Solver for MockSolver {
        fn name(&self) -> &'static str {
            self.name
        }

        fn meta(&self) -> BackendMeta {
            BackendMeta {
                name: self.name,
                version: "mock",
            }
        }

        fn available(&self) -> bool {
            self.available
        }

        fn capabilities(&self) -> Capabilities {
            self.caps
        }

        fn solve(&self, _problem: &Problem, _config: &Config) -> Result<Reply, Error> {
            Err(Error::Failed("mock solver does not execute".into()))
        }
    }

    #[test]
    fn auto_routing_prefers_first_capable_available_backend_and_falls_back() {
        let gpu_fast = MockSolver {
            name: "uipc",
            available: true,
            caps: Capabilities {
                pair_contact_matrix: true,
                ..Capabilities::default()
            },
        };
        let cpu_full = MockSolver {
            name: "stark",
            available: true,
            caps: Capabilities::all(),
        };
        let registry: &[&dyn Solver] = &[&gpu_fast, &cpu_full];

        // Plain contact problem routes to fast GPU backend.
        let basic = Capabilities {
            pair_contact_matrix: true,
            ..Capabilities::default()
        };
        assert_eq!(select(registry, &basic, None).expect("auto").name(), "uipc");
        assert_eq!(select(registry, &basic, Some("auto")).expect("auto").name(), "uipc");

        // Prestrained composite problem falls back automatically to full CPU backend.
        let advanced = Capabilities {
            composite_body: true,
            active_prestrain: true,
            ..Capabilities::default()
        };
        assert_eq!(select(registry, &advanced, None).expect("fallback").name(), "stark");

        // When GPU backend is unavailable, even basic problems fall back cleanly to Stark.
        let gpu_absent = MockSolver {
            name: "uipc",
            available: false,
            caps: gpu_fast.caps,
        };
        let fallback_registry: &[&dyn Solver] = &[&gpu_absent, &cpu_full];
        assert_eq!(
            select(fallback_registry, &basic, None).expect("cpu fallback").name(),
            "stark"
        );
    }

    #[test]
    fn explicit_override_reports_missing_capabilities_or_unavailability_without_silent_drop() {
        let gpu_limited = MockSolver {
            name: "uipc",
            available: true,
            caps: Capabilities {
                pair_contact_matrix: true,
                ..Capabilities::default()
            },
        };
        let gpu_offline = MockSolver {
            name: "uipc",
            available: false,
            caps: gpu_limited.caps,
        };
        let cpu_full = MockSolver {
            name: "stark",
            available: true,
            caps: Capabilities::all(),
        };

        let advanced = Capabilities {
            active_prestrain: true,
            tension_only: true,
            ..Capabilities::default()
        };
        let err = select(&[&gpu_limited, &cpu_full], &advanced, Some("uipc"))
            .err()
            .expect("must refuse missing capabilities");
        assert!(
            matches!(err, Error::Invalid(ref m) if m.contains("active_prestrain") && m.contains("tension_only")),
            "unexpected error: {err:?}"
        );

        let err_unavail = select(&[&gpu_offline, &cpu_full], &Capabilities::default(), Some("uipc"))
            .err()
            .expect("must refuse unavailable explicit backend");
        assert!(matches!(err_unavail, Error::Unavailable(ref m) if m.contains("not available")));

        let err_unknown = select(&[&gpu_limited, &cpu_full], &Capabilities::default(), Some("bogus"))
            .err()
            .expect("must refuse unknown backend");
        assert!(matches!(err_unknown, Error::Invalid(ref m) if m.contains("bogus")));
    }

    #[test]
    fn live_uipc_and_stark_agree_on_gravity_tet_equilibrium() {
        if !kata_uipc::Uipc.available() {
            assert!(
                env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        let rest = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        let body = Body {
            kind: Kind::Soft,
            rest: rest.clone(),
            start: rest.clone(),
            target: rest,
            triangles: vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            contact_triangles: vec![],
            surface_points: 4,
            thickness_m: 0.001,
            volume_density: 1000.0,
            surface_density: 0.0,
            solid_moduli: [2000.0, 6000.0],
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            tets: vec![[0, 1, 2, 3]],
            shape: vec![[10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0]],
            volume: vec![0.001 / 6.0],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![PinGroup {
                points: vec![0, 1, 2],
                targets: vec![],
                stiffness_n_m: 1e6,
                tolerance_m: 1e-6,
            }],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        let problem = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![body],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        let cfg = Config {
            threads: 1,
            attempts: 10,
            halvings: 15,
            timeout_s: 60.0,
            drain_s: 2.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 1,
        };
        let uipc_reply = select(BACKENDS, &problem.required_capabilities(), Some("auto"))
            .expect("auto selects uipc when available")
            .solve(&problem, &cfg)
            .expect("uipc solve");
        assert_eq!(uipc_reply.backend.name, "uipc");

        let stark_reply = select(BACKENDS, &problem.required_capabilities(), Some("stark"))
            .expect("explicit stark")
            .solve(&problem, &cfg)
            .expect("stark solve");
        assert_eq!(stark_reply.backend.name, "stark");

        let dy_uipc = uipc_reply.positions[0][3][1];
        let dy_stark = stark_reply.positions[0][3][1];
        assert!(
            dy_uipc < 0.0 && dy_stark < 0.0,
            "both sag downward: {dy_uipc} vs {dy_stark}"
        );
        assert!(
            (dy_uipc - dy_stark).abs() < 2e-3,
            "uipc ({dy_uipc}) and stark ({dy_stark}) equilibrium sag diverge"
        );
    }

    #[test]
    fn live_uipc_and_stark_agree_on_hanging_cloth_gravity_stretch() {
        if !kata_uipc::Uipc.available() {
            assert!(
                env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Hanging 0.1m x 0.1m cloth square pinned along the top edge (y = 0.1), no floor support.
        // Verifies NeoHookeanShell h = 2*r mass/stiffness scaling and untouched vertex thickness.
        let rest = vec![[0.0, 0.1, 0.0], [0.1, 0.1, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]];
        let cloth = Body {
            kind: Kind::Soft,
            rest: rest.clone(),
            start: rest.clone(),
            target: rest,
            triangles: vec![[0, 2, 1], [1, 2, 3]],
            contact_triangles: vec![],
            surface_points: 4,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 1.0,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [10.0, 20.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![PinGroup {
                points: vec![0, 1],
                targets: vec![],
                stiffness_n_m: 1e6,
                tolerance_m: 1e-6,
            }],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        let problem = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![cloth],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        let cfg = Config {
            threads: 1,
            attempts: 10,
            halvings: 15,
            timeout_s: 60.0,
            drain_s: 2.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 1,
        };
        let uipc_reply = select(BACKENDS, &problem.required_capabilities(), Some("auto"))
            .expect("auto selects uipc when available")
            .solve(&problem, &cfg)
            .expect("uipc hanging cloth solve");
        assert_eq!(uipc_reply.backend.name, "uipc");
        assert!(
            uipc_reply.converged,
            "uipc hanging cloth did not converge: residual={}",
            uipc_reply.residual_n
        );

        let stark_reply = select(BACKENDS, &problem.required_capabilities(), Some("stark"))
            .expect("explicit stark")
            .solve(&problem, &cfg)
            .expect("stark hanging cloth solve");
        assert_eq!(stark_reply.backend.name, "stark");

        let dy_uipc = f64::midpoint(uipc_reply.positions[0][2][1], uipc_reply.positions[0][3][1]);
        let dy_stark = f64::midpoint(stark_reply.positions[0][2][1], stark_reply.positions[0][3][1]);
        assert!(
            dy_uipc < -5e-4 && dy_stark < -5e-4,
            "both must stretch measurably downward: uipc={dy_uipc} vs stark={dy_stark}"
        );
        assert!(
            (dy_uipc - dy_stark).abs() < 3e-4,
            "uipc ({dy_uipc}) and stark ({dy_stark}) hanging cloth stretch diverge"
        );
    }

    fn attachment_shell(kind: Kind, start: Vec<[f64; 3]>, target: Vec<[f64; 3]>, pinned_all: bool) -> Body {
        let rest = if kind == Kind::Pinned {
            target.clone()
        } else {
            start.clone()
        };
        let pin_groups = if pinned_all {
            vec![PinGroup {
                points: vec![0, 1, 2],
                targets: vec![],
                stiffness_n_m: 1e6,
                tolerance_m: 1e-5,
            }]
        } else {
            vec![]
        };
        Body {
            kind,
            rest,
            start,
            target,
            triangles: vec![[0, 1, 2]],
            contact_triangles: vec![],
            surface_points: 3,
            thickness_m: 0.0,
            volume_density: 0.0,
            surface_density: if kind == Kind::Soft { 0.25 } else { 0.0 },
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: if kind == Kind::Soft { [20.0, 40.0] } else { [0.0, 0.0] },
            tri_rest: vec![],
            bending_nm: 0.0,
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups,
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        }
    }

    fn assert_uipc_stark_parity(problem: &Problem, cfg: &Config, label: &str) {
        let u_reply = select(BACKENDS, &problem.required_capabilities(), Some("uipc"))
            .expect("uipc supports attachment test")
            .solve(problem, cfg)
            .expect("uipc attachment solve");
        let s_reply = select(BACKENDS, &problem.required_capabilities(), Some("stark"))
            .expect("stark attachment")
            .solve(problem, cfg)
            .expect("stark attachment solve");
        for i in 0..3 {
            for k in 0..3 {
                assert!(
                    (u_reply.positions[1][i][k] - s_reply.positions[1][i][k]).abs() < 2e-4,
                    "{label} vertex {i} axis {k} mismatch: uipc={:?} stark={:?}",
                    u_reply.positions[1][i],
                    s_reply.positions[1][i]
                );
            }
        }
    }

    #[test]
    fn live_uipc_and_stark_agree_on_fem_rigid_and_fem_fem_attachments() {
        if !kata_uipc::Uipc.available() {
            assert!(
                env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        let cfg = Config {
            threads: 1,
            attempts: 10,
            halvings: 15,
            timeout_s: 60.0,
            drain_s: 2.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 6,
        };
        let sup_start = vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]];
        let sup_target = vec![[0.0, 0.0, 0.03], [0.2, 0.0, 0.03], [0.0, 0.2, 0.03]];
        let drv_rest = vec![[0.05, 0.05, 0.0], [0.1, 0.0, 0.0], [0.0, 0.0, 0.0]];
        let driven_shell = attachment_shell(Kind::Soft, drv_rest.clone(), drv_rest, false);
        let attachments = vec![
            AttachmentGroup {
                body_a: 1,
                body_b: 0,
                kind: AttachmentKind::PointTriangle,
                points_a: vec![0],
                targets_b: vec![0, 1, 2],
                bary_b: vec![0.5, 0.25, 0.25],
                stiffness_n_m: 1e5,
                tolerance_m: 1e-4,
            },
            AttachmentGroup {
                body_a: 1,
                body_b: 0,
                kind: AttachmentKind::PointEdge,
                points_a: vec![1],
                targets_b: vec![0, 1],
                bary_b: vec![0.5, 0.5],
                stiffness_n_m: 1e5,
                tolerance_m: 1e-4,
            },
            AttachmentGroup {
                body_a: 1,
                body_b: 0,
                kind: AttachmentKind::PointPoint,
                points_a: vec![2],
                targets_b: vec![0],
                bary_b: vec![],
                stiffness_n_m: 1e5,
                tolerance_m: 1e-4,
            },
        ];

        let fem_rigid = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![
                attachment_shell(Kind::Pinned, sup_start.clone(), sup_target.clone(), true),
                driven_shell.clone(),
            ],
            attachments: attachments.clone(),
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        assert_uipc_stark_parity(&fem_rigid, &cfg, "FEM->rigid");

        let fem_fem = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![attachment_shell(Kind::Soft, sup_start, sup_target, true), driven_shell],
            attachments,
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        assert_uipc_stark_parity(&fem_fem, &cfg, "FEM->FEM");
    }

    #[test]
    fn live_separated_barycentric_point_triangle_routes_to_stark() {
        let cfg = Config {
            threads: 1,
            attempts: 10,
            halvings: 15,
            timeout_s: 60.0,
            drain_s: 2.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 4,
        };
        let sup_start = vec![[0.0, 0.0, 0.0], [0.2, 0.0, 0.0], [0.0, 0.2, 0.0]];
        let sup_target = vec![[0.0, 0.0, 0.02], [0.2, 0.0, 0.02], [0.0, 0.2, 0.02]];
        let drv_rest = vec![[0.05, 0.05, 0.0], [0.15, 0.05, 0.0], [0.05, 0.15, 0.0]];

        // Case A: 0.5 mm gap in both rest and start.
        let mut drv_gap = attachment_shell(Kind::Soft, drv_rest.clone(), drv_rest.clone(), false);
        for p in drv_gap
            .rest
            .iter_mut()
            .chain(&mut drv_gap.start)
            .chain(&mut drv_gap.target)
        {
            p[2] += 5e-4;
        }
        // Case B: coincident in rest, 0.5 mm separated in start.
        let mut drv_sep_start = attachment_shell(Kind::Soft, drv_rest.clone(), drv_rest, false);
        for p in &mut drv_sep_start.start {
            p[2] += 5e-4;
        }

        for (label, driven) in [("0.5mm-gap", drv_gap), ("separated-start", drv_sep_start)] {
            let problem = Problem {
                tolerance_n: 1e-4,
                iterations: 80,
                gravity: [0.0, 0.0, 0.0],
                contact: ContactParams::default(),
                bodies: vec![
                    attachment_shell(Kind::Soft, sup_start.clone(), sup_target.clone(), true),
                    driven,
                ],
                attachments: vec![AttachmentGroup {
                    body_a: 1,
                    body_b: 0,
                    kind: AttachmentKind::PointTriangle,
                    points_a: vec![0],
                    targets_b: vec![0, 1, 2],
                    bary_b: vec![0.5, 0.25, 0.25],
                    stiffness_n_m: 1e5,
                    tolerance_m: 1e-4,
                }],
                links: vec![],
                pair_friction: vec![],
                pairs: vec![],
            };
            let uipc_err = select(BACKENDS, &problem.required_capabilities(), Some("uipc"))
                .err()
                .expect("uipc must refuse non-coincident Soft<->Soft PointTriangle");
            assert!(
                matches!(uipc_err, Error::Invalid(ref m) if m.contains("arbitrary_barycentric_attachments")),
                "{label}: unexpected uipc error {uipc_err:?}"
            );
            let auto_reply = select(BACKENDS, &problem.required_capabilities(), Some("auto"))
                .expect("auto routes to stark")
                .solve(&problem, &cfg)
                .expect("stark solve");
            assert_eq!(auto_reply.backend.name, "stark", "{label}: expected stark backend");
            let z = auto_reply.positions[1][0][2];
            assert!(
                (z - 0.02).abs() < 2e-4,
                "{label}: attached vertex must follow moving target triangle to z=0.02, got {z}"
            );
        }
    }
}
