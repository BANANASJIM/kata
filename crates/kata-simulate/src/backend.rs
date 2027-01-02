//! Single physics solver registry and capability-based backend dispatch; swapping or adding backends
//! touches only this file.
use kata_physics::{Capabilities, Config, Error, Problem, Reply, Solver};

static BACKENDS: &[&dyn Solver] = &[&kata_uipc::Uipc, &kata_stark::Stark];

fn select<'a>(
    backends: &[&'a dyn Solver],
    required: &Capabilities,
    preference: Option<&str>,
) -> Result<&'a dyn Solver, Error> {
    let pref = preference.map(str::trim).filter(|s| !s.is_empty());
    if pref.is_none_or(|s| s.eq_ignore_ascii_case("auto")) {
        let mut reasons = vec![];
        for &backend in backends {
            let missing = backend.capabilities().missing(required);
            let reason = if missing.is_empty() {
                match backend.available() {
                    Ok(()) => return Ok(backend),
                    Err(reason) => reason,
                }
            } else {
                format!("it has no {}", missing.join(", "))
            };
            reasons.push(format!("{}: {reason}", backend.name()));
        }
        return Err(Error::Unavailable(format!(
            "no physics solver can run this step here. {}",
            reasons.join(". ")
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
    if let Err(reason) = backend.available() {
        return Err(Error::Unavailable(format!(
            "physics backend {:?} was explicitly requested but is not available: {reason}",
            backend.name()
        )));
    }
    Ok(backend)
}

pub fn solve(problem: &Problem, config: &Config, preference: Option<&str>) -> Result<Reply, Error> {
    let required = problem.required_capabilities();
    let backend = select(BACKENDS, &required, preference)?;
    backend.solve(problem, config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_physics::{AttachmentGroup, AttachmentKind, BackendMeta, Body, ContactParams, CrossLink, Kind, PinGroup};
    use std::env;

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

        fn available(&self) -> Result<(), String> {
            self.available.then_some(()).ok_or_else(|| "it is a mock".into())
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
        if !gpu_available() {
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
            bending_scale: vec![],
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
            max_bisections: 0,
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
        if !gpu_available() {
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
            bending_scale: vec![],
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
            max_bisections: 0,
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
            bending_scale: vec![],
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
        if !gpu_available() {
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
            max_bisections: 0,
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
    fn live_separated_barycentric_point_triangle_tracks_the_moving_target() {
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
            max_bisections: 0,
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
            assert!(problem.required_capabilities().arbitrary_barycentric_attachments);
            let reference = solve(&problem, &cfg, Some("stark")).expect("Stark equilibrium");
            let auto_reply = solve(&problem, &cfg, None).expect("auto equilibrium");
            assert!(auto_reply.converged && reference.converged);
            assert_eq!(auto_reply.backend.name, if gpu_available() { "uipc" } else { "stark" });
            // Only the attached point is determined. The triangle can freely rotate about it.
            for k in 0..3 {
                assert!((auto_reply.positions[1][0][k] - reference.positions[1][0][k]).abs() < 1e-4);
            }
            let z = auto_reply.positions[1][0][2];
            assert!(
                (z - 0.02).abs() < 2e-4,
                "{label}: attached vertex must follow moving target triangle to z=0.02, got {z}"
            );
        }
    }

    fn tet_shape_and_volume(pts: &[[f64; 3]], tet: [u32; 4]) -> ([f64; 9], f64) {
        let p0 = pts[tet[0] as usize];
        let e1 = [
            pts[tet[1] as usize][0] - p0[0],
            pts[tet[1] as usize][1] - p0[1],
            pts[tet[1] as usize][2] - p0[2],
        ];
        let e2 = [
            pts[tet[2] as usize][0] - p0[0],
            pts[tet[2] as usize][1] - p0[1],
            pts[tet[2] as usize][2] - p0[2],
        ];
        let e3 = [
            pts[tet[3] as usize][0] - p0[0],
            pts[tet[3] as usize][1] - p0[1],
            pts[tet[3] as usize][2] - p0[2],
        ];
        // Column matrix Dm = [e1 e2 e3].
        let c00 = e2[1].mul_add(e3[2], -(e2[2] * e3[1]));
        let c01 = e2[2].mul_add(e3[0], -(e2[0] * e3[2]));
        let c02 = e2[0].mul_add(e3[1], -(e2[1] * e3[0]));
        let det = e1[2].mul_add(c02, e1[1].mul_add(c01, e1[0] * c00));
        assert!(det > 0.0, "expected positive tet volume, got det={det}");
        let inv = 1.0 / det;
        let shape = [
            c00 * inv,
            c01 * inv,
            c02 * inv,
            e3[1].mul_add(e1[2], -(e3[2] * e1[1])) * inv,
            e3[2].mul_add(e1[0], -(e3[0] * e1[2])) * inv,
            e3[0].mul_add(e1[1], -(e3[1] * e1[0])) * inv,
            e1[1].mul_add(e2[2], -(e1[2] * e2[1])) * inv,
            e1[2].mul_add(e2[0], -(e1[0] * e2[2])) * inv,
            e1[0].mul_add(e2[1], -(e1[1] * e2[0])) * inv,
        ];
        (shape, det / 6.0)
    }

    fn signed_tet_volume(pts: &[[f64; 3]], tet: [u32; 4]) -> f64 {
        let p0 = pts[tet[0] as usize];
        let e1 = [
            pts[tet[1] as usize][0] - p0[0],
            pts[tet[1] as usize][1] - p0[1],
            pts[tet[1] as usize][2] - p0[2],
        ];
        let e2 = [
            pts[tet[2] as usize][0] - p0[0],
            pts[tet[2] as usize][1] - p0[1],
            pts[tet[2] as usize][2] - p0[2],
        ];
        let e3 = [
            pts[tet[3] as usize][0] - p0[0],
            pts[tet[3] as usize][1] - p0[1],
            pts[tet[3] as usize][2] - p0[2],
        ];
        let cx = e2[1].mul_add(e3[2], -(e2[2] * e3[1]));
        let cy = e2[2].mul_add(e3[0], -(e2[0] * e3[2]));
        let cz = e2[0].mul_add(e3[1], -(e2[1] * e3[0]));
        e1[2].mul_add(cz, e1[1].mul_add(cy, e1[0] * cx)) / 6.0
    }

    fn hex_tets(pts: &[[f64; 3]], nx: usize, ny: usize, nz: usize) -> Vec<[u32; 4]> {
        let idx =
            |gx: usize, gy: usize, gz: usize| -> u32 { u32::try_from((gz * ny + gy) * nx + gx).expect("small grid") };
        let mut tets = Vec::new();
        for gz in 0..(nz - 1) {
            for gy in 0..(ny - 1) {
                for gx in 0..(nx - 1) {
                    let v000 = idx(gx, gy, gz);
                    let v100 = idx(gx + 1, gy, gz);
                    let v010 = idx(gx, gy + 1, gz);
                    let v110 = idx(gx + 1, gy + 1, gz);
                    let v001 = idx(gx, gy, gz + 1);
                    let v101 = idx(gx + 1, gy, gz + 1);
                    let v011 = idx(gx, gy + 1, gz + 1);
                    let v111 = idx(gx + 1, gy + 1, gz + 1);
                    let raw = if (gx + gy + gz).is_multiple_of(2) {
                        [
                            [v000, v100, v110, v101],
                            [v000, v110, v010, v011],
                            [v000, v011, v001, v101],
                            [v110, v111, v011, v101],
                            [v000, v110, v011, v101],
                        ]
                    } else {
                        [
                            [v100, v110, v010, v111],
                            [v000, v100, v010, v001],
                            [v100, v101, v001, v111],
                            [v010, v011, v111, v001],
                            [v100, v010, v111, v001],
                        ]
                    };
                    for mut t in raw {
                        if signed_tet_volume(pts, t) < 0.0 {
                            t.swap(2, 3);
                        }
                        tets.push(t);
                    }
                }
            }
        }
        tets
    }

    fn tet_boundary_triangles(tets: &[[u32; 4]]) -> Vec<[u32; 3]> {
        let mut face_counts: std::collections::HashMap<[u32; 3], (usize, [u32; 3])> = std::collections::HashMap::new();
        for &[a, b, c, d] in tets {
            for tri in [[a, c, b], [a, b, d], [a, d, c], [b, c, d]] {
                let mut key = tri;
                key.sort_unstable();
                let entry = face_counts.entry(key).or_insert((0, tri));
                entry.0 += 1;
            }
        }
        face_counts
            .into_values()
            .filter_map(|(cnt, tri)| (cnt == 1).then_some(tri))
            .collect()
    }

    fn build_hex_lobe(xs: &[f64], ys: &[f64], zs: &[f64], solid_moduli: [f64; 2]) -> Body {
        let (nx, ny, nz) = (xs.len(), ys.len(), zs.len());
        let mut pts = Vec::with_capacity(nx * ny * nz);
        for &z in zs {
            for &y in ys {
                for &x in xs {
                    pts.push([x, y, z]);
                }
            }
        }
        let tets = hex_tets(&pts, nx, ny, nz);
        let (shape, volume): (Vec<_>, Vec<_>) = tets.iter().map(|&t| tet_shape_and_volume(&pts, t)).unzip();
        let triangles = tet_boundary_triangles(&tets);
        let back_pins: Vec<u32> = (0..ny)
            .flat_map(|gy| (0..nx).map(move |gx| u32::try_from(gy * nx + gx).expect("small grid")))
            .collect();
        let n_pts = u32::try_from(pts.len()).expect("small");
        Body {
            kind: Kind::Soft,
            rest: pts.clone(),
            start: pts.clone(),
            target: pts,
            triangles,
            contact_triangles: vec![],
            surface_points: n_pts,
            thickness_m: 0.001,
            volume_density: 1000.0,
            surface_density: 0.0,
            solid_moduli,
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
            tets,
            shape,
            volume,
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![PinGroup {
                points: back_pins,
                targets: vec![],
                stiffness_n_m: 1e6,
                tolerance_m: 1e-6,
            }],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        }
    }

    fn shifted_tet_body(dx: f64, solid_moduli: [f64; 2], loads: Vec<(u32, [f64; 3])>) -> Body {
        let rest = vec![[dx, 0.0, 0.0], [dx + 0.1, 0.0, 0.0], [dx, 0.1, 0.0], [dx, 0.0, 0.1]];
        Body {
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
            solid_moduli,
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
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
            loads,
        }
    }

    fn test_continuation_config(continuation_steps: u32) -> Config {
        Config {
            threads: 1,
            attempts: 10,
            halvings: 15,
            timeout_s: 60.0,
            drain_s: 2.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps,
            max_bisections: 0,
        }
    }

    fn loaded_shell_body() -> Body {
        let s_rest = vec![[0.0, 0.1, 0.0], [0.1, 0.1, 0.0], [0.0, 0.0, 0.0], [0.1, 0.0, 0.0]];
        Body {
            kind: Kind::Soft,
            rest: s_rest.clone(),
            start: s_rest.clone(),
            target: s_rest,
            triangles: vec![[0, 2, 1], [1, 2, 3]],
            contact_triangles: vec![],
            surface_points: 4,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.5,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [20.0, 40.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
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
            loads: vec![(2, [0.0, -0.3, 0.0]), (3, [0.0, -0.3, 0.0])],
        }
    }

    fn gpu_available() -> bool {
        let available = kata_uipc::Uipc.available().is_ok();
        assert!(available || env::var_os("KATA_REQUIRE_UIPC").is_none(), "CUDA required");
        available
    }

    fn fixture(bodies: Vec<Body>) -> Problem {
        Problem {
            tolerance_n: 1e-5,
            iterations: 120,
            gravity: [0.; 3],
            contact: ContactParams::default(),
            bodies,
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        }
    }

    fn compare(problem: &Problem, config: &Config, tolerance_m: f64) -> Reply {
        let reference = solve(problem, config, Some("stark")).expect("Stark equilibrium");
        let gpu = solve(problem, config, Some("uipc")).expect("CUDA equilibrium");
        assert!(
            reference.converged && gpu.converged,
            "Stark {reference:?} vs CUDA {gpu:?}"
        );
        let error = reference
            .positions
            .iter()
            .flatten()
            .zip(gpu.positions.iter().flatten())
            .map(|(x, y)| (0..3).map(|k| (x[k] - y[k]).powi(2)).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        eprintln!(
            "max position error {error:.6e} m, CUDA residual {:.6e} N, {} frames",
            gpu.residual_n, gpu.newton_steps
        );
        assert!(error < tolerance_m, "Stark {reference:?} vs CUDA {gpu:?}");
        gpu
    }

    #[test]
    fn contact_primitive_masks_route_to_stark_before_cuda_probe() {
        for (triangle, edge) in [(true, false), (false, true), (false, false)] {
            let mut problem = fixture(vec![loaded_shell_body()]);
            problem.contact.triangle_point_enabled = triangle;
            problem.contact.edge_edge_enabled = edge;
            let required = problem.required_capabilities();
            assert_eq!(select(BACKENDS, &required, None).expect("Stark").name(), "stark");
            assert!(matches!(
                select(BACKENDS, &required, Some("uipc")),
                Err(Error::Invalid(message)) if message.contains("contact_primitive_filter")
            ));
        }
    }

    #[test]
    fn live_uipc_segment_rest_lengths_and_elastic_compliance() {
        if !gpu_available() {
            return;
        }
        let rest = vec![[0.; 3], [0.1, 0., 0.], [0.2, 0., 0.]];
        let mut cord = attachment_shell(Kind::Soft, rest.clone(), rest, false);
        cord.triangles.clear();
        cord.surface_density = 0.;
        cord.membrane_moduli = [0.; 2];
        cord.segments = vec![
            kata_physics::Segment {
                a: 0,
                b: 1,
                rest_m: 0.09,
                stiffness_n_m: 100.,
                tension_only: false,
            },
            kata_physics::Segment {
                a: 1,
                b: 2,
                rest_m: 0.1,
                stiffness_n_m: 200.,
                tension_only: false,
            },
        ];
        cord.pin_groups.push(PinGroup {
            points: vec![0],
            targets: vec![],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-6,
        });
        cord.loads = vec![(2, [0.2, 0., 0.])];
        let mut problem = fixture(vec![cord]);
        problem.gravity = [0., -9.81, 0.];
        let reply = compare(&problem, &test_continuation_config(1), 1e-5);
        assert!((reply.positions[0][2][0] - 0.193).abs() < 1e-5);
    }

    #[test]
    fn live_uipc_signed_spatial_bending() {
        if !gpu_available() {
            return;
        }
        let mut shell = loaded_shell_body();
        shell.pin_groups[0].points.push(2);
        shell.bending_nm = 0.001;
        shell.loads = vec![(3, [0., 0., -0.01])];
        shell.rest[3][2] = 0.01;
        shell.target.clone_from(&shell.rest);
        shell.start[3][2] = -0.01;
        let mut problem = fixture(vec![shell]);
        let mut previous = -1.;
        for scale in [1., 5.] {
            problem.bodies[0].bending_scale = vec![0., 0., 2. * scale, 0.];
            let reply = compare(&problem, &test_continuation_config(1), 1e-4);
            let z = reply.positions[0][3][2];
            assert!(z > previous && z > 0.0);
            previous = z;
        }
    }

    #[test]
    fn live_uipc_composite_surface_mass_and_membrane() {
        if !gpu_available() {
            return;
        }
        let mut tet = shifted_tet_body(0., [2000., 6000.], vec![(3, [0., -0.1, 0.])]);
        tet.surface_density = 0.3;
        tet.membrane_moduli = [50., 100.];
        let mut problem = fixture(vec![tet]);
        problem.gravity = [0., -9.81, 0.];
        let reply = compare(&problem, &test_continuation_config(1), 3e-4);
        let y = reply.positions[0][3][1];
        assert!(y < -1e-3);
        problem.bodies[0].membrane_moduli = [0.; 2];
        let no_membrane = compare(&problem, &test_continuation_config(1), 3e-4);
        assert!(no_membrane.positions[0][3][1] < y - 1e-3);
    }

    #[test]
    fn live_uipc_massless_quasistatic_motion() {
        if !gpu_available() {
            return;
        }
        let mut tet = shifted_tet_body(0., [2000., 6000.], vec![(3, [0., -0.1, 0.])]);
        tet.volume_density = 0.;
        tet.pin_groups[0].targets = tet.start[..3].iter().map(|&[x, y, z]| [-y, x, z]).collect();
        let mut problem = fixture(vec![tet]);
        problem.gravity = [0., -9.81, 0.];
        let mut config = test_continuation_config(4);
        config.max_bisections = 2;
        let reply = compare(&problem, &config, 1e-4);
        assert!(reply.positions[0][3][1] < -0.002);
        assert!(reply.newton_steps >= 4);
        assert!((reply.target_fraction - 1.).abs() < f64::EPSILON);
    }

    #[test]
    fn live_uipc_barycentric_soft_attachment_with_gap() {
        if !gpu_available() {
            return;
        }
        let a = shifted_tet_body(0., [2000., 6000.], vec![]);
        let b = shifted_tet_body(0.01, [2000., 6000.], vec![]);
        let mut problem = fixture(vec![a, b]);
        problem.attachments.push(AttachmentGroup {
            body_a: 0,
            body_b: 1,
            kind: AttachmentKind::PointEdge,
            points_a: vec![3],
            targets_b: vec![0, 3],
            bary_b: vec![0.2, 0.8],
            stiffness_n_m: 5.,
            tolerance_m: 0.,
        });
        let reply = compare(&problem, &test_continuation_config(1), 2e-4);
        assert!(reply.positions[0][3][0] > 0.001);
        assert!(reply.positions[1][3][0] < 0.0095);
    }

    #[test]
    fn live_uipc_non_topological_self_attachment_and_pinned_source() {
        if !gpu_available() {
            return;
        }
        let shell = loaded_shell_body();
        let mut problem = fixture(vec![shell]);
        problem.bodies[0].loads.clear();
        problem.bodies[0].guide_n_m = 50.;
        problem.attachments.push(AttachmentGroup {
            body_a: 0,
            body_b: 0,
            kind: AttachmentKind::PointEdge,
            points_a: vec![2],
            targets_b: vec![0, 3],
            bary_b: vec![0.4, 0.6],
            stiffness_n_m: 1.,
            tolerance_m: 0.,
        });
        let reply = compare(&problem, &test_continuation_config(1), 1e-4);
        assert!(reply.positions[0][2][0] > 1e-4);
        let anchor = vec![[0.08, 0.05, 0.01], [0.1, 0.05, 0.01], [0.08, 0.07, 0.01]];
        problem
            .bodies
            .push(attachment_shell(Kind::Pinned, anchor.clone(), anchor, true));
        problem.attachments[0].body_a = 1;
        let reply = compare(&problem, &test_continuation_config(1), 1e-4);
        assert!(reply.positions[0][3][2] > 1e-5);
    }

    #[test]
    fn live_uipc_and_stark_agree_on_nodal_loads_tet_and_shell() {
        if !gpu_available() {
            return;
        }
        let cfg = test_continuation_config(4);
        let tet_prob = Problem {
            tolerance_n: 1e-4,
            iterations: 140,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![shifted_tet_body(
                0.0,
                [1000.0, 3000.0],
                vec![(3, [0.15, -0.075, -0.25])],
            )],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        let u_tet = select(BACKENDS, &tet_prob.required_capabilities(), Some("auto"))
            .expect("auto selects uipc")
            .solve(&tet_prob, &cfg)
            .expect("uipc tet load");
        assert_eq!(u_tet.backend.name, "uipc");
        assert!(u_tet.converged, "uipc tet load did not converge");
        let s_tet = select(BACKENDS, &tet_prob.required_capabilities(), Some("stark"))
            .expect("stark")
            .solve(&tet_prob, &cfg)
            .expect("stark tet load");
        for k in 0..3 {
            assert!(
                (u_tet.positions[0][3][k] - s_tet.positions[0][3][k]).abs() < 4e-4,
                "tet load axis {k} mismatch: uipc={:?} stark={:?}",
                u_tet.positions[0][3],
                s_tet.positions[0][3]
            );
        }

        let shell_prob = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![loaded_shell_body()],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        let u_sh = select(BACKENDS, &shell_prob.required_capabilities(), Some("auto"))
            .expect("auto selects uipc")
            .solve(&shell_prob, &cfg)
            .expect("uipc shell load");
        assert_eq!(u_sh.backend.name, "uipc");
        assert!(u_sh.converged, "uipc shell load did not converge");
        let s_sh = select(BACKENDS, &shell_prob.required_capabilities(), Some("stark"))
            .expect("stark")
            .solve(&shell_prob, &cfg)
            .expect("stark shell load");
        for &idx in &[2usize, 3usize] {
            for k in 0..3 {
                assert!(
                    (u_sh.positions[0][idx][k] - s_sh.positions[0][idx][k]).abs() < 1e-3,
                    "shell load v{idx} axis {k} mismatch: uipc={:?} stark={:?}",
                    u_sh.positions[0][idx],
                    s_sh.positions[0][idx]
                );
            }
        }
    }

    #[test]
    fn live_uipc_and_stark_agree_on_cross_links_soft_soft_and_soft_pinned() {
        if !gpu_available() {
            return;
        }
        let cfg = test_continuation_config(4);
        let anchor_start = vec![[0.08, 0.0, 0.22], [0.18, 0.0, 0.22], [0.08, 0.1, 0.22]];
        let anchor_target = vec![[0.08, 0.0, 0.25], [0.18, 0.0, 0.25], [0.08, 0.1, 0.25]];
        let anchor = attachment_shell(Kind::Pinned, anchor_start, anchor_target, true);
        let problem = Problem {
            tolerance_n: 1e-4,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![
                shifted_tet_body(0.0, [5000.0, 15000.0], vec![]),
                shifted_tet_body(0.16, [5000.0, 15000.0], vec![]),
                anchor,
            ],
            attachments: vec![],
            links: vec![
                CrossLink {
                    body_a: 0,
                    node_a: 3,
                    body_b: 1,
                    node_b: 3,
                    rest_m: 0.10,
                    stiffness_n_m: 120.0,
                    tension_only: false,
                },
                CrossLink {
                    body_a: 0,
                    node_a: 3,
                    body_b: 2,
                    node_b: 0,
                    rest_m: 0.08,
                    stiffness_n_m: 80.0,
                    tension_only: false,
                },
                CrossLink {
                    body_a: 2,
                    node_a: 1,
                    body_b: 1,
                    node_b: 3,
                    rest_m: 0.12,
                    stiffness_n_m: 150.0,
                    tension_only: false,
                },
            ],
            pair_friction: vec![],
            pairs: vec![],
        };
        let u_reply = select(BACKENDS, &problem.required_capabilities(), Some("auto"))
            .expect("auto selects uipc for two-sided cross_links")
            .solve(&problem, &cfg)
            .expect("uipc cross_links");
        assert_eq!(u_reply.backend.name, "uipc");
        assert!(u_reply.converged, "uipc cross_links did not converge");
        let s_reply = select(BACKENDS, &problem.required_capabilities(), Some("stark"))
            .expect("stark")
            .solve(&problem, &cfg)
            .expect("stark cross_links");

        for b_idx in [0usize, 1usize] {
            // A free tip travels up to 40% of the tet height. SNK and isochoric
            // Neo-Hookean match at small strain but differ at this extension.
            for i in 0..3 {
                for k in 0..3 {
                    assert!(
                        (u_reply.positions[b_idx][i][k] - problem.bodies[b_idx].start[i][k]).abs()
                            < cfg.pin_tolerance_m
                    );
                }
            }
            for k in 0..3 {
                assert!(
                    (u_reply.positions[b_idx][3][k] - s_reply.positions[b_idx][3][k]).abs() < 2e-3,
                    "cross_link body {b_idx} axis {k} mismatch: uipc={:?} stark={:?}",
                    u_reply.positions[b_idx][3],
                    s_reply.positions[b_idx][3]
                );
            }
        }
        assert!(u_reply.positions[0][3][0] > 0.005);
        assert!(u_reply.positions[1][3][0] < 0.155);
        assert!(u_reply.positions[0][3][2] > 0.105);
    }

    fn mirror_lobe_x(src: &Body) -> Body {
        let mirror_pts = |v: &[[f64; 3]]| -> Vec<[f64; 3]> { v.iter().map(|&[x, y, z]| [-x, y, z]).collect() };
        let rest = mirror_pts(&src.rest);
        let start = mirror_pts(&src.start);
        let target = mirror_pts(&src.target);
        let triangles = src.triangles.iter().map(|&[a, b, c]| [a, c, b]).collect();
        let tets: Vec<[u32; 4]> = src.tets.iter().map(|&[a, b, c, d]| [a, b, d, c]).collect();
        let (shape, volume): (Vec<_>, Vec<_>) = tets.iter().map(|&t| tet_shape_and_volume(&rest, t)).unzip();
        Body {
            rest,
            start,
            target,
            triangles,
            tets,
            shape,
            volume,
            loads: src.loads.iter().map(|&(i, [fx, fy, fz])| (i, [-fx, fy, fz])).collect(),
            ..src.clone()
        }
    }

    fn build_dual_lobe_shell(ys: &[f64]) -> (Body, Vec<u32>) {
        let sh_profile: [(f64, f64); 9] = [
            (-0.088, 0.050),
            (-0.050, 0.053),
            (-0.012, 0.053),
            (-0.009, 0.036),
            (0.000, 0.022),
            (0.009, 0.036),
            (0.012, 0.053),
            (0.050, 0.053),
            (0.088, 0.050),
        ];
        let mut sh_pts = Vec::with_capacity(27);
        for &y in ys {
            for &(x, z) in &sh_profile {
                sh_pts.push([x, y, z]);
            }
        }
        let sh_idx = |col: usize, row: usize| -> u32 { u32::try_from(row * 9 + col).expect("grid") };
        let mut sh_tris = Vec::with_capacity(32);
        let mut sh_contact_tris = Vec::new();
        for row in 0..2 {
            for col in 0..8 {
                let a = sh_idx(col, row);
                let b = sh_idx(col + 1, row);
                let c = sh_idx(col + 1, row + 1);
                let d = sh_idx(col, row + 1);
                let (t0, t1) = if col < 4 {
                    ([a, b, c], [a, c, d])
                } else {
                    ([a, b, d], [b, c, d])
                };
                sh_tris.push(t0);
                sh_tris.push(t1);
                if (1..7).contains(&col) {
                    sh_contact_tris.push(t0);
                    sh_contact_tris.push(t1);
                }
            }
        }
        let midline_pins: Vec<u32> = (0..3).map(|row| sh_idx(4, row)).collect();
        let shell = Body {
            kind: Kind::Soft,
            rest: sh_pts.clone(),
            start: sh_pts.clone(),
            target: sh_pts,
            triangles: sh_tris,
            contact_triangles: sh_contact_tris,
            surface_points: 27,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.25,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [10.0, 20.0],
            tri_rest: vec![],
            bending_nm: 1e-4,
            bending_scale: vec![],
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![PinGroup {
                points: midline_pins.clone(),
                targets: vec![],
                stiffness_n_m: 1e6,
                tolerance_m: 1e-6,
            }],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        (shell, midline_pins)
    }

    fn build_dual_lobe_problem() -> (Problem, Vec<u32>) {
        let ys = [-0.03, 0.0, 0.03];
        let zs = [0.0, 0.05];
        let mut left_lobe = build_hex_lobe(&[-0.085, -0.050, -0.015], &ys, &zs, [1200.0, 9600.0]);
        let lobe_idx =
            |gx: usize, gy: usize, gz: usize| -> u32 { u32::try_from((gz * 3 + gy) * 3 + gx).expect("grid") };
        let left_fx = [0.50, 0.25, 0.0];
        for gy in 0..3 {
            for (gx, &fx) in left_fx.iter().enumerate() {
                left_lobe.loads.push((lobe_idx(gx, gy, 1), [fx, 0.0, 0.0]));
            }
        }
        let right_lobe = mirror_lobe_x(&left_lobe);
        let (shell, midline_pins) = build_dual_lobe_shell(&ys);
        let sh_idx = |col: usize, row: usize| -> u32 { u32::try_from(row * 9 + col).expect("grid") };
        let mut links = Vec::new();
        for row in 0..3 {
            for (col, lobe_body, l_ix, stiffness_n_m) in [
                (0usize, 0u32, 0usize, 300.0),
                (1, 0, 1, 500.0),
                (2, 0, 2, 600.0),
                (6, 1, 2, 600.0),
                (7, 1, 1, 500.0),
                (8, 1, 0, 300.0),
            ] {
                links.push(CrossLink {
                    body_a: 2,
                    node_a: sh_idx(col, row),
                    body_b: lobe_body,
                    node_b: lobe_idx(l_ix, row, 1),
                    rest_m: 0.003,
                    stiffness_n_m,
                    tension_only: false,
                });
            }
        }
        let problem = Problem {
            tolerance_n: 1e-3,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![left_lobe, right_lobe, shell],
            attachments: vec![],
            links,
            pair_friction: vec![0.1, 0.1, 0.1, 0.1],
            pairs: vec![[2, 2], [0, 1], [0, 2], [1, 2]],
        };
        (problem, midline_pins)
    }

    #[test]
    fn coupled_dual_lobe_membrane_self_contact_forms_valley() {
        if !gpu_available() {
            return;
        }
        let (problem, midline_pins) = build_dual_lobe_problem();
        let cfg = test_continuation_config(8);
        let reply = select(BACKENDS, &problem.required_capabilities(), Some("auto"))
            .expect("auto routes coupled dual-lobe problem to uipc")
            .solve(&problem, &cfg)
            .expect("coupled dual-lobe membrane solve");
        assert_eq!(reply.backend.name, "uipc");
        assert!(
            reply.converged,
            "coupled dual-lobe solve did not converge: residual={} steps={}",
            reply.residual_n, reply.newton_steps
        );

        for lobe_i in [0usize, 1usize] {
            let inv = problem.bodies[lobe_i]
                .tets
                .iter()
                .filter(|&&t| signed_tet_volume(&reply.positions[lobe_i], t) <= 0.0)
                .count();
            assert_eq!(inv, 0, "lobe {lobe_i} had {inv} inverted tets");
        }

        let sh_out = &reply.positions[2];
        for &p in &midline_pins {
            let pos = sh_out[p as usize];
            assert!(
                pos[0].abs() < 5e-5 && (pos[2] - 0.022).abs() < 5e-5,
                "midline pin {p} drifted: {pos:?}"
            );
        }

        let sh_idx = |col: usize, row: usize| -> usize { row * 9 + col };
        let mut final_shoulder_gap = f64::INFINITY;
        let mut final_wall_gap = f64::INFINITY;
        for row in 0..3 {
            let left_shoulder = sh_out[sh_idx(2, row)];
            let right_shoulder = sh_out[sh_idx(6, row)];
            let left_wall_x = sh_out[sh_idx(3, row)][0];
            let right_wall_x = sh_out[sh_idx(5, row)][0];
            let sh_dist = (0..3)
                .map(|k| (right_shoulder[k] - left_shoulder[k]).powi(2))
                .sum::<f64>()
                .sqrt();
            assert!(
                left_wall_x < 0.0 && right_wall_x > 0.0 && right_wall_x - left_wall_x > 5e-4,
                "row {row} medial walls crossed or penetrated IPC barrier: wall=({left_wall_x}, {right_wall_x})"
            );
            assert!(
                right_shoulder[0] > left_shoulder[0] && sh_dist > 2e-4,
                "row {row} medial shoulders crossed or penetrated IPC barrier: left={left_shoulder:?} right={right_shoulder:?}"
            );
            final_shoulder_gap = final_shoulder_gap.min(right_shoulder[0] - left_shoulder[0]);
            final_wall_gap = final_wall_gap.min(right_wall_x - left_wall_x);
        }
        assert!(
            final_shoulder_gap < 0.35 * 0.024 && final_wall_gap < 0.6 * 0.018,
            "medial valley did not narrow enough: shoulder {final_shoulder_gap:.4}, wall {final_wall_gap:.4}"
        );

        let rest_depth = 0.053 - 0.022;
        let z_mid = sh_out[sh_idx(4, 1)][2];
        let z_left_peak = (0..4)
            .map(|c| sh_out[sh_idx(c, 1)][2])
            .fold(f64::NEG_INFINITY, f64::max);
        let z_right_peak = (5..9)
            .map(|c| sh_out[sh_idx(c, 1)][2])
            .fold(f64::NEG_INFINITY, f64::max);
        let final_depth = f64::midpoint(z_left_peak, z_right_peak) - z_mid;
        assert!(
            final_depth > rest_depth + 0.0025,
            "expected deeper valley than rest ({rest_depth:.4} m), got {final_depth:.4} m"
        );
    }
}
