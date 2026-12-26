//! Single-adapter CUDA physics backend powered by `pyuipc` (`libuipc`) in a persistent worker process.
mod worker;

use kata_physics::{BackendMeta, Capabilities, Config, Error, Problem, Reply, Solver};

/// Pinned `pyuipc` wheel version targeted by this adapter.
pub const VERSION: &str = "1.0.1";

/// CUDA `libuipc` solver backend implementing the solver-neutral [`Solver`] contract.
#[derive(Clone, Copy, Debug, Default)]
pub struct Uipc;

impl Solver for Uipc {
    fn name(&self) -> &'static str {
        "uipc"
    }

    fn meta(&self) -> BackendMeta {
        BackendMeta {
            name: self.name(),
            version: VERSION,
        }
    }

    fn available(&self) -> bool {
        worker::probe_available()
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            composite_body: false,
            active_prestrain: false,
            explicit_tri_rest: false,
            explicit_rest_angle: false,
            spatial_bending: false,
            tension_only: false,
            pair_contact_matrix: true,
            quasistatic: false,
            attachments: true,
            arbitrary_barycentric_attachments: false,
            cross_links: true,
            segments: false,
            nodal_loads: true,
            soft_pins: true,
            contact_subsets: true,
            contact_primitive_filter: false,
        }
    }

    fn solve(&self, problem: &Problem, config: &Config) -> Result<Reply, Error> {
        problem.validate()?;
        config.validate()?;
        let required = problem.required_capabilities();
        let missing = self.capabilities().missing(&required);
        if !missing.is_empty() {
            return Err(Error::Invalid(format!(
                "uipc backend does not support required capabilities: {}",
                missing.join(", ")
            )));
        }
        if !self.available() {
            return Err(Error::Unavailable(
                "uipc CUDA backend is not available (install optional pixi 'cuda' env with pyuipc==1.0.1 on a CUDA GPU)"
                    .into(),
            ));
        }
        worker::solve_persistent(problem, config, self.meta())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_physics::{Body, ContactParams, Kind, PinGroup};

    fn sample_config() -> Config {
        Config {
            threads: 1,
            attempts: 5,
            halvings: 5,
            timeout_s: 30.0,
            drain_s: 1.0,
            pin_stiffness_n_m: 1e6,
            pin_tolerance_m: 1e-6,
            step_reach_m: 0.01,
            continuation_steps: 1,
            max_bisections: 0,
        }
    }

    fn sample_tet_problem() -> Problem {
        let rest = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        // Inverse of [0.1 I] is [10 I].
        let shape = [10.0, 0.0, 0.0, 0.0, 10.0, 0.0, 0.0, 0.0, 10.0];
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
            solid_moduli: [1000.0, 3000.0],
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
            tets: vec![[0, 1, 2, 3]],
            shape: vec![shape],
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
        Problem {
            tolerance_n: 1e-3,
            iterations: 40,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![body],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        }
    }

    #[test]
    fn capabilities_are_honest_and_reject_unsupported_problems() {
        let caps = Uipc.capabilities();
        assert!(caps.pair_contact_matrix);
        assert!(caps.soft_pins);
        assert!(caps.attachments);
        assert!(caps.cross_links);
        assert!(caps.nodal_loads);
        assert!(caps.contact_subsets);
        assert!(!caps.contact_primitive_filter);
        assert!(!caps.arbitrary_barycentric_attachments);
        assert!(!caps.composite_body);
        assert!(!caps.active_prestrain);
        assert!(!caps.explicit_tri_rest);
        assert!(!caps.explicit_rest_angle);
        assert!(!caps.tension_only);
        assert!(!caps.quasistatic);
        assert!(!caps.segments);

        let mut problem = sample_tet_problem();
        assert!(caps.satisfies(&problem.required_capabilities()));

        // Disabling primitive contact channels requires contact_primitive_filter and must be rejected.
        let mut filtered = problem.clone();
        filtered.contact.edge_edge_enabled = false;
        let filter_err = Uipc
            .solve(&filtered, &sample_config())
            .expect_err("must reject contact_primitive_filter");
        assert!(
            matches!(filter_err, Error::Invalid(ref m) if m.contains("contact_primitive_filter")),
            "unexpected error: {filter_err:?}"
        );

        // Tension-only cross-link still requires tension_only and must be rejected.
        let mut unilateral = problem.clone();
        unilateral.links.push(kata_physics::CrossLink {
            body_a: 0,
            node_a: 0,
            body_b: 0,
            node_b: 3,
            rest_m: 0.08,
            stiffness_n_m: 100.0,
            tension_only: true,
        });
        let uni_err = Uipc
            .solve(&unilateral, &sample_config())
            .expect_err("must reject tension_only link");
        assert!(
            matches!(uni_err, Error::Invalid(ref m) if m.contains("tension_only")),
            "unexpected error: {uni_err:?}"
        );

        // Active prestrain must be refused with Error::Invalid naming the capability.
        problem.bodies[0].shape[0] = [12.0, 0.0, 0.0, 0.0, 9.0, 0.0, 0.0, 0.0, 9.0];
        let err = Uipc
            .solve(&problem, &sample_config())
            .expect_err("must reject prestrain");
        assert!(
            matches!(err, Error::Invalid(ref m) if m.contains("active_prestrain")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn protocol_frame_serialization_and_reply_decoding_validate_payloads() {
        let problem = sample_tet_problem();
        let cfg = sample_config();
        let frame = worker::encode_frame(&problem, &cfg).expect("frame encodes");
        let body_len = u32::from_le_bytes([frame[0], frame[1], frame[2], frame[3]]) as usize;
        assert_eq!(body_len, frame.len() - 4);
        let parsed: serde_json::Value = serde_json::from_slice(&frame[4..]).expect("valid JSON");
        assert_eq!(parsed["problem"]["bodies"][0]["kind"], "Soft");

        let ok_reply = br#"{"ok":true,"reply":{"converged":true,"newton_steps":5,"retries":0,"residual_n":1e-5,"seconds":0.1,"positions":[[[0,0,0],[0.1,0,0],[0,0.1,0],[0,0,0.09]]]}}"#;
        let decoded = worker::decode_response(ok_reply, &problem, Uipc.meta()).expect("reply decodes");
        assert_eq!(decoded.backend.name, "uipc");
        assert!(decoded.converged);
        assert_eq!(decoded.positions[0][3], [0.0, 0.0, 0.09]);

        let err_reply = br#"{"ok":false,"error":"sanity check failed"}"#;
        let err = worker::decode_response(err_reply, &problem, Uipc.meta()).expect_err("error reply");
        assert!(matches!(err, Error::Failed(ref m) if m.contains("sanity check failed")));

        let bad_count = br#"{"ok":true,"reply":{"converged":true,"newton_steps":1,"retries":0,"residual_n":0.0,"seconds":0.1,"positions":[[[0,0,0]]]}}"#;
        assert!(matches!(
            worker::decode_response(bad_count, &problem, Uipc.meta()),
            Err(Error::Failed(_))
        ));
    }

    #[test]
    fn missing_python_probe_cleanly_reports_unavailable() {
        assert!(!worker::run_probe(std::path::Path::new(
            "/nonexistent/kata-uipc-python"
        )));
    }

    #[test]
    fn live_cuda_solve_and_persistent_worker_reuse() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        let problem = sample_tet_problem();
        let cfg = sample_config();
        let first = Uipc.solve(&problem, &cfg).expect("first CUDA solve");
        assert_eq!(first.backend.name, "uipc");
        assert_eq!(first.positions.len(), 1);
        assert_eq!(first.positions[0].len(), 4);
        // Free vertex 3 must sag downward under -Y gravity while pinned base stays fixed.
        assert!(
            first.positions[0][3][1] < -1e-4,
            "expected downward sag: {:?}",
            first.positions[0][3]
        );
        assert!((first.positions[0][0][1]).abs() < 1e-9);

        // Second solve reuses the persistent worker and matches the first deterministically.
        let second = Uipc.solve(&problem, &cfg).expect("second CUDA solve");
        for (a, b) in first.positions[0].iter().zip(&second.positions[0]) {
            for k in 0..3 {
                assert!((a[k] - b[k]).abs() < 1e-7, "nondeterministic replay: {a:?} vs {b:?}");
            }
        }
    }

    #[test]
    fn live_cuda_shell_drape_over_pinned_collider_contact() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Pinned horizontal floor at y = 0 and a soft cloth square starting at y = 0.02 falling onto it.
        let floor_pts = vec![[-0.2, 0.0, -0.2], [0.2, 0.0, -0.2], [0.2, 0.0, 0.2], [-0.2, 0.0, 0.2]];
        let floor = Body {
            kind: Kind::Pinned,
            rest: floor_pts.clone(),
            start: floor_pts.clone(),
            target: floor_pts,
            triangles: vec![[0, 2, 1], [0, 3, 2]],
            contact_triangles: vec![],
            surface_points: 4,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.0,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![PinGroup {
                points: vec![0, 1, 2, 3],
                targets: vec![],
                stiffness_n_m: 1e8,
                tolerance_m: 1e-6,
            }],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        let cloth_pts = vec![
            [-0.05, 0.02, -0.05],
            [0.05, 0.02, -0.05],
            [0.05, 0.02, 0.05],
            [-0.05, 0.02, 0.05],
        ];
        let cloth = Body {
            kind: Kind::Soft,
            rest: cloth_pts.clone(),
            start: cloth_pts.clone(),
            target: cloth_pts,
            triangles: vec![[0, 2, 1], [0, 3, 2]],
            contact_triangles: vec![],
            surface_points: 4,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.25,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [50.0, 100.0],
            tri_rest: vec![],
            bending_nm: 1e-4,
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
            tolerance_n: 1e-3,
            iterations: 50,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![floor, cloth],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![0.3],
            pairs: vec![[0, 1]],
        };
        let reply = Uipc.solve(&problem, &sample_config()).expect("cloth contact solve");
        assert_eq!(reply.backend.name, "uipc");
        assert_eq!(reply.positions.len(), 2);
        // Free cloth corners drape downward under gravity yet never penetrate below floor y = 0.
        for &idx in &[2usize, 3usize] {
            let y = reply.positions[1][idx][1];
            assert!(y < 0.019, "expected cloth corner {idx} to drape downward, got y={y}");
            assert!(y > 0.0, "cloth corner {idx} penetrated floor, got y={y}");
        }
    }

    #[test]
    fn continuation_steps_zero_and_arbitrary_barycentric_are_rejected() {
        let problem = sample_tet_problem();
        let bad_cfg = Config {
            continuation_steps: 0,
            ..sample_config()
        };
        assert!(matches!(Uipc.solve(&problem, &bad_cfg), Err(Error::Invalid(_))));

        // Soft elastic FEM->FEM PointEdge attachment requires arbitrary_barycentric_attachments (Stark).
        let mut att_prob = sample_tet_problem();
        let mut second = att_prob.bodies[0].clone();
        for p in second
            .rest
            .iter_mut()
            .chain(&mut second.start)
            .chain(&mut second.target)
        {
            p[0] += 0.05;
        }
        att_prob.bodies.push(second);
        att_prob.attachments.push(kata_physics::AttachmentGroup {
            body_a: 1,
            body_b: 0,
            kind: kata_physics::AttachmentKind::PointEdge,
            points_a: vec![0],
            targets_b: vec![0, 1],
            bary_b: vec![0.5, 0.5],
            stiffness_n_m: 100.0,
            tolerance_m: 0.0,
        });
        let err = Uipc
            .solve(&att_prob, &sample_config())
            .expect_err("must reject soft elastic FEM->FEM PointEdge");
        assert!(
            matches!(err, Error::Invalid(ref m) if m.contains("arbitrary_barycentric_attachments")),
            "unexpected error: {err:?}"
        );
    }

    #[test]
    fn live_cuda_moving_hard_pin_and_soft_pin_continuation() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Single tet with base statically pinned (0, 1, 2) and apex (3) moved downward by 0.02 m via moving hard pin.
        let mut problem = sample_tet_problem();
        problem.gravity = [0.0, 0.0, 0.0];
        let moved_apex = [0.0, 0.0, 0.08];
        problem.bodies[0].pin_groups.push(PinGroup {
            points: vec![3],
            targets: vec![moved_apex],
            stiffness_n_m: 1e6,
            tolerance_m: 1e-5,
        });
        let cfg = Config {
            continuation_steps: 8,
            ..sample_config()
        };
        let reply = Uipc.solve(&problem, &cfg).expect("moving hard pin continuation");
        let p3 = reply.positions[0][3];
        let drift = (0..3).map(|k| (p3[k] - moved_apex[k]).powi(2)).sum::<f64>().sqrt();
        assert!(drift < 1.5e-4, "moving hard pin drift too large: {drift} m ({p3:?})");
        assert!(
            reply.newton_steps >= 8,
            "expected at least 8 continuation frames, got {}",
            reply.newton_steps
        );

        // Soft elastic pin (tolerance_m == 0.0) under gravity deflects strictly less than a free apex.
        let mut free_prob = sample_tet_problem();
        free_prob.bodies[0].solid_moduli = [100.0, 300.0];
        let free_y = Uipc.solve(&free_prob, &sample_config()).expect("free sag").positions[0][3][1];
        let mut soft_prob = free_prob;
        soft_prob.bodies[0].pin_groups.push(PinGroup {
            points: vec![3],
            targets: vec![[0.0, 0.0, 0.1]],
            stiffness_n_m: 10.0,
            tolerance_m: 0.0,
        });
        let soft_y = Uipc
            .solve(&soft_prob, &sample_config())
            .expect("soft pin sag")
            .positions[0][3][1];
        assert!(
            free_y < soft_y && soft_y < 0.0,
            "soft elastic pin should limit gravity sag: free_y={free_y}, soft_y={soft_y}"
        );
    }

    fn pinned_mesh(start: Vec<[f64; 3]>, target: Vec<[f64; 3]>, triangles: Vec<[u32; 3]>, thickness_m: f64) -> Body {
        let surface_points = u32::try_from(start.len()).expect("small mesh");
        Body {
            kind: Kind::Pinned,
            rest: target.clone(),
            start,
            target,
            triangles,
            contact_triangles: vec![],
            surface_points,
            thickness_m,
            volume_density: 0.0,
            surface_density: 0.0,
            solid_moduli: [0.0, 0.0],
            cell_moduli: vec![],
            membrane_moduli: [0.0, 0.0],
            tri_rest: vec![],
            bending_nm: 0.0,
            bending_scale: vec![],
            tets: vec![],
            shape: vec![],
            volume: vec![],
            segments: vec![],
            hinges: vec![],
            pin_groups: vec![],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        }
    }

    #[test]
    fn live_cuda_point_point_stiff_tet_moving_bone() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Stiff tet attached via PointPoint to a moving rigid bone participating in contact (AffineBodyShell).
        let mut stiff_tet = sample_tet_problem().bodies.pop().expect("tet");
        stiff_tet.solid_moduli = [1e5, 5e5];
        let bone_start = vec![[0.0, 0.0, 0.1], [0.05, 0.0, 0.1], [0.0, 0.05, 0.1], [0.0, 0.0, 0.15]];
        let bone_target: Vec<[f64; 3]> = bone_start.iter().map(|p| [p[0], p[1], p[2] + 0.02]).collect();
        let bone = pinned_mesh(
            bone_start,
            bone_target.clone(),
            vec![[0, 2, 1], [0, 1, 3], [0, 3, 2], [1, 2, 3]],
            0.001,
        );
        // Distant rigid wall paired with bone so bone is instantiated as an AffineBodyShell in the scene.
        let wall_pts = vec![[1.0, 0.0, 0.0], [1.1, 0.0, 0.0], [1.0, 0.1, 0.0]];
        let wall = pinned_mesh(wall_pts.clone(), wall_pts, vec![[0, 1, 2]], 0.001);
        let tol = 1e-4;
        let prob = Problem {
            tolerance_n: 1e-3,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![stiff_tet, bone, wall],
            attachments: vec![kata_physics::AttachmentGroup {
                body_a: 0,
                body_b: 1,
                kind: kata_physics::AttachmentKind::PointPoint,
                points_a: vec![3],
                targets_b: vec![0],
                bary_b: vec![],
                stiffness_n_m: 100.0,
                tolerance_m: tol,
            }],
            links: vec![],
            pair_friction: vec![0.0],
            pairs: vec![[1, 2]],
        };
        let cfg = Config {
            continuation_steps: 6,
            ..sample_config()
        };
        let reply = Uipc.solve(&prob, &cfg).expect("stiff tet + moving rigid bone");
        let bone_drift = reply.positions[1]
            .iter()
            .zip(&bone_target)
            .map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            bone_drift < 5e-5,
            "moving rigid bone drifted off target: {bone_drift} m"
        );
        let apex_err = (0..3)
            .map(|k| (reply.positions[0][3][k] - bone_target[0][k]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            apex_err < tol,
            "soft apex PointPoint error {apex_err} m exceeded tolerance {tol} m"
        );
    }

    #[test]
    fn live_cuda_point_point_soft_soft_hard_tolerance() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Soft <-> Soft PointPoint with low nominal stiffness (100 N/m) and hard tolerance_m = 1e-4.
        let mut stiff_tet = sample_tet_problem().bodies.pop().expect("tet");
        stiff_tet.solid_moduli = [1e5, 5e5];
        let mut puller = stiff_tet.clone();
        for p in puller
            .rest
            .iter_mut()
            .chain(&mut puller.start)
            .chain(&mut puller.target)
        {
            p[2] += 0.1;
        }
        puller.pin_groups = vec![PinGroup {
            points: vec![0, 1, 2, 3],
            targets: puller.start.iter().map(|p| [p[0], p[1], p[2] + 0.02]).collect(),
            stiffness_n_m: 1e7,
            tolerance_m: 1e-5,
        }];
        let tol = 1e-4;
        let prob = Problem {
            tolerance_n: 1e-3,
            iterations: 80,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![stiff_tet, puller],
            attachments: vec![kata_physics::AttachmentGroup {
                body_a: 0,
                body_b: 1,
                kind: kata_physics::AttachmentKind::PointPoint,
                points_a: vec![3],
                targets_b: vec![0],
                bary_b: vec![],
                stiffness_n_m: 100.0,
                tolerance_m: tol,
            }],
            links: vec![],
            pair_friction: vec![],
            pairs: vec![],
        };
        let cfg = Config {
            continuation_steps: 6,
            ..sample_config()
        };
        let reply = Uipc.solve(&prob, &cfg).expect("soft<->soft hard PointPoint");
        let gap = (0..3)
            .map(|k| (reply.positions[0][3][k] - reply.positions[1][0][k]).powi(2))
            .sum::<f64>()
            .sqrt();
        assert!(
            gap < tol,
            "Soft<->Soft hard PointPoint gap {gap} m exceeded tolerance {tol} m"
        );
    }

    #[test]
    fn live_cuda_non_affine_stretching_pinned_shell_tracking_and_thickness() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // 3-vertex pinned floor stretching 20% along +X (non-affine in 3D, routes to _build_pinned_kinematic).
        let floor_start = vec![[-0.1, 0.0, -0.1], [0.1, 0.0, -0.1], [-0.1, 0.0, 0.1]];
        let floor_target = vec![[-0.1, 0.0, -0.1], [0.14, 0.0, -0.1], [-0.1, 0.0, 0.1]];
        let floor = pinned_mesh(floor_start, floor_target.clone(), vec![[0, 2, 1]], 0.003);
        // Free soft tet sitting 6 mm above the floor with thickness 1 mm (total contact offset = 4 mm).
        let mut tet = sample_tet_problem().bodies.pop().expect("tet");
        tet.pin_groups.clear();
        tet.thickness_m = 0.001;
        for p in tet.rest.iter_mut().chain(&mut tet.start).chain(&mut tet.target) {
            p[0] = p[0].mul_add(0.4, -0.06);
            p[1] = p[1].mul_add(0.4, 0.006);
            p[2] = p[2].mul_add(0.4, -0.06);
        }
        tet.shape = vec![[25.0, 0.0, 0.0, 0.0, 25.0, 0.0, 0.0, 0.0, 25.0]];
        tet.volume = vec![(0.04_f64).powi(3) / 6.0];

        let problem = Problem {
            tolerance_n: 1e-3,
            iterations: 80,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![floor, tet],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![0.0],
            pairs: vec![[0, 1]],
        };
        let cfg = Config {
            continuation_steps: 6,
            ..sample_config()
        };
        let reply = Uipc.solve(&problem, &cfg).expect("non-affine kinematic shell contact");
        let max_err = reply.positions[0]
            .iter()
            .zip(&floor_target)
            .map(|(a, b)| (0..3).map(|k| (a[k] - b[k]).powi(2)).sum::<f64>().sqrt())
            .fold(0.0_f64, f64::max);
        assert!(
            max_err < 1e-4,
            "non-affine stretching pinned shell max tracking error {max_err} m >= 0.1 mm ({:?})",
            reply.positions[0]
        );
        // Full contact thickness (0.003 + 0.001 = 0.004 m) keeps the resting tet well above the old 0.0021 m clamp.
        let min_tet_y = reply.positions[1].iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
        assert!(
            min_tet_y > 0.003,
            "expected full 4 mm contact thickness to keep tet above y=0.003 m, got min_y={min_tet_y}"
        );
    }

    #[test]
    fn live_cuda_contact_subsets() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // Floor at y = 0; cloth has two disconnected triangles at y = 0.015.
        // Only triangle 0 is listed in contact_triangles, so triangle 0 stops on the floor
        // while triangle 1 falls cleanly through it.
        let floor_pts = vec![[-0.4, 0.0, -0.4], [0.4, 0.0, -0.4], [0.4, 0.0, 0.4], [-0.4, 0.0, 0.4]];
        let floor = pinned_mesh(floor_pts.clone(), floor_pts, vec![[0, 2, 1], [0, 3, 2]], 0.001);
        let cloth_pts = vec![
            [-0.15, 0.015, -0.05],
            [-0.05, 0.015, -0.05],
            [-0.10, 0.015, 0.05],
            [0.05, 0.015, -0.05],
            [0.15, 0.015, -0.05],
            [0.10, 0.015, 0.05],
        ];
        let cloth = Body {
            kind: Kind::Soft,
            rest: cloth_pts.clone(),
            start: cloth_pts.clone(),
            target: cloth_pts,
            triangles: vec![[0, 2, 1], [3, 5, 4]],
            contact_triangles: vec![[0, 2, 1]],
            surface_points: 6,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.25,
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
            pin_groups: vec![],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        let problem = Problem {
            tolerance_n: 1e-3,
            iterations: 20,
            gravity: [0.0, -9.81, 0.0],
            contact: ContactParams::default(),
            bodies: vec![floor, cloth],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![0.0],
            pairs: vec![[0, 1]],
        };
        let reply = Uipc.solve(&problem, &sample_config()).expect("contact_subsets solve");
        let tri0_min_y = reply.positions[1][..3]
            .iter()
            .map(|p| p[1])
            .fold(f64::INFINITY, f64::min);
        let tri1_max_y = reply.positions[1][3..]
            .iter()
            .map(|p| p[1])
            .fold(f64::NEG_INFINITY, f64::max);
        assert!(
            tri0_min_y > 0.0,
            "included contact triangle penetrated floor: min_y={tri0_min_y}"
        );
        assert!(
            tri1_max_y < -0.05,
            "excluded triangle should pass through floor, got max_y={tri1_max_y}"
        );
    }

    #[test]
    fn live_cuda_sanity_checker_diagnostics() {
        if !Uipc.available() {
            assert!(
                std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
                "KATA_REQUIRE_UIPC is set but Uipc.available() returned false"
            );
            return;
        }
        // SanityChecker error reporting must surface concrete libuipc checker details on initial intersection.
        let tri_a = vec![[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0]];
        let tri_b = vec![[0.02, 0.02, -0.05], [0.02, 0.02, 0.05], [0.2, 0.02, 0.0]];
        let make_shell = |pts: Vec<[f64; 3]>| Body {
            kind: Kind::Soft,
            rest: pts.clone(),
            start: pts.clone(),
            target: pts,
            triangles: vec![[0, 1, 2]],
            contact_triangles: vec![],
            surface_points: 3,
            thickness_m: 0.001,
            volume_density: 0.0,
            surface_density: 0.25,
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
            pin_groups: vec![],
            guide_n_m: 0.0,
            proximal_n_m: 0.0,
            loads: vec![],
        };
        let bad_prob = Problem {
            tolerance_n: 1e-3,
            iterations: 10,
            gravity: [0.0, 0.0, 0.0],
            contact: ContactParams::default(),
            bodies: vec![make_shell(tri_a), make_shell(tri_b)],
            attachments: vec![],
            links: vec![],
            pair_friction: vec![0.0],
            pairs: vec![[0, 1]],
        };
        let err = Uipc
            .solve(&bad_prob, &sample_config())
            .expect_err("intersecting initial meshes must fail SanityCheck");
        assert!(
            matches!(err, Error::Failed(ref m) if m.contains("SanityCheck") && m.contains("Intersection")),
            "expected detailed SanityCheck intersection error, got: {err:?}"
        );
    }
}
