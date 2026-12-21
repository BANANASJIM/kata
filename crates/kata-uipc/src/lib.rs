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
            tension_only: false,
            pair_contact_matrix: true,
            quasistatic: false,
            attachments: false,
            cross_links: false,
            segments: false,
            nodal_loads: false,
            soft_pins: false,
            contact_subsets: false,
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
        assert!(!caps.composite_body);
        assert!(!caps.active_prestrain);
        assert!(!caps.explicit_tri_rest);
        assert!(!caps.explicit_rest_angle);
        assert!(!caps.tension_only);
        assert!(!caps.quasistatic);

        let mut problem = sample_tet_problem();
        assert!(caps.satisfies(&problem.required_capabilities()));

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
}
