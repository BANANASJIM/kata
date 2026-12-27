//! Single-adapter CUDA physics backend powered by `pyuipc` (`libuipc`) in a persistent worker process.
mod frame;
mod worker;

pub use worker::worker_python;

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
            composite_body: true,
            // Reference geometry fixes FEM metrics and signed rest angles in pyuipc 1.0.1.
            active_prestrain: false,
            explicit_tri_rest: false,
            explicit_rest_angle: false,
            spatial_bending: true,
            // Distance stitches are bilateral.
            tension_only: false,
            pair_contact_matrix: true,
            quasistatic: true,
            attachments: true,
            surface_slide: false,
            contact_pair_exclusions: false,
            arbitrary_barycentric_attachments: true,
            cross_links: true,
            segments: true,
            nodal_loads: true,
            soft_pins: true,
            contact_subsets: true,
            // Clearing edge surface flags in 1.0.1 also loses near-rim point-face CCD.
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

    pub fn sample_config() -> Config {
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

    pub fn sample_tet_problem() -> Problem {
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
        assert_eq!(
            caps.missing(&Capabilities::all()),
            [
                "active_prestrain",
                "explicit_tri_rest",
                "explicit_rest_angle",
                "tension_only",
                "surface_slide",
                "contact_pair_exclusions",
                "contact_primitive_filter"
            ]
        );
        let mut problem = sample_tet_problem();
        assert!(caps.satisfies(&problem.required_capabilities()));

        let mut folded = problem.clone();
        folded.bodies[0].hinges.push(kata_physics::Hinge {
            verts: [0, 1, 2, 3],
            rest_angle: -0.4,
            edge_over_height: 2.,
            stiffness: 0.001,
        });
        assert!(
            matches!(Uipc.solve(&folded, &sample_config()), Err(Error::Invalid(m)) if m.contains("explicit_rest_angle"))
        );

        let mut panels = problem.clone();
        panels.bodies[0].membrane_moduli = [20., 40.];
        panels.bodies[0].tri_rest = vec![
            kata_physics::TriRest {
                dm_inv: [1., 0., 0., 1.],
                area: 0.005
            };
            4
        ];
        assert!(
            matches!(Uipc.solve(&panels, &sample_config()), Err(Error::Invalid(m)) if m.contains("explicit_tri_rest"))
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
    fn missing_python_probe_cleanly_reports_unavailable() {
        assert!(!worker::run_probe(std::path::Path::new(
            "/nonexistent/kata-uipc-python"
        )));
    }

    fn gpu_available() -> bool {
        let available = Uipc.available();
        assert!(
            available || std::env::var_os("KATA_REQUIRE_UIPC").is_none(),
            "CUDA required"
        );
        available
    }

    #[test]
    fn live_cuda_bisections_report_the_last_trial_when_the_budget_runs_out() {
        if !gpu_available() {
            return;
        }
        let mut problem = sample_tet_problem();
        problem.bodies[0].target[1][0] += 0.01;
        problem.iterations = 1;
        problem.tolerance_n = 1e-9;
        let config = Config {
            max_bisections: 2,
            ..sample_config()
        };
        let reply = Uipc.solve(&problem, &config).expect("short solve");
        assert!(!reply.converged);
        assert_eq!(reply.bisections, 2);
        assert_eq!(reply.target_fraction.to_bits(), 0.25_f64.to_bits());
        assert!((reply.positions[0][1][0] - 0.1025).abs() < 1e-5);
    }

    #[test]
    fn live_cuda_solve_and_persistent_worker_reuse() {
        if !gpu_available() {
            return;
        }
        let problem = sample_tet_problem();
        let cfg = sample_config();
        let first = Uipc.solve(&problem, &cfg).expect("first CUDA solve");
        assert_eq!(first.backend.name, "uipc");
        let python = worker_python().expect("persistent worker interpreter");
        assert!(python.is_file());
        eprintln!("worker Python: {}", python.display());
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
        if !gpu_available() {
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
    fn continuation_steps_zero_is_rejected() {
        let problem = sample_tet_problem();
        let bad_cfg = Config {
            continuation_steps: 0,
            ..sample_config()
        };
        assert!(matches!(Uipc.solve(&problem, &bad_cfg), Err(Error::Invalid(_))));
    }

    #[test]
    fn live_cuda_moving_hard_pin_and_soft_pin_continuation() {
        if !gpu_available() {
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
        if !gpu_available() {
            return;
        }
        // Stiff tet attached via PointPoint to a moving rigid bone participating in contact.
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
        // Pair the bone with a distant wall to exercise its moving contact surface.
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
        if !gpu_available() {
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
        if !gpu_available() {
            return;
        }
        // 3-vertex pinned floor stretching 20% along +X.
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
        if !gpu_available() {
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
        if !gpu_available() {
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
