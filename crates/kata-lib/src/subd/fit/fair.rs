use glam::{DMat3, DVec3};
use kata_model::Mesh;
use serde::Deserialize;
use serde_json::{Value, json};

use std::collections::BTreeSet;

use super::{
    Cage, Row, Surface, Term, Twins, apply, double, float,
    guard::{HALVINGS, folding_controls, slow_neighbors},
    hinge::Hinges,
    regularize::{barrier_edges, fair_strips_with_barriers},
    solve_step,
};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Smoothing {
    vertices: Vec<usize>,
    #[serde(default)]
    keep: Vec<Vec<usize>>,
    #[serde(default)]
    mirror: bool,
    fair: f64,
    hinge: f64,
    max_move_m: f64,
}

/// Rounds of raising the pull of controls that go too far, and how near the limit is near enough.
const ROUNDS: usize = 48;
const NEAR: f64 = 1.01;
/// Local fold-damping rounds before falling back to local step halving, and hits before locking a vertex.
const FOLD_ROUNDS: usize = 12;
const LOCK_AFTER_HITS: u8 = 5;
const DAMP_FACTOR: f64 = 4.0;
const MAX_PULL: f64 = 1e12;

fn quantize(p: DVec3, step: DVec3, limit: f64) -> DVec3 {
    let mut q = float(p + step);
    // Rounding a step exactly at the limit to the mesh precision can put it outside the allowed sphere.
    if p.distance(double(q)) > limit {
        for (v, origin) in q.iter_mut().zip(float(p)) {
            if *v > origin {
                *v = v.next_down();
            } else if *v < origin {
                *v = v.next_up();
            }
        }
    }
    double(q)
}

/// The smoothing step with every control within `limit`, the converged pulls, and how many controls the limit holds.
///
/// `terms` starts with one term per control that pulls it to where it is. A control that would go too far gets a
/// stronger pull and everything is solved again, so the others arrange themselves around it.
fn within(
    terms: &mut [Term],
    free: &[DMat3],
    x: &[DVec3],
    limit: f64,
    base_pull: &[f64],
    twins: Option<&Twins>,
) -> Result<(Vec<DVec3>, Vec<f64>, usize), String> {
    let mut pull = base_pull.to_vec();
    for (term, &p) in terms.iter_mut().zip(&pull) {
        term.metric = DMat3::IDENTITY * p;
    }
    let mut round = 0;
    loop {
        let mut dx = solve_step(terms, free, x, twins)?;
        let most = dx.iter().map(|d| d.length()).fold(0., f64::max) / limit;
        round += 1;
        if most <= NEAR || round == ROUNDS {
            let mut clamped = 0;
            for ((d, &p), &base) in dx.iter_mut().zip(&pull).zip(base_pull) {
                let length = d.length();
                if p > base || length > limit {
                    clamped += 1;
                }
                if length > limit {
                    *d *= limit / length;
                }
            }
            return Ok((dx, pull, clamped));
        }
        for (((term, p), &base), d) in terms.iter_mut().zip(&mut pull).zip(base_pull).zip(&dx) {
            let ratio = d.length() / limit;
            let next = if ratio > 2. {
                *p * ratio * 1.5
            } else if ratio > 1. {
                *p * ratio
            } else {
                *p * ratio.sqrt()
            };
            *p = next.clamp(base, MAX_PULL);
            term.metric = DMat3::IDENTITY * *p;
        }
    }
}

struct Step {
    positions: Vec<DVec3>,
    samples: Vec<DVec3>,
    clamped: usize,
    damped: usize,
    fraction: f64,
}

fn smooth(
    cage: &Cage,
    surface: &Surface,
    before: &[DVec3],
    terms: &mut [Term],
    motion: &Motion,
    limit: f64,
) -> Result<Step, String> {
    let x = &cage.positions;
    let twins = motion.twins.as_ref();
    let mut part = motion.compliance.clone();
    let mut base = vec![1.; x.len()];
    let mut active = motion.free.clone();
    let mut hits = vec![0_u8; x.len()];
    let (mut dx, mut pull, mut clamped) = within(terms, &active, x, limit, &base, twins)?;
    let intended: Vec<_> = dx.iter().map(|d| d.length()).collect();
    let mut edges = None;
    for round in 0.. {
        let positions: Vec<_> = (0..x.len()).map(|i| quantize(x[i], dx[i] * part[i], limit)).collect();
        let samples = surface.positions(&positions);
        let mut bad = folding_controls(cage, surface, (x, &positions), (before, &samples), |_| true);
        bad.retain(|&i, _| active[i] != DMat3::ZERO && part[i] > 0.);
        if bad.is_empty() {
            let damped = hits.iter().filter(|&&n| n > 0).count();
            let fraction = if damped == 0 {
                1.
            } else {
                let achieved: f64 = (0..x.len()).map(|i| x[i].distance(positions[i]).min(intended[i])).sum();
                achieved / intended.iter().sum::<f64>()
            };
            return Ok(Step {
                positions,
                samples,
                clamped,
                damped,
                fraction,
            });
        }

        // Opposite quads need not use matching diagonals. A fold on either side slows the pair once.
        if let Some(twins) = twins {
            let other: Vec<_> = bad.keys().map(|&i| twins.of(i)).collect();
            for i in other {
                bad.entry(i).or_default();
            }
        }
        if round < FOLD_ROUNDS {
            for i in bad.into_keys() {
                hits[i] += 1;
                if hits[i] >= LOCK_AFTER_HITS {
                    active[i] = DMat3::ZERO;
                } else {
                    base[i] = (pull[i] * DAMP_FACTOR).min(MAX_PULL);
                }
            }
            (dx, pull, clamped) = within(terms, &active, x, limit, &base, twins)?;
        } else {
            // If folds keep spreading to new controls, stop re-solving and shorten only the remaining trouble spots.
            for i in bad.into_keys() {
                hits[i] = hits[i].max(1);
                part[i] = if round < FOLD_ROUNDS + HALVINGS {
                    part[i] / 2.
                } else {
                    0.
                };
            }
            slow_neighbors(edges.get_or_insert_with(|| cage.edges()), &mut part);
            if let Some(twins) = twins {
                twins.limit(&mut part);
            }
        }
    }
    unreachable!("after halving, every round stops at least one control")
}

struct Motion {
    free: Vec<DMat3>,
    compliance: Vec<f64>,
    twins: Option<Twins>,
}

fn mobility(mesh: &Mesh, cage: &Cage, surface: &Surface, request: &Smoothing) -> Result<Motion, String> {
    let twins = request.mirror.then(|| Twins::new(cage)).transpose()?;
    let stiffness = mesh.stiffness();
    let mut compliance: Vec<_> = cage
        .first
        .iter()
        .map(|&i| stiffness.as_deref().map_or(1., |s| 1. - f64::from(s[i])))
        .collect();
    if let Some(twins) = &twins {
        twins.limit(&mut compliance);
    }
    let mut free = vec![DMat3::ZERO; cage.first.len()];
    for i in cage.controls(&request.vertices)? {
        if compliance[i] > 0. {
            free[i] = DMat3::IDENTITY;
            if let Some(twins) = &twins {
                free[twins.of(i)] = DMat3::IDENTITY;
            }
        }
    }
    // Fix the complete support so even limit samples between marked controls stay put.
    for &i in surface.chains.iter().flatten() {
        for &(j, w) in &surface.rows[i] {
            if w != 0. {
                free[j] = DMat3::ZERO;
            }
        }
    }
    if let Some(twins) = &twins {
        twins.share(&mut free);
    }
    Ok(Motion {
        free,
        compliance,
        twins,
    })
}

fn noop_warning(cage: &Cage, motion: &Motion, strips: &[Row], slopes: &[Row], request: &Smoothing) -> Option<String> {
    let free_count = motion.free.iter().filter(|m| **m != DMat3::ZERO).count();
    if free_count == 0 {
        return None;
    }
    let mut in_strip = vec![false; cage.positions.len()];
    for row in strips {
        for &(i, _) in row {
            in_strip[i] = true;
        }
    }
    let strip_covered = (0..cage.positions.len())
        .filter(|&i| motion.free[i] != DMat3::ZERO && in_strip[i])
        .count();
    let has_strip = strip_covered > 0;
    let has_slope = slopes
        .iter()
        .any(|row| row.iter().any(|&(i, _)| motion.free[i] != DMat3::ZERO));
    if request.fair > 0. && !has_strip && !(request.hinge > 0. && has_slope) {
        return Some(if has_slope {
            "fair found no 4-point quad strips on the movable controls and hinge is 0, so nothing moved; set hinge > 0 or use shape.fair"
                .to_string()
        } else {
            "no 4-point fairing strips or shared interior edges exist on the movable controls, so nothing moved; use shape.fair"
                .to_string()
        });
    }
    if request.fair > 0. && request.hinge == 0. && cage.faces.iter().all(|f| f.len() == 3) && strip_covered < free_count
    {
        let uncovered = free_count - strip_covered;
        return Some(format!(
            "cage has only triangle faces and hinge is 0, so fair left {uncovered} of {free_count} movable controls without 4-point quad strips; set hinge > 0 or use shape.fair"
        ));
    }
    if request.hinge > 0. && !has_slope && !(request.fair > 0. && has_strip) {
        return Some(
            "no shared interior edges exist on the movable controls for hinge smoothing, so nothing moved; use shape.fair"
                .to_string(),
        );
    }
    None
}

pub fn fair(mesh: &Mesh, request: &Smoothing, level: u32) -> Result<(Mesh, Value), String> {
    if request.vertices.is_empty() || request.fair < 0. || request.hinge < 0. || request.max_move_m <= 0. {
        return Err("give movable vertices, nonnegative fair and hinge, and positive max_move_m".into());
    }
    let cage = Cage::new(mesh)?;
    let chains = request
        .keep
        .iter()
        .map(|row| {
            if row.len() < 2 {
                return Err("protect chains of at least two vertices".to_string());
            }
            cage.controls(row)
        })
        .collect::<Result<Vec<_>, _>>()?;
    let surface = cage.surface(level, chains.clone(), false)?;
    let motion = mobility(mesh, &cage, &surface, request)?;
    let x = &cage.positions;
    let mut barriers = barrier_edges(&cage, &BTreeSet::new(), &chains);
    if let Some(twins) = &motion.twins {
        twins.share_edges(&mut barriers);
    }
    let hinges = Hinges::new(&cage, &barriers);
    let strips = fair_strips_with_barriers(&cage, &barriers, |_| false);
    let slopes = hinges.slopes(x);
    let identity: Vec<_> = (0..x.len()).map(|i| vec![(i, 1.)]).collect();
    let mut terms: Vec<_> = identity
        .iter()
        .zip(x)
        .map(|(row, &goal)| Term {
            row,
            goal,
            metric: DMat3::IDENTITY,
        })
        .collect();
    for (rows, w) in [(&strips, request.fair), (&slopes, request.hinge)] {
        terms.extend(rows.iter().map(|row| Term {
            row,
            goal: DVec3::ZERO,
            metric: DMat3::IDENTITY * w,
        }));
    }

    let before = surface.positions(x);
    let Step {
        positions: out,
        samples: after,
        clamped,
        damped: damped_points,
        fraction: step_fraction,
    } = smooth(&cage, &surface, &before, &mut terms, &motion, request.max_move_m)?;
    let movement = (0..x.len())
        .filter(|&i| motion.free[i] != DMat3::ZERO)
        .map(|i| x[i].distance(out[i]));
    let max_moved = movement.clone().fold(0., f64::max);
    let mean_moved = movement.clone().sum::<f64>() / movement.count().max(1) as f64;

    let energy = |p: &[DVec3]| strips.iter().map(|row| apply(row, p).length_squared()).sum::<f64>();
    let drift = surface
        .chains
        .iter()
        .flatten()
        .map(|&i| before[i].distance(after[i]))
        .fold(0., f64::max);
    let mut result = mesh.clone();
    result.positions = cage.column.iter().map(|&i| float(out[i])).collect();
    result.normals = Some(kata_model::smooth_vertex_normals(&result));
    let mut report = json!({
        "before": hinges.inspect(&cage, x),
        "after": hinges.inspect(&cage, &out),
        "strip_energy_m2": [energy(x), energy(&out)],
        "structure_drift_m": drift,
        "max_moved_m": max_moved,
        "mean_moved_m": mean_moved,
        "clamped_points": clamped,
        "damped_points": damped_points,
        "step_fraction": step_fraction,
    });
    let mut warnings = Vec::new();
    if damped_points > 0 {
        warnings.push(format!(
            "moved only {step_fraction} of the smoothing step: locally damped {damped_points} controls to avoid folding triangles"
        ));
    }
    if let Some(warning) = noop_warning(&cage, &motion, &strips, &slopes, request) {
        warnings.push(warning);
    }
    if !warnings.is_empty() {
        report["warnings"] = json!(warnings);
    }
    Ok((result, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subd::{self, fit::preserves_faces};

    #[test]
    fn large_grid_with_tight_spot_and_many_clamped_points_makes_real_progress() {
        // 30x30 = 900 vertices (784 interior free vertices) with sinusoidal ripples that all want to exceed max_move_m,
        // plus one severely crowded vertex whose incident quad wants to fold.
        let side = 30_usize;
        let mut pts = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                let fx = x as f32 * 0.01;
                let fy = y as f32 * 0.01;
                // High-frequency ripples across the whole grid so 600+ interior points exceed max_move_m.
                let z = 0.0025 * (x as f32 * 1.3).sin() * (y as f32 * 1.3).cos();
                pts.push([fx, fy, z]);
            }
        }
        // Crowd one interior vertex right against its neighbor so a global step would fold that local face.
        let tight = 15 * side + 15;
        pts[tight][0] = pts[tight + 1][0] - 0.0001;
        pts[tight][2] += 0.008;

        let mesh = subd::cage(&pts, side, false).expect("cage");
        let free: Vec<usize> = (1..side - 1)
            .flat_map(|y| (1..side - 1).map(move |x| y * side + x))
            .collect();
        let req = Smoothing {
            vertices: free,
            keep: vec![],
            mirror: false,
            fair: 5.0,
            hinge: 0.0,
            max_move_m: 0.00025,
        };
        let (out, report) = fair(&mesh, &req, 2).expect("fair");
        let e0 = report["strip_energy_m2"][0].as_f64().expect("e0");
        let e1 = report["strip_energy_m2"][1].as_f64().expect("e1");
        let max_moved = report["max_moved_m"].as_f64().expect("max_moved_m");
        let mean_moved = report["mean_moved_m"].as_f64().expect("mean_moved_m");
        let step_fraction = report["step_fraction"].as_f64().expect("step_fraction");
        let clamped = report["clamped_points"].as_u64().expect("clamped_points");

        assert!(e1 < e0 * 0.85, "expected real energy drop, got {e0} -> {e1}");
        assert!(max_moved <= 0.00026, "exceeded max_move_m: {max_moved}");
        assert!(mean_moved > 0.00015, "free points stalled: mean_moved={mean_moved}");
        assert!(
            step_fraction > 0.8,
            "global stall detected: step_fraction={step_fraction}"
        );
        assert!(clamped > 400, "expected many clamped points, got {clamped}");

        // Verify zero folded cage or limit faces.
        let cage = Cage::new(&mesh).expect("cage");
        let x0 = &cage.positions;
        let x1: Vec<DVec3> = cage.first.iter().map(|&i| double(out.positions[i])).collect();
        assert!(preserves_faces(&cage.faces, x0, &x1));
        let surf = cage.surface(2, vec![], false).expect("surface");
        let b = surf.positions(x0);
        let a = surf.positions(&x1);
        assert!(preserves_faces(&surf.faces, &b, &a));
    }

    #[test]
    fn local_fold_damping_does_not_starve_distant_vertices() {
        // 15x15 wavy grid with one sharply crowded spike in the middle that wants to fold its incident quad.
        let side = 15_usize;
        let mut pts = Vec::with_capacity(side * side);
        for y in 0..side {
            for x in 0..side {
                let z = 0.12 * (x as f32 * 0.9).sin() * (y as f32 * 0.9).cos();
                pts.push([x as f32, y as f32, z]);
            }
        }
        let center = (side / 2) * side + (side / 2);
        pts[center] = [pts[center + 1][0] - 0.01, pts[center][1], 0.2];

        let mesh = subd::cage(&pts, side, false).expect("cage");
        let free: Vec<usize> = (1..side - 1)
            .flat_map(|y| (1..side - 1).map(move |x| y * side + x))
            .collect();
        let req = Smoothing {
            vertices: free,
            keep: vec![],
            mirror: false,
            fair: 50.0,
            hinge: 0.0,
            max_move_m: 0.3,
        };
        let (out, report) = fair(&mesh, &req, 2).expect("fair");
        let e0 = report["strip_energy_m2"][0].as_f64().expect("e0");
        let e1 = report["strip_energy_m2"][1].as_f64().expect("e1");
        let damped = report["damped_points"].as_u64().expect("damped_points");
        let step_fraction = report["step_fraction"].as_f64().expect("step_fraction");

        assert!(damped > 0, "expected local fold damping to activate");
        assert!(damped < 30, "damping spread too widely: damped={damped}");
        assert!(
            step_fraction > 0.8,
            "local fold starved the rest of the mesh: step_fraction={step_fraction}, damped={damped}, e={e0}->{e1}"
        );
        assert!(
            e1 < e0 * 0.75,
            "expected real fairing progress across mesh: {e0} -> {e1}"
        );

        // Verify zero folded cage or limit faces.
        let cage = Cage::new(&mesh).expect("cage");
        let x0 = &cage.positions;
        let x1: Vec<DVec3> = cage.first.iter().map(|&i| double(out.positions[i])).collect();
        assert!(preserves_faces(&cage.faces, x0, &x1));
        let surf = cage.surface(2, vec![], false).expect("surface");
        let b = surf.positions(x0);
        let a = surf.positions(&x1);
        assert!(preserves_faces(&surf.faces, &b, &a));
    }

    #[test]
    fn triangle_mesh_warns_when_hinge_is_zero_and_moves_with_hinge() {
        let side = 5_u16;
        let mut positions = Vec::with_capacity(usize::from(side * side));
        for y in 0..side {
            for x in 0..side {
                positions.push([f32::from(x) * 0.05, f32::from(y) * 0.05, 0.0]);
            }
        }
        positions[12][2] = 0.05;
        let mut indices = Vec::new();
        for y in 0..side - 1 {
            for x in 0..side - 1 {
                let q = [
                    u32::from(y * side + x),
                    u32::from(y * side + x + 1),
                    u32::from((y + 1) * side + x + 1),
                    u32::from((y + 1) * side + x),
                ];
                indices.push([q[0], q[1], q[2]]);
                indices.push([q[0], q[2], q[3]]);
            }
        }
        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        let without_hinge = Smoothing {
            vertices: vec![12],
            keep: vec![],
            mirror: false,
            fair: 0.5,
            hinge: 0.0,
            max_move_m: 0.05,
        };
        let (_, zero_report) = fair(&mesh, &without_hinge, 2).expect("tri fair hinge=0");
        assert_eq!(zero_report["max_moved_m"].as_f64(), Some(0.0));
        let warnings = zero_report["warnings"].as_array().expect("warnings array");
        assert!(warnings.iter().any(|w| w.as_str().unwrap_or("").contains("hinge")));

        let with_hinge = Smoothing {
            hinge: 0.5,
            ..without_hinge
        };
        let (_, hinge_report) = fair(&mesh, &with_hinge, 2).expect("tri fair hinge=0.5");
        assert!(hinge_report["max_moved_m"].as_f64().unwrap_or(0.0) > 0.01);
        assert!(hinge_report.get("warnings").is_none());
    }
}
