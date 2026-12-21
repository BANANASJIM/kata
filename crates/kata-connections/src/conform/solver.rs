use super::rotations::{
    COV_NORM_FLOOR_SQ, contact_rotations, diffuse_rotations, fit_global_rotation, frobenius_sq, outer,
};
use super::support::SupportSurface;
use super::{Falloff, Options};
use crate::harmonic::ShellGraph;
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::polar_rotation;
use kata_kernel::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_model::Mesh;
use std::cmp::Ordering;
use std::collections::BinaryHeap;

const ARAP_CONVERGENCE_M: f64 = 1e-6;
const MAX_CLEARANCE_ROUNDS: usize = 3;
const CLEARANCE_EPS: f64 = 1e-6;
const PRIOR_ROT_EPS: f64 = 1e-9;

#[derive(Clone, Copy)]
struct HeapNode {
    dist: f64,
    node: usize,
}

impl PartialEq for HeapNode {
    fn eq(&self, other: &Self) -> bool {
        self.dist.to_bits() == other.dist.to_bits() && self.node == other.node
    }
}

impl Eq for HeapNode {}

impl Ord for HeapNode {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

impl PartialOrd for HeapNode {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

pub(super) fn build_adjacency(n_verts: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<(usize, f64)>> {
    let mut adj = vec![Vec::new(); n_verts];
    for &(u, v, w) in edges {
        adj[u].push((v, w));
        adj[v].push((u, w));
    }
    adj
}

fn intrinsic_distances(positions: &[DVec3], adj: &[Vec<(usize, f64)>], seeds: &[usize], limit_m: f64) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; positions.len()];
    let mut heap = BinaryHeap::new();
    for &seed in seeds {
        dist[seed] = 0.0;
        heap.push(HeapNode { dist: 0.0, node: seed });
    }
    while let Some(HeapNode { dist: d, node: u }) = heap.pop() {
        if d > dist[u] || d >= limit_m {
            continue;
        }
        for &(v, _) in &adj[u] {
            let next = d + positions[u].distance(positions[v]);
            if next < dist[v] {
                dist[v] = next;
                if next < limit_m {
                    heap.push(HeapNode { dist: next, node: v });
                }
            }
        }
    }
    dist
}

fn solve_poisson_step(
    lap: &FreeLaplacian,
    positions: &[DVec3],
    local_of_free: &[usize],
    pinned: &[Option<DVec3>],
    rots: &[DMat3],
    sol: &mut [DVec3],
    scratch: &mut Vec3PcgScratch,
) {
    let n_free = local_of_free.len();
    let mut rhs = vec![DVec3::ZERO; n_free];
    for (fi, &u) in local_of_free.iter().enumerate() {
        let pos_u = positions[u];
        let grad_u = rots[u] - DMat3::IDENTITY;
        let mut sum = DVec3::ZERO;
        for (fj, w) in lap.free_neighbors(fi) {
            let v = local_of_free[fj];
            let avg_grad = (grad_u + (rots[v] - DMat3::IDENTITY)) * 0.5;
            sum += avg_grad * (pos_u - positions[v]) * w;
        }
        for (v, w) in lap.pin_neighbors(fi) {
            let avg_grad = (grad_u + (rots[v] - DMat3::IDENTITY)) * 0.5;
            let pin_v = pinned[v].unwrap_or(DVec3::ZERO);
            sum += (pin_v + avg_grad * (pos_u - positions[v])) * w;
        }
        rhs[fi] = sum;
    }
    lap.solve_pcg_vec3(&rhs, sol, scratch);
}

fn solve_harmonic(
    lap: &FreeLaplacian,
    positions: &[DVec3],
    local_of_free: &[usize],
    pinned: &[Option<DVec3>],
    r_global: DMat3,
) -> Vec<DVec3> {
    let grad = r_global - DMat3::IDENTITY;
    let n_free = local_of_free.len();
    let mut rhs = vec![DVec3::ZERO; n_free];
    for (fi, slot) in rhs.iter_mut().enumerate() {
        let mut sum = DVec3::ZERO;
        for (pin_v, w) in lap.pin_neighbors(fi) {
            let res = pinned[pin_v].unwrap_or(DVec3::ZERO) - grad * positions[pin_v];
            sum += res * w;
        }
        *slot = sum;
    }
    let mut sol = vec![DVec3::ZERO; n_free];
    let mut scratch = Vec3PcgScratch::new(n_free);
    lap.solve_pcg_vec3(&rhs, &mut sol, &mut scratch);

    let mut disp: Vec<DVec3> = pinned.iter().map(|p| p.unwrap_or(DVec3::ZERO)).collect();
    for (fi, &u) in local_of_free.iter().enumerate() {
        disp[u] = grad * positions[u] + sol[fi];
    }
    disp
}

fn solve_arap_or_poisson(
    lap: &FreeLaplacian,
    positions: &[DVec3],
    adj: &[Vec<(usize, f64)>],
    local_of_free: &[usize],
    pinned: &[Option<DVec3>],
    mut rots: Vec<DMat3>,
    iterations: usize,
) -> Vec<DVec3> {
    let n_free = local_of_free.len();
    let mut sol = vec![DVec3::ZERO; n_free];
    let mut scratch = Vec3PcgScratch::new(n_free);
    solve_poisson_step(lap, positions, local_of_free, pinned, &rots, &mut sol, &mut scratch);

    let mut disp: Vec<DVec3> = pinned.iter().map(|p| p.unwrap_or(DVec3::ZERO)).collect();
    for (fi, &u) in local_of_free.iter().enumerate() {
        disp[u] = sol[fi];
    }
    for _ in 0..iterations {
        for (u, rot) in rots.iter_mut().enumerate() {
            let pi = positions[u];
            let qi = pi + disp[u];
            let mut cov = DMat3::ZERO;
            for &(v, w) in &adj[u] {
                let e_orig = positions[v] - pi;
                let e_curr = (positions[v] + disp[v]) - qi;
                cov += outer(e_curr, e_orig) * w;
            }
            if adj[u].len() < 2 {
                cov += *rot * PRIOR_ROT_EPS;
            }
            if frobenius_sq(cov) > COV_NORM_FLOOR_SQ {
                let next = polar_rotation(cov);
                if next.is_finite() {
                    *rot = next;
                }
            }
        }
        solve_poisson_step(lap, positions, local_of_free, pinned, &rots, &mut sol, &mut scratch);
        let mut max_step = 0.0_f64;
        for (fi, &u) in local_of_free.iter().enumerate() {
            max_step = max_step.max(sol[fi].distance(disp[u]));
            disp[u] = sol[fi];
        }
        if max_step < ARAP_CONVERGENCE_M {
            break;
        }
    }
    disp
}

pub(super) struct ShellResult {
    pub(super) displacements: Vec<DVec3>,
    pub(super) clearance_rounds: usize,
    pub(super) clearance_pins: usize,
}

pub(super) struct ShellSolveInputs<'a> {
    pub(super) mesh: &'a Mesh,
    pub(super) rows: &'a [usize],
    pub(super) graph: &'a ShellGraph,
    pub(super) is_contact_global: &'a [bool],
    pub(super) offsets: &'a [f64],
    pub(super) orig_normals_global: &'a [DVec3],
    pub(super) support: &'a SupportSurface<'a>,
    pub(super) opts: Options,
}

pub(super) fn solve_shell_pde(
    edges: &[(usize, usize, f64)],
    positions: &[DVec3],
    adj: &[Vec<(usize, f64)>],
    pinned: &[Option<DVec3>],
    rot_pinned: &[Option<DMat3>],
    r_global: DMat3,
    opts: Options,
) -> Vec<DVec3> {
    let mut free_of = vec![None; positions.len()];
    let mut local_of_free = Vec::new();
    for (u, pin) in pinned.iter().enumerate() {
        if pin.is_none() {
            free_of[u] = Some(local_of_free.len());
            local_of_free.push(u);
        }
    }
    if local_of_free.is_empty() {
        return pinned.iter().map(|p| p.unwrap_or(DVec3::ZERO)).collect();
    }
    let lap = FreeLaplacian::build(edges, &free_of, local_of_free.len(), None);
    match opts.falloff {
        Falloff::Harmonic => solve_harmonic(&lap, positions, &local_of_free, pinned, r_global),
        Falloff::Poisson => {
            let rots = diffuse_rotations(edges, rot_pinned, r_global);
            solve_arap_or_poisson(&lap, positions, adj, &local_of_free, pinned, rots, 0)
        }
        Falloff::Arap => {
            let rots = diffuse_rotations(edges, rot_pinned, r_global);
            solve_arap_or_poisson(&lap, positions, adj, &local_of_free, pinned, rots, opts.iterations)
        }
    }
}

fn enforce_clearance_rounds(
    inputs: &ShellSolveInputs<'_>,
    positions: &[DVec3],
    adj: &[Vec<(usize, f64)>],
    pinned: &mut [Option<DVec3>],
    rot_pinned: &[Option<DMat3>],
    r_global: DMat3,
    disp: &mut Vec<DVec3>,
) -> (usize, usize) {
    let mut clearance_rounds = 0_usize;
    let mut clearance_pins = 0_usize;
    for _ in 0..MAX_CLEARANCE_ROUNDS {
        let mut newly_pinned = 0_usize;
        for (u, pin) in pinned.iter_mut().enumerate() {
            if pin.is_some() {
                continue;
            }
            let p_curr = positions[u] + disp[u];
            let Some((signed, foot, n_smooth)) = inputs.support.signed_clearance(p_curr) else {
                continue;
            };
            let clearance = inputs.offsets[inputs.rows[u]].max(0.0);
            if signed < clearance - CLEARANCE_EPS {
                *pin = Some(foot + n_smooth * clearance - positions[u]);
                newly_pinned += 1;
            }
        }
        if newly_pinned == 0 {
            break;
        }
        clearance_rounds += 1;
        clearance_pins += newly_pinned;
        *disp = solve_shell_pde(
            inputs.graph.edges(),
            positions,
            adj,
            pinned,
            rot_pinned,
            r_global,
            inputs.opts,
        );
    }
    (clearance_rounds, clearance_pins)
}

pub(super) fn solve_shell(inputs: &ShellSolveInputs<'_>) -> ShellResult {
    let n_verts = inputs.rows.len();
    let positions: Vec<DVec3> = inputs
        .rows
        .iter()
        .map(|&g| Vec3::from(inputs.mesh.positions[g]).as_dvec3())
        .collect();
    let adj = build_adjacency(n_verts, inputs.graph.edges());

    let mut is_contact = vec![false; n_verts];
    let mut contact_locals = Vec::new();
    let mut contact_deltas = vec![DVec3::ZERO; n_verts];
    let mut support_normals = vec![DVec3::ZERO; n_verts];
    let mut orig_normals = vec![DVec3::ZERO; n_verts];
    let mut pinned: Vec<Option<DVec3>> = vec![None; n_verts];

    for (u, &global) in inputs.rows.iter().enumerate() {
        orig_normals[u] = inputs.orig_normals_global[global];
        if inputs.is_contact_global[global] {
            is_contact[u] = true;
            contact_locals.push(u);
            let (target, n_sup) = inputs
                .support
                .project_target(inputs.mesh.positions[global], inputs.offsets[global]);
            let delta = target - positions[u];
            contact_deltas[u] = delta;
            support_normals[u] = n_sup;
            pinned[u] = Some(delta);
        }
    }

    let r_global = fit_global_rotation(&positions, &contact_locals, &contact_deltas);
    let local_rots = contact_rotations(
        &positions,
        &adj,
        &is_contact,
        &contact_deltas,
        &orig_normals,
        &support_normals,
        r_global,
    );
    let mut rot_pinned: Vec<Option<DMat3>> = (0..n_verts).map(|u| is_contact[u].then_some(local_rots[u])).collect();

    if let Some(falloff_m) = inputs.opts.falloff_m {
        let dists = intrinsic_distances(&positions, &adj, &contact_locals, falloff_m);
        for (u, &d) in dists.iter().enumerate() {
            if !is_contact[u] && d >= falloff_m {
                pinned[u] = Some(DVec3::ZERO);
                rot_pinned[u] = Some(DMat3::IDENTITY);
            }
        }
    }

    let mut disp = solve_shell_pde(
        inputs.graph.edges(),
        &positions,
        &adj,
        &pinned,
        &rot_pinned,
        r_global,
        inputs.opts,
    );

    let (clearance_rounds, clearance_pins) = if inputs.opts.enforce_clearance {
        enforce_clearance_rounds(inputs, &positions, &adj, &mut pinned, &rot_pinned, r_global, &mut disp)
    } else {
        (0, 0)
    };

    ShellResult {
        displacements: disp,
        clearance_rounds,
        clearance_pins,
    }
}
