//! Surface-conforming mesh deformation with ARAP, Poisson, and harmonic falloff.

use crate::{
    components,
    follow::stabilized_prior,
    harmonic::{self, ShellGraph},
    labels,
};
use glam::{DMat3, DVec3, Vec3};
use kata_kernel::field::{
    MeshReport, Similarity, Tools, Transport, Unclosed, displace_mesh_arrays, polar_rotation, referenced,
};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::{MeshFolds, Policy};
use kata_kernel::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_lib::distance::gap as surface_gap;
use kata_lib::intersect::{intersecting_faces, self_intersecting_faces, surface as intersect_surface};
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_lib::project::{Projection, Projector, selection};
use kata_model::{Level, Mesh, Values};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap};

const ARAP_CONVERGENCE_M: f64 = 1e-6;
const MAX_CLEARANCE_ROUNDS: usize = 3;
const CLEARANCE_EPS: f64 = 1e-6;
const PENETRATION_EPS: f64 = 1e-5;
const OPEN_RIM_TANGENT_TOL: f64 = 1e-4;
const BARY_EDGE_EPS: f32 = 1e-5;
const BLEND_DET_FLOOR: f64 = 1e-6;
const COV_NORM_FLOOR_SQ: f64 = 1e-18;
const PRIOR_ROT_EPS: f64 = 1e-9;

const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

/// Deformation falloff model away from the conformed contact vertices.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Falloff {
    #[default]
    Arap,
    Poisson,
    Harmonic,
}

/// Solver and transport options for [`conform`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub falloff: Falloff,
    pub falloff_m: Option<f64>,
    pub iterations: usize,
    pub enforce_clearance: bool,
    pub transport: Transport,
    pub update_rest: bool,
    pub folds: Policy,
    pub gap: f32,
}

/// Audit summary returned by [`conform`].
#[derive(Debug, Serialize)]
pub struct ConformReport {
    pub falloff: Falloff,
    pub contact_points: usize,
    pub moved: usize,
    pub peak_move_m: f64,
    pub max_contact_error_m: f64,
    pub mean_contact_error_m: f64,
    pub clearance_rounds: usize,
    pub clearance_pins: usize,
    pub penetrating: usize,
    pub support_crossings: usize,
    pub support_crossing_face_ids: Vec<[u64; 2]>,
    pub self_crossings: usize,
    pub self_crossing_face_ids: Vec<[u64; 2]>,
    pub min_gap_m: Option<f64>,
    pub unbound_component_ids: Vec<u64>,
    pub folds: MeshFolds,
    pub unclosed: Vec<Unclosed>,
    pub warnings: Vec<String>,
}

struct SupportSurface<'a> {
    mesh: &'a Mesh,
    projector: Projector,
    remap: Vec<u32>,
    smooth_normals: Vec<DVec3>,
    selected_tris: Vec<[u32; 3]>,
    selected_face_map: Option<Vec<u32>>,
    boundary_edges: BTreeSet<[u32; 2]>,
    boundary_verts: BTreeSet<u32>,
    open_region: bool,
}

impl<'a> SupportSurface<'a> {
    fn new(support: &'a Mesh, support_region: Option<&str>) -> Result<Self, String> {
        let (selected_tris, face_map) = selection(support, support_region)?;
        let projector = Projector::from_triangles(&support.positions, selected_tris.clone(), face_map.clone())?;
        let raw = vertex_normals(&support.positions, &support.indices);
        let remap = position_remap(&support.positions);
        let mut accum = vec![DVec3::ZERO; support.positions.len()];
        for (i, &n) in raw.iter().enumerate() {
            accum[remap[i] as usize] += Vec3::from(n).as_dvec3();
        }
        let smooth_normals = remap
            .iter()
            .map(|&r| accum[r as usize].try_normalize().unwrap_or(DVec3::ZERO))
            .collect();
        let mut edge_counts: BTreeMap<[u32; 2], u32> = BTreeMap::new();
        for face in &selected_tris {
            let [v0, v1, v2] = face.map(|idx| remap[idx as usize]);
            for [e0, e1] in [[v0, v1], [v1, v2], [v2, v0]] {
                if e0 != e1 {
                    *edge_counts.entry([e0.min(e1), e0.max(e1)]).or_insert(0) += 1;
                }
            }
        }
        let boundary_edges: BTreeSet<[u32; 2]> = edge_counts
            .into_iter()
            .filter_map(|(key, count)| (count == 1).then_some(key))
            .collect();
        let boundary_verts: BTreeSet<u32> = boundary_edges.iter().flat_map(|&[e0, e1]| [e0, e1]).collect();
        let open_region = !projector.is_closed();
        Ok(Self {
            mesh: support,
            projector,
            remap,
            smooth_normals,
            selected_tris,
            selected_face_map: face_map.map(|c| c.to_vec()),
            boundary_edges,
            boundary_verts,
            open_region,
        })
    }

    fn hit_on_open_rim(&self, hit: &Projection) -> bool {
        let tri = self.mesh.indices[hit.anchor.face as usize];
        let canon = tri.map(|idx| self.remap[idx as usize]);
        let bary = hit.anchor.barycentric;
        let active: [bool; 3] = bary.map(|w| w > BARY_EDGE_EPS);
        match active {
            [true, true, true] => false,
            [true, true, false] => self
                .boundary_edges
                .contains(&[canon[0].min(canon[1]), canon[0].max(canon[1])]),
            [false, true, true] => self
                .boundary_edges
                .contains(&[canon[1].min(canon[2]), canon[1].max(canon[2])]),
            [true, false, true] => self
                .boundary_edges
                .contains(&[canon[2].min(canon[0]), canon[2].max(canon[0])]),
            [true, false, false] => self.boundary_verts.contains(&canon[0]),
            [false, true, false] => self.boundary_verts.contains(&canon[1]),
            [false, false, true] => self.boundary_verts.contains(&canon[2]),
            [false, false, false] => canon.iter().any(|v| self.boundary_verts.contains(v)),
        }
    }

    fn smooth_normal_at(&self, hit: &Projection, face_normal: Option<Vec3>) -> DVec3 {
        let tri = self.mesh.indices[hit.anchor.face as usize];
        let bary = hit.anchor.barycentric;
        let interp = self.smooth_normals[tri[0] as usize] * f64::from(bary[0])
            + self.smooth_normals[tri[1] as usize] * f64::from(bary[1])
            + self.smooth_normals[tri[2] as usize] * f64::from(bary[2]);
        let geo = face_normal.map(Vec3::as_dvec3);
        match (interp.try_normalize(), geo) {
            (Some(n), Some(g)) if n.dot(g) > 0.0 => n,
            (_, Some(g)) => g,
            (Some(n), None) => n,
            (None, None) => DVec3::Y,
        }
    }

    fn project_target(&self, pos: [f32; 3], offset_m: f64) -> (DVec3, DVec3) {
        let (hit, face_n) = self.projector.oriented(pos);
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        let target = Vec3::from(hit.point).as_dvec3() + n_smooth * offset_m;
        (target, n_smooth)
    }

    /// Returns `(signed_distance, foot, smooth_normal)` or `None` when the point lies laterally past an open rim.
    fn signed_clearance(&self, point: DVec3) -> Option<(f64, DVec3, DVec3)> {
        let (hit, face_n) = self.projector.oriented(point.as_vec3().to_array());
        let foot = Vec3::from(hit.point).as_dvec3();
        let n_smooth = self.smooth_normal_at(&hit, face_n);
        if let Some(sd) = hit.signed_distance {
            return Some((f64::from(sd), foot, n_smooth));
        }
        let diff = point - foot;
        let normal_comp = diff.dot(n_smooth);
        if self.open_region && self.hit_on_open_rim(&hit) {
            let tang_smooth = (diff - n_smooth * normal_comp).length();
            let tang_geo = face_n.map_or(tang_smooth, |gn| {
                let g = gn.as_dvec3();
                (diff - g * diff.dot(g)).length()
            });
            if tang_smooth.min(tang_geo) > OPEN_RIM_TANGENT_TOL {
                return None;
            }
        }
        Some((normal_comp, foot, n_smooth))
    }
}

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

fn frobenius_sq(mat: DMat3) -> f64 {
    mat.x_axis.length_squared() + mat.y_axis.length_squared() + mat.z_axis.length_squared()
}

fn outer(lhs: DVec3, rhs: DVec3) -> DMat3 {
    DMat3::from_cols(lhs * rhs.x, lhs * rhs.y, lhs * rhs.z)
}

fn contact_surface_normals(mesh: &Mesh, twins: &[u32], is_contact: &[bool]) -> Vec<DVec3> {
    let mut accum = vec![DVec3::ZERO; twins.len()];
    for face in mesh.indices.iter() {
        let [i0, i1, i2] = face.map(|i| twins[i as usize] as usize);
        if is_contact[i0] && is_contact[i1] && is_contact[i2] {
            let p0 = Vec3::from(mesh.positions[i0]).as_dvec3();
            let p1 = Vec3::from(mesh.positions[i1]).as_dvec3();
            let p2 = Vec3::from(mesh.positions[i2]).as_dvec3();
            let area_normal = (p1 - p0).cross(p2 - p0);
            accum[i0] += area_normal;
            accum[i1] += area_normal;
            accum[i2] += area_normal;
        }
    }
    accum
        .into_iter()
        .map(|v| v.try_normalize().unwrap_or(DVec3::ZERO))
        .collect()
}

fn build_adjacency(n_verts: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<(usize, f64)>> {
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

fn fit_global_rotation(positions: &[DVec3], contact_locals: &[usize], deltas: &[DVec3]) -> DMat3 {
    let samples: Vec<(Vec3, Vec3)> = contact_locals
        .iter()
        .map(|&u| (positions[u].as_vec3(), deltas[u].as_vec3()))
        .collect();
    let Ok(fit) = Similarity::fit(&samples) else {
        return DMat3::IDENTITY;
    };
    let stabilized = stabilized_prior(&samples, fit.matrix()) + DMat3::IDENTITY;
    let candidate = if stabilized.is_finite() && stabilized.determinant() > BLEND_DET_FLOOR {
        stabilized
    } else {
        fit.matrix()
    };
    let rot = polar_rotation(candidate);
    if rot.is_finite() { rot } else { DMat3::IDENTITY }
}

fn contact_rotations(
    positions: &[DVec3],
    adj: &[Vec<(usize, f64)>],
    is_contact: &[bool],
    deltas: &[DVec3],
    orig_normals: &[DVec3],
    support_normals: &[DVec3],
    r_global: DMat3,
) -> Vec<DMat3> {
    let mut sign_vote = 0.0_f64;
    for (u, &contact) in is_contact.iter().enumerate() {
        if contact {
            sign_vote += (r_global * orig_normals[u]).dot(support_normals[u]);
        }
    }
    let shell_sign = if sign_vote < 0.0 { -1.0 } else { 1.0 };

    let mut rots = vec![r_global; positions.len()];
    for (u, &contact) in is_contact.iter().enumerate() {
        if !contact {
            continue;
        }
        let mut cov = DMat3::ZERO;
        let mut edge_scale = 0.0_f64;
        let pu = positions[u];
        let tu = pu + deltas[u];
        for &(v, w) in &adj[u] {
            if !is_contact[v] {
                continue;
            }
            let e_orig = positions[v] - pu;
            let e_targ = (positions[v] + deltas[v]) - tu;
            cov += outer(e_targ, e_orig) * w;
            edge_scale = (w * e_orig.length()).mul_add(e_targ.length(), edge_scale);
        }
        let n_orig = orig_normals[u];
        let n_sup = support_normals[u];
        if n_orig.length_squared() > 0.0 && n_sup.length_squared() > 0.0 {
            let nw = if edge_scale > 0.0 { edge_scale } else { 1.0 };
            cov += outer(n_sup * shell_sign, n_orig) * nw;
        } else if edge_scale > 0.0 {
            cov += r_global * (0.1 * edge_scale);
        }
        if frobenius_sq(cov) > COV_NORM_FLOOR_SQ {
            let rot = polar_rotation(cov);
            if rot.is_finite() {
                rots[u] = rot;
            }
        }
    }
    rots
}

fn diffuse_rotations(edges: &[(usize, usize, f64)], rot_pinned: &[Option<DMat3>], fallback: DMat3) -> Vec<DMat3> {
    let n_verts = rot_pinned.len();
    let mut free_of = vec![None; n_verts];
    let mut local_of_free = Vec::new();
    for (u, rot) in rot_pinned.iter().enumerate() {
        if rot.is_none() {
            free_of[u] = Some(local_of_free.len());
            local_of_free.push(u);
        }
    }
    let mut rots: Vec<DMat3> = rot_pinned.iter().map(|r| r.unwrap_or(fallback)).collect();
    let n_free = local_of_free.len();
    if n_free == 0 {
        return rots;
    }

    let lap = FreeLaplacian::build(edges, &free_of, n_free, None);
    let mut scratch = Vec3PcgScratch::new(n_free);
    let mut rhs = vec![DVec3::ZERO; n_free];
    let mut cols = [
        vec![DVec3::ZERO; n_free],
        vec![DVec3::ZERO; n_free],
        vec![DVec3::ZERO; n_free],
    ];
    for (col_idx, col_sol) in cols.iter_mut().enumerate() {
        for (fi, slot) in rhs.iter_mut().enumerate() {
            let mut sum = DVec3::ZERO;
            for (pin_v, w) in lap.pin_neighbors(fi) {
                let mat = rot_pinned[pin_v].unwrap_or(fallback);
                let col = match col_idx {
                    0 => mat.x_axis,
                    1 => mat.y_axis,
                    _ => mat.z_axis,
                };
                sum += col * w;
            }
            *slot = sum;
        }
        lap.solve_pcg_vec3(&rhs, col_sol, &mut scratch);
    }

    for (fi, &u) in local_of_free.iter().enumerate() {
        let blend = DMat3::from_cols(cols[0][fi], cols[1][fi], cols[2][fi]);
        if blend.is_finite() && blend.determinant() > BLEND_DET_FLOOR {
            let rot = polar_rotation(blend);
            rots[u] = if rot.is_finite() { rot } else { fallback };
        }
    }
    rots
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

struct ShellResult {
    displacements: Vec<DVec3>,
    clearance_rounds: usize,
    clearance_pins: usize,
}

struct ShellSolveInputs<'a> {
    mesh: &'a Mesh,
    rows: &'a [usize],
    graph: &'a ShellGraph,
    is_contact_global: &'a [bool],
    offsets: &'a [f64],
    orig_normals_global: &'a [DVec3],
    support: &'a SupportSurface<'a>,
    opts: Options,
}

fn solve_shell_pde(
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

fn solve_shell(inputs: &ShellSolveInputs<'_>) -> ShellResult {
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

fn shift_isolated_vertices(out: &mut Mesh, mesh: &Mesh, displacements: &[[f32; 3]], update_rest: bool) {
    let used = referenced(mesh);
    if used.iter().all(|&u| u) {
        return;
    }
    let mut positions = out.positions.to_vec();
    let mut moved_any = false;
    let nonzero = |d: [f32; 3]| d.iter().any(|&c| c.to_bits() != 0);
    for (v, &is_used) in used.iter().enumerate() {
        if !is_used && nonzero(displacements[v]) {
            positions[v] = (Vec3::from(positions[v]) + Vec3::from(displacements[v])).to_array();
            moved_any = true;
        }
    }
    if !moved_any {
        return;
    }
    out.positions = positions.into();
    if update_rest
        && let Some(attr) = out.attributes.get_mut("rest")
        && attr.level == Level::Point
        && attr.width == 3
        && let Values::F32(values) = &mut attr.values
    {
        let mut next = values.to_vec();
        for (v, chunk) in next.as_chunks_mut::<3>().0.iter_mut().enumerate() {
            if !used[v] && nonzero(displacements[v]) {
                *chunk = (Vec3::from(*chunk) + Vec3::from(displacements[v])).to_array();
            }
        }
        *values = next.into();
    }
}

struct AuditStats {
    max_contact_error_m: f64,
    mean_contact_error_m: f64,
    penetrating: usize,
    support_crossing_face_ids: Vec<[u64; 2]>,
    self_crossing_face_ids: Vec<[u64; 2]>,
    min_gap_m: Option<f64>,
}

fn audit_conformed(
    out: &Mesh,
    shells: &[Vec<usize>],
    is_contact: &[bool],
    offsets: &[f64],
    support: &SupportSurface<'_>,
) -> AuditStats {
    let mut max_err = 0.0_f64;
    let mut sum_err = 0.0_f64;
    let mut contact_count = 0_u32;
    let mut penetrating = 0_usize;

    for &global in shells.iter().flatten() {
        let point = Vec3::from(out.positions[global]).as_dvec3();
        if is_contact[global] {
            let (hit, face_n) = support.projector.oriented(out.positions[global]);
            let foot = Vec3::from(hit.point).as_dvec3();
            let n_smooth = support.smooth_normal_at(&hit, face_n);
            let actual = hit
                .signed_distance
                .map_or_else(|| (point - foot).dot(n_smooth), f64::from);
            let err = (actual - offsets[global]).abs();
            max_err = max_err.max(err);
            sum_err += err;
            contact_count += 1;
        }
        if let Some((signed, _, _)) = support.signed_clearance(point)
            && signed < -PENETRATION_EPS
        {
            penetrating += 1;
        }
    }
    let mean_err = if contact_count > 0 {
        sum_err / f64::from(contact_count)
    } else {
        0.0
    };

    let out_surf = intersect_surface(&out.positions, &out.indices);
    let sup_surf = intersect_surface(&support.mesh.positions, &support.selected_tris);
    let out_polys = out.triangle_polygons();
    let out_face_ids = out.face_keys();
    let sup_polys = support.mesh.triangle_polygons();
    let sup_face_ids = support.mesh.face_keys();

    let mut sup_crossings = BTreeSet::new();
    let mut self_crossings = BTreeSet::new();
    if let Some(a) = &out_surf {
        if let Some(b) = &sup_surf {
            let hits = intersecting_faces(a, b, 0.0);
            for [ti, tj] in hits.crossing {
                let fa = out_face_ids[out_polys[ti as usize] as usize];
                let orig_sup = support
                    .selected_face_map
                    .as_ref()
                    .map_or(tj, |faces| faces[tj as usize]);
                let fb = sup_face_ids[sup_polys[orig_sup as usize] as usize];
                sup_crossings.insert([fa, fb]);
            }
        }
        let self_hits = self_intersecting_faces(a, 0.0);
        for [ti, tj] in self_hits.crossing {
            let fa = out_face_ids[out_polys[ti as usize] as usize];
            let fb = out_face_ids[out_polys[tj as usize] as usize];
            if fa != fb {
                self_crossings.insert([fa.min(fb), fa.max(fb)]);
            }
        }
    }

    let min_gap_m = if sup_crossings.is_empty() && !out.indices.is_empty() {
        let a_pts: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
        let b_pts: Vec<DVec3> = support
            .mesh
            .positions
            .iter()
            .map(|&p| Vec3::from(p).as_dvec3())
            .collect();
        surface_gap(&a_pts, &out.indices, &b_pts, &support.selected_tris)
    } else {
        None
    };

    AuditStats {
        max_contact_error_m: max_err,
        mean_contact_error_m: mean_err,
        penetrating,
        support_crossing_face_ids: sup_crossings.into_iter().collect(),
        self_crossing_face_ids: self_crossings.into_iter().collect(),
        min_gap_m,
    }
}

fn resolve_contacts(
    mesh: &Mesh,
    twins: &[u32],
    shell_of: &[Option<usize>],
    contact_ids: Option<&[u64]>,
) -> Result<(Vec<bool>, usize), String> {
    let mut is_contact = vec![false; twins.len()];
    let mut count = 0_usize;
    if let Some(ids) = contact_ids {
        if ids.is_empty() {
            return Err("contact point selection is empty".into());
        }
        let lookup = rows_by_id(mesh);
        for &id in ids {
            let rows = lookup
                .get(&id)
                .ok_or_else(|| format!("unknown contact point ID {id}"))?;
            let canon = twins[rows[0]] as usize;
            if shell_of[canon].is_none() {
                return Err(format!("contact point ID {id} is unused on the surface"));
            }
            if !std::mem::replace(&mut is_contact[canon], true) {
                count += 1;
            }
        }
    } else {
        for (canon, slot) in shell_of.iter().enumerate() {
            if slot.is_some() && twins[canon] as usize == canon {
                is_contact[canon] = true;
                count += 1;
            }
        }
    }
    Ok((is_contact, count))
}

fn validate_inputs(mesh: &Mesh, offsets: &[f64], opts: Options) -> Result<(), String> {
    if let Some(fm) = opts.falloff_m
        && (!fm.is_finite() || fm <= 0.0)
    {
        return Err("falloff_m must be finite and positive".into());
    }
    if !opts.gap.is_finite() || opts.gap < 0.0 {
        return Err("gap must be finite and non-negative".into());
    }
    if offsets.len() != mesh.positions.len() {
        return Err(format!(
            "offsets has {} entries; mesh has {} vertices",
            offsets.len(),
            mesh.positions.len()
        ));
    }
    if offsets.iter().any(|o| !o.is_finite()) {
        return Err("offset_m must be finite".into());
    }
    Ok(())
}

struct MoveSummary {
    contact_points: usize,
    moved: usize,
    peak_move_m: f64,
    clearance_rounds: usize,
    clearance_pins: usize,
    unbound_component_ids: Vec<u64>,
}

fn assemble_report(opts: Options, summary: MoveSummary, mesh_report: MeshReport, audit: AuditStats) -> ConformReport {
    let mut warnings = mesh_report.warnings;
    if !summary.unbound_component_ids.is_empty() {
        warnings.push(format!(
            "surface_conform left {} disconnected component(s) without contacts",
            summary.unbound_component_ids.len()
        ));
    }
    if audit.penetrating > 0 {
        warnings.push(format!(
            "surface_conform left {} vertex(es) behind support",
            audit.penetrating
        ));
    }
    if !audit.support_crossing_face_ids.is_empty() {
        warnings.push(format!(
            "surface_conform has {} face pair(s) crossing support",
            audit.support_crossing_face_ids.len()
        ));
    }
    if !audit.self_crossing_face_ids.is_empty() {
        warnings.push(format!(
            "surface_conform has {} self-crossing face pair(s)",
            audit.self_crossing_face_ids.len()
        ));
    }
    ConformReport {
        falloff: opts.falloff,
        contact_points: summary.contact_points,
        moved: summary.moved,
        peak_move_m: summary.peak_move_m,
        max_contact_error_m: audit.max_contact_error_m,
        mean_contact_error_m: audit.mean_contact_error_m,
        clearance_rounds: summary.clearance_rounds,
        clearance_pins: summary.clearance_pins,
        penetrating: audit.penetrating,
        support_crossings: audit.support_crossing_face_ids.len(),
        support_crossing_face_ids: audit.support_crossing_face_ids,
        self_crossings: audit.self_crossing_face_ids.len(),
        self_crossing_face_ids: audit.self_crossing_face_ids,
        min_gap_m: audit.min_gap_m,
        unbound_component_ids: summary.unbound_component_ids,
        folds: mesh_report.folds,
        unclosed: mesh_report.unclosed,
        warnings,
    }
}

/// Conforms `mesh` onto `support` (or its `support_region`) with smooth falloff and optional clearance enforcement.
pub fn conform(
    mesh: &Mesh,
    support: &Mesh,
    contact_ids: Option<&[u64]>,
    support_region: Option<&str>,
    offsets: &[f64],
    opts: Options,
) -> Result<(Mesh, ConformReport), String> {
    validate_inputs(mesh, offsets, opts)?;
    let support_surface = SupportSurface::new(support, support_region)?;
    let lookup = rows_by_id(mesh);
    let (twins, _) = labels(&[], mesh, &lookup)?;
    let shells = components(mesh, &twins);
    let mut shell_of = vec![None; twins.len()];
    for (s, rows) in shells.iter().enumerate() {
        for &global in rows {
            shell_of[global] = Some(s);
        }
    }
    let (is_contact, contact_points) = resolve_contacts(mesh, &twins, &shell_of, contact_ids)?;
    let graphs = harmonic::build_graphs(mesh, &twins, &shells, &shell_of);
    let orig_normals = contact_surface_normals(mesh, &twins, &is_contact);
    let keys = mesh.point_keys();

    let mut canon_shifts = vec![DVec3::ZERO; twins.len()];
    let mut unbound_component_ids = Vec::new();
    let mut clearance_rounds = 0_usize;
    let mut clearance_pins = 0_usize;

    for (shell_idx, rows) in shells.iter().enumerate() {
        if !rows.iter().any(|&g| is_contact[g]) {
            unbound_component_ids.push(keys[rows[0]]);
            continue;
        }
        let solved = solve_shell(&ShellSolveInputs {
            mesh,
            rows,
            graph: &graphs[shell_idx],
            is_contact_global: &is_contact,
            offsets,
            orig_normals_global: &orig_normals,
            support: &support_surface,
            opts,
        });
        clearance_rounds += solved.clearance_rounds;
        clearance_pins += solved.clearance_pins;
        for (&global, delta) in rows.iter().zip(solved.displacements) {
            canon_shifts[global] = delta;
        }
    }

    let mut moved = 0_usize;
    let mut peak_move_m = 0.0_f64;
    for &global in shells.iter().flatten() {
        let delta = canon_shifts[global];
        if !delta.is_finite() {
            return Err(format!("non-finite conform displacement at point ID {}", keys[global]));
        }
        let len = delta.length();
        if len > 0.0 {
            moved += 1;
            peak_move_m = peak_move_m.max(len);
        }
    }

    let shifts: Vec<[f32; 3]> = twins
        .iter()
        .map(|&t| canon_shifts[t as usize].as_vec3().to_array())
        .collect();
    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report) = displace_mesh_arrays(&working, &shifts, opts.transport, opts.folds, opts.gap, TOOLS)
        .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &shifts, opts.update_rest);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }

    let audit = audit_conformed(&out, &shells, &is_contact, offsets, &support_surface);
    let summary = MoveSummary {
        contact_points,
        moved,
        peak_move_m,
        clearance_rounds,
        clearance_pins,
        unbound_component_ids,
    };
    Ok((out, assemble_report(opts, summary, mesh_report, audit)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::DQuat;
    use kata_kernel::field::DEFAULT_GAP;
    use std::f64::consts::{FRAC_PI_2, PI};

    fn default_opts(falloff: Falloff) -> Options {
        Options {
            falloff,
            falloff_m: None,
            iterations: 8,
            enforce_clearance: true,
            transport: Transport::Surface,
            update_rest: true,
            folds: Policy::default(),
            gap: DEFAULT_GAP,
        }
    }

    fn plane_grid(nx: usize, ny: usize, x_range: [f64; 2], y_range: [f64; 2], z_pos: f64) -> Mesh {
        let mut positions = Vec::with_capacity(nx * ny);
        for row_y in 0..ny {
            let tv = f64::from(u32::try_from(row_y).expect("row_y")) / f64::from(u32::try_from(ny - 1).expect("ny"));
            let py = tv.mul_add(y_range[1] - y_range[0], y_range[0]);
            for col_x in 0..nx {
                let tu =
                    f64::from(u32::try_from(col_x).expect("col_x")) / f64::from(u32::try_from(nx - 1).expect("nx"));
                let px = tu.mul_add(x_range[1] - x_range[0], x_range[0]);
                positions.push(DVec3::new(px, py, z_pos).as_vec3().to_array());
            }
        }
        let mut indices = Vec::new();
        for row_y in 0..(ny - 1) {
            for col_x in 0..(nx - 1) {
                let i00 = u32::try_from(row_y * nx + col_x).expect("idx");
                let i10 = i00 + 1;
                let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("idx");
                let i11 = i01 + 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
            }
        }
        Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(indices.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn box_mesh(min: DVec3, max: DVec3) -> (Mesh, Vec<u64>) {
        let corners = [
            DVec3::new(min.x, min.y, min.z),
            DVec3::new(max.x, min.y, min.z),
            DVec3::new(max.x, max.y, min.z),
            DVec3::new(min.x, max.y, min.z),
            DVec3::new(min.x, min.y, max.z),
            DVec3::new(max.x, min.y, max.z),
            DVec3::new(max.x, max.y, max.z),
            DVec3::new(min.x, max.y, max.z),
        ];
        let positions: Vec<[f32; 3]> = corners.iter().map(|p| p.as_vec3().to_array()).collect();
        let indices: Vec<[u32; 3]> = vec![
            [0, 2, 1],
            [0, 3, 2],
            [4, 5, 6],
            [4, 6, 7],
            [0, 1, 5],
            [0, 5, 4],
            [2, 3, 7],
            [2, 7, 6],
            [0, 4, 7],
            [0, 7, 3],
            [1, 2, 6],
            [1, 6, 5],
        ];
        let mesh = Mesh {
            point_ids: Some((100..108).collect()),
            face_ids: Some((0..12).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        (mesh, vec![100, 101, 102, 103])
    }

    fn closed_dome(radius: f64, rings: usize, sides: usize) -> (Mesh, Vec<u64>) {
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut indices: Vec<[u32; 3]> = Vec::new();
        positions.push(DVec3::new(0.0, 0.0, radius).as_vec3().to_array());
        for ring in 1..=rings {
            let phi = FRAC_PI_2 * f64::from(u32::try_from(ring).expect("ring"))
                / f64::from(u32::try_from(rings).expect("rings"));
            let rr = radius * phi.sin();
            let zz = radius * phi.cos();
            for side in 0..sides {
                let theta = 2.0 * PI * f64::from(u32::try_from(side).expect("side"))
                    / f64::from(u32::try_from(sides).expect("sides"));
                positions.push(DVec3::new(rr * theta.cos(), rr * theta.sin(), zz).as_vec3().to_array());
            }
        }
        let rim_base = 1 + (rings - 1) * sides;
        let mut back_rings = vec![rim_base];
        for br in 1..rings {
            let rr = radius * f64::from(u32::try_from(rings - br).expect("br"))
                / f64::from(u32::try_from(rings).expect("rings"));
            let base = positions.len();
            back_rings.push(base);
            for side in 0..sides {
                let theta = 2.0 * PI * f64::from(u32::try_from(side).expect("side"))
                    / f64::from(u32::try_from(sides).expect("sides"));
                positions.push(DVec3::new(rr * theta.cos(), rr * theta.sin(), 0.0).as_vec3().to_array());
            }
        }
        let back_center = u32::try_from(positions.len()).expect("bc");
        positions.push([0.0, 0.0, 0.0]);
        for side in 0..sides {
            let i0 = u32::try_from(1 + side).expect("i0");
            let i1 = u32::try_from(1 + (side + 1) % sides).expect("i1");
            indices.push([0, i0, i1]);
        }
        for ring in 1..rings {
            let base0 = 1 + (ring - 1) * sides;
            let base1 = 1 + ring * sides;
            for side in 0..sides {
                let next_side = (side + 1) % sides;
                let i00 = u32::try_from(base0 + side).expect("i00");
                let i10 = u32::try_from(base0 + next_side).expect("i10");
                let i01 = u32::try_from(base1 + side).expect("i01");
                let i11 = u32::try_from(base1 + next_side).expect("i11");
                indices.push([i00, i01, i11]);
                indices.push([i00, i11, i10]);
            }
        }
        for pair in back_rings.windows(2) {
            let (outer_base, inner_base) = (pair[0], pair[1]);
            for side in 0..sides {
                let next_side = (side + 1) % sides;
                let o0 = u32::try_from(outer_base + side).expect("o0");
                let o1 = u32::try_from(outer_base + next_side).expect("o1");
                let n0 = u32::try_from(inner_base + side).expect("n0");
                let n1 = u32::try_from(inner_base + next_side).expect("n1");
                indices.push([o0, n0, o1]);
                indices.push([o1, n0, n1]);
            }
        }
        let innermost = *back_rings.last().expect("innermost");
        for side in 0..sides {
            let next_side = (side + 1) % sides;
            let i0 = u32::try_from(innermost + side).expect("i0");
            let i1 = u32::try_from(innermost + next_side).expect("i1");
            indices.push([back_center, i1, i0]);
        }
        let mut back_ids = vec![u64::from(back_center)];
        for &base in &back_rings {
            for side in 0..sides {
                back_ids.push(u64::try_from(base + side).expect("id"));
            }
        }
        let mesh = Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(indices.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        (mesh, back_ids)
    }

    fn curved_cylinder_patch(radius: f64, nx: usize, ny: usize) -> Mesh {
        let mut positions = Vec::with_capacity(nx * ny);
        for row_y in 0..ny {
            let tv = f64::from(u32::try_from(row_y).expect("row_y")) / f64::from(u32::try_from(ny - 1).expect("ny"));
            let py = 0.6_f64.mul_add(tv, -0.3);
            for col_x in 0..nx {
                let tu =
                    f64::from(u32::try_from(col_x).expect("col_x")) / f64::from(u32::try_from(nx - 1).expect("nx"));
                let angle = tu - 0.5;
                let px = radius * angle.sin();
                let pz = radius * (angle.cos() - 1.0);
                positions.push(DVec3::new(px, py, pz).as_vec3().to_array());
            }
        }
        let mut indices = Vec::new();
        for row_y in 0..(ny - 1) {
            for col_x in 0..(nx - 1) {
                let i00 = u32::try_from(row_y * nx + col_x).expect("i00");
                let i10 = i00 + 1;
                let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("i01");
                let i11 = i01 + 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
            }
        }
        Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(indices.len()).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    #[test]
    fn rigid_reproduction_for_all_falloffs() {
        // 1. Exact rigid rotation + translation reproduction through the shell PDE for all 3 falloffs.
        let (cube, bottom_ids) = box_mesh(DVec3::new(-0.1, -0.1, 0.0), DVec3::new(0.1, 0.1, 0.2));
        let lookup = rows_by_id(&cube);
        let (twins, _) = labels(&[], &cube, &lookup).expect("labels");
        let shells = components(&cube, &twins);
        let mut shell_of = vec![None; twins.len()];
        for (s, rows) in shells.iter().enumerate() {
            for &g in rows {
                shell_of[g] = Some(s);
            }
        }
        let graphs = harmonic::build_graphs(&cube, &twins, &shells, &shell_of);
        let rows = &shells[0];
        let positions: Vec<DVec3> = rows.iter().map(|&g| Vec3::from(cube.positions[g]).as_dvec3()).collect();
        let adj = build_adjacency(rows.len(), graphs[0].edges());
        let rot = DMat3::from_quat(DQuat::from_rotation_y(0.7) * DQuat::from_rotation_x(-0.4));
        let shift = DVec3::new(0.05, -0.02, 0.12);
        let pinned: Vec<Option<DVec3>> = rows
            .iter()
            .enumerate()
            .map(|(u, &g)| (g < 4).then(|| (rot * positions[u] + shift) - positions[u]))
            .collect();
        let rot_pinned: Vec<Option<DMat3>> = rows.iter().map(|&g| (g < 4).then_some(rot)).collect();

        for falloff in [Falloff::Arap, Falloff::Poisson, Falloff::Harmonic] {
            let disp = solve_shell_pde(
                graphs[0].edges(),
                &positions,
                &adj,
                &pinned,
                &rot_pinned,
                rot,
                default_opts(falloff),
            );
            for (u, (&p, &d)) in positions.iter().zip(&disp).enumerate() {
                let expected = rot * p + shift;
                assert!(
                    (p + d).distance(expected) < 1e-6,
                    "{falloff:?} vertex {u}: got {:?}, expected {expected:?}",
                    p + d
                );
            }
        }

        // 2. End-to-end conform onto a translated parallel support plane reproduces pure translation exactly.
        let support = plane_grid(5, 5, [-1.0, 1.0], [-1.0, 1.0], 0.15);
        let offsets = vec![0.005; cube.positions.len()];
        for falloff in [Falloff::Arap, Falloff::Poisson, Falloff::Harmonic] {
            let (out, report) = conform(
                &cube,
                &support,
                Some(&bottom_ids),
                None,
                &offsets,
                default_opts(falloff),
            )
            .expect("conform");
            assert_eq!(report.folds.inverted, 0);
            assert_eq!(report.folds.collapsed, 0);
            assert!(report.max_contact_error_m < 1e-5);
            for (&p_in, &p_out) in cube.positions.iter().zip(out.positions.iter()) {
                let expected = Vec3::from(p_in) + Vec3::new(0.0, 0.0, 0.155);
                assert!(Vec3::from(p_out).distance(expected) < 1e-5, "{falloff:?}");
            }
        }
    }

    #[test]
    fn curved_support_closed_dome_conform() {
        let (dome, back_ids) = closed_dome(0.12, 4, 24);
        let support = curved_cylinder_patch(0.35, 13, 9);
        let offsets = vec![0.002; dome.positions.len()];
        let (out, report) = conform(
            &dome,
            &support,
            Some(&back_ids),
            None,
            &offsets,
            default_opts(Falloff::Arap),
        )
        .expect("conform");
        assert_eq!(report.folds.inverted, 0);
        assert_eq!(report.folds.collapsed, 0);
        assert_eq!(report.support_crossings, 0);
        assert_eq!(report.penetrating, 0);
        assert!(report.max_contact_error_m < 1e-3);
        assert!(report.min_gap_m.is_some_and(|g| g > 0.001));
        let apex = Vec3::from(out.positions[0]).as_dvec3();
        assert!(apex.z > 0.08, "apex collapsed or flipped: {apex:?}");
    }

    #[test]
    fn active_set_clearance_resolves_penetration() {
        let mut sheet = plane_grid(5, 5, [-0.2, 0.2], [-0.2, 0.2], 0.02);
        let mut pts = sheet.positions.to_vec();
        pts[12][2] = -0.05;
        sheet.positions = pts.into();
        let support = plane_grid(5, 5, [-0.5, 0.5], [-0.5, 0.5], 0.0);
        let corners = vec![0_u64, 4, 20, 24];
        let offsets = vec![0.005; sheet.positions.len()];

        let mut no_clear = default_opts(Falloff::Harmonic);
        no_clear.enforce_clearance = false;
        let (_, raw_report) = conform(&sheet, &support, Some(&corners), None, &offsets, no_clear).expect("raw");
        assert!(raw_report.penetrating > 0);

        let (fixed, fixed_report) = conform(
            &sheet,
            &support,
            Some(&corners),
            None,
            &offsets,
            default_opts(Falloff::Harmonic),
        )
        .expect("cleared");
        assert_eq!(fixed_report.penetrating, 0);
        assert!(fixed_report.clearance_rounds >= 1);
        assert!(fixed_report.clearance_pins >= 1);
        assert!(fixed.positions[12][2] >= 0.0049);
    }

    #[test]
    fn open_rim_guard_does_not_push_vertices_past_rim() {
        let support = plane_grid(5, 5, [0.0, 0.2], [-0.2, 0.2], 0.0);
        let mut sheet = plane_grid(6, 3, [0.0, 0.5], [-0.1, 0.1], 0.01);
        let mut pts = sheet.positions.to_vec();
        for p in &mut pts {
            if p[0] > 0.25 {
                p[2] = -0.05;
            }
        }
        sheet.positions = pts.into();
        let contacts = [0_u64, 6, 12];
        let offsets = vec![0.01; sheet.positions.len()];
        let (out, report) = conform(
            &sheet,
            &support,
            Some(&contacts),
            None,
            &offsets,
            default_opts(Falloff::Harmonic),
        )
        .expect("conform");
        assert_eq!(report.clearance_pins, 0);
        assert!(out.positions[5][2] < -0.04);
    }

    #[test]
    fn creased_open_support_does_not_skip_interior_penetration() {
        // Open V-valley support z = |x| with a sharp 90-degree interior crease along x = 0.
        let mut support = plane_grid(5, 5, [-0.3, 0.3], [-0.3, 0.3], 0.0);
        let sup_pts: Vec<[f32; 3]> = support.positions.iter().map(|&p| [p[0], p[1], p[0].abs()]).collect();
        support.positions = sup_pts.into();

        // Sheet sitting above the valley except one free vertex offset 5 mm laterally and 4 cm behind the crease.
        let mut sheet = plane_grid(5, 5, [-0.2, 0.2], [-0.2, 0.2], 0.25);
        let mut pts = sheet.positions.to_vec();
        pts[12] = [0.005, 0.0, -0.04];
        sheet.positions = pts.into();
        let corners = [0_u64, 4, 20, 24];
        let offsets = vec![0.005; sheet.positions.len()];
        let (out, report) = conform(
            &sheet,
            &support,
            Some(&corners),
            None,
            &offsets,
            default_opts(Falloff::Harmonic),
        )
        .expect("conform");
        assert_eq!(report.penetrating, 0);
        assert!(report.clearance_pins >= 1);
        assert!(out.positions[12][2] >= 0.0049);
    }

    #[test]
    fn local_falloff_m_pins_far_vertices_at_zero() {
        let strip = plane_grid(11, 3, [0.0, 1.0], [0.0, 0.2], 0.0);
        let support = plane_grid(5, 5, [-0.5, 1.5], [-0.5, 0.5], 0.1);
        let contacts = vec![0_u64, 11, 22];
        let offsets = vec![0.0; strip.positions.len()];
        let mut opts = default_opts(Falloff::Arap);
        opts.falloff_m = Some(0.45);
        opts.enforce_clearance = false;
        let (out, report) = conform(&strip, &support, Some(&contacts), None, &offsets, opts).expect("conform");
        assert!(report.max_contact_error_m < 1e-5);
        for &cid in &contacts {
            let idx = usize::try_from(cid).expect("idx");
            assert!((out.positions[idx][2] - 0.1).abs() < 1e-5);
        }
        for (i, (&orig, &moved)) in strip.positions.iter().zip(out.positions.iter()).enumerate() {
            if orig[0] >= 0.49 {
                assert_eq!(moved, orig, "far vertex {i} at x={} should not move", orig[0]);
            }
        }
    }

    #[test]
    fn uv_seam_twins_get_bit_identical_displacements() {
        let positions = vec![
            [0.0, 0.0, 0.0],
            [0.5, 0.0, 0.0],
            [0.0, 0.5, 0.0],
            [0.5, 0.0, 0.0],
            [0.5, 0.5, 0.0],
            [0.0, 0.5, 0.0],
        ];
        let mesh = Mesh {
            point_ids: Some([10, 11, 12, 11, 13, 12].into()),
            face_ids: Some([0, 1].into()),
            positions: positions.into(),
            indices: [[0, 1, 2], [3, 4, 5]].into(),
            ..Mesh::default()
        };
        let support = curved_cylinder_patch(0.6, 9, 9);
        let offsets = vec![0.003; 6];
        let (out, _) = conform(
            &mesh,
            &support,
            Some(&[10, 11, 12]),
            None,
            &offsets,
            default_opts(Falloff::Arap),
        )
        .expect("conform");
        assert_eq!(out.positions[1].map(f32::to_bits), out.positions[3].map(f32::to_bits));
        assert_eq!(out.positions[2].map(f32::to_bits), out.positions[5].map(f32::to_bits));
    }
}
