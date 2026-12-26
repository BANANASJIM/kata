//! Multi-obstacle clearance resolution with harmonic falloff, Laplacian smoothing, and frozen-vertex preservation.

mod audit;
mod layers;

use crate::{
    FIELD_TOOLS,
    harmonic::{ShellGraph, intrinsic_distances},
    labels,
};
use glam::{DVec3, Vec3};
use kata_kernel::field::{DEFAULT_GAP, Transport, curve_edges, displace_mesh_arrays, referenced};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::Policy;
use kata_kernel::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_lib::bvh::Aabb;
use kata_lib::clearance::{AuditResolve, ObstacleSet};
use kata_model::{Level, Mesh, Values};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

const NEIGHBORHOOD_PAD_EPS: f64 = 1e-6;
const SIDE_FLIP_DOT: f64 = 0.1;
const REF_VEC_MIN_LEN: f64 = 0.05;
const MAJORITY_MIN_RATIO: f64 = 0.1;
const SHEET_NORMAL_MIN_LEN: f64 = 0.5;

/// Solver and transport options for [`resolve`].
#[derive(Clone, Copy, Debug)]
pub struct Options {
    pub clearance_m: f64,
    pub falloff_m: f64,
    pub smooth_iters: usize,
    pub max_shift_m: Option<f64>,
    pub update_rest: bool,
}

/// Summary metrics returned by [`resolve`].
#[derive(Debug, Default, Serialize)]
pub struct ClearanceReport {
    pub obstacles_checked: usize,
    pub penetrating_before: usize,
    pub below_clearance_before: usize,
    pub penetrating_after: usize,
    pub crossing_pairs_after: usize,
    pub self_crossing_pairs_before: usize,
    pub self_crossing_pairs_after: usize,
    pub self_crossing_pairs_introduced: usize,
    pub folds: audit::FoldReport,
    pub moved_points: usize,
    pub max_shift_m: f64,
    pub warnings: Vec<String>,
}

fn clamp_shift(delta: DVec3, max_shift_m: Option<f64>) -> DVec3 {
    if let Some(cap) = max_shift_m {
        let len = delta.length();
        if len > cap && len > 0.0 {
            return delta * (cap / len);
        }
    }
    delta
}

fn build_unweighted_adjacency(n_verts: usize, edges: &[(usize, usize, f64)]) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); n_verts];
    for &(u, v, _) in edges {
        adj[u].push(v);
        adj[v].push(u);
    }
    adj
}

fn validate_inputs(mesh: &Mesh, weights: Option<&[f64]>, opts: Options) -> Result<(), String> {
    if !opts.clearance_m.is_finite() || opts.clearance_m < 0.0 {
        return Err("clearance_m must be finite and non-negative".into());
    }
    if !opts.falloff_m.is_finite() || opts.falloff_m < 0.0 {
        return Err("falloff_m must be finite and non-negative".into());
    }
    if let Some(cap) = opts.max_shift_m
        && (!cap.is_finite() || cap <= 0.0)
    {
        return Err("max_shift_m must be finite and positive".into());
    }
    if mesh.positions.iter().flatten().any(|coord| !coord.is_finite()) {
        return Err("mesh positions must be finite".into());
    }
    if let Some(ws) = weights {
        if ws.len() != mesh.positions.len() {
            return Err(format!(
                "weights length {} does not match mesh vertex count {}",
                ws.len(),
                mesh.positions.len()
            ));
        }
        if !ws.iter().all(|&w| w.is_finite() && (0.0..=1.0).contains(&w)) {
            return Err("weights must be finite and in [0, 1]".into());
        }
    }
    Ok(())
}

fn harmonic_falloff(
    graph: &ShellGraph,
    raw_pushes: &[DVec3],
    dists: &[f64],
    local_weights: &[f64],
    opts: Options,
) -> Vec<DVec3> {
    if opts.falloff_m <= 0.0 {
        return raw_pushes.to_vec();
    }
    let n_verts = raw_pushes.len();
    let mut free_of = vec![None; n_verts];
    let mut local_of_free = Vec::new();
    let mut boundary = vec![DVec3::ZERO; n_verts];
    for (u, ((&raw, &dist), &weight)) in raw_pushes.iter().zip(dists).zip(local_weights).enumerate() {
        if raw.length_squared() > 0.0 {
            boundary[u] = raw;
        } else if dist < opts.falloff_m && weight > 0.0 {
            free_of[u] = Some(local_of_free.len());
            local_of_free.push(u);
        }
    }
    if local_of_free.is_empty() {
        return boundary;
    }
    let lap = FreeLaplacian::build(graph.edges(), &free_of, local_of_free.len(), None);
    let rhs = lap.rhs_from_boundary(&boundary);
    let mut sol = vec![DVec3::ZERO; local_of_free.len()];
    let mut scratch = Vec3PcgScratch::new(local_of_free.len());
    lap.solve_pcg_vec3(&rhs, &mut sol, &mut scratch);
    for (fi, &u) in local_of_free.iter().enumerate() {
        boundary[u] = clamp_shift(sol[fi], opts.max_shift_m);
    }
    boundary
}

fn enforce_movable_clearance(
    positions: &[DVec3],
    movable: &[bool],
    obstacles: &ObstacleSet,
    side_hints: &[(usize, Vec<Option<DVec3>>)],
    opts: Options,
    disp: &mut [DVec3],
) {
    let cand_pos: Vec<DVec3> = positions.iter().zip(disp.iter()).map(|(&p, &d)| p + d).collect();
    let extra = obstacles.resolve_points_with_hints(&cand_pos, movable, opts.clearance_m, side_hints);
    for ((slot, &delta), &is_movable) in disp.iter_mut().zip(&extra).zip(movable) {
        if is_movable {
            *slot = clamp_shift(*slot + delta, opts.max_shift_m);
        }
    }
}

fn smooth_and_enforce(
    positions: &[DVec3],
    adj: &[Vec<usize>],
    movable: &[bool],
    obstacles: &ObstacleSet,
    side_hints: &[(usize, Vec<Option<DVec3>>)],
    opts: Options,
    disp: &mut Vec<DVec3>,
) {
    if !movable.iter().any(|&m| m) {
        return;
    }
    if opts.smooth_iters == 0 {
        if opts.falloff_m > 0.0 {
            enforce_movable_clearance(positions, movable, obstacles, side_hints, opts, disp);
        }
        return;
    }
    let mut next = vec![DVec3::ZERO; positions.len()];
    for _ in 0..opts.smooth_iters {
        let iter = disp.iter().zip(movable).zip(adj);
        for (slot, ((&cur, &is_movable), neighbors)) in next.iter_mut().zip(iter) {
            *slot = if is_movable && !neighbors.is_empty() {
                let sum = neighbors.iter().fold(DVec3::ZERO, |acc, &v| acc + disp[v]);
                let deg = u32::try_from(neighbors.len()).unwrap_or(u32::MAX);
                (cur + sum / f64::from(deg)) * 0.5
            } else {
                cur
            };
        }
        enforce_movable_clearance(positions, movable, obstacles, side_hints, opts, &mut next);
        std::mem::swap(disp, &mut next);
    }
}

struct LocalShell {
    globals: Vec<usize>,
    positions: Vec<DVec3>,
    faces: Vec<[usize; 3]>,
    graph: ShellGraph,
}

fn split_local_components(n_verts: usize, adj: &[Vec<usize>]) -> Vec<Vec<usize>> {
    let mut visited = vec![false; n_verts];
    let mut comps = Vec::new();
    for seed in 0..n_verts {
        if visited[seed] {
            continue;
        }
        visited[seed] = true;
        let mut comp = Vec::new();
        let mut stack = vec![seed];
        while let Some(u) = stack.pop() {
            comp.push(u);
            for &v in &adj[u] {
                if !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        comp.sort_unstable();
        comps.push(comp);
    }
    comps
}

fn intern_local(g: usize, map: &mut [Option<usize>], globals: &mut Vec<usize>) -> usize {
    map[g].unwrap_or_else(|| {
        let id = globals.len();
        map[g] = Some(id);
        globals.push(g);
        id
    })
}

fn component_maps(comps: &[Vec<usize>], n_verts: usize) -> (Vec<usize>, Vec<usize>) {
    let mut comp_of = vec![0_usize; n_verts];
    let mut local_of = vec![0_usize; n_verts];
    for (c_idx, comp) in comps.iter().enumerate() {
        for (loc, &sub_v) in comp.iter().enumerate() {
            comp_of[sub_v] = c_idx;
            local_of[sub_v] = loc;
        }
    }
    (comp_of, local_of)
}

fn build_local_curve_shells(
    mesh: &Mesh,
    twins: &[u32],
    positions: &[DVec3],
    in_ball: &[bool],
) -> (Vec<LocalShell>, Vec<bool>) {
    let mut global_to_sub: Vec<Option<usize>> = vec![None; twins.len()];
    let mut sub_globals: Vec<usize> = Vec::new();
    let mut kept_edges: Vec<(usize, usize)> = Vec::new();
    for [raw_a, raw_b] in curve_edges(mesh) {
        let ga = twins[raw_a] as usize;
        let gb = twins[raw_b] as usize;
        if ga != gb && (in_ball[ga] || in_ball[gb]) {
            let sa = intern_local(ga, &mut global_to_sub, &mut sub_globals);
            let sb = intern_local(gb, &mut global_to_sub, &mut sub_globals);
            kept_edges.push((sa.min(sb), sa.max(sb)));
        }
    }
    let mut sub_adj = vec![Vec::new(); sub_globals.len()];
    for &(a, b) in &kept_edges {
        sub_adj[a].push(b);
        sub_adj[b].push(a);
    }
    let comps = split_local_components(sub_globals.len(), &sub_adj);
    let (comp_of, local_of) = component_maps(&comps, sub_globals.len());
    let mut per_comp_edges: Vec<Vec<(usize, usize)>> = vec![Vec::new(); comps.len()];
    for (a, b) in kept_edges {
        let la = local_of[a];
        let lb = local_of[b];
        per_comp_edges[comp_of[a]].push((la.min(lb), la.max(lb)));
    }
    let in_shell: Vec<bool> = global_to_sub.iter().map(Option::is_some).collect();
    let shells = comps
        .into_iter()
        .zip(per_comp_edges)
        .map(|(comp, pairs)| {
            let globals: Vec<usize> = comp.iter().map(|&sv| sub_globals[sv]).collect();
            let local_pos: Vec<DVec3> = globals.iter().map(|&g| positions[g]).collect();
            let graph = ShellGraph::from_local_curves(&local_pos, pairs);
            LocalShell {
                globals,
                positions: local_pos,
                faces: Vec::new(),
                graph,
            }
        })
        .collect();
    (shells, in_shell)
}

fn build_local_triangle_shells(
    mesh: &Mesh,
    twins: &[u32],
    positions: &[DVec3],
    in_ball: &[bool],
) -> (Vec<LocalShell>, Vec<bool>) {
    let mut global_to_sub: Vec<Option<usize>> = vec![None; twins.len()];
    let mut sub_globals: Vec<usize> = Vec::new();
    let mut kept_faces: Vec<[usize; 3]> = Vec::new();
    for face in mesh.indices.iter() {
        let [ga, gb, gc] = face.map(|idx| twins[idx as usize] as usize);
        if in_ball[ga] || in_ball[gb] || in_ball[gc] {
            let sa = intern_local(ga, &mut global_to_sub, &mut sub_globals);
            let sb = intern_local(gb, &mut global_to_sub, &mut sub_globals);
            let sc = intern_local(gc, &mut global_to_sub, &mut sub_globals);
            kept_faces.push([sa, sb, sc]);
        }
    }
    let mut sub_adj = vec![Vec::new(); sub_globals.len()];
    for &[a, b, c] in &kept_faces {
        for [u, v] in [[a, b], [b, c], [c, a]] {
            sub_adj[u].push(v);
            sub_adj[v].push(u);
        }
    }
    let comps = split_local_components(sub_globals.len(), &sub_adj);
    let (comp_of, local_of) = component_maps(&comps, sub_globals.len());
    let mut per_comp_faces: Vec<Vec<[usize; 3]>> = vec![Vec::new(); comps.len()];
    for [a, b, c] in kept_faces {
        per_comp_faces[comp_of[a]].push([local_of[a], local_of[b], local_of[c]]);
    }
    let in_shell: Vec<bool> = global_to_sub.iter().map(Option::is_some).collect();
    let shells = comps
        .into_iter()
        .zip(per_comp_faces)
        .map(|(comp, faces)| {
            let globals: Vec<usize> = comp.iter().map(|&sv| sub_globals[sv]).collect();
            let local_pos: Vec<DVec3> = globals.iter().map(|&g| positions[g]).collect();
            let graph = ShellGraph::from_local_triangles(&local_pos, &faces);
            LocalShell {
                globals,
                positions: local_pos,
                faces,
                graph,
            }
        })
        .collect();
    (shells, in_shell)
}

fn build_local_shells(
    mesh: &Mesh,
    twins: &[u32],
    positions: &[DVec3],
    seeds: &[usize],
    falloff_m: f64,
) -> (Vec<LocalShell>, Vec<bool>) {
    let seed_aabb = Aabb::from_points(seeds.iter().map(|&u| positions[u]));
    let pad = falloff_m + NEIGHBORHOOD_PAD_EPS;
    let in_ball: Vec<bool> = positions.iter().map(|&p| seed_aabb.contains(p, pad)).collect();
    if mesh.indices.is_empty() {
        build_local_curve_shells(mesh, twins, positions, &in_ball)
    } else {
        build_local_triangle_shells(mesh, twins, positions, &in_ball)
    }
}

fn component_average_normal(positions: &[DVec3], faces: &[[usize; 3]], in_comp: &[bool]) -> Option<DVec3> {
    let mut sum = DVec3::ZERO;
    let mut count = 0_u32;
    for &[a, b, c] in faces {
        if in_comp[a] || in_comp[b] || in_comp[c] {
            let n = (positions[b] - positions[a]).cross(positions[c] - positions[a]);
            if let Some(unit) = n.try_normalize() {
                sum += unit;
                count += 1;
            }
        }
    }
    if count == 0 {
        return None;
    }
    let avg = sum / f64::from(count);
    (avg.length() >= SHEET_NORMAL_MIN_LEN).then(|| avg.normalize())
}

fn apply_symmetric_fallback(
    shell: &LocalShell,
    adj: &[Vec<usize>],
    pen_raw_n: &[Option<DVec3>],
    patches: &[Vec<usize>],
    hints: &mut [Option<DVec3>],
) {
    let mut in_patch = vec![false; shell.positions.len()];
    for patch in patches {
        if patch.iter().all(|&u| hints[u].is_some()) {
            continue;
        }
        for &u in patch {
            in_patch[u] = true;
        }
        let has_flip_edge = patch.iter().any(|&u| {
            let Some(nu) = pen_raw_n[u] else {
                return false;
            };
            adj[u]
                .iter()
                .any(|&v| in_patch[v] && pen_raw_n[v].is_some_and(|nv| nu.dot(nv) < -SIDE_FLIP_DOT))
        });
        if has_flip_edge {
            let sum = patch
                .iter()
                .filter_map(|&u| pen_raw_n[u])
                .fold(DVec3::ZERO, |acc, n| acc + n);
            let count = f64::from(u32::try_from(patch.len()).unwrap_or(u32::MAX));
            let fallback = if sum.length() >= MAJORITY_MIN_RATIO * count {
                sum.try_normalize()
            } else {
                component_average_normal(&shell.positions, &shell.faces, &in_patch)
            };
            if let Some(dir) = fallback {
                for &u in patch {
                    hints[u].get_or_insert(dir);
                }
            }
        }
        for &u in patch {
            in_patch[u] = false;
        }
    }
}

fn compute_obstacle_side_hints(
    shell: &LocalShell,
    adj: &[Vec<usize>],
    obs_idx: usize,
    pen_raw_n: &[Option<DVec3>],
    obstacles: &ObstacleSet,
) -> Vec<Option<DVec3>> {
    let n_verts = shell.positions.len();
    let mut hints: Vec<Option<DVec3>> = vec![None; n_verts];
    let mut boundary_dir: Vec<Option<DVec3>> = vec![None; n_verts];
    for (u, raw) in pen_raw_n.iter().enumerate() {
        if raw.is_none() {
            continue;
        }
        for &v in &adj[u] {
            if pen_raw_n[v].is_none()
                && boundary_dir[v].is_none()
                && let Some((signed, dir)) = obstacles.obstacle_side_dir(obs_idx, shell.positions[v])
                && signed >= 0.0
            {
                boundary_dir[v] = Some(dir);
                hints[v] = Some(dir);
            }
        }
    }

    let mut visited = vec![false; n_verts];
    let mut boundary_rhs = vec![DVec3::ZERO; n_verts];
    for (v, dir) in boundary_dir.iter().enumerate() {
        if let Some(d) = dir {
            boundary_rhs[v] = *d;
        }
    }
    let mut is_free = vec![false; n_verts];
    let mut patches: Vec<Vec<usize>> = Vec::new();
    for seed in 0..n_verts {
        if visited[seed] || pen_raw_n[seed].is_none() {
            continue;
        }
        visited[seed] = true;
        let mut patch = Vec::new();
        let mut has_boundary = false;
        let mut stack = vec![seed];
        while let Some(u) = stack.pop() {
            patch.push(u);
            for &v in &adj[u] {
                if boundary_dir[v].is_some() {
                    has_boundary = true;
                } else if pen_raw_n[v].is_some() && !visited[v] {
                    visited[v] = true;
                    stack.push(v);
                }
            }
        }
        if has_boundary {
            for &u in &patch {
                is_free[u] = true;
            }
        }
        patches.push(patch);
    }

    let mut free_of = vec![None; n_verts];
    let mut local_of_free = Vec::new();
    for (u, &free) in is_free.iter().enumerate() {
        if free {
            free_of[u] = Some(local_of_free.len());
            local_of_free.push(u);
        }
    }
    if !local_of_free.is_empty() {
        let lap = FreeLaplacian::build(shell.graph.edges(), &free_of, local_of_free.len(), None);
        let rhs = lap.rhs_from_boundary(&boundary_rhs);
        let mut sol = vec![DVec3::ZERO; local_of_free.len()];
        let mut scratch = Vec3PcgScratch::new(local_of_free.len());
        lap.solve_pcg_vec3(&rhs, &mut sol, &mut scratch);
        for (fi, &u) in local_of_free.iter().enumerate() {
            if sol[fi].length() >= REF_VEC_MIN_LEN {
                hints[u] = Some(sol[fi].normalize());
            }
        }
    }
    apply_symmetric_fallback(shell, adj, pen_raw_n, &patches, &mut hints);
    hints
}

fn solve_shell_clearance(
    shell: &LocalShell,
    adj: &[Vec<usize>],
    raw_pushes: &mut [DVec3],
    local_weights: &[f64],
    pen_by_obs: &BTreeMap<usize, Vec<(usize, DVec3)>>,
    obstacles: &ObstacleSet,
    opts: Options,
) -> Vec<DVec3> {
    let n_verts = shell.positions.len();
    let mut side_hints: Vec<(usize, Vec<Option<DVec3>>)> = Vec::with_capacity(pen_by_obs.len());
    let mut flipped_verts: Vec<bool> = vec![false; n_verts];
    for (&obs_idx, entries) in pen_by_obs {
        let mut pen_raw_n: Vec<Option<DVec3>> = vec![None; n_verts];
        for &(local_u, n_smooth) in entries {
            pen_raw_n[local_u] = Some(n_smooth);
        }
        let hints = compute_obstacle_side_hints(shell, adj, obs_idx, &pen_raw_n, obstacles);
        for &(local_u, n_smooth) in entries {
            if hints[local_u].is_some_and(|ref_dir| n_smooth.dot(ref_dir) < -SIDE_FLIP_DOT) {
                flipped_verts[local_u] = true;
            }
        }
        side_hints.push((obs_idx, hints));
    }

    if flipped_verts.iter().any(|&f| f) {
        let mut vert_hints = Vec::with_capacity(side_hints.len());
        for (u, &is_flipped) in flipped_verts.iter().enumerate() {
            if !is_flipped {
                continue;
            }
            vert_hints.clear();
            for (obs_idx, per_v) in &side_hints {
                if let Some(dir) = per_v[u] {
                    vert_hints.push((*obs_idx, dir));
                }
            }
            let push = obstacles.resolve_point_with_hints(shell.positions[u], opts.clearance_m, &vert_hints);
            raw_pushes[u] = clamp_shift(push, opts.max_shift_m);
        }
    }

    let seeds: Vec<usize> = raw_pushes
        .iter()
        .enumerate()
        .filter_map(|(u, push)| (push.length_squared() > 0.0).then_some(u))
        .collect();
    if seeds.is_empty() {
        return vec![DVec3::ZERO; n_verts];
    }

    let dists = if opts.falloff_m > 0.0 {
        intrinsic_distances(&shell.positions, adj, |&v| v, &seeds, opts.falloff_m)
    } else {
        raw_pushes
            .iter()
            .map(|push| {
                if push.length_squared() > 0.0 {
                    0.0
                } else {
                    f64::INFINITY
                }
            })
            .collect()
    };

    let mut disp = harmonic_falloff(&shell.graph, raw_pushes, &dists, local_weights, opts);
    let movable: Vec<bool> = local_weights
        .iter()
        .zip(&dists)
        .zip(raw_pushes.iter())
        .map(|((&w, &d), &raw)| {
            w > 0.0
                && if opts.falloff_m > 0.0 {
                    d < opts.falloff_m
                } else {
                    raw.length_squared() > 0.0
                }
        })
        .collect();

    smooth_and_enforce(&shell.positions, adj, &movable, obstacles, &side_hints, opts, &mut disp);

    disp
}

/// Applies displacements directly to unreferenced (isolated) vertices that `displace_mesh_arrays` skips.
pub fn shift_isolated_vertices(out: &mut Mesh, mesh: &Mesh, displacements: &[[f32; 3]], update_rest: bool) {
    let used = referenced(mesh);
    if used.iter().all(|&u| u) {
        return;
    }
    let mut positions = out.positions.to_vec();
    let mut moved_any = false;
    let nonzero = |d: [f32; 3]| d.iter().any(|&c| c.to_bits() != 0);
    for ((pos, &is_used), &disp) in positions.iter_mut().zip(&used).zip(displacements) {
        if !is_used && nonzero(disp) {
            *pos = (Vec3::from(*pos) + Vec3::from(disp)).to_array();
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
        for ((chunk, &is_used), &disp) in next.as_chunks_mut::<3>().0.iter_mut().zip(&used).zip(displacements) {
            if !is_used && nonzero(disp) {
                *chunk = (Vec3::from(*chunk) + Vec3::from(disp)).to_array();
            }
        }
        *values = next.into();
    }
}

/// Restores positions, normals, morphs, and vector point/corner attributes bit-for-bit on frozen vertices.
pub fn restore_frozen_vertices(out: &mut Mesh, original: &Mesh, frozen: &[bool]) {
    if !frozen.iter().any(|&f| f) {
        return;
    }
    let mut positions = out.positions.to_vec();
    for ((dst, &src), &is_frozen) in positions.iter_mut().zip(original.positions.iter()).zip(frozen) {
        if is_frozen {
            *dst = src;
        }
    }
    out.positions = positions.into();
    if let (Some(orig_normals), Some(out_normals)) = (&original.normals, &mut out.normals) {
        let mut next = out_normals.to_vec();
        for ((dst, &src), &is_frozen) in next.iter_mut().zip(orig_normals.iter()).zip(frozen) {
            if is_frozen {
                *dst = src;
            }
        }
        *out_normals = next.into();
    }
    for ((_, orig_morph), (_, out_morph)) in original.morphs.iter().zip(out.morphs.iter_mut()) {
        let mut next_pos = out_morph.positions.to_vec();
        for ((dst, &src), &is_frozen) in next_pos.iter_mut().zip(orig_morph.positions.iter()).zip(frozen) {
            if is_frozen {
                *dst = src;
            }
        }
        out_morph.positions = next_pos.into();
        if let (Some(orig_n), Some(out_n)) = (&orig_morph.normals, &mut out_morph.normals) {
            let mut next_n = out_n.to_vec();
            for ((dst, &src), &is_frozen) in next_n.iter_mut().zip(orig_n.iter()).zip(frozen) {
                if is_frozen {
                    *dst = src;
                }
            }
            *out_n = next_n.into();
        }
    }
    let std = kata_model::standard::core_standard();
    for (name, out_attr) in &mut out.attributes {
        if name != "rest" && std.vector_transform(out_attr.level, name).is_none() {
            continue;
        }
        if let Some(orig_attr) = original.attributes.get(name)
            && matches!(orig_attr.width, 3 | 4)
            && out_attr.width == orig_attr.width
            && let (Values::F32(orig_vals), Values::F32(out_vals)) = (&orig_attr.values, &mut out_attr.values)
            && orig_vals.len() == frozen.len() * orig_attr.width
            && out_vals.len() == frozen.len() * orig_attr.width
        {
            let w = orig_attr.width;
            let mut next = out_vals.to_vec();
            for ((dst, src), &is_frozen) in next.chunks_exact_mut(w).zip(orig_vals.chunks_exact(w)).zip(frozen) {
                if is_frozen {
                    dst.copy_from_slice(src);
                }
            }
            *out_vals = next.into();
        }
    }
}

pub(crate) fn canonical_weights(twins: &[u32], weights: Option<&[f64]>) -> Vec<f64> {
    let Some(ws) = weights else {
        return vec![1.0; twins.len()];
    };
    let mut canon = vec![f64::INFINITY; twins.len()];
    for (&twin, &w) in twins.iter().zip(ws) {
        let idx = twin as usize;
        if w < canon[idx] {
            canon[idx] = w;
        }
    }
    for slot in &mut canon {
        if !slot.is_finite() {
            *slot = 0.0;
        }
    }
    canon
}

struct CanonicalMesh<'a> {
    mesh: &'a Mesh,
    twins: &'a [u32],
    positions: &'a [DVec3],
    canon_w: &'a [f64],
    active_canon: &'a [bool],
}

fn compute_canonical_displacements(
    canon: &CanonicalMesh<'_>,
    initial: &AuditResolve,
    obstacle_set: &ObstacleSet,
    opts: Options,
) -> Vec<DVec3> {
    let raw_pushes: Vec<DVec3> = initial
        .pushes
        .iter()
        .map(|&delta| clamp_shift(delta, opts.max_shift_m))
        .collect();
    let seeds: Vec<usize> = raw_pushes
        .iter()
        .enumerate()
        .filter_map(|(u, push)| (push.length_squared() > 0.0).then_some(u))
        .collect();
    if seeds.is_empty() {
        return vec![DVec3::ZERO; canon.twins.len()];
    }

    let (local_shells, in_shell) = build_local_shells(canon.mesh, canon.twins, canon.positions, &seeds, opts.falloff_m);
    let mut canon_disp = vec![DVec3::ZERO; canon.twins.len()];
    let isolated_iter = raw_pushes.iter().zip(canon.active_canon).zip(&in_shell);
    for (slot, ((&raw, &is_active), &on_shell)) in canon_disp.iter_mut().zip(isolated_iter) {
        if is_active && !on_shell {
            *slot = raw;
        }
    }

    let mut global_to_shell: Vec<Option<(usize, usize)>> = vec![None; canon.twins.len()];
    for (s_idx, shell) in local_shells.iter().enumerate() {
        for (loc_u, &g) in shell.globals.iter().enumerate() {
            global_to_shell[g] = Some((s_idx, loc_u));
        }
    }
    let mut shell_pens: Vec<BTreeMap<usize, Vec<(usize, DVec3)>>> = vec![BTreeMap::new(); local_shells.len()];
    for &(global_u, obs_idx, n_smooth) in &initial.closed_penetrations {
        if let Some((s_idx, loc_u)) = global_to_shell[global_u] {
            shell_pens[s_idx].entry(obs_idx).or_default().push((loc_u, n_smooth));
        }
    }

    for (shell, pen_by_obs) in local_shells.iter().zip(&shell_pens) {
        let mut local_raw: Vec<DVec3> = shell.globals.iter().map(|&g| raw_pushes[g]).collect();
        let local_w: Vec<f64> = shell.globals.iter().map(|&g| canon.canon_w[g]).collect();
        let adj = build_unweighted_adjacency(shell.positions.len(), shell.graph.edges());
        let solved = solve_shell_clearance(shell, &adj, &mut local_raw, &local_w, pen_by_obs, obstacle_set, opts);
        for (&global, delta) in shell.globals.iter().zip(solved) {
            canon_disp[global] = delta;
        }
    }
    layers::share_pushes(canon, &mut canon_disp, opts.clearance_m);
    for (delta, &weight) in canon_disp.iter_mut().zip(canon.canon_w) {
        *delta = clamp_shift(*delta * weight, opts.max_shift_m);
    }
    canon_disp
}

fn build_vertex_shifts(
    twins: &[u32],
    frozen: &[bool],
    keys: &[u64],
    canon_disp: &[DVec3],
) -> (Vec<[f32; 3]>, usize, f64) {
    let mut moved_ids = BTreeSet::new();
    let mut max_shift_m = 0.0_f64;
    let shifts: Vec<[f32; 3]> = twins
        .iter()
        .zip(frozen)
        .zip(keys.iter())
        .map(|((&twin, &is_frozen), &key)| {
            if is_frozen {
                return [0.0; 3];
            }
            let shift = canon_disp[twin as usize].as_vec3().to_array();
            if shift.iter().any(|&c| c.to_bits() != 0) {
                moved_ids.insert(key);
                max_shift_m = max_shift_m.max(Vec3::from(shift).as_dvec3().length());
            }
            shift
        })
        .collect();
    (shifts, moved_ids.len(), max_shift_m)
}

/// Resolves clearance of `mesh` against all non-empty `obstacles` simultaneously with smooth falloff.
pub fn resolve(
    mesh: &Mesh,
    obstacles: &[&Mesh],
    weights: Option<&[f64]>,
    opts: Options,
) -> Result<(Mesh, ClearanceReport), String> {
    validate_inputs(mesh, weights, opts)?;
    let obstacle_set = ObstacleSet::new(obstacles)?;
    let mut report = ClearanceReport {
        obstacles_checked: obstacle_set.len(),
        ..ClearanceReport::default()
    };
    let open = obstacle_set.open_count();
    if open > 0 {
        report.warnings.push(format!(
            "resolve_clearance found {open} open obstacle(s). Inside and outside are ambiguous. \
             Local normals have limited reach behind the surface. Check winding or cap the boundaries."
        ));
    }
    let out = if obstacle_set.is_empty() || mesh.positions.is_empty() {
        mesh.clone()
    } else {
        resolve_vertices(mesh, &obstacle_set, weights, opts, &mut report)?
    };
    report.audit_faces(mesh, &out, obstacles);
    Ok((out, report))
}

fn resolve_vertices(
    mesh: &Mesh,
    obstacle_set: &ObstacleSet,
    weights: Option<&[f64]>,
    opts: Options,
    report: &mut ClearanceReport,
) -> Result<Mesh, String> {
    let lookup = rows_by_id(mesh);
    let (twins, _) = labels(&[], mesh, &lookup)?;
    let canon_w = canonical_weights(&twins, weights);
    let positions: Vec<DVec3> = mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let active_canon: Vec<bool> = twins
        .iter()
        .zip(&canon_w)
        .enumerate()
        .map(|(i, (&twin, &w))| twin as usize == i && w > 0.0)
        .collect();

    let initial = obstacle_set.audit_and_resolve(&positions, &active_canon, opts.clearance_m);
    report.penetrating_before = initial.penetrating;
    report.below_clearance_before = initial.below_clearance;
    if initial.below_clearance == 0 {
        return Ok(mesh.clone());
    }

    let canon = CanonicalMesh {
        mesh,
        twins: &twins,
        positions: &positions,
        canon_w: &canon_w,
        active_canon: &active_canon,
    };
    let canon_disp = compute_canonical_displacements(&canon, &initial, obstacle_set, opts);
    let frozen: Vec<bool> =
        weights.map_or_else(|| vec![false; twins.len()], |ws| ws.iter().map(|&w| w <= 0.0).collect());
    let keys = mesh.point_keys();
    let (shifts, moved_points, max_shift_m) = build_vertex_shifts(&twins, &frozen, &keys, &canon_disp);
    report.moved_points = moved_points;
    report.max_shift_m = max_shift_m;
    if moved_points == 0 {
        report.penetrating_after = initial.penetrating;
        return Ok(mesh.clone());
    }

    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report) = displace_mesh_arrays(
        &working,
        &shifts,
        Transport::Surface,
        Policy::default(),
        DEFAULT_GAP,
        FIELD_TOOLS,
    )
    .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &shifts, opts.update_rest);
    restore_frozen_vertices(&mut out, mesh, &frozen);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }

    let after_pos: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let post_active: Vec<bool> = active_canon
        .iter()
        .zip(&initial.below_mask)
        .zip(&canon_disp)
        .map(|((&is_active, &was_below), &disp)| is_active && (was_below || disp.length_squared() > 0.0))
        .collect();
    let (penetrating_after, _) = obstacle_set.audit_points(&after_pos, &post_active, opts.clearance_m);
    report.penetrating_after = penetrating_after;
    report.folds = audit::FoldReport::from_triangles(mesh, mesh_report.folds);
    report.warnings.extend(mesh_report.warnings);
    if penetrating_after > 0 {
        report.warnings.push(format!(
            "resolve_clearance left {penetrating_after} active vertex(es) penetrating obstacles"
        ));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::{Attribute, Carry, Morph};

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
                let i00 = u32::try_from(row_y * nx + col_x).expect("i00");
                let i10 = i00 + 1;
                let i01 = u32::try_from((row_y + 1) * nx + col_x).expect("i01");
                let i11 = i01 + 1;
                indices.push([i00, i10, i11]);
                indices.push([i00, i11, i01]);
            }
        }
        let normals = vec![[0.0_f32, 0.0, 1.0]; positions.len()];
        Mesh {
            point_ids: Some((0..).take(positions.len()).collect()),
            face_ids: Some((0..).take(indices.len()).collect()),
            positions: positions.into(),
            normals: Some(normals.into()),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn box_mesh(min: DVec3, max: DVec3) -> Mesh {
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
        Mesh {
            point_ids: Some((0..8).collect()),
            face_ids: Some((0..12).collect()),
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        }
    }

    fn clearance_options() -> Options {
        Options {
            clearance_m: 0.003,
            falloff_m: 0.0,
            smooth_iters: 0,
            max_shift_m: None,
            update_rest: false,
        }
    }

    #[test]
    fn coarse_face_crosses_box_without_moving_a_vertex() {
        let cloth = Mesh {
            positions: vec![[-2., -2., 0.], [2., -2., 0.], [0., 2., 0.]].into(),
            indices: vec![[0, 1, 2]].into(),
            ..Mesh::default()
        };
        let mut obstacle = box_mesh(DVec3::splat(-0.1), DVec3::splat(0.1));
        obstacle.polygon_sizes = Some(vec![4; 6].into());
        obstacle.face_ids = Some((10..16).collect());
        let (_, report) = resolve(&cloth, &[&obstacle], None, clearance_options()).expect("audit");
        assert_eq!(report.penetrating_after, 0);
        assert_eq!(report.moved_points, 0);
        assert_eq!(report.crossing_pairs_after, 4);
        assert!(report.warnings.iter().any(|w| w.contains("4 crossing face pairs")));
    }

    #[test]
    fn folded_stack_translates_together_and_respects_shift_cap() {
        let obstacle = plane_grid(2, 2, [-1., 1.], [-1., 1.], 0.);
        let mut sheet = plane_grid(6, 2, [-0.03, 0.03], [-0.02, 0.02], 0.);
        let mut positions = sheet.positions.to_vec();
        for row in positions.as_chunks_mut::<6>().0 {
            for (p, x) in row.iter_mut().zip([-0.03, 0.03, 0.03, -0.03, -0.03, 0.03]) {
                p[0] = x;
            }
            for (p, z) in row.iter_mut().zip([-0.004, -0.004, -0.002, -0.002, 0., 0.]) {
                p[2] = z;
            }
        }
        sheet.positions = positions.into();
        for cap in [None, Some(0.002)] {
            let opts = Options {
                max_shift_m: cap,
                ..clearance_options()
            };
            let (out, report) = resolve(&sheet, &[&obstacle], None, opts).expect("fold");
            assert!(report.warnings.iter().any(|w| w.contains("open")));
            assert_eq!(report.self_crossing_pairs_after, 0);
            for (p, q) in sheet.positions.iter().zip(out.positions.iter()) {
                assert!((f64::from(q[2] - p[2]) - cap.unwrap_or(0.007)).abs() < 2e-6);
            }
        }
    }

    #[test]
    fn staggered_layers_carry_the_middle_sheets_new_push_into_the_clear_top() {
        let obstacle = box_mesh(DVec3::splat(-0.5), DVec3::new(0.5, 0.5, 0.));
        let mut positions = Vec::new();
        let mut indices = Vec::new();
        for (r, z) in [(0.02, -0.0005), (0.03, 0.0015), (0.05, 0.0035)] {
            let start = u32::try_from(positions.len()).expect("index");
            positions.extend([[-r, -r, z], [r, -r, z], [r, r, z], [-r, r, z]]);
            indices.extend([[start, start + 1, start + 2], [start, start + 2, start + 3]]);
        }
        let cloth = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        let (out, report) = resolve(&cloth, &[&obstacle], None, clearance_options()).expect("resolve stack");
        assert_eq!(report.moved_points, 12);
        let layers = out.positions.as_chunks::<4>().0;
        for pair in layers.windows(2) {
            for (bottom, top) in pair[0].iter().zip(&pair[1]) {
                assert!((top[2] - bottom[2] - 0.002).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn warns_when_a_pinned_sheet_cuts_through_the_moving_sheet() {
        let obstacle = plane_grid(2, 2, [-1., 1.], [-1., 1.], 0.);
        let cloth = Mesh {
            positions: vec![
                [-0.2, -0.2, -0.002],
                [0.2, -0.2, -0.002],
                [0., 0.2, -0.002],
                [0.04, -0.04, 0.001],
                [0.04, 0.04, 0.001],
                [0.04, 0., 0.006],
            ]
            .into(),
            indices: vec![[0, 1, 2], [3, 4, 5]].into(),
            ..Mesh::default()
        };
        let weights = [1., 1., 1., 0., 0., 0.];
        let (_, report) = resolve(&cloth, &[&obstacle], Some(&weights), clearance_options()).expect("pin");
        assert_eq!(report.self_crossing_pairs_before, 0);
        assert_eq!(report.self_crossing_pairs_after, 1);
        assert_eq!(report.self_crossing_pairs_introduced, 1);
        assert!(report.warnings.iter().any(|w| w.contains("introduced 1 self-crossing")));
    }

    #[test]
    fn resolves_multiple_overlapping_obstacles_with_smooth_falloff_and_frozen_boundary() {
        let mut skin = plane_grid(9, 9, [-0.1, 0.1], [-0.1, 0.1], 0.0);
        let n = skin.positions.len();
        skin.morphs.push((
            "bump".into(),
            Morph {
                positions: vec![[0.0, 0.0, 0.01]; n].into(),
                normals: None,
            },
        ));
        skin.attributes.insert(
            "rest".into(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(skin.positions.as_flattened().into()),
                edges: None,
            },
        );

        let obs_a = box_mesh(DVec3::new(-0.03, -0.03, -0.05), DVec3::new(0.01, 0.03, 0.01));
        let obs_b = box_mesh(DVec3::new(-0.01, -0.03, -0.05), DVec3::new(0.03, 0.03, 0.012));

        let mut weights = vec![1.0_f64; n];
        for (slot, p) in weights.iter_mut().zip(skin.positions.iter()) {
            if p[0] <= -0.07 {
                *slot = 0.0;
            }
        }
        let opts = Options {
            clearance_m: 0.003,
            falloff_m: 0.04,
            smooth_iters: 3,
            max_shift_m: None,
            update_rest: false,
        };
        let (out, report) = resolve(&skin, &[&obs_a, &obs_b], Some(&weights), opts).expect("resolve");
        assert_eq!(report.obstacles_checked, 2);
        assert!(report.penetrating_before > 0);
        assert_eq!(report.penetrating_after, 0);
        assert!(report.moved_points > report.penetrating_before);

        let center = out.positions[40];
        assert!(center[2] >= 0.0149, "center z = {}", center[2]);

        let orig_normals = skin.normals.as_deref().expect("orig normals");
        let out_normals = out.normals.as_deref().expect("out normals");
        for (i, &w) in weights.iter().enumerate() {
            if w == 0.0 {
                assert_eq!(out.positions[i].map(f32::to_bits), skin.positions[i].map(f32::to_bits));
                assert_eq!(out_normals[i].map(f32::to_bits), orig_normals[i].map(f32::to_bits));
                assert_eq!(
                    out.morphs[0].1.positions[i].map(f32::to_bits),
                    skin.morphs[0].1.positions[i].map(f32::to_bits)
                );
            }
        }
    }

    fn cylinder_x(x_range: [f64; 2], radius: f64, segs: usize) -> Mesh {
        let mut positions = Vec::with_capacity(segs * 2 + 2);
        let mut indices = Vec::with_capacity(segs * 4);
        for &x in &x_range {
            for s in 0..segs {
                let angle = std::f64::consts::TAU * f64::from(u32::try_from(s).expect("s"))
                    / f64::from(u32::try_from(segs).expect("segs"));
                positions.push(
                    DVec3::new(x, radius * angle.cos(), radius * angle.sin())
                        .as_vec3()
                        .to_array(),
                );
            }
        }
        let cap0 = u32::try_from(positions.len()).expect("cap0");
        positions.push(DVec3::new(x_range[0], 0.0, 0.0).as_vec3().to_array());
        let cap1 = u32::try_from(positions.len()).expect("cap1");
        positions.push(DVec3::new(x_range[1], 0.0, 0.0).as_vec3().to_array());
        let segs_u32 = u32::try_from(segs).expect("segs");
        for s in 0..segs_u32 {
            let next = (s + 1) % segs_u32;
            let a0 = s;
            let a1 = next;
            let b0 = segs_u32 + s;
            let b1 = segs_u32 + next;
            // Outward winding for cylinder along +X.
            indices.push([a0, b1, b0]);
            indices.push([a0, a1, b1]);
            indices.push([cap0, a1, a0]);
            indices.push([cap1, b0, b1]);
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
    fn thin_sheet_near_slender_rod_stays_on_same_anatomical_side() {
        // Horizontal slender rod along X, centered at y=0, z=0 with radius 8 mm.
        let rod = cylinder_x([-0.12, 0.12], 0.008, 24);
        // Thin sheet lying primarily on the +Z side (z = +0.014 away from rod), dipping down to
        // z = -0.003 at y = 0 (3 mm past the rod centerline!).
        let mut sheet = plane_grid(13, 17, [-0.08, 0.08], [-0.06, 0.06], 0.014);
        let mut pos = sheet.positions.to_vec();
        for p in &mut pos {
            let y = f64::from(p[1]);
            let dip = (-y * y / (2.0 * 0.012 * 0.012)).exp();
            p[2] = DVec3::new(0.0, 0.0, 0.017_f64.mul_add(-dip, 0.014)).as_vec3().z;
        }
        sheet.positions = pos.into();

        let opts = Options {
            clearance_m: 0.002,
            falloff_m: 0.025,
            smooth_iters: 3,
            max_shift_m: None,
            update_rest: false,
        };
        let (out, report) = resolve(&sheet, &[&rod], None, opts).expect("resolve thin sheet");
        assert!(report.penetrating_before > 0);
        assert_eq!(report.penetrating_after, 0);

        // Every vertex stays on the +Z side of the rod; dipped center vertices clear the +Z crest
        // rather than flipping across to -Z, and no triangle edge cuts across the rod shaft.
        for (orig, moved) in sheet.positions.iter().zip(out.positions.iter()) {
            let z = f64::from(moved[2]);
            assert!(z > -0.001, "vertex flipped across slender rod to -Z side: {moved:?}");
            if f64::from(orig[1]).abs() < 1e-4 {
                assert!(z >= 0.0098, "dipped center vertex did not clear +Z crest: {moved:?}");
            }
        }
        for &[a, b, c] in out.indices.iter() {
            for [u, v] in [[a, b], [b, c], [c, a]] {
                let mid = (Vec3::from(out.positions[u as usize]).as_dvec3()
                    + Vec3::from(out.positions[v as usize]).as_dvec3())
                    * 0.5;
                let radial = mid.y.hypot(mid.z);
                assert!(radial >= 0.0079, "edge midpoint cut through rod shaft: {mid:?}");
            }
        }
    }

    #[test]
    fn local_neighborhood_matches_large_mesh_without_touching_distant_vertices() {
        let grid = plane_grid(41, 41, [-0.5, 0.5], [-0.5, 0.5], 0.0);
        let small_obs = box_mesh(DVec3::new(-0.02, -0.02, -0.05), DVec3::new(0.02, 0.02, 0.01));
        let opts = Options {
            clearance_m: 0.003,
            falloff_m: 0.05,
            smooth_iters: 2,
            max_shift_m: None,
            update_rest: false,
        };
        let (out, report) = resolve(&grid, &[&small_obs], None, opts).expect("resolve large grid");
        assert!(report.penetrating_before > 0);
        assert_eq!(report.penetrating_after, 0);
        assert!(report.moved_points < 100, "moved = {}", report.moved_points);
        for (orig, moved) in grid.positions.iter().zip(out.positions.iter()) {
            if orig[0].abs() > 0.15 || orig[1].abs() > 0.15 {
                assert_eq!(moved.map(f32::to_bits), orig.map(f32::to_bits));
            }
        }
    }
}
