//! Multi-obstacle clearance resolution with harmonic falloff, Laplacian smoothing, and frozen-vertex preservation.

use crate::{
    components,
    harmonic::{self, ShellGraph},
    labels,
};
use glam::{DVec3, Vec3};
use kata_kernel::field::{DEFAULT_GAP, Tools, Transport, displace_mesh_arrays, referenced};
use kata_kernel::fit::rows_by_id;
use kata_kernel::fold::Policy;
use kata_kernel::laplacian::{FreeLaplacian, Vec3PcgScratch};
use kata_lib::clearance::ObstacleSet;
use kata_lib::mesh::position_remap;
use kata_lib::project::Projector;
use kata_model::{Level, Mesh, Values};
use serde::Serialize;
use std::cmp::Ordering;
use std::collections::{BTreeSet, BinaryHeap};

const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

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
#[derive(Debug, Serialize)]
pub struct ClearanceReport {
    pub obstacles_checked: usize,
    pub penetrating_before: usize,
    pub below_clearance_before: usize,
    pub penetrating_after: usize,
    pub moved_points: usize,
    pub max_shift_m: f64,
    pub warnings: Vec<String>,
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

fn intrinsic_distances(positions: &[DVec3], adj: &[Vec<usize>], seeds: &[usize], limit_m: f64) -> Vec<f64> {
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
        for &v in &adj[u] {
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
    opts: Options,
    disp: &mut [DVec3],
) {
    let cand_pos: Vec<DVec3> = positions.iter().zip(disp.iter()).map(|(&p, &d)| p + d).collect();
    let extra = obstacles.resolve_points(&cand_pos, movable, opts.clearance_m);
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
    opts: Options,
    disp: &mut Vec<DVec3>,
) {
    if !movable.iter().any(|&m| m) {
        return;
    }
    if opts.smooth_iters == 0 {
        if opts.falloff_m > 0.0 {
            enforce_movable_clearance(positions, movable, obstacles, opts, disp);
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
        enforce_movable_clearance(positions, movable, obstacles, opts, &mut next);
        std::mem::swap(disp, &mut next);
    }
}

fn solve_shell_clearance(
    positions: &[DVec3],
    graph: &ShellGraph,
    raw_pushes: &[DVec3],
    local_weights: &[f64],
    obstacles: &ObstacleSet,
    opts: Options,
) -> Vec<DVec3> {
    let seeds: Vec<usize> = raw_pushes
        .iter()
        .enumerate()
        .filter_map(|(u, push)| (push.length_squared() > 0.0).then_some(u))
        .collect();
    if seeds.is_empty() {
        return vec![DVec3::ZERO; positions.len()];
    }

    let adj = build_unweighted_adjacency(positions.len(), graph.edges());
    let dists = if opts.falloff_m > 0.0 {
        intrinsic_distances(positions, &adj, &seeds, opts.falloff_m)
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

    let mut disp = harmonic_falloff(graph, raw_pushes, &dists, local_weights, opts);
    let movable: Vec<bool> = local_weights
        .iter()
        .zip(&dists)
        .zip(raw_pushes)
        .map(|((&w, &d), &raw)| {
            w > 0.0
                && if opts.falloff_m > 0.0 {
                    d < opts.falloff_m
                } else {
                    raw.length_squared() > 0.0
                }
        })
        .collect();

    smooth_and_enforce(positions, &adj, &movable, obstacles, opts, &mut disp);

    for (slot, &w) in disp.iter_mut().zip(local_weights) {
        if w <= 0.0 {
            *slot = DVec3::ZERO;
        } else {
            if w < 1.0 {
                *slot *= w;
            }
            *slot = clamp_shift(*slot, opts.max_shift_m);
        }
    }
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
    for name in ["rest", "outline_normal", "shading_normal"] {
        if let (Some(orig_attr), Some(out_attr)) = (original.attributes.get(name), out.attributes.get_mut(name))
            && orig_attr.width == 3
            && out_attr.width == 3
            && let (Values::F32(orig_vals), Values::F32(out_vals)) = (&orig_attr.values, &mut out_attr.values)
            && orig_vals.len() == frozen.len() * 3
            && out_vals.len() == frozen.len() * 3
        {
            let mut next = out_vals.to_vec();
            for ((dst, src), &is_frozen) in next
                .as_chunks_mut::<3>()
                .0
                .iter_mut()
                .zip(orig_vals.as_chunks::<3>().0.iter())
                .zip(frozen)
            {
                if is_frozen {
                    *dst = *src;
                }
            }
            *out_vals = next.into();
        }
    }
}

fn canonical_weights(twins: &[u32], weights: Option<&[f64]>) -> Vec<f64> {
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

fn compute_canonical_displacements(
    mesh: &Mesh,
    twins: &[u32],
    positions: &[DVec3],
    canon_w: &[f64],
    active_canon: &[bool],
    obstacle_set: &ObstacleSet,
    opts: Options,
) -> Vec<DVec3> {
    let raw_pushes: Vec<DVec3> = obstacle_set
        .resolve_points(positions, active_canon, opts.clearance_m)
        .into_iter()
        .map(|delta| clamp_shift(delta, opts.max_shift_m))
        .collect();

    let shells = components(mesh, twins);
    let mut shell_of = vec![None; twins.len()];
    for (s, rows) in shells.iter().enumerate() {
        for &global in rows {
            shell_of[global] = Some(s);
        }
    }
    let graphs = harmonic::build_graphs(mesh, twins, &shells, &shell_of);

    let mut canon_disp = vec![DVec3::ZERO; twins.len()];
    let isolated_iter = raw_pushes.iter().zip(active_canon).zip(canon_w).zip(&shell_of);
    for (slot, (((&raw, &is_active), &w), &shell)) in canon_disp.iter_mut().zip(isolated_iter) {
        if is_active && shell.is_none() {
            *slot = clamp_shift(raw * w, opts.max_shift_m);
        }
    }
    for (shell_idx, rows) in shells.iter().enumerate() {
        let local_pos: Vec<DVec3> = rows.iter().map(|&g| positions[g]).collect();
        let local_raw: Vec<DVec3> = rows.iter().map(|&g| raw_pushes[g]).collect();
        let local_w: Vec<f64> = rows.iter().map(|&g| canon_w[g]).collect();
        let solved = solve_shell_clearance(&local_pos, &graphs[shell_idx], &local_raw, &local_w, obstacle_set, opts);
        for (&global, delta) in rows.iter().zip(solved) {
            canon_disp[global] = delta;
        }
    }
    canon_disp
}

const fn empty_report(obstacles_checked: usize) -> ClearanceReport {
    ClearanceReport {
        obstacles_checked,
        penetrating_before: 0,
        below_clearance_before: 0,
        penetrating_after: 0,
        moved_points: 0,
        max_shift_m: 0.0,
        warnings: Vec::new(),
    }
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
    if obstacle_set.is_empty() || mesh.positions.is_empty() {
        return Ok((mesh.clone(), empty_report(obstacle_set.len())));
    }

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

    let (penetrating_before, below_clearance_before) =
        obstacle_set.audit_points(&positions, &active_canon, opts.clearance_m);
    if below_clearance_before == 0 {
        return Ok((mesh.clone(), empty_report(obstacle_set.len())));
    }

    let canon_disp =
        compute_canonical_displacements(mesh, &twins, &positions, &canon_w, &active_canon, &obstacle_set, opts);
    let frozen: Vec<bool> =
        weights.map_or_else(|| vec![false; twins.len()], |ws| ws.iter().map(|&w| w <= 0.0).collect());
    let keys = mesh.point_keys();
    let (shifts, moved_points, max_shift_m) = build_vertex_shifts(&twins, &frozen, &keys, &canon_disp);
    if moved_points == 0 {
        return Ok((
            mesh.clone(),
            ClearanceReport {
                obstacles_checked: obstacle_set.len(),
                penetrating_before,
                below_clearance_before,
                penetrating_after: penetrating_before,
                moved_points: 0,
                max_shift_m: 0.0,
                warnings: Vec::new(),
            },
        ));
    }

    let mut working = mesh.clone();
    let saved_rest = (!opts.update_rest).then(|| working.attributes.remove("rest")).flatten();
    let (mut out, mesh_report) = displace_mesh_arrays(
        &working,
        &shifts,
        Transport::Surface,
        Policy::default(),
        DEFAULT_GAP,
        TOOLS,
    )
    .map_err(|e| e.to_string())?;
    shift_isolated_vertices(&mut out, &working, &shifts, opts.update_rest);
    restore_frozen_vertices(&mut out, mesh, &frozen);
    if let Some(rest) = saved_rest {
        out.attributes.insert("rest".into(), rest);
    }

    let after_pos: Vec<DVec3> = out.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect();
    let (penetrating_after, _) = obstacle_set.audit_points(&after_pos, &active_canon, opts.clearance_m);
    let mut warnings = mesh_report.warnings;
    if penetrating_after > 0 {
        warnings.push(format!(
            "resolve_clearance left {penetrating_after} active vertex(es) penetrating obstacles"
        ));
    }
    Ok((
        out,
        ClearanceReport {
            obstacles_checked: obstacle_set.len(),
            penetrating_before,
            below_clearance_before,
            penetrating_after,
            moved_points,
            max_shift_m,
            warnings,
        },
    ))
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
}
