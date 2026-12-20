//! Harmonic-rotation Poisson solver for mesh-intrinsic soft follow on one connected shell.
use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_kernel::field::{Similarity, curve_edges, polar_rotation};
use kata_model::Mesh;
use std::collections::BTreeMap;

const MIN_EDGE_WEIGHT: f64 = 1e-3;
const MAX_EDGE_WEIGHT: f64 = 1e3;
const FRAME_DEDUP_TOL: f64 = 1e-10;
const CONSTANT_RESIDUAL_TOL: f64 = 1e-11;
const PCG_REL_TOL_SQ: f64 = 1e-20;
const MIN_PCG_ITERS: usize = 256;
const MAX_PCG_ITERS: usize = 4000;
const DET_FLOOR: f64 = 1e-12;
const BLEND_DET_FLOOR: f64 = 1e-6;
const COT_CROSS_TOL: f64 = 1e-12;
const CURVE_LEN_FLOOR_SCALE: f64 = 1e-6;

/// Weighted undirected graph on one connected shell's local vertices (`0..rows.len()`).
pub struct ShellGraph {
    /// Sorted unique undirected edges `(first, second, weight)` with `first < second`
    /// and strictly positive clamped `weight`.
    edges: Vec<(usize, usize, f64)>,
}

#[derive(Clone, Copy)]
struct TransformClass {
    scale: f64,
    rot: DMat3,
    gradient: DMat3,
}

struct FreeLaplacian {
    n_free: usize,
    diag: Vec<f64>,
    inv_diag: Vec<f64>,
    row_ptr: Vec<usize>,
    split: Vec<usize>,
    off_col: Vec<usize>,
    off_val: Vec<f64>,
    pin_ptr: Vec<usize>,
    pin_local: Vec<usize>,
    pin_val: Vec<f64>,
}

struct PcgScratch {
    residual: Vec<f64>,
    precond: Vec<f64>,
    dir: Vec<f64>,
    mat_dir: Vec<f64>,
}

impl PcgScratch {
    fn new(size: usize) -> Self {
        Self {
            residual: vec![0.0; size],
            precond: vec![0.0; size],
            dir: vec![0.0; size],
            mat_dir: vec![0.0; size],
        }
    }
}

/// Builds deterministic positive-weight shell graphs for every connected component in one pass.
#[must_use]
pub fn build_graphs(mesh: &Mesh, twins: &[u32], shells: &[Vec<usize>], shell_of: &[Option<usize>]) -> Vec<ShellGraph> {
    let mut local_of = vec![0_usize; twins.len()];
    for rows in shells {
        for (local, &global) in rows.iter().enumerate() {
            local_of[global] = local;
        }
    }
    if mesh.indices.is_empty() {
        build_curve_graphs(mesh, twins, shells, shell_of, &local_of)
    } else {
        build_triangle_graphs(mesh, twins, shells.len(), shell_of, &local_of)
    }
}

fn build_triangle_graphs(
    mesh: &Mesh,
    twins: &[u32],
    shell_count: usize,
    shell_of: &[Option<usize>],
    local_of: &[usize],
) -> Vec<ShellGraph> {
    let mut raw: Vec<Vec<(usize, usize, f64)>> = vec![Vec::new(); shell_count];
    for face in mesh.indices.iter() {
        let [ga, gb, gc] = face.map(|idx| twins[idx as usize] as usize);
        let Some(shell) = shell_of[ga] else {
            continue;
        };
        let [la, lb, lc] = [local_of[ga], local_of[gb], local_of[gc]];
        let [pa, pb, pc] = [ga, gb, gc].map(|idx| Vec3::from(mesh.positions[idx]).as_dvec3());
        let buf = &mut raw[shell];
        push_undirected(buf, lb, lc, half_cot(pb - pa, pc - pa));
        push_undirected(buf, lc, la, half_cot(pc - pb, pa - pb));
        push_undirected(buf, la, lb, half_cot(pa - pc, pb - pc));
    }
    raw.into_iter()
        .map(|mut entries| {
            entries.sort_by_key(|&(first, second, _)| (first, second));
            let mut edges = Vec::new();
            let mut iter = entries.into_iter();
            if let Some((mut cur_a, mut cur_b, mut acc)) = iter.next() {
                for (next_a, next_b, weight) in iter {
                    if next_a == cur_a && next_b == cur_b {
                        acc += weight;
                    } else {
                        edges.push((cur_a, cur_b, acc.clamp(MIN_EDGE_WEIGHT, MAX_EDGE_WEIGHT)));
                        cur_a = next_a;
                        cur_b = next_b;
                        acc = weight;
                    }
                }
                edges.push((cur_a, cur_b, acc.clamp(MIN_EDGE_WEIGHT, MAX_EDGE_WEIGHT)));
            }
            ShellGraph { edges }
        })
        .collect()
}

fn build_curve_graphs(
    mesh: &Mesh,
    twins: &[u32],
    shells: &[Vec<usize>],
    shell_of: &[Option<usize>],
    local_of: &[usize],
) -> Vec<ShellGraph> {
    let mut raw: Vec<Vec<(usize, usize)>> = vec![Vec::new(); shells.len()];
    for [raw_a, raw_b] in curve_edges(mesh) {
        let ga = twins[raw_a] as usize;
        let gb = twins[raw_b] as usize;
        if ga == gb {
            continue;
        }
        let Some(shell) = shell_of[ga] else {
            continue;
        };
        let la = local_of[ga];
        let lb = local_of[gb];
        raw[shell].push((la.min(lb), la.max(lb)));
    }
    raw.into_iter()
        .enumerate()
        .map(|(shell, mut pairs)| {
            pairs.sort_unstable();
            pairs.dedup();
            let rows = &shells[shell];
            let mut len_sum = 0.0_f64;
            let mut positive_count = 0_u32;
            let lengths: Vec<f64> = pairs
                .iter()
                .map(|&(first, second)| {
                    let pos_a = Vec3::from(mesh.positions[rows[first]]).as_dvec3();
                    let pos_b = Vec3::from(mesh.positions[rows[second]]).as_dvec3();
                    let len = pos_a.distance(pos_b);
                    if len > 0.0 && len.is_finite() {
                        len_sum += len;
                        positive_count += 1;
                        len
                    } else {
                        0.0
                    }
                })
                .collect();
            let mean_len = if positive_count > 0 {
                len_sum / f64::from(positive_count)
            } else {
                1.0
            };
            let min_len = CURVE_LEN_FLOOR_SCALE * mean_len;
            let edges = pairs
                .into_iter()
                .zip(lengths)
                .map(|((first, second), len)| {
                    let weight = (mean_len / len.max(min_len)).clamp(MIN_EDGE_WEIGHT, MAX_EDGE_WEIGHT);
                    (first, second, weight)
                })
                .collect();
            ShellGraph { edges }
        })
        .collect()
}

fn push_undirected(buf: &mut Vec<(usize, usize, f64)>, first: usize, second: usize, weight: f64) {
    if first != second {
        buf.push((first.min(second), first.max(second), weight));
    }
}

fn half_cot(edge_u: DVec3, edge_v: DVec3) -> f64 {
    let cross_len = edge_u.cross(edge_v).length();
    let scale = edge_u.length() * edge_v.length();
    if cross_len > COT_CROSS_TOL * scale {
        edge_u.dot(edge_v) / (2.0 * cross_len)
    } else {
        0.0
    }
}

fn same_frame(scale_a: f64, rot_a: DMat3, scale_b: f64, rot_b: DMat3) -> bool {
    if (scale_a - scale_b).abs() > FRAME_DEDUP_TOL {
        return false;
    }
    let diff = rot_a - rot_b;
    let frob_sq = diff.x_axis.length_squared() + diff.y_axis.length_squared() + diff.z_axis.length_squared();
    frob_sq <= FRAME_DEDUP_TOL * FRAME_DEDUP_TOL
}

fn fit_group_frame(samples: &[(Vec3, Vec3)]) -> (f64, DMat3) {
    let Ok(fit) = Similarity::fit(samples) else {
        return (1.0, DMat3::IDENTITY);
    };
    let matrix = crate::follow::stabilized_prior(samples, fit.matrix()) + DMat3::IDENTITY;
    let det = matrix.determinant();
    if !det.is_finite() || det <= DET_FLOOR {
        return (1.0, DMat3::IDENTITY);
    }
    let scale = det.cbrt();
    let rot = polar_rotation(matrix);
    if !scale.is_finite() || !rot.is_finite() {
        return (1.0, DMat3::IDENTITY);
    }
    if same_frame(scale, rot, 1.0, DMat3::IDENTITY) {
        return (1.0, DMat3::IDENTITY);
    }
    (scale, rot)
}

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs).fold(0.0, |acc, (&a, &b)| a.mul_add(b, acc))
}

impl FreeLaplacian {
    fn build(graph: &ShellGraph, free_of: &[Option<usize>], n_free: usize) -> Self {
        let mut diag = vec![0.0_f64; n_free];
        let mut free_counts = vec![0_usize; n_free];
        let mut pin_counts = vec![0_usize; n_free];
        for &(first, second, weight) in &graph.edges {
            match (free_of[first], free_of[second]) {
                (Some(fi), Some(fj)) => {
                    diag[fi] += weight;
                    diag[fj] += weight;
                    free_counts[fi] += 1;
                    free_counts[fj] += 1;
                }
                (Some(fi), None) => {
                    diag[fi] += weight;
                    pin_counts[fi] += 1;
                }
                (None, Some(fj)) => {
                    diag[fj] += weight;
                    pin_counts[fj] += 1;
                }
                (None, None) => {}
            }
        }
        let mut row_ptr = Vec::with_capacity(n_free + 1);
        let mut pin_ptr = Vec::with_capacity(n_free + 1);
        row_ptr.push(0);
        pin_ptr.push(0);
        for (&fc, &pc) in free_counts.iter().zip(&pin_counts) {
            row_ptr.push(row_ptr[row_ptr.len() - 1] + fc);
            pin_ptr.push(pin_ptr[pin_ptr.len() - 1] + pc);
        }
        let total_off = row_ptr[n_free];
        let total_pin = pin_ptr[n_free];
        let mut off_col = vec![0_usize; total_off];
        let mut off_val = vec![0.0_f64; total_off];
        let mut pin_local = vec![0_usize; total_pin];
        let mut pin_val = vec![0.0_f64; total_pin];
        let mut free_cursor = row_ptr[..n_free].to_vec();
        let mut pin_cursor = pin_ptr[..n_free].to_vec();
        for &(first, second, weight) in &graph.edges {
            match (free_of[first], free_of[second]) {
                (Some(fi), Some(fj)) => {
                    let slot_i = free_cursor[fi];
                    off_col[slot_i] = fj;
                    off_val[slot_i] = weight;
                    free_cursor[fi] += 1;
                    let slot_j = free_cursor[fj];
                    off_col[slot_j] = fi;
                    off_val[slot_j] = weight;
                    free_cursor[fj] += 1;
                }
                (Some(fi), None) => {
                    let slot = pin_cursor[fi];
                    pin_local[slot] = second;
                    pin_val[slot] = weight;
                    pin_cursor[fi] += 1;
                }
                (None, Some(fj)) => {
                    let slot = pin_cursor[fj];
                    pin_local[slot] = first;
                    pin_val[slot] = weight;
                    pin_cursor[fj] += 1;
                }
                (None, None) => {}
            }
        }
        let split = (0..n_free)
            .map(|row| {
                let start = row_ptr[row];
                let end = row_ptr[row + 1];
                debug_assert!(off_col[start..end].windows(2).all(|pair| pair[0] < pair[1]));
                start + off_col[start..end].partition_point(|&col| col < row)
            })
            .collect();
        let inv_diag = diag
            .iter()
            .map(|&val| if val > 0.0 { val.recip() } else { 0.0 })
            .collect();
        Self {
            n_free,
            diag,
            inv_diag,
            row_ptr,
            split,
            off_col,
            off_val,
            pin_ptr,
            pin_local,
            pin_val,
        }
    }

    fn mul(&self, vec: &[f64], out: &mut [f64]) {
        for (row, (&diag_val, slot)) in self.diag.iter().zip(out.iter_mut()).enumerate() {
            let mut acc = diag_val * vec[row];
            let range = self.row_ptr[row]..self.row_ptr[row + 1];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                acc = (-weight).mul_add(vec[col], acc);
            }
            *slot = acc;
        }
    }

    fn apply_ssor(&self, rhs: &[f64], out: &mut [f64]) {
        for row in 0..self.n_free {
            let mut sum = rhs[row];
            let range = self.row_ptr[row]..self.split[row];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                sum = weight.mul_add(out[col], sum);
            }
            out[row] = sum * self.inv_diag[row];
        }
        for row in (0..self.n_free).rev() {
            let mut sum = 0.0;
            let range = self.split[row]..self.row_ptr[row + 1];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                sum = weight.mul_add(out[col], sum);
            }
            out[row] = sum.mul_add(self.inv_diag[row], out[row]);
        }
    }

    fn solve_pcg(&self, rhs: &[f64], sol: &mut [f64], scratch: &mut PcgScratch) {
        sol.fill(0.0);
        let rhs_norm_sq = dot(rhs, rhs);
        if rhs_norm_sq == 0.0 || !rhs_norm_sq.is_finite() {
            return;
        }
        let tol_sq = PCG_REL_TOL_SQ * rhs_norm_sq;
        scratch.residual.copy_from_slice(rhs);
        self.apply_ssor(&scratch.residual, &mut scratch.precond);
        scratch.dir.copy_from_slice(&scratch.precond);
        let mut rz = dot(&scratch.residual, &scratch.precond);
        let max_iters = (2 * self.n_free).clamp(MIN_PCG_ITERS, MAX_PCG_ITERS);
        for _ in 0..max_iters {
            if rz <= 0.0 || !rz.is_finite() {
                break;
            }
            self.mul(&scratch.dir, &mut scratch.mat_dir);
            let pap = dot(&scratch.dir, &scratch.mat_dir);
            if pap <= 0.0 || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            let mut err_norm_sq = 0.0;
            for ((sol_i, res_i), (&dir_i, &ap_i)) in sol
                .iter_mut()
                .zip(scratch.residual.iter_mut())
                .zip(scratch.dir.iter().zip(&scratch.mat_dir))
            {
                *sol_i = alpha.mul_add(dir_i, *sol_i);
                let next_res = (-alpha).mul_add(ap_i, *res_i);
                *res_i = next_res;
                err_norm_sq = next_res.mul_add(next_res, err_norm_sq);
            }
            if err_norm_sq <= tol_sq {
                break;
            }
            self.apply_ssor(&scratch.residual, &mut scratch.precond);
            let rz_next = dot(&scratch.residual, &scratch.precond);
            if rz_next <= 0.0 || !rz_next.is_finite() {
                break;
            }
            let beta = rz_next / rz;
            for (dir_i, &prec_i) in scratch.dir.iter_mut().zip(&scratch.precond) {
                *dir_i = beta.mul_add(*dir_i, prec_i);
            }
            rz = rz_next;
        }
    }
}

/// Solves mesh-intrinsic harmonic-rotation Poisson displacements for one connected shell.
#[must_use]
pub fn solve_shell(
    mesh: &Mesh,
    rows: &[usize],
    graph: &ShellGraph,
    pinned: &[Option<(DVec3, Option<usize>)>],
    group_samples: &BTreeMap<usize, Vec<(Vec3, Vec3)>>,
) -> Vec<DVec3> {
    let n_verts = rows.len();
    let positions: Vec<DVec3> = rows
        .iter()
        .map(|&global| Vec3::from(mesh.positions[global]).as_dvec3())
        .collect();
    let group_frames: BTreeMap<usize, (f64, DMat3)> = group_samples
        .iter()
        .map(|(&group, samples)| (group, fit_group_frame(samples)))
        .collect();

    let mut classes: Vec<TransformClass> = Vec::new();
    let mut free_of = vec![None; n_verts];
    let mut local_of_free = Vec::new();
    let mut pin_disps = vec![DVec3::ZERO; n_verts];
    let mut pin_class: Vec<Option<usize>> = vec![None; n_verts];
    let mut pin_count = 0_usize;

    for (local, &global) in rows.iter().enumerate() {
        if let Some((delta, group)) = pinned[global] {
            pin_disps[local] = delta;
            pin_count += 1;
            if let Some(gid) = group {
                let (scale, rot) = group_frames.get(&gid).copied().unwrap_or((1.0, DMat3::IDENTITY));
                let cls_idx = classes
                    .iter()
                    .position(|cls| same_frame(cls.scale, cls.rot, scale, rot))
                    .unwrap_or_else(|| {
                        let idx = classes.len();
                        classes.push(TransformClass {
                            scale,
                            rot,
                            gradient: rot * scale - DMat3::IDENTITY,
                        });
                        idx
                    });
                pin_class[local] = Some(cls_idx);
            }
        } else {
            free_of[local] = Some(local_of_free.len());
            local_of_free.push(local);
        }
    }

    if pin_count == 0 {
        return vec![DVec3::ZERO; n_verts];
    }
    if local_of_free.is_empty() {
        return pin_disps;
    }

    if classes.len() <= 1 {
        let gradient = classes.first().map_or(DMat3::ZERO, |cls| cls.gradient);
        return solve_single_class(graph, &positions, &free_of, &local_of_free, &pin_disps, gradient);
    }

    solve_multi_class(
        graph,
        &positions,
        &free_of,
        &local_of_free,
        &pin_disps,
        &pin_class,
        &classes,
    )
}

fn solve_single_class(
    graph: &ShellGraph,
    positions: &[DVec3],
    free_of: &[Option<usize>],
    local_of_free: &[usize],
    pin_disps: &[DVec3],
    gradient: DMat3,
) -> Vec<DVec3> {
    let mut first_residual = None;
    let mut max_disp = 0.0_f64;
    for (local, &is_free) in free_of.iter().enumerate() {
        if is_free.is_none() {
            let disp = pin_disps[local];
            max_disp = max_disp.max(disp.length());
            if first_residual.is_none() {
                first_residual = Some(disp - gradient * positions[local]);
            }
        }
    }
    let anchor_res = first_residual.unwrap_or(DVec3::ZERO);
    let tol = CONSTANT_RESIDUAL_TOL * (1.0 + max_disp);
    let is_constant = free_of.iter().enumerate().all(|(local, &is_free)| {
        is_free.is_some() || (pin_disps[local] - gradient * positions[local] - anchor_res).length() <= tol
    });
    if is_constant {
        return free_of
            .iter()
            .enumerate()
            .map(|(local, &is_free)| {
                if is_free.is_some() {
                    anchor_res + gradient * positions[local]
                } else {
                    pin_disps[local]
                }
            })
            .collect();
    }

    let n_free = local_of_free.len();
    let lap = FreeLaplacian::build(graph, free_of, n_free);
    let mut rhs_x = vec![0.0_f64; n_free];
    let mut rhs_y = vec![0.0_f64; n_free];
    let mut rhs_z = vec![0.0_f64; n_free];
    for fi in 0..n_free {
        let mut rhs = DVec3::ZERO;
        let range = lap.pin_ptr[fi]..lap.pin_ptr[fi + 1];
        for (&pin_v, &weight) in lap.pin_local[range.clone()].iter().zip(&lap.pin_val[range]) {
            let residual = pin_disps[pin_v] - gradient * positions[pin_v];
            rhs += residual * weight;
        }
        rhs_x[fi] = rhs.x;
        rhs_y[fi] = rhs.y;
        rhs_z[fi] = rhs.z;
    }

    let mut scratch = PcgScratch::new(n_free);
    let mut sol_x = vec![0.0_f64; n_free];
    let mut sol_y = vec![0.0_f64; n_free];
    let mut sol_z = vec![0.0_f64; n_free];
    lap.solve_pcg(&rhs_x, &mut sol_x, &mut scratch);
    lap.solve_pcg(&rhs_y, &mut sol_y, &mut scratch);
    lap.solve_pcg(&rhs_z, &mut sol_z, &mut scratch);

    let mut out = pin_disps.to_vec();
    for (fi, &local) in local_of_free.iter().enumerate() {
        out[local] = gradient * positions[local] + DVec3::new(sol_x[fi], sol_y[fi], sol_z[fi]);
    }
    out
}

fn solve_multi_class(
    graph: &ShellGraph,
    positions: &[DVec3],
    free_of: &[Option<usize>],
    local_of_free: &[usize],
    pin_disps: &[DVec3],
    pin_class: &[Option<usize>],
    classes: &[TransformClass],
) -> Vec<DVec3> {
    let n_free = local_of_free.len();
    let lap = FreeLaplacian::build(graph, free_of, n_free);
    let mut scratch = PcgScratch::new(n_free);
    let has_position_only_pins = free_of
        .iter()
        .zip(pin_class)
        .any(|(free_idx, cls)| free_idx.is_none() && cls.is_none());
    let gradients = if has_position_only_pins {
        let mut weight_free_of = vec![None; positions.len()];
        let mut local_of_weight_free = Vec::new();
        for (local, &cls) in pin_class.iter().enumerate() {
            if cls.is_none() {
                weight_free_of[local] = Some(local_of_weight_free.len());
                local_of_weight_free.push(local);
            }
        }
        let weight_lap = FreeLaplacian::build(graph, &weight_free_of, local_of_weight_free.len());
        let mut weight_scratch = PcgScratch::new(local_of_weight_free.len());
        let weights = solve_harmonic_weights(&weight_lap, pin_class, classes.len(), &mut weight_scratch);
        interpolate_gradients(positions.len(), &local_of_weight_free, pin_class, classes, &weights)
    } else {
        let weights = solve_harmonic_weights(&lap, pin_class, classes.len(), &mut scratch);
        interpolate_gradients(positions.len(), local_of_free, pin_class, classes, &weights)
    };

    let mut rhs_x = vec![0.0_f64; n_free];
    let mut rhs_y = vec![0.0_f64; n_free];
    let mut rhs_z = vec![0.0_f64; n_free];
    for (fi, &local_i) in local_of_free.iter().enumerate() {
        let pos_i = positions[local_i];
        let grad_i = gradients[local_i];
        let mut rhs = DVec3::ZERO;
        let off_range = lap.row_ptr[fi]..lap.row_ptr[fi + 1];
        for (&fj, &weight) in lap.off_col[off_range.clone()].iter().zip(&lap.off_val[off_range]) {
            let local_j = local_of_free[fj];
            let avg_grad = (grad_i + gradients[local_j]) * 0.5;
            rhs += avg_grad * (pos_i - positions[local_j]) * weight;
        }
        let pin_range = lap.pin_ptr[fi]..lap.pin_ptr[fi + 1];
        for (&local_j, &weight) in lap.pin_local[pin_range.clone()].iter().zip(&lap.pin_val[pin_range]) {
            let avg_grad = (grad_i + gradients[local_j]) * 0.5;
            rhs += (pin_disps[local_j] + avg_grad * (pos_i - positions[local_j])) * weight;
        }
        rhs_x[fi] = rhs.x;
        rhs_y[fi] = rhs.y;
        rhs_z[fi] = rhs.z;
    }

    let mut sol_x = vec![0.0_f64; n_free];
    let mut sol_y = vec![0.0_f64; n_free];
    let mut sol_z = vec![0.0_f64; n_free];
    lap.solve_pcg(&rhs_x, &mut sol_x, &mut scratch);
    lap.solve_pcg(&rhs_y, &mut sol_y, &mut scratch);
    lap.solve_pcg(&rhs_z, &mut sol_z, &mut scratch);

    let mut out = pin_disps.to_vec();
    for (fi, &local) in local_of_free.iter().enumerate() {
        out[local] = DVec3::new(sol_x[fi], sol_y[fi], sol_z[fi]);
    }
    out
}

fn solve_harmonic_weights(
    lap: &FreeLaplacian,
    pin_class: &[Option<usize>],
    class_count: usize,
    scratch: &mut PcgScratch,
) -> Vec<Vec<f64>> {
    let n_free = lap.n_free;
    let mut weights = vec![vec![0.0_f64; n_free]; class_count];
    let mut rhs = vec![0.0_f64; n_free];
    for (cls_idx, cls_weights) in weights[..(class_count - 1)].iter_mut().enumerate() {
        for (fi, slot) in rhs.iter_mut().enumerate() {
            let range = lap.pin_ptr[fi]..lap.pin_ptr[fi + 1];
            let mut sum = 0.0;
            for (&pin_v, &weight) in lap.pin_local[range.clone()].iter().zip(&lap.pin_val[range]) {
                if pin_class[pin_v] == Some(cls_idx) {
                    sum += weight;
                }
            }
            *slot = sum;
        }
        lap.solve_pcg(&rhs, cls_weights, scratch);
    }

    for fi in 0..n_free {
        let mut sum_prev = 0.0;
        for cls_weights in &weights[..(class_count - 1)] {
            sum_prev += cls_weights[fi];
        }
        weights[class_count - 1][fi] = 1.0 - sum_prev;
        let mut total = 0.0;
        for cls_weights in &mut weights {
            let clamped = cls_weights[fi].clamp(0.0, 1.0);
            cls_weights[fi] = clamped;
            total += clamped;
        }
        if total > 0.0 {
            let inv_total = total.recip();
            for cls_weights in &mut weights {
                cls_weights[fi] *= inv_total;
            }
        } else {
            weights[0][fi] = 1.0;
        }
    }
    weights
}

fn interpolate_gradients(
    n_verts: usize,
    local_of_weight_free: &[usize],
    pin_class: &[Option<usize>],
    classes: &[TransformClass],
    weights: &[Vec<f64>],
) -> Vec<DMat3> {
    let mut gradients = vec![DMat3::ZERO; n_verts];
    for (local, &cls_opt) in pin_class.iter().enumerate() {
        if let Some(cls) = cls_opt {
            gradients[local] = classes[cls].gradient;
        }
    }
    let log_scales: Vec<f64> = classes.iter().map(|cls| cls.scale.ln()).collect();
    if classes.len() == 2 {
        let q0 = DQuat::from_mat3(&classes[0].rot).normalize();
        let raw_q1 = DQuat::from_mat3(&classes[1].rot).normalize();
        let q1 = if q0.dot(raw_q1) < 0.0 { -raw_q1 } else { raw_q1 };
        for (wi, &local) in local_of_weight_free.iter().enumerate() {
            let w0 = weights[0][wi];
            let w1 = weights[1][wi];
            let scale = w0.mul_add(log_scales[0], w1 * log_scales[1]).exp();
            let rot = DMat3::from_quat(q0.slerp(q1, w1));
            gradients[local] = rot * scale - DMat3::IDENTITY;
        }
        return gradients;
    }

    for (wi, &local) in local_of_weight_free.iter().enumerate() {
        let mut log_scale = 0.0;
        let mut blend = DMat3::ZERO;
        let mut best_idx = 0;
        let mut best_weight = -1.0;
        for (cls_idx, cls) in classes.iter().enumerate() {
            let weight = weights[cls_idx][wi];
            log_scale = weight.mul_add(log_scales[cls_idx], log_scale);
            blend += cls.rot * weight;
            if weight > best_weight {
                best_weight = weight;
                best_idx = cls_idx;
            }
        }
        let scale = log_scale.exp();
        let rot = if blend.determinant() > BLEND_DET_FLOOR {
            polar_rotation(blend)
        } else {
            classes[best_idx].rot
        };
        gradients[local] = rot * scale - DMat3::IDENTITY;
    }
    gradients
}
