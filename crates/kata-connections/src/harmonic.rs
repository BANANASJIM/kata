//! Harmonic-rotation Poisson solver for mesh-intrinsic soft follow on one connected shell.
use glam::{DMat3, DQuat, DVec3, Vec3};
use kata_kernel::fair::WeightedTri;
use kata_kernel::field::{Similarity, curve_edges};
use kata_kernel::laplacian::{FreeLaplacian, PcgScratch, half_cot};
use kata_lib::linalg::polar_rotation;
use kata_model::Mesh;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BinaryHeap};

const MIN_EDGE_WEIGHT: f64 = 1e-3;
const MAX_EDGE_WEIGHT: f64 = 1e3;
const FRAME_DEDUP_TOL: f64 = 1e-10;
const CONSTANT_RESIDUAL_TOL: f64 = 1e-11;
const DET_FLOOR: f64 = 1e-12;
const BLEND_DET_FLOOR: f64 = 1e-6;
const CURVE_LEN_FLOOR_SCALE: f64 = 1e-6;

/// Weighted undirected graph on one connected shell's local vertices (`0..rows.len()`).
pub struct ShellGraph {
    /// Sorted unique undirected edges `(first, second, weight)` with `first < second`
    /// and strictly positive clamped `weight`.
    edges: Vec<(usize, usize, f64)>,
}

impl ShellGraph {
    /// Builds a cotangent-weighted `ShellGraph` from local vertex positions and local triangle indices.
    #[must_use]
    pub(crate) fn from_local_triangles(positions: &[DVec3], faces: &[[usize; 3]]) -> Self {
        Self::from_weighted_triangles(positions, faces.iter().map(|&verts| WeightedTri { verts, scale: 1. }))
    }

    pub(crate) fn from_weighted_triangles(
        positions: &[DVec3],
        faces: impl ExactSizeIterator<Item = WeightedTri>,
    ) -> Self {
        let mut entries = Vec::with_capacity(faces.len() * 3);
        for WeightedTri {
            verts: [la, lb, lc],
            scale,
        } in faces
        {
            let [pa, pb, pc] = [positions[la], positions[lb], positions[lc]];
            push_undirected(&mut entries, lb, lc, scale * half_cot(pb - pa, pc - pa));
            push_undirected(&mut entries, lc, la, scale * half_cot(pc - pb, pa - pb));
            push_undirected(&mut entries, la, lb, scale * half_cot(pa - pc, pb - pc));
        }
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
        Self { edges }
    }

    /// Builds a length-weighted `ShellGraph` from local vertex positions and local undirected curve edges.
    #[must_use]
    pub(crate) fn from_local_curves(positions: &[DVec3], mut pairs: Vec<(usize, usize)>) -> Self {
        pairs.sort_unstable();
        pairs.dedup();
        let mut len_sum = 0.0_f64;
        let mut positive_count = 0_u32;
        let lengths: Vec<f64> = pairs
            .iter()
            .map(|&(first, second)| {
                let len = positions[first].distance(positions[second]);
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
        Self { edges }
    }

    /// Sorted unique undirected edges `(first, second, weight)` with `first < second`.
    #[must_use]
    pub fn edges(&self) -> &[(usize, usize, f64)] {
        &self.edges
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

/// Computes bounded multi-source Dijkstra distances along graph edges using Euclidean edge lengths.
#[must_use]
pub fn intrinsic_distances<N>(
    positions: &[DVec3],
    adj: &[Vec<N>],
    neighbor: impl Fn(&N) -> usize,
    seeds: &[usize],
    limit_m: f64,
) -> Vec<f64> {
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
        for edge in &adj[u] {
            let v = neighbor(edge);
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

#[derive(Clone, Copy)]
struct TransformClass {
    scale: f64,
    rot: DMat3,
    gradient: DMat3,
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
    let lap = FreeLaplacian::build(&graph.edges, free_of, n_free, None);
    let mut rhs_x = vec![0.0_f64; n_free];
    let mut rhs_y = vec![0.0_f64; n_free];
    let mut rhs_z = vec![0.0_f64; n_free];
    for fi in 0..n_free {
        let mut rhs = DVec3::ZERO;
        for (pin_v, weight) in lap.pin_neighbors(fi) {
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
    let lap = FreeLaplacian::build(&graph.edges, free_of, n_free, None);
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
        let weight_lap = FreeLaplacian::build(&graph.edges, &weight_free_of, local_of_weight_free.len(), None);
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
        for (fj, weight) in lap.free_neighbors(fi) {
            let local_j = local_of_free[fj];
            let avg_grad = (grad_i + gradients[local_j]) * 0.5;
            rhs += avg_grad * (pos_i - positions[local_j]) * weight;
        }
        for (local_j, weight) in lap.pin_neighbors(fi) {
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
    let n_free = lap.n_free();
    let mut weights = vec![vec![0.0_f64; n_free]; class_count];
    let mut rhs = vec![0.0_f64; n_free];
    for (cls_idx, cls_weights) in weights[..(class_count - 1)].iter_mut().enumerate() {
        for (fi, slot) in rhs.iter_mut().enumerate() {
            let mut sum = 0.0;
            for (pin_v, weight) in lap.pin_neighbors(fi) {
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
