//! Implicit SPD screened biharmonic curve fairing and discrete arc-length curvature diagnostics.

use glam::DVec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::rmf::{compute_vertex_rmf, transport_graph_normals};
use super::{CurveGraph, Segment, discrete_turn_curvature, to_f32};

const MIN_LEN: f64 = 1e-9;
const MIN_EDGE_RATIO: f64 = 0.05;
const MIN_WEIGHT: f64 = 1e-6;
const INFLECTION_SIN_TOL: f64 = 1e-5;
const INFLECTION_DOT_TOL: f64 = -1e-6;
const FREE_TANGENT_PENALTY: f64 = 1e4;
const ARCH_BISECT_ITERS: usize = 48;
const MAX_DYNAMIC_ARCH_SCALE: f64 = 1e6;
const DEFAULT_LAPLACIAN_RATIO: f64 = 0.25;
const DEFAULT_BIHARMONIC_RATIO: f64 = 40.0;

const fn default_smooth() -> f64 {
    0.25
}
const fn default_true() -> bool {
    true
}
fn default_transport() -> String {
    "rmf".to_owned()
}

/// Parameters for [`curve_fair`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
#[allow(clippy::struct_excessive_bools)]
pub struct FairSpec {
    #[serde(default = "default_smooth")]
    pub smooth: f64,
    #[serde(default)]
    pub laplacian_weight: Option<f64>,
    #[serde(default)]
    pub biharmonic_weight: Option<f64>,
    #[serde(default = "default_true")]
    pub pin_roots: bool,
    #[serde(default)]
    pub pin_tips: bool,
    #[serde(default = "default_true")]
    pub pin_junctions: bool,
    #[serde(default)]
    pub pin_tangents: bool,
    #[serde(default)]
    pub weights: Option<Vec<f64>>,
    #[serde(default = "default_true")]
    pub fair_attributes: bool,
    #[serde(default = "default_true")]
    pub preserve_length: bool,
    #[serde(default = "default_transport")]
    pub transport: String,
}

/// Structured receipt returned by [`curve_fair`].
#[derive(Clone, Debug, Serialize)]
pub struct FairReport {
    pub vertices: usize,
    pub chains_faired: usize,
    pub max_curvature_before: f64,
    pub max_curvature_after: f64,
    pub curvature_variation_before: f64,
    pub curvature_variation_after: f64,
    pub min_turn_cos_before: f64,
    pub min_turn_cos_after: f64,
    pub max_displacement_m: f64,
    pub preserved_length: bool,
    pub transport: String,
}

/// Per-chain discrete curvature summary returned by [`curve_curvature`].
#[derive(Clone, Debug, Serialize)]
pub struct ChainCurvatureReport {
    pub chain_index: usize,
    pub point_count: usize,
    pub arc_length_m: f64,
    pub max_curvature: f64,
    pub mean_curvature: f64,
    pub curvature_variation: f64,
    pub min_turn_cos: f64,
    pub inflection_count: usize,
    pub worst_point_id: Option<u64>,
    pub worst_kink_deg: f64,
}

/// Read-only discrete curvature diagnostic report returned by [`curve_curvature`].
#[derive(Clone, Debug, Serialize)]
pub struct CurvatureReport {
    pub chain_count: usize,
    pub interior_points: usize,
    pub max_curvature: f64,
    pub mean_curvature: f64,
    pub curvature_variation: f64,
    pub min_turn_cos: f64,
    pub inflection_count: usize,
    pub worst_point_id: Option<u64>,
    pub worst_kink_deg: f64,
    pub chains: Vec<ChainCurvatureReport>,
}

/// Symmetric pentadiagonal matrix stored by main diagonal and two subdiagonals (`d0`, `d1`, `d2`).
#[derive(Clone, Debug)]
struct PentadiagonalSpd {
    n: usize,
    d0: Vec<f64>,
    d1: Vec<f64>,
    d2: Vec<f64>,
}

/// Factored `L D L^T` form of a symmetric positive definite pentadiagonal matrix.
#[derive(Clone, Debug)]
struct PentadiagonalLdlt {
    n: usize,
    diag: Vec<f64>,
    l1: Vec<f64>,
    l2: Vec<f64>,
}

impl PentadiagonalSpd {
    fn zeros(n: usize) -> Self {
        Self {
            n,
            d0: vec![0.0; n],
            d1: vec![0.0; n.saturating_sub(1)],
            d2: vec![0.0; n.saturating_sub(2)],
        }
    }

    fn add_sym(&mut self, i: usize, j: usize, value: f64) {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        match r - c {
            0 => self.d0[c] += value,
            1 => self.d1[c] += value,
            2 => self.d2[c] += value,
            _ => {}
        }
    }

    fn get(&self, i: usize, j: usize) -> f64 {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        match r - c {
            0 => self.d0[c],
            1 => self.d1[c],
            2 => self.d2[c],
            _ => 0.0,
        }
    }

    fn set_sym(&mut self, i: usize, j: usize, value: f64) {
        let (r, c) = if i >= j { (i, j) } else { (j, i) };
        match r - c {
            0 => self.d0[c] = value,
            1 => self.d1[c] = value,
            2 => self.d2[c] = value,
            _ => {}
        }
    }

    /// Eliminates pinned rows/columns cleanly while preserving symmetry and pentadiagonal sparsity.
    fn apply_dirichlet_pins(&mut self, pinned: &[bool], rhs_cols: &mut [Vec<f64>], targets: &[Vec<f64>]) {
        for i in 0..self.n {
            if !pinned[i] {
                continue;
            }
            let start = i.saturating_sub(2);
            let end = (i + 2).min(self.n - 1);
            for j in start..=end {
                if j == i {
                    continue;
                }
                let a_ji = self.get(j, i);
                if a_ji != 0.0 && !pinned[j] {
                    for (rhs, target) in rhs_cols.iter_mut().zip(targets) {
                        rhs[j] = a_ji.mul_add(-target[i], rhs[j]);
                    }
                }
                self.set_sym(j, i, 0.0);
            }
            self.d0[i] = 1.0;
            for (rhs, target) in rhs_cols.iter_mut().zip(targets) {
                rhs[i] = target[i];
            }
        }
    }

    fn factor_ldlt(&self) -> Result<PentadiagonalLdlt, String> {
        let n = self.n;
        let mut diag = vec![0.0_f64; n];
        let mut l1 = vec![0.0_f64; n];
        let mut l2 = vec![0.0_f64; n];

        for i in 0..n {
            if i >= 2 {
                l2[i] = self.d2[i - 2] / diag[i - 2];
            }
            if i >= 1 {
                let sub = if i >= 2 { l2[i] * diag[i - 2] * l1[i - 1] } else { 0.0 };
                l1[i] = (self.d1[i - 1] - sub) / diag[i - 1];
            }
            let mut d = self.d0[i];
            if i >= 1 {
                d = (l1[i] * l1[i]).mul_add(-diag[i - 1], d);
            }
            if i >= 2 {
                d = (l2[i] * l2[i]).mul_add(-diag[i - 2], d);
            }
            if !d.is_finite() || d <= 1e-15 {
                return Err(format!(
                    "screened biharmonic matrix is not strictly positive definite at row {i} (pivot={d})"
                ));
            }
            diag[i] = d;
        }

        Ok(PentadiagonalLdlt { n, diag, l1, l2 })
    }
}

impl PentadiagonalLdlt {
    fn solve(&self, rhs: &[f64]) -> Vec<f64> {
        let n = self.n;
        let mut y = vec![0.0_f64; n];
        for i in 0..n {
            let mut val = rhs[i];
            if i >= 1 {
                val = self.l1[i].mul_add(-y[i - 1], val);
            }
            if i >= 2 {
                val = self.l2[i].mul_add(-y[i - 2], val);
            }
            y[i] = val;
        }
        let mut x = vec![0.0_f64; n];
        for i in (0..n).rev() {
            let mut val = y[i] / self.diag[i];
            if i + 1 < n {
                val = self.l1[i + 1].mul_add(-x[i + 1], val);
            }
            if i + 2 < n {
                val = self.l2[i + 2].mul_add(-x[i + 2], val);
            }
            x[i] = val;
        }
        x
    }
}

fn is_worse_kink(kink: f64, kappa: f64, pid: u64, cur_kink: f64, cur_kappa: f64, cur_id: Option<u64>) -> bool {
    cur_id.is_none()
        || kink > cur_kink + 1e-12
        || ((kink - cur_kink).abs() <= 1e-12
            && (kappa > cur_kappa + 1e-12 || ((kappa - cur_kappa).abs() <= 1e-12 && cur_id.is_some_and(|w| pid < w))))
}

#[allow(clippy::cast_precision_loss)]
fn compute_chain_curvature(
    graph: &CurveGraph,
    seg: &Segment,
    chain_idx: usize,
    point_ids: Option<&[u64]>,
) -> (ChainCurvatureReport, usize, f64, f64) {
    let m = seg.vertices.len();
    let mut arc_len = 0.0_f64;
    for pair in seg.vertices.windows(2) {
        arc_len += graph.positions[pair[0]].distance(graph.positions[pair[1]]);
    }

    let mut kappas = Vec::with_capacity(m.saturating_sub(2));
    let mut max_kappa = 0.0_f64;
    let mut min_cos = 1.0_f64;
    let mut inflections = 0_usize;
    let mut worst_kink = 0.0_f64;
    let mut worst_kappa = -1.0_f64;
    let mut worst_id: Option<u64> = None;
    let mut prev_binormal: Option<DVec3> = None;

    for j in 1..m.saturating_sub(1) {
        let v_prev = seg.vertices[j - 1];
        let v_cur = seg.vertices[j];
        let v_next = seg.vertices[j + 1];
        let Some((kappa, kink_deg, cos_theta, t0, t1)) =
            discrete_turn_curvature(graph.positions[v_prev], graph.positions[v_cur], graph.positions[v_next])
        else {
            continue;
        };
        let pid = point_ids
            .and_then(|ids| ids.get(v_cur).copied())
            .unwrap_or(v_cur as u64);

        kappas.push(kappa);
        max_kappa = max_kappa.max(kappa);
        min_cos = min_cos.min(cos_theta);

        let cross = t0.cross(t1);
        let sin_theta = cross.length();
        if sin_theta > INFLECTION_SIN_TOL {
            let binormal = cross / sin_theta;
            if let Some(prev_b) = prev_binormal
                && prev_b.dot(binormal) < INFLECTION_DOT_TOL
            {
                inflections += 1;
            }
            prev_binormal = Some(binormal);
        }

        if is_worse_kink(kink_deg, kappa, pid, worst_kink, worst_kappa, worst_id) {
            worst_kink = kink_deg;
            worst_kappa = kappa;
            worst_id = Some(pid);
        }
    }

    let sum_kappa: f64 = kappas.iter().sum();
    let mean_kappa = if kappas.is_empty() {
        0.0
    } else {
        sum_kappa / (kappas.len() as f64)
    };
    let tv: f64 = kappas.windows(2).map(|w| (w[1] - w[0]).abs()).sum();
    let report = ChainCurvatureReport {
        chain_index: chain_idx,
        point_count: m,
        arc_length_m: arc_len,
        max_curvature: max_kappa,
        mean_curvature: mean_kappa,
        curvature_variation: tv,
        min_turn_cos: min_cos,
        inflection_count: inflections,
        worst_point_id: worst_id,
        worst_kink_deg: worst_kink,
    };
    (report, kappas.len(), sum_kappa, worst_kappa)
}

/// Evaluates exact discrete arc-length curvature diagnostics across all maximal unbranched chains.
#[allow(clippy::cast_precision_loss)]
fn compute_graph_curvature(graph: &CurveGraph, point_ids: Option<&[u64]>) -> CurvatureReport {
    let segments = graph.segments();
    let mut chains = Vec::with_capacity(segments.len());
    let mut total_interior = 0_usize;
    let mut sum_kappa = 0.0_f64;
    let mut global_max_kappa = 0.0_f64;
    let mut global_tv = 0.0_f64;
    let mut global_min_cos = 1.0_f64;
    let mut global_inflections = 0_usize;
    let mut global_worst_kink = 0.0_f64;
    let mut global_worst_kappa = -1.0_f64;
    let mut global_worst_id: Option<u64> = None;

    for (chain_idx, seg) in segments.iter().enumerate() {
        let (chain_rep, interior_n, chain_sum, chain_worst_kappa) =
            compute_chain_curvature(graph, seg, chain_idx, point_ids);
        total_interior += interior_n;
        sum_kappa += chain_sum;
        global_max_kappa = global_max_kappa.max(chain_rep.max_curvature);
        global_tv += chain_rep.curvature_variation;
        global_min_cos = global_min_cos.min(chain_rep.min_turn_cos);
        global_inflections += chain_rep.inflection_count;
        if let Some(cid) = chain_rep.worst_point_id
            && is_worse_kink(
                chain_rep.worst_kink_deg,
                chain_worst_kappa,
                cid,
                global_worst_kink,
                global_worst_kappa,
                global_worst_id,
            )
        {
            global_worst_kink = chain_rep.worst_kink_deg;
            global_worst_kappa = chain_worst_kappa;
            global_worst_id = Some(cid);
        }
        chains.push(chain_rep);
    }

    let mean_curvature = if total_interior == 0 {
        0.0
    } else {
        sum_kappa / (total_interior as f64)
    };

    CurvatureReport {
        chain_count: segments.len(),
        interior_points: total_interior,
        max_curvature: global_max_kappa,
        mean_curvature,
        curvature_variation: global_tv,
        min_turn_cos: global_min_cos,
        inflection_count: global_inflections,
        worst_point_id: global_worst_id,
        worst_kink_deg: global_worst_kink,
        chains,
    }
}

/// Computes read-only discrete arc-length curvature diagnostics across every curve chain.
pub fn curve_curvature(mesh: &Mesh) -> Result<CurvatureReport, String> {
    let graph = CurveGraph::from_mesh(mesh)?;
    Ok(compute_graph_curvature(&graph, mesh.point_ids.as_deref()))
}

fn validate_fair_spec(spec: &FairSpec, n_vertices: usize) -> Result<(f64, f64), String> {
    if !spec.smooth.is_finite() || spec.smooth < 0.0 {
        return Err(format!("smooth must be finite and nonnegative, got {}", spec.smooth));
    }
    if let Some(lw) = spec.laplacian_weight
        && (!lw.is_finite() || lw < 0.0)
    {
        return Err(format!("laplacian_weight must be finite and nonnegative, got {lw}"));
    }
    if let Some(bw) = spec.biharmonic_weight
        && (!bw.is_finite() || bw < 0.0)
    {
        return Err(format!("biharmonic_weight must be finite and nonnegative, got {bw}"));
    }
    if !matches!(spec.transport.as_str(), "rmf" | "none") {
        return Err(format!("transport must be 'rmf' or 'none', got {:?}", spec.transport));
    }
    if let Some(weights) = &spec.weights {
        if weights.len() != n_vertices {
            return Err(format!(
                "weights length {} does not match point count {n_vertices}",
                weights.len()
            ));
        }
        if weights.iter().any(|w| !w.is_finite() || !(0.0..=1.0).contains(w)) {
            return Err("weights must be finite and in [0, 1]".into());
        }
    }
    let alpha1 = spec.laplacian_weight.unwrap_or(DEFAULT_LAPLACIAN_RATIO * spec.smooth);
    let alpha2 = spec.biharmonic_weight.unwrap_or(DEFAULT_BIHARMONIC_RATIO * spec.smooth);
    Ok((alpha1, alpha2))
}

/// Builds the dimensionless arc-length-weighted SPD matrix `M + alpha1 * L1 + alpha2 * L2`.
#[allow(clippy::cast_precision_loss)]
fn build_chain_operator(pts: &[DVec3], seg_weights: &[f64], alpha1: f64, alpha2: f64) -> Option<PentadiagonalSpd> {
    let m = pts.len();
    if m < 3 {
        return None;
    }
    let edge_lens: Vec<f64> = pts.windows(2).map(|pair| pair[0].distance(pair[1])).collect();
    let total_len: f64 = edge_lens.iter().sum();
    if total_len <= MIN_LEN {
        return None;
    }
    let mean_h = total_len / (edge_lens.len() as f64);
    let h_norm: Vec<f64> = edge_lens.iter().map(|&l| (l / mean_h).max(MIN_EDGE_RATIO)).collect();

    let mut mat = PentadiagonalSpd::zeros(m);
    for (i, &w) in seg_weights.iter().enumerate() {
        let diag_w = if w > MIN_WEIGHT { 1.0 / w } else { 1.0 };
        mat.add_sym(i, i, diag_w);
    }

    if alpha1 > 0.0 {
        for (e, &h) in h_norm.iter().enumerate() {
            let w1 = alpha1 / h;
            mat.add_sym(e, e, w1);
            mat.add_sym(e + 1, e + 1, w1);
            mat.add_sym(e, e + 1, -w1);
        }
    }

    if alpha2 > 0.0 {
        for i in 1..(m - 1) {
            let h_prev = h_norm[i - 1];
            let h_next = h_norm[i];
            let s_bar = f64::midpoint(h_prev, h_next);
            let c_prev = 1.0 / (s_bar * h_prev);
            let c_next = 1.0 / (s_bar * h_next);
            let c_mid = -(c_prev + c_next);
            let w2 = alpha2 * s_bar;
            let coeffs = [(i - 1, c_prev), (i, c_mid), (i + 1, c_next)];
            for (idx_a, &(r, cr)) in coeffs.iter().enumerate() {
                for &(c, cc) in &coeffs[idx_a..] {
                    mat.add_sym(r, c, w2 * cr * cc);
                }
            }
        }
    }

    Some(mat)
}

#[derive(Clone, Debug)]
struct SegmentSolveResult {
    positions: Vec<DVec3>,
    widths: Vec<f64>,
    thicknesses: Vec<f64>,
    twists: Vec<f64>,
    faired: bool,
}

struct ChainPinFlags {
    pos_pinned: Vec<bool>,
    attr_pinned: Vec<bool>,
    free_root_tangent: bool,
    free_tip_tangent: bool,
}

fn segment_pin_flags(
    graph: &CurveGraph,
    seg: &Segment,
    seg_weights: &[f64],
    spec: &FairSpec,
    lock_junctions: bool,
) -> ChainPinFlags {
    let m = seg.vertices.len();
    let v_start = seg.vertices[0];
    let v_end = seg.vertices[m - 1];
    let start_is_root = graph.in_deg[v_start] == 0;
    let start_is_junction = graph.out_degree(v_start) >= 2;
    let end_is_tip = graph.out_degree(v_end) == 0;
    let end_is_junction = graph.out_degree(v_end) >= 2;

    let mut attr_pinned: Vec<bool> = seg_weights.iter().map(|&w| w <= MIN_WEIGHT).collect();
    if (start_is_root && spec.pin_roots) || (start_is_junction && lock_junctions) {
        attr_pinned[0] = true;
    }
    if (end_is_tip && spec.pin_tips) || (end_is_junction && lock_junctions) {
        attr_pinned[m - 1] = true;
    }

    let mut pos_pinned = attr_pinned.clone();
    let mut free_root_tangent = false;
    let mut free_tip_tangent = false;
    if spec.pin_tangents && m >= 3 {
        if start_is_root {
            if pos_pinned[0] {
                pos_pinned[1] = true;
            } else {
                free_root_tangent = true;
            }
        }
        if end_is_tip {
            if pos_pinned[m - 1] {
                pos_pinned[m - 2] = true;
            } else {
                free_tip_tangent = true;
            }
        }
    }

    ChainPinFlags {
        pos_pinned,
        attr_pinned,
        free_root_tangent,
        free_tip_tangent,
    }
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn solve_segment(
    graph: &CurveGraph,
    seg: &Segment,
    seg_weights: &[f64],
    alpha1: f64,
    alpha2: f64,
    spec: &FairSpec,
    lock_junctions: bool,
    junction_pos_override: &[Option<DVec3>],
    junction_attr_override: &[Option<[f64; 3]>],
) -> Result<SegmentSolveResult, String> {
    let m = seg.vertices.len();
    let mut orig_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
    let mut orig_widths: Vec<f64> = seg.vertices.iter().map(|&v| f64::from(graph.widths[v])).collect();
    let mut orig_thick: Vec<f64> = seg.vertices.iter().map(|&v| f64::from(graph.thicknesses[v])).collect();
    let mut orig_twists: Vec<f64> = seg.vertices.iter().map(|&v| f64::from(graph.twists[v])).collect();

    if lock_junctions {
        for (local, &v) in seg.vertices.iter().enumerate() {
            if let Some(p) = junction_pos_override[v] {
                orig_pts[local] = p;
            }
            if let Some([w, th, tw]) = junction_attr_override[v] {
                orig_widths[local] = w;
                orig_thick[local] = th;
                orig_twists[local] = tw;
            }
        }
    }

    let flags = segment_pin_flags(graph, seg, seg_weights, spec, lock_junctions);
    let any_free_pos = flags.pos_pinned.iter().any(|&p| !p);
    let any_free_attr = spec.fair_attributes && flags.attr_pinned.iter().any(|&p| !p);
    if (alpha1 <= 0.0 && alpha2 <= 0.0) || (!any_free_pos && !any_free_attr) {
        return Ok(SegmentSolveResult {
            positions: orig_pts,
            widths: orig_widths,
            thicknesses: orig_thick,
            twists: orig_twists,
            faired: false,
        });
    }

    let Some(base_mat) = build_chain_operator(&orig_pts, seg_weights, alpha1, alpha2) else {
        return Ok(SegmentSolveResult {
            positions: orig_pts,
            widths: orig_widths,
            thicknesses: orig_thick,
            twists: orig_twists,
            faired: false,
        });
    };

    // Solve 3D coordinates.
    let solved_positions = if any_free_pos {
        let mut pos_mat = base_mat.clone();
        let targets = [
            orig_pts.iter().map(|p| p.x).collect::<Vec<_>>(),
            orig_pts.iter().map(|p| p.y).collect::<Vec<_>>(),
            orig_pts.iter().map(|p| p.z).collect::<Vec<_>>(),
        ];
        let mut rhs: Vec<Vec<f64>> = targets
            .iter()
            .map(|col| {
                col.iter()
                    .zip(seg_weights)
                    .map(|(&val, &w)| if w > MIN_WEIGHT { val / w } else { val })
                    .collect()
            })
            .collect();

        if flags.free_root_tangent && m >= 2 {
            let d0 = orig_pts[1] - orig_pts[0];
            pos_mat.add_sym(0, 0, FREE_TANGENT_PENALTY);
            pos_mat.add_sym(1, 1, FREE_TANGENT_PENALTY);
            pos_mat.add_sym(0, 1, -FREE_TANGENT_PENALTY);
            for (axis, delta) in [d0.x, d0.y, d0.z].into_iter().enumerate() {
                rhs[axis][0] = FREE_TANGENT_PENALTY.mul_add(-delta, rhs[axis][0]);
                rhs[axis][1] = FREE_TANGENT_PENALTY.mul_add(delta, rhs[axis][1]);
            }
        }
        if flags.free_tip_tangent && m >= 2 {
            let d_end = orig_pts[m - 1] - orig_pts[m - 2];
            pos_mat.add_sym(m - 2, m - 2, FREE_TANGENT_PENALTY);
            pos_mat.add_sym(m - 1, m - 1, FREE_TANGENT_PENALTY);
            pos_mat.add_sym(m - 2, m - 1, -FREE_TANGENT_PENALTY);
            for (axis, delta) in [d_end.x, d_end.y, d_end.z].into_iter().enumerate() {
                rhs[axis][m - 2] = FREE_TANGENT_PENALTY.mul_add(-delta, rhs[axis][m - 2]);
                rhs[axis][m - 1] = FREE_TANGENT_PENALTY.mul_add(delta, rhs[axis][m - 1]);
            }
        }

        pos_mat.apply_dirichlet_pins(&flags.pos_pinned, &mut rhs, &targets);
        let ldlt = pos_mat.factor_ldlt()?;
        let xs = ldlt.solve(&rhs[0]);
        let ys = ldlt.solve(&rhs[1]);
        let zs = ldlt.solve(&rhs[2]);
        (0..m).map(|i| DVec3::new(xs[i], ys[i], zs[i])).collect()
    } else {
        orig_pts
    };

    // Solve scalar curve attributes (width, thickness, twist) with non-negativity clamping on width/thickness.
    let (solved_widths, solved_thick, solved_twists) = if any_free_attr {
        let mut attr_mat = base_mat;
        let targets = [orig_widths, orig_thick, orig_twists];
        let mut rhs: Vec<Vec<f64>> = targets
            .iter()
            .map(|col| {
                col.iter()
                    .zip(seg_weights)
                    .map(|(&val, &w)| if w > MIN_WEIGHT { val / w } else { val })
                    .collect()
            })
            .collect();
        attr_mat.apply_dirichlet_pins(&flags.attr_pinned, &mut rhs, &targets);
        let ldlt = attr_mat.factor_ldlt()?;
        let widths: Vec<f64> = ldlt.solve(&rhs[0]).into_iter().map(|v| v.max(0.0)).collect();
        let thicknesses: Vec<f64> = ldlt.solve(&rhs[1]).into_iter().map(|v| v.max(0.0)).collect();
        let twists = ldlt.solve(&rhs[2]);
        (widths, thicknesses, twists)
    } else {
        (orig_widths, orig_thick, orig_twists)
    };

    Ok(SegmentSolveResult {
        positions: solved_positions,
        widths: solved_widths,
        thicknesses: solved_thick,
        twists: solved_twists,
        faired: true,
    })
}

/// Restores total arc length of an interior free run between pinned endpoints
/// via global affine transverse scaling so C2 smoothness is preserved without local buckling.
pub(super) fn restore_bracketed_run(positions: &mut [DVec3], rest_lens: &[f64], relative_tolerance: f64) {
    let last = positions.len() - 1;
    let target_len: f64 = rest_lens.iter().sum();
    let pa = positions[0];
    let pb = positions[last];
    let chord = pb - pa;
    let chord_len = chord.length();
    if target_len <= chord_len + MIN_LEN {
        return;
    }
    let chord_dir = chord.try_normalize().unwrap_or(DVec3::NEG_Y);
    let mut base_proj = Vec::with_capacity(positions.len());
    let mut transverse = Vec::with_capacity(positions.len());
    let mut max_trans = 0.0_f64;
    for p in positions.iter() {
        let rel = *p - pa;
        let along = chord_dir * rel.dot(chord_dir);
        let perp = rel - along;
        max_trans = max_trans.max(perp.length());
        base_proj.push(pa + along);
        transverse.push(perp);
    }
    // Do not buckle a collinear straight faired line back into synthetic kinks.
    if max_trans <= MIN_LEN.max(1e-9 * chord_len) {
        return;
    }
    let eval_len = |scale: f64| -> f64 {
        let mut total = 0.0;
        for k in 0..last {
            let p0 = base_proj[k] + transverse[k] * scale;
            let p1 = base_proj[k + 1] + transverse[k + 1] * scale;
            total += p0.distance(p1);
        }
        total
    };
    let cur_len = eval_len(1.0);
    if (cur_len - target_len).abs() <= relative_tolerance * target_len {
        return;
    }
    let (mut lo, mut hi) = if cur_len < target_len {
        let mut lo_s = 1.0_f64;
        let mut hi_s = 2.0_f64;
        while eval_len(hi_s) < target_len && hi_s < MAX_DYNAMIC_ARCH_SCALE {
            lo_s = hi_s;
            hi_s *= 2.0;
        }
        if eval_len(hi_s) <= target_len {
            for k in 1..last {
                positions[k] = base_proj[k] + transverse[k] * hi_s;
            }
            return;
        }
        (lo_s, hi_s)
    } else {
        if eval_len(0.0) >= target_len {
            positions[1..last].copy_from_slice(&base_proj[1..last]);
            return;
        }
        (0.0_f64, 1.0_f64)
    };
    for _ in 0..ARCH_BISECT_ITERS {
        let mid = f64::midpoint(lo, hi);
        if eval_len(mid) < target_len {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let scale = f64::midpoint(lo, hi);
    for k in 1..last {
        positions[k] = base_proj[k] + transverse[k] * scale;
    }
}

/// Restores edge lengths along one segment while strictly keeping every pinned vertex fixed
/// and preserving the smooth faired edge directions without foldback.
#[allow(clippy::cast_precision_loss)]
fn restore_segment_lengths(positions: &mut [DVec3], pinned: &[bool], rest_lens: &[f64]) {
    let m = positions.len();
    if m < 2 {
        return;
    }
    let faired = positions.to_vec();
    let pinned_indices: Vec<usize> = pinned.iter().enumerate().filter_map(|(i, &p)| p.then_some(i)).collect();

    if pinned_indices.is_empty() {
        let orig_centroid = faired.iter().copied().sum::<DVec3>() / (m as f64);
        for i in 0..(m - 1) {
            let rest = rest_lens[i];
            if rest <= MIN_LEN {
                positions[i + 1] = positions[i];
            } else if let Some(unit) = (faired[i + 1] - faired[i]).try_normalize() {
                positions[i + 1] = positions[i] + unit * rest;
            }
        }
        let new_centroid = positions.iter().copied().sum::<DVec3>() / (m as f64);
        let shift = orig_centroid - new_centroid;
        for p in positions.iter_mut() {
            *p += shift;
        }
        return;
    }

    // Leading free prefix before the first pinned vertex: walk backward using smooth faired directions.
    let first_pin = pinned_indices[0];
    for i in (0..first_pin).rev() {
        let rest = rest_lens[i];
        if rest <= MIN_LEN {
            positions[i] = positions[i + 1];
        } else if let Some(unit) = (faired[i] - faired[i + 1]).try_normalize() {
            positions[i] = positions[i + 1] + unit * rest;
        }
    }

    // Trailing free suffix after the last pinned vertex: walk forward using smooth faired directions.
    let last_pin = pinned_indices[pinned_indices.len() - 1];
    for i in last_pin..(m - 1) {
        let rest = rest_lens[i];
        if rest <= MIN_LEN {
            positions[i + 1] = positions[i];
        } else if let Some(unit) = (faired[i + 1] - faired[i]).try_normalize() {
            positions[i + 1] = positions[i] + unit * rest;
        }
    }

    for span in pinned_indices.windows(2) {
        if span[1] > span[0] + 1 {
            restore_bracketed_run(&mut positions[span[0]..=span[1]], &rest_lens[span[0]..span[1]], 1e-6);
        }
    }
}

/// Restores every directed edge length across the whole tree from root to tip using smooth faired directions.
fn restore_tree_lengths(graph: &mut CurveGraph, rest_lengths: &[f64]) {
    let faired = graph.positions.clone();
    let order = graph.topological_order();
    for &u in &order {
        let p_u = graph.positions[u];
        let start = graph.out_offsets[u];
        let end = graph.out_offsets[u + 1];
        for idx in start..end {
            let v = graph.out_targets[idx];
            let eid = graph.out_edge_ids[idx];
            let rest = rest_lengths[eid];
            if rest <= MIN_LEN {
                graph.positions[v] = p_u;
            } else if let Some(unit) = (faired[v] - faired[u]).try_normalize() {
                graph.positions[v] = p_u + unit * rest;
            }
        }
    }
}

/// Implicit SPD screened biharmonic curve fairing with endpoint/tangent pinning, masking,
/// attribute fairing, arc-length preservation, and Wang 2008 RMF normal transport.
#[allow(clippy::too_many_lines)]
pub fn curve_fair(mesh: &Mesh, spec: &FairSpec) -> Result<(Mesh, FairReport), String> {
    let mut graph = CurveGraph::from_mesh(mesh)?;
    let n = graph.positions.len();
    let (alpha1, alpha2) = validate_fair_spec(spec, n)?;

    let point_ids = mesh.point_ids.as_deref();
    let before = compute_graph_curvature(&graph, point_ids);
    let orig_positions = graph.positions.clone();
    let rest_lengths = graph.edge_lengths();
    let orig_frames = compute_vertex_rmf(&graph);
    if !graph.has_normals {
        for (i, frame) in orig_frames.iter().enumerate() {
            graph.normals[i] = frame.normal;
        }
        graph.has_normals = true;
    }

    let weights: Vec<f64> = spec.weights.clone().unwrap_or_else(|| vec![1.0; n]);
    let segments = graph.segments();
    let has_free_junctions = !spec.pin_junctions && graph.has_branches();

    let mut junction_pos_override: Vec<Option<DVec3>> = vec![None; n];
    let mut junction_attr_override: Vec<Option<[f64; 3]>> = vec![None; n];

    // When junctions are unpinned, compute a smooth consensus across all incident segments first.
    if has_free_junctions && (alpha1 > 0.0 || alpha2 > 0.0) {
        let mut pos_sum = vec![DVec3::ZERO; n];
        let mut attr_sum = vec![[0.0_f64; 3]; n];
        let mut counts = vec![0_usize; n];
        for seg in &segments {
            let seg_w: Vec<f64> = seg.vertices.iter().map(|&v| weights[v]).collect();
            let solved = solve_segment(
                &graph,
                seg,
                &seg_w,
                alpha1,
                alpha2,
                spec,
                false,
                &junction_pos_override,
                &junction_attr_override,
            )?;
            for (local, &v) in seg.vertices.iter().enumerate() {
                if graph.out_degree(v) >= 2 && weights[v] > MIN_WEIGHT {
                    pos_sum[v] += solved.positions[local];
                    attr_sum[v][0] += solved.widths[local];
                    attr_sum[v][1] += solved.thicknesses[local];
                    attr_sum[v][2] += solved.twists[local];
                    counts[v] += 1;
                }
            }
        }
        for v in 0..n {
            if counts[v] > 0 {
                #[allow(clippy::cast_precision_loss)]
                let inv = 1.0 / (counts[v] as f64);
                junction_pos_override[v] = Some(pos_sum[v] * inv);
                junction_attr_override[v] = Some([
                    (attr_sum[v][0] * inv).max(0.0),
                    (attr_sum[v][1] * inv).max(0.0),
                    attr_sum[v][2] * inv,
                ]);
            }
        }
    }

    let mut chains_faired = 0_usize;
    let mut global_pos_pinned = vec![false; n];
    let lock_junctions = spec.pin_junctions || has_free_junctions;

    for seg in &segments {
        let seg_w: Vec<f64> = seg.vertices.iter().map(|&v| weights[v]).collect();
        let flags = segment_pin_flags(&graph, seg, &seg_w, spec, spec.pin_junctions);
        let solved = solve_segment(
            &graph,
            seg,
            &seg_w,
            alpha1,
            alpha2,
            spec,
            lock_junctions,
            &junction_pos_override,
            &junction_attr_override,
        )?;
        if solved.faired {
            chains_faired += 1;
        }
        for (local, &v) in seg.vertices.iter().enumerate() {
            graph.positions[v] = solved.positions[local];
            if flags.pos_pinned[local] {
                global_pos_pinned[v] = true;
            }
            if spec.fair_attributes {
                graph.widths[v] = to_f32(solved.widths[local].max(0.0));
                graph.thicknesses[v] = to_f32(solved.thicknesses[local].max(0.0));
                graph.twists[v] = to_f32(solved.twists[local]);
            }
        }
    }

    if spec.preserve_length && chains_faired > 0 {
        let can_walk_tree = has_free_junctions
            && spec.pin_roots
            && !spec.pin_tips
            && !spec.pin_tangents
            && weights.iter().all(|&w| w > MIN_WEIGHT);
        if can_walk_tree {
            restore_tree_lengths(&mut graph, &rest_lengths);
        } else {
            for seg in &segments {
                let mut seg_pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
                let seg_pins: Vec<bool> = seg
                    .vertices
                    .iter()
                    .map(|&v| global_pos_pinned[v] || (graph.out_degree(v) >= 2 && lock_junctions))
                    .collect();
                let seg_rest: Vec<f64> = seg.edge_indices.iter().map(|&eid| rest_lengths[eid]).collect();
                restore_segment_lengths(&mut seg_pts, &seg_pins, &seg_rest);
                for (&v, p) in seg.vertices.iter().zip(seg_pts) {
                    graph.positions[v] = p;
                }
            }
        }
    }

    if spec.transport == "rmf" {
        transport_graph_normals(&mut graph, &orig_frames);
    }

    let after = compute_graph_curvature(&graph, point_ids);
    let max_disp = orig_positions
        .iter()
        .zip(&graph.positions)
        .map(|(a, b)| a.distance(*b))
        .fold(0.0_f64, f64::max);

    let report = FairReport {
        vertices: n,
        chains_faired,
        max_curvature_before: before.max_curvature,
        max_curvature_after: after.max_curvature,
        curvature_variation_before: before.curvature_variation,
        curvature_variation_after: after.curvature_variation,
        min_turn_cos_before: before.min_turn_cos,
        min_turn_cos_after: after.min_turn_cos,
        max_displacement_m: max_disp,
        preserved_length: spec.preserve_length,
        transport: spec.transport.clone(),
    };
    Ok((graph.to_mesh()?, report))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::f64::consts::PI;

    use super::*;

    fn chain_mesh(pts: Vec<DVec3>) -> Mesh {
        let n = pts.len();
        let edges: Vec<[usize; 2]> = (0..n - 1).map(|i| [i, i + 1]).collect();
        let graph = CurveGraph::from_parts(
            pts,
            vec![0.02; n],
            vec![0.005; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph");
        graph.to_mesh().expect("mesh")
    }

    #[test]
    fn pentadiagonal_ldlt_matches_exact_solution() {
        let n = 12;
        let pts: Vec<DVec3> = (0..n)
            .map(|i| {
                let y = f64::from(u32::try_from(i).expect("idx")).mul_add(-0.1, 1.0);
                DVec3::new(0.0, y, 0.0)
            })
            .collect();
        let w = vec![1.0; n];
        let mat = build_chain_operator(&pts, &w, 0.25, 3.0).expect("operator");
        let expected: Vec<f64> = (0..n)
            .map(|i| (f64::from(u32::try_from(i).expect("idx")) * 0.7).sin())
            .collect();
        let mut rhs = vec![0.0; n];
        for (i, slot) in rhs.iter_mut().enumerate() {
            let start = i.saturating_sub(2);
            let end = (i + 2).min(n - 1);
            for (j, &val) in expected.iter().enumerate().take(end + 1).skip(start) {
                *slot = mat.get(i, j).mul_add(val, *slot);
            }
        }
        let ldlt = mat.factor_ldlt().expect("factor");
        let solved = ldlt.solve(&rhs);
        let max_err = solved
            .iter()
            .zip(&expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_err < 1e-12, "max_err={max_err}");
    }

    #[test]
    fn analytic_circle_curvature_equals_inverse_radius() {
        let radius = 0.4;
        let n = 33_u32;
        let pts: Vec<DVec3> = (0..n)
            .map(|i| {
                let theta = PI * f64::from(i) / f64::from(n - 1);
                DVec3::new(radius * theta.cos(), radius * theta.sin(), 0.0)
            })
            .collect();
        let mesh = chain_mesh(pts);
        let rep = curve_curvature(&mesh).expect("curvature");
        let expected = 1.0 / radius;
        assert!((rep.max_curvature - expected).abs() < 1e-4);
        assert!((rep.mean_curvature - expected).abs() < 1e-4);
        assert!(rep.curvature_variation < 1e-3);
        assert_eq!(rep.inflection_count, 0);
    }

    #[test]
    fn screened_biharmonic_fairing_removes_kinks_and_preserves_root_tangent() {
        let n = 17_u32;
        let pts: Vec<DVec3> = (0..n)
            .map(|i| {
                let t = f64::from(i) / f64::from(n - 1);
                let kink = if i >= 3 && i <= n - 3 {
                    if i % 2 == 0 { 0.03 } else { -0.03 }
                } else {
                    0.0
                };
                DVec3::new(kink, 1.0 - t, 0.0)
            })
            .collect();
        let mesh = chain_mesh(pts);
        let (out, rep) = curve_fair(
            &mesh,
            &FairSpec {
                smooth: 0.4,
                laplacian_weight: None,
                biharmonic_weight: None,
                pin_roots: true,
                pin_tips: false,
                pin_junctions: true,
                pin_tangents: true,
                weights: None,
                fair_attributes: true,
                preserve_length: true,
                transport: "rmf".to_owned(),
            },
        )
        .expect("fair");
        assert_eq!(rep.chains_faired, 1);
        assert!(rep.curvature_variation_after < 0.2 * rep.curvature_variation_before);
        assert!(rep.max_curvature_after < 0.3 * rep.max_curvature_before);
        assert!(rep.min_turn_cos_after > rep.min_turn_cos_before);
        // Root and first tangent preserved exactly.
        assert_eq!(out.positions[0], mesh.positions[0]);
        assert_eq!(out.positions[1], mesh.positions[1]);
    }

    #[test]
    fn bracketed_arch_preserves_arc_length_and_three_vertex_chain_pins_tip_tangent() {
        // Semicircular arch with pinned endpoints: heavy fairing shrinks transverse amplitude past 1.35x.
        let n = 17_u32;
        let arch_pts: Vec<DVec3> = (0..n)
            .map(|i| {
                let theta = PI * f64::from(i) / f64::from(n - 1);
                DVec3::new(theta.cos(), theta.sin(), 0.0)
            })
            .collect();
        let orig_len: f64 = arch_pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        let arch_mesh = chain_mesh(arch_pts);
        let (faired, _) = curve_fair(
            &arch_mesh,
            &FairSpec {
                smooth: 1.0,
                laplacian_weight: Some(20.0),
                biharmonic_weight: Some(50.0),
                pin_roots: true,
                pin_tips: true,
                pin_junctions: true,
                pin_tangents: false,
                weights: None,
                fair_attributes: false,
                preserve_length: true,
                transport: "rmf".to_owned(),
            },
        )
        .expect("fair arch");
        let new_len: f64 = faired
            .positions
            .windows(2)
            .map(|w| DVec3::from(w[0].map(f64::from)).distance(DVec3::from(w[1].map(f64::from))))
            .sum();
        assert!(
            ((new_len - orig_len) / orig_len).abs() < 1e-4,
            "arch length shrank: orig={orig_len:.6}, new={new_len:.6}"
        );

        // Sub-meter 20 mm V-arch: heavy fairing flattens mid_y below 0.1 mm, yet length must stay ~28.284 mm.
        let v_pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.01, 0.01, 0.0),
            DVec3::new(0.02, 0.0, 0.0),
        ];
        let v_orig_len: f64 = v_pts.windows(2).map(|w| w[0].distance(w[1])).sum();
        let v_mesh = chain_mesh(v_pts);
        let (v_faired, _) = curve_fair(
            &v_mesh,
            &FairSpec {
                smooth: 1.0,
                laplacian_weight: None,
                biharmonic_weight: None,
                pin_roots: true,
                pin_tips: true,
                pin_junctions: true,
                pin_tangents: false,
                weights: None,
                fair_attributes: false,
                preserve_length: true,
                transport: "rmf".to_owned(),
            },
        )
        .expect("fair 20mm v-arch");
        let v_new_len: f64 = v_faired
            .positions
            .windows(2)
            .map(|w| DVec3::from(w[0].map(f64::from)).distance(DVec3::from(w[1].map(f64::from))))
            .sum();
        assert!(
            ((v_new_len - v_orig_len) / v_orig_len).abs() < 1e-4,
            "20 mm V-arch shrank: orig={v_orig_len:.6}, new={v_new_len:.6}"
        );

        // Three-vertex chain (m == 3) with pin_tips=true, pin_roots=false, pin_tangents=true honors tip tangent.
        let tri_pts = vec![
            DVec3::new(0.0, 0.0, 0.0),
            DVec3::new(0.2, 0.5, 0.0),
            DVec3::new(0.0, 1.0, 0.0),
        ];
        let tri_mesh = chain_mesh(tri_pts);
        let (tri_out, _) = curve_fair(
            &tri_mesh,
            &FairSpec {
                smooth: 0.8,
                laplacian_weight: None,
                biharmonic_weight: None,
                pin_roots: false,
                pin_tips: true,
                pin_junctions: true,
                pin_tangents: true,
                weights: None,
                fair_attributes: false,
                preserve_length: false,
                transport: "rmf".to_owned(),
            },
        )
        .expect("fair m=3");
        assert_eq!(tri_out.positions[1], tri_mesh.positions[1]);
        assert_eq!(tri_out.positions[2], tri_mesh.positions[2]);
    }
}
