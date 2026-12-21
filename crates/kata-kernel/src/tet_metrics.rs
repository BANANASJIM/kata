//! Tetrahedral geodesic moduli fields and deformation/preflight diagnostics.

use std::cmp::Ordering;
use std::collections::BinaryHeap;

use glam::{DMat3, DVec3};
use nalgebra::Matrix3;
use serde::Serialize;

use crate::tet::tet_audit;

const DEGEN_DET_EPS: f64 = 1e-30;
const SAFE_BISECT_ITERS: usize = 28;
const SAFE_MARGIN: f64 = 0.9;
const MAX_CONTINUATION_STEPS: usize = 1_000_000;

/// Summary statistics for [`tet_moduli_from_pins`].
#[derive(Clone, Debug, Serialize)]
pub struct TetModuliStats {
    pub min_mu_pa: f64,
    pub max_mu_pa: f64,
    pub min_kappa_pa: f64,
    pub max_kappa_pa: f64,
    pub pin_count: usize,
    pub pinned_tets: usize,
    pub cell_count: usize,
    pub max_distance_m: f64,
}

/// Volume, Jacobian, principal-stretch and continuation-preflight diagnostics for a tetrahedral mesh.
#[derive(Clone, Debug, Serialize)]
pub struct TetDeformationDiagnostics {
    pub cell_count: usize,
    pub rest_volume_m3: f64,
    pub live_volume_m3: f64,
    pub volume_ratio: Option<f64>,
    pub rest_inverted_count: usize,
    pub inverted_count: usize,
    pub inverted_cells: Vec<u32>,
    pub j_min: f64,
    pub j_p05: f64,
    pub j_p95: f64,
    pub j_max: f64,
    pub rest_min_radius_ratio: f64,
    pub live_min_radius_ratio: f64,
    pub stretch_min: f64,
    pub stretch_p05: f64,
    pub stretch_p95: f64,
    pub stretch_max: f64,
    pub safe_fraction: f64,
    pub recommended_continuation_steps: Option<usize>,
}

#[derive(Clone, Copy, Debug)]
struct HeapState {
    dist: f64,
    node: usize,
}

impl PartialEq for HeapState {
    fn eq(&self, other: &Self) -> bool {
        self.node == other.node && self.dist.total_cmp(&other.dist) == Ordering::Equal
    }
}

impl Eq for HeapState {}

impl PartialOrd for HeapState {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapState {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .dist
            .total_cmp(&self.dist)
            .then_with(|| other.node.cmp(&self.node))
    }
}

fn edge_matrix(pts: [DVec3; 4]) -> DMat3 {
    DMat3::from_cols(pts[1] - pts[0], pts[2] - pts[0], pts[3] - pts[0])
}

fn validate_mesh(points: &[[f64; 3]], cells: &[[u32; 4]]) -> Result<(), String> {
    if cells.is_empty() {
        return Err("cells cannot be empty".into());
    }
    if let Some((idx, _)) = points
        .iter()
        .enumerate()
        .find(|(_, pt)| pt.iter().any(|c| !c.is_finite()))
    {
        return Err(format!("non-finite point at index {idx}"));
    }
    let n_pts = points.len();
    for (ci, &cell) in cells.iter().enumerate() {
        for &vi in &cell {
            if (vi as usize) >= n_pts {
                return Err(format!(
                    "cell {ci} references vertex {vi} out of range for {n_pts} points"
                ));
            }
        }
        let [a, b, c, d] = cell;
        if a == b || a == c || a == d || b == c || b == d || c == d {
            return Err(format!("cell {ci} has duplicate vertex indices {cell:?}"));
        }
    }
    Ok(())
}

fn validate_moduli_pair(name: &str, pair: [f64; 2]) -> Result<(), String> {
    if !pair[0].is_finite() || pair[0] <= 0.0 || !pair[1].is_finite() || pair[1] <= 0.0 {
        return Err(format!(
            "{name} entries must be positive and finite, got [{}, {}]",
            pair[0], pair[1]
        ));
    }
    Ok(())
}

fn build_tet_graph(points: &[[f64; 3]], cells: &[[u32; 4]]) -> Vec<Vec<(usize, f64)>> {
    let mut raw_edges = Vec::with_capacity(cells.len() * 6);
    for &cell in cells {
        let verts = cell.map(|v| v as usize);
        for i in 0..4 {
            for j in (i + 1)..4 {
                let (va, vb) = (verts[i], verts[j]);
                let (lo, hi) = if va < vb { (va, vb) } else { (vb, va) };
                raw_edges.push((lo, hi));
            }
        }
    }
    raw_edges.sort_unstable();
    raw_edges.dedup();
    let mut adj = vec![Vec::new(); points.len()];
    for (u, v) in raw_edges {
        let len = DVec3::from(points[u]).distance(DVec3::from(points[v]));
        adj[u].push((v, len));
        adj[v].push((u, len));
    }
    adj
}

fn multi_source_dijkstra(adj: &[Vec<(usize, f64)>], is_pin: &[bool]) -> Vec<f64> {
    let mut dist = vec![f64::INFINITY; adj.len()];
    let mut heap = BinaryHeap::new();
    for (node, &pinned) in is_pin.iter().enumerate() {
        if pinned {
            dist[node] = 0.0;
            heap.push(HeapState { dist: 0.0, node });
        }
    }
    while let Some(HeapState { dist: d, node }) = heap.pop() {
        if d > dist[node] {
            continue;
        }
        for &(nbr, weight) in &adj[node] {
            let cand = d + weight;
            if cand < dist[nbr] {
                dist[nbr] = cand;
                heap.push(HeapState { dist: cand, node: nbr });
            }
        }
    }
    dist
}

fn smoothstep(t: f64) -> f64 {
    let x = t.clamp(0.0, 1.0);
    x * x * (-2.0_f64).mul_add(x, 3.0)
}

/// Computes smooth per-tetrahedron `[mu_pa, kappa_pa]` moduli transitioning from `pin_moduli_pa` at
/// pinned vertices to `core_moduli_pa` across `transition_m` metres along the tetrahedral edge graph.
pub fn tet_moduli_from_pins(
    points: &[[f64; 3]],
    cells: &[[u32; 4]],
    pins: &[u32],
    pin_moduli_pa: [f64; 2],
    core_moduli_pa: [f64; 2],
    transition_m: f64,
) -> Result<(Vec<[f64; 2]>, TetModuliStats), String> {
    validate_mesh(points, cells)?;
    validate_moduli_pair("pin_moduli_pa", pin_moduli_pa)?;
    validate_moduli_pair("core_moduli_pa", core_moduli_pa)?;
    if !transition_m.is_finite() || transition_m <= 0.0 {
        return Err(format!("transition_m must be positive and finite, got {transition_m}"));
    }
    if pins.is_empty() {
        return Err("pins must be non-empty".into());
    }

    let mut is_pin = vec![false; points.len()];
    let mut pin_count = 0_usize;
    for &pin in pins {
        let idx = pin as usize;
        if idx >= points.len() {
            return Err(format!("pin index {pin} out of range for {} points", points.len()));
        }
        if !is_pin[idx] {
            is_pin[idx] = true;
            pin_count += 1;
        }
    }

    let adj = build_tet_graph(points, cells);
    let distances = multi_source_dijkstra(&adj, &is_pin);
    let inv_width = transition_m.recip();
    let vertex_blend: Vec<f64> = distances
        .iter()
        .map(|&d| if d.is_finite() { smoothstep(d * inv_width) } else { 1.0 })
        .collect();
    let max_distance_m = distances
        .iter()
        .copied()
        .filter(|d| d.is_finite())
        .fold(0.0_f64, f64::max);

    let d_mu = core_moduli_pa[0] - pin_moduli_pa[0];
    let d_kappa = core_moduli_pa[1] - pin_moduli_pa[1];
    let mut moduli = Vec::with_capacity(cells.len());
    let mut min_mu = f64::INFINITY;
    let mut max_mu = f64::NEG_INFINITY;
    let mut min_kappa = f64::INFINITY;
    let mut max_kappa = f64::NEG_INFINITY;
    let mut pinned_tets = 0_usize;

    for &cell in cells {
        let verts = cell.map(|v| v as usize);
        if verts.iter().any(|&v| is_pin[v]) {
            pinned_tets += 1;
        }
        let s =
            0.25 * (vertex_blend[verts[0]] + vertex_blend[verts[1]] + vertex_blend[verts[2]] + vertex_blend[verts[3]]);
        let mu = s.mul_add(d_mu, pin_moduli_pa[0]);
        let kappa = s.mul_add(d_kappa, pin_moduli_pa[1]);
        min_mu = min_mu.min(mu);
        max_mu = max_mu.max(mu);
        min_kappa = min_kappa.min(kappa);
        max_kappa = max_kappa.max(kappa);
        moduli.push([mu, kappa]);
    }

    Ok((
        moduli,
        TetModuliStats {
            min_mu_pa: min_mu,
            max_mu_pa: max_mu,
            min_kappa_pa: min_kappa,
            max_kappa_pa: max_kappa,
            pin_count,
            pinned_tets,
            cell_count: cells.len(),
            max_distance_m,
        },
    ))
}

fn percentile_rational(sorted: &[f64], num: usize, den: usize) -> f64 {
    let len = sorted.len();
    if len == 0 {
        return 0.0;
    }
    if len == 1 {
        return sorted[0];
    }
    let scaled = (len - 1) * num;
    let lo = scaled / den;
    let rem = scaled % den;
    if rem == 0 || lo + 1 >= len {
        return sorted[lo];
    }
    let frac = f64::from(u32::try_from(rem).unwrap_or(u32::MAX)) / f64::from(u32::try_from(den).unwrap_or(u32::MAX));
    (sorted[lo + 1] - sorted[lo]).mul_add(frac, sorted[lo])
}

fn all_cells_positive_at(rest: &[[f64; 3]], live: &[[f64; 3]], cells: &[[u32; 4]], alpha: f64) -> bool {
    for &cell in cells {
        let pts = cell.map(|v| {
            let idx = v as usize;
            let r = DVec3::from(rest[idx]);
            let l = DVec3::from(live[idx]);
            r + (l - r) * alpha
        });
        if edge_matrix(pts).determinant() <= 0.0 {
            return false;
        }
    }
    true
}

fn continuation_steps(safe_fraction: f64) -> Option<usize> {
    if !safe_fraction.is_finite() || safe_fraction <= 0.0 {
        return None;
    }
    if safe_fraction >= 1.0 {
        return Some(1);
    }
    let mut lo = 2_usize;
    let mut hi = MAX_CONTINUATION_STEPS;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if f64::from(u32::try_from(mid).unwrap_or(u32::MAX)) * safe_fraction >= 1.0 {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }
    Some(lo)
}

fn safe_continuation_fraction(
    rest: &[[f64; 3]],
    live: &[[f64; 3]],
    cells: &[[u32; 4]],
    rest_inverted: bool,
    live_inverted: bool,
) -> (f64, Option<usize>) {
    if rest_inverted {
        return (0.0, None);
    }
    if !live_inverted {
        return (1.0, Some(1));
    }
    let mut lo = 0.0_f64;
    let mut hi = 1.0_f64;
    for _ in 0..SAFE_BISECT_ITERS {
        let mid = f64::midpoint(lo, hi);
        if all_cells_positive_at(rest, live, cells, mid) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    // Guard against a non-monotonic cubic dip in (0, lo) by probing sub-intervals.
    let mut ceiling = lo;
    for k in 1_u32..8 {
        let probe = lo * (f64::from(k) / 8.0);
        if !all_cells_positive_at(rest, live, cells, probe) {
            ceiling = probe;
            break;
        }
    }
    if ceiling < lo {
        lo = 0.0;
        hi = ceiling;
        for _ in 0..SAFE_BISECT_ITERS {
            let mid = f64::midpoint(lo, hi);
            if all_cells_positive_at(rest, live, cells, mid) {
                lo = mid;
            } else {
                hi = mid;
            }
        }
    }
    let candidate = SAFE_MARGIN * lo;
    let safe = if candidate > 0.0 && all_cells_positive_at(rest, live, cells, candidate) {
        candidate
    } else {
        lo
    };
    (safe, continuation_steps(safe))
}

/// Computes volume, Jacobian, signed-SVD principal stretch, radius-ratio and continuation-preflight
/// diagnostics comparing `rest_points` and `live_points` over tetrahedral `cells`.
pub fn tet_deformation_diagnostics(
    rest_points: &[[f64; 3]],
    live_points: &[[f64; 3]],
    cells: &[[u32; 4]],
) -> Result<TetDeformationDiagnostics, String> {
    if rest_points.len() != live_points.len() {
        return Err(format!(
            "rest_points ({}) and live_points ({}) must have the same length",
            rest_points.len(),
            live_points.len()
        ));
    }
    validate_mesh(rest_points, cells)?;
    validate_mesh(live_points, cells)?;

    let rest_audit = tet_audit(rest_points, cells)?;
    let live_audit = tet_audit(live_points, cells)?;

    let mut j_vals = Vec::with_capacity(cells.len());
    let mut s_mins = Vec::with_capacity(cells.len());
    let mut s_maxs = Vec::with_capacity(cells.len());

    for (ci, &cell) in cells.iter().enumerate() {
        let dm = edge_matrix(cell.map(|v| DVec3::from(rest_points[v as usize])));
        let det_dm = dm.determinant();
        if !det_dm.is_finite() || det_dm.abs() <= DEGEN_DET_EPS {
            return Err(format!("cell {ci} has degenerate rest volume (det={det_dm})"));
        }
        let ds = edge_matrix(cell.map(|v| DVec3::from(live_points[v as usize])));
        let def_grad = ds * dm.inverse();
        let det_f = def_grad.determinant();
        let f_mat = Matrix3::new(
            def_grad.x_axis.x,
            def_grad.y_axis.x,
            def_grad.z_axis.x,
            def_grad.x_axis.y,
            def_grad.y_axis.y,
            def_grad.z_axis.y,
            def_grad.x_axis.z,
            def_grad.y_axis.z,
            def_grad.z_axis.z,
        );
        let svd = f_mat.svd(false, false);
        let mut singular = [svd.singular_values[0], svd.singular_values[1], svd.singular_values[2]];
        singular.sort_by(f64::total_cmp);
        let lambda_min = if det_f < 0.0 { -singular[0] } else { singular[0] };
        let lambda_max = singular[2];
        j_vals.push(det_f);
        s_mins.push(lambda_min);
        s_maxs.push(lambda_max);
    }

    j_vals.sort_by(f64::total_cmp);
    s_mins.sort_by(f64::total_cmp);
    s_maxs.sort_by(f64::total_cmp);

    let volume_ratio = (rest_audit.signed_volume_m3 > DEGEN_DET_EPS)
        .then(|| live_audit.signed_volume_m3 / rest_audit.signed_volume_m3);

    let (safe_fraction, recommended_continuation_steps) = safe_continuation_fraction(
        rest_points,
        live_points,
        cells,
        !rest_audit.inverted.is_empty(),
        !live_audit.inverted.is_empty(),
    );

    Ok(TetDeformationDiagnostics {
        cell_count: cells.len(),
        rest_volume_m3: rest_audit.signed_volume_m3,
        live_volume_m3: live_audit.signed_volume_m3,
        volume_ratio,
        rest_inverted_count: rest_audit.inverted.len(),
        inverted_count: live_audit.inverted.len(),
        inverted_cells: live_audit.inverted,
        j_min: j_vals[0],
        j_p05: percentile_rational(&j_vals, 5, 100),
        j_p95: percentile_rational(&j_vals, 95, 100),
        j_max: j_vals[j_vals.len() - 1],
        rest_min_radius_ratio: rest_audit.min_radius_ratio,
        live_min_radius_ratio: live_audit.min_radius_ratio,
        stretch_min: s_mins[0],
        stretch_p05: percentile_rational(&s_mins, 5, 100),
        stretch_p95: percentile_rational(&s_maxs, 95, 100),
        stretch_max: s_maxs[s_maxs.len() - 1],
        safe_fraction,
        recommended_continuation_steps,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn chain_of_cubes() -> (Vec<[f64; 3]>, Vec<[u32; 4]>) {
        // Three cubes stacked along +X: [0, 0.1] x [0, 0.1] x [0, 0.1], [0.1, 0.2], [0.2, 0.3].
        // Each cube split into 5 positive-volume tetrahedra.
        let mut pts = Vec::new();
        for gx in 0..=3 {
            let x = f64::from(gx) * 0.1;
            for gy in 0..=1 {
                let y = f64::from(gy) * 0.1;
                for gz in 0..=1 {
                    let z = f64::from(gz) * 0.1;
                    pts.push([x, y, z]);
                }
            }
        }
        let idx = |gx: u32, gy: u32, gz: u32| gx * 4 + gy * 2 + gz;
        let mut cells = Vec::new();
        for gx in 0..3 {
            let v000 = idx(gx, 0, 0);
            let v100 = idx(gx + 1, 0, 0);
            let v010 = idx(gx, 1, 0);
            let v110 = idx(gx + 1, 1, 0);
            let v001 = idx(gx, 0, 1);
            let v101 = idx(gx + 1, 0, 1);
            let v011 = idx(gx, 1, 1);
            let v111 = idx(gx + 1, 1, 1);
            cells.extend_from_slice(&[
                [v000, v100, v110, v101],
                [v000, v110, v010, v011],
                [v000, v001, v101, v011],
                [v111, v110, v101, v011],
                [v000, v110, v101, v011],
            ]);
        }
        (pts, cells)
    }

    #[test]
    fn moduli_from_pins_is_monotonic_and_hits_core_beyond_transition() {
        let (pts, cells) = chain_of_cubes();
        let pins = [0, 1, 2, 3]; // x = 0 face
        let pin_m = [20_000.0, 60_000.0];
        let core_m = [2_000.0, 6_000.0];
        let (moduli, stats) = tet_moduli_from_pins(&pts, &cells, &pins, pin_m, core_m, 0.15).expect("valid");

        assert_eq!(stats.pin_count, 4);
        assert_eq!(stats.cell_count, 15);
        assert!(stats.pinned_tets > 0 && stats.pinned_tets < 15);
        assert!(stats.max_mu_pa <= pin_m[0] + 1e-9);
        assert!((stats.min_mu_pa - core_m[0]).abs() < 1e-9);

        // Cube 0 (x in [0, 0.1]) avg mu > Cube 1 ([0.1, 0.2]) > Cube 2 ([0.2, 0.3]) == core_m.
        let mean_mu = |slice: &[[f64; 2]]| slice.iter().map(|m| m[0]).sum::<f64>() / 5.0;
        let m0 = mean_mu(&moduli[0..5]);
        let m1 = mean_mu(&moduli[5..10]);
        let m2 = mean_mu(&moduli[10..15]);
        assert!(m0 > m1 && m1 > m2);
        assert!((m2 - core_m[0]).abs() < 1e-9);
    }

    #[test]
    fn diagnostics_exact_anisotropic_shear_and_inversion_safe_fraction() {
        let rest = [[0.0, 0.0, 0.0], [0.1, 0.0, 0.0], [0.0, 0.1, 0.0], [0.0, 0.0, 0.1]];
        let cells = [[0, 1, 2, 3]];

        // Pure shear F = [[1, 1, 0], [0, 1, 0], [0, 0, 1]]: det(F) = 1, singular values = (phi, 1, 1/phi).
        let shear = rest.map(|[x, y, z]| [x + y, y, z]);
        let diag = tet_deformation_diagnostics(&rest, &shear, &cells).expect("valid");
        let phi = f64::midpoint(1.0, 5.0_f64.sqrt());
        assert_eq!(diag.inverted_count, 0);
        assert!((diag.volume_ratio.expect("ratio") - 1.0).abs() < 1e-12);
        assert!((diag.j_min - 1.0).abs() < 1e-12);
        assert!((diag.stretch_max - phi).abs() < 1e-10);
        assert!((diag.stretch_min - phi.recip()).abs() < 1e-10);
        assert!((diag.safe_fraction - 1.0).abs() < 1e-12);
        assert_eq!(diag.recommended_continuation_steps, Some(1));

        // Flip vertex 3 across z = 0 from z = +0.1 to z = -0.1: zero volume at alpha = 0.5.
        let mut inverted = rest;
        inverted[3] = [0.0, 0.0, -0.1];
        let inv_diag = tet_deformation_diagnostics(&rest, &inverted, &cells).expect("valid");
        assert_eq!(inv_diag.inverted_count, 1);
        assert_eq!(inv_diag.inverted_cells, vec![0]);
        assert!((inv_diag.j_min - (-1.0)).abs() < 1e-12);
        assert!((inv_diag.stretch_min - (-1.0)).abs() < 1e-12);
        assert!(inv_diag.safe_fraction > 0.4 && inv_diag.safe_fraction < 0.5);
        assert!(all_cells_positive_at(&rest, &inverted, &cells, inv_diag.safe_fraction));
        assert_eq!(inv_diag.recommended_continuation_steps, Some(3));
    }
}
