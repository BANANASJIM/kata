//! Shared cotangent edge weights and sparse SSOR-PCG solvers for SPD graph Laplacians.

use glam::DVec3;

const COT_CROSS_TOL: f64 = 1e-12;
const PCG_REL_TOL_SQ: f64 = 1e-20;
const MIN_PCG_ITERS: usize = 256;
const MAX_PCG_ITERS: usize = 4000;

/// Half the cotangent of the angle between `edge_u` and `edge_v`, or `0.0` for degenerate corners.
#[must_use]
pub fn half_cot(edge_u: DVec3, edge_v: DVec3) -> f64 {
    let cross_len = edge_u.cross(edge_v).length();
    let scale = edge_u.length() * edge_v.length();
    if cross_len > COT_CROSS_TOL * scale {
        edge_u.dot(edge_v) / (2.0 * cross_len)
    } else {
        0.0
    }
}

/// Convergence diagnostics returned by one PCG solve.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct SolveStats {
    pub iters: usize,
    pub rel_residual: f64,
}

/// Reusable workspace for scalar SSOR-PCG solves.
pub struct PcgScratch {
    residual: Vec<f64>,
    precond: Vec<f64>,
    dir: Vec<f64>,
    mat_dir: Vec<f64>,
}

impl PcgScratch {
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            residual: vec![0.0; size],
            precond: vec![0.0; size],
            dir: vec![0.0; size],
            mat_dir: vec![0.0; size],
        }
    }
}

/// Reusable workspace for packed 3-axis (`DVec3`) SSOR-PCG solves.
pub struct Vec3PcgScratch {
    residual: Vec<DVec3>,
    precond: Vec<DVec3>,
    dir: Vec<DVec3>,
    mat_dir: Vec<DVec3>,
}

impl Vec3PcgScratch {
    #[must_use]
    pub fn new(size: usize) -> Self {
        Self {
            residual: vec![DVec3::ZERO; size],
            precond: vec![DVec3::ZERO; size],
            dir: vec![DVec3::ZERO; size],
            mat_dir: vec![DVec3::ZERO; size],
        }
    }
}

/// Sparse SPD operator `L_ff + diag(diag_shift)` on free vertices with incident pinned-neighbor weights.
pub struct FreeLaplacian {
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

fn dot(lhs: &[f64], rhs: &[f64]) -> f64 {
    lhs.iter().zip(rhs).fold(0.0, |acc, (&a, &b)| a.mul_add(b, acc))
}

const fn mul_add_vec3(lhs: DVec3, rhs: DVec3, acc: DVec3) -> DVec3 {
    DVec3::new(
        lhs.x.mul_add(rhs.x, acc.x),
        lhs.y.mul_add(rhs.y, acc.y),
        lhs.z.mul_add(rhs.z, acc.z),
    )
}

fn dot_vec3(lhs: &[DVec3], rhs: &[DVec3]) -> DVec3 {
    lhs.iter()
        .zip(rhs)
        .fold(DVec3::ZERO, |acc, (&a, &b)| mul_add_vec3(a, b, acc))
}

fn prefix_sums(counts: &[usize]) -> Vec<usize> {
    let mut ptr = Vec::with_capacity(counts.len() + 1);
    ptr.push(0);
    for &count in counts {
        ptr.push(ptr[ptr.len() - 1] + count);
    }
    ptr
}

const fn any_active(active: [bool; 3]) -> bool {
    active[0] || active[1] || active[2]
}

fn axis_ratios(active: &mut [bool; 3], num: [f64; 3], den: [f64; 3]) -> ([f64; 3], [f64; 3]) {
    let mut ratio = [0.0_f64; 3];
    let mut mask = [0.0_f64; 3];
    for axis in 0..3 {
        if active[axis] && num[axis] > 0.0 && num[axis].is_finite() && den[axis] > 0.0 && den[axis].is_finite() {
            ratio[axis] = num[axis] / den[axis];
            mask[axis] = 1.0;
        } else {
            active[axis] = false;
        }
    }
    (ratio, mask)
}

struct ScreenedOp<'a> {
    lap: &'a FreeLaplacian,
    mass: &'a [f64],
    inv_mass: Vec<f64>,
    inv_diag_c: Vec<f64>,
    precond_scale: f64,
    alpha1: f64,
    alpha2: f64,
}

impl<'a> ScreenedOp<'a> {
    fn new(lap: &'a FreeLaplacian, mass: &'a [f64], alpha1: f64, alpha2: f64) -> Self {
        let precond_scale = if alpha2 > 0.0 {
            alpha2.sqrt().max(0.5 * alpha1)
        } else {
            alpha1
        };
        let inv_diag_c = lap
            .diag
            .iter()
            .zip(mass)
            .map(|(&d, &m)| {
                let shifted = precond_scale.mul_add(d, m);
                if shifted > 0.0 && shifted.is_finite() {
                    shifted.recip()
                } else {
                    0.0
                }
            })
            .collect();
        let inv_mass = mass.iter().map(|&m| if m > 0.0 { m.recip() } else { 0.0 }).collect();
        Self {
            lap,
            mass,
            inv_mass,
            inv_diag_c,
            precond_scale,
            alpha1,
            alpha2,
        }
    }

    fn mul(&self, x: &[f64], out: &mut [f64], lx: &mut [f64], minv_lx: &mut [f64]) {
        self.lap.mul(x, lx);
        if self.alpha2 > 0.0 {
            for ((dst, &val), &im) in minv_lx.iter_mut().zip(lx.iter()).zip(&self.inv_mass) {
                *dst = val * im;
            }
            self.lap.mul(minv_lx, out);
            for i in 0..self.lap.n_free {
                out[i] = self.mass[i].mul_add(x[i], self.alpha1.mul_add(lx[i], self.alpha2 * out[i]));
            }
        } else {
            for i in 0..self.lap.n_free {
                out[i] = self.mass[i].mul_add(x[i], self.alpha1 * lx[i]);
            }
        }
    }

    fn precond(&self, r: &[f64], z: &mut [f64], work: &mut [f64]) {
        if self.alpha2 > 0.0 {
            self.lap
                .apply_scaled_ssor(self.precond_scale, &self.inv_diag_c, r, work);
            for (slot, &m) in work.iter_mut().zip(self.mass) {
                *slot *= m;
            }
            self.lap
                .apply_scaled_ssor(self.precond_scale, &self.inv_diag_c, work, z);
        } else {
            self.lap.apply_scaled_ssor(self.precond_scale, &self.inv_diag_c, r, z);
        }
    }
}

impl FreeLaplacian {
    /// Builds the CSR operator from sorted unique undirected edges `(first, second, weight)`
    /// (`first < second`) and a monotone `free_of` map into `0..n_free`, ignoring non-positive weights.
    #[must_use]
    pub fn build(
        edges: &[(usize, usize, f64)],
        free_of: &[Option<usize>],
        n_free: usize,
        diag_shift: Option<&[f64]>,
    ) -> Self {
        Self::build_with(edges, free_of, n_free, diag_shift, false)
    }

    /// Builds the CSR operator allowing signed off-diagonal weights (e.g. 3D P1 FEM tet stiffness
    /// with obtuse negative edge weights and strictly positive diagonal).
    #[must_use]
    pub fn build_signed(
        edges: &[(usize, usize, f64)],
        free_of: &[Option<usize>],
        n_free: usize,
        diag_shift: Option<&[f64]>,
    ) -> Self {
        Self::build_with(edges, free_of, n_free, diag_shift, true)
    }

    fn build_with(
        edges: &[(usize, usize, f64)],
        free_of: &[Option<usize>],
        n_free: usize,
        diag_shift: Option<&[f64]>,
        allow_negative: bool,
    ) -> Self {
        let keep = |w: f64| w.is_finite() && if allow_negative { w != 0.0 } else { w > 0.0 };
        let mut diag = vec![0.0_f64; n_free];
        let mut free_counts = vec![0_usize; n_free];
        let mut pin_counts = vec![0_usize; n_free];
        for &(first, second, weight) in edges {
            if !keep(weight) {
                continue;
            }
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
        if let Some(shift) = diag_shift {
            debug_assert_eq!(shift.len(), n_free);
            for (slot, &val) in diag.iter_mut().zip(shift) {
                *slot += val;
            }
        }
        let row_ptr = prefix_sums(&free_counts);
        let pin_ptr = prefix_sums(&pin_counts);
        let mut off_col = vec![0_usize; row_ptr[n_free]];
        let mut off_val = vec![0.0_f64; row_ptr[n_free]];
        let mut pin_local = vec![0_usize; pin_ptr[n_free]];
        let mut pin_val = vec![0.0_f64; pin_ptr[n_free]];
        let mut free_cursor = row_ptr[..n_free].to_vec();
        let mut pin_cursor = pin_ptr[..n_free].to_vec();
        for &(first, second, weight) in edges {
            if !keep(weight) {
                continue;
            }
            match (free_of[first], free_of[second]) {
                (Some(fi), Some(fj)) => {
                    off_col[free_cursor[fi]] = fj;
                    off_val[free_cursor[fi]] = weight;
                    free_cursor[fi] += 1;
                    off_col[free_cursor[fj]] = fi;
                    off_val[free_cursor[fj]] = weight;
                    free_cursor[fj] += 1;
                }
                (Some(fi), None) => {
                    pin_local[pin_cursor[fi]] = second;
                    pin_val[pin_cursor[fi]] = weight;
                    pin_cursor[fi] += 1;
                }
                (None, Some(fj)) => {
                    pin_local[pin_cursor[fj]] = first;
                    pin_val[pin_cursor[fj]] = weight;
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

    #[must_use]
    pub fn has_positive_diag(&self) -> bool {
        self.diag.iter().all(|&val| val > 0.0 && val.is_finite())
    }

    /// Computes harmonic RHS `rhs[row] = sum_{p in pin(row)} weight * boundary[p]` for `solve_pcg_vec3`.
    #[must_use]
    pub fn rhs_from_boundary(&self, boundary: &[DVec3]) -> Vec<DVec3> {
        (0..self.n_free)
            .map(|row| {
                self.pin_neighbors(row).fold(DVec3::ZERO, |acc, (pin, weight)| {
                    mul_add_vec3(boundary[pin], DVec3::splat(weight), acc)
                })
            })
            .collect()
    }

    #[must_use]
    pub const fn n_free(&self) -> usize {
        self.n_free
    }

    /// Iterates `(free_neighbor_index, edge_weight)` for free row `row`.
    pub fn free_neighbors(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.row_ptr[row]..self.row_ptr[row + 1];
        self.off_col[range.clone()]
            .iter()
            .copied()
            .zip(self.off_val[range].iter().copied())
    }

    /// Iterates `(pinned_vertex_index, edge_weight)` for free row `row`.
    pub fn pin_neighbors(&self, row: usize) -> impl Iterator<Item = (usize, f64)> + '_ {
        let range = self.pin_ptr[row]..self.pin_ptr[row + 1];
        self.pin_local[range.clone()]
            .iter()
            .copied()
            .zip(self.pin_val[range].iter().copied())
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

    fn apply_scaled_ssor(&self, scale: f64, inv_diag: &[f64], rhs: &[f64], out: &mut [f64]) {
        for row in 0..self.n_free {
            let mut lower = 0.0;
            let range = self.row_ptr[row]..self.split[row];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                lower = weight.mul_add(out[col], lower);
            }
            out[row] = scale.mul_add(lower, rhs[row]) * inv_diag[row];
        }
        for row in (0..self.n_free).rev() {
            let mut upper = 0.0;
            let range = self.split[row]..self.row_ptr[row + 1];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                upper = weight.mul_add(out[col], upper);
            }
            out[row] = (scale * upper).mul_add(inv_diag[row], out[row]);
        }
    }

    fn apply_ssor(&self, rhs: &[f64], out: &mut [f64]) {
        self.apply_scaled_ssor(1.0, &self.inv_diag, rhs, out);
    }

    /// Solves the SPD screened membrane + thin-plate biharmonic system
    /// `(M + alpha1 * L + alpha2 * L * M^{-1} * L) sol = rhs` for a single scalar channel
    /// using matrix-free PCG with factored SSOR preconditioning.
    ///
    /// Expects `self` to be an unshifted symmetric positive semi-definite Laplacian `L`
    /// (`diag_shift = None`), `mass.len() == self.n_free()`, every `mass[i] > 0.0`,
    /// `alpha1 >= 0.0`, and `alpha2 >= 0.0`.
    pub fn solve_screened_biharmonic(
        &self,
        mass: &[f64],
        alpha1: f64,
        alpha2: f64,
        rhs: &[f64],
        sol: &mut [f64],
    ) -> SolveStats {
        let n = self.n_free;
        sol.fill(0.0);
        if n == 0 {
            return SolveStats::default();
        }
        debug_assert_eq!(mass.len(), n);
        debug_assert_eq!(rhs.len(), n);
        debug_assert_eq!(sol.len(), n);

        let rhs_norm_sq = dot(rhs, rhs);
        if rhs_norm_sq == 0.0 || !rhs_norm_sq.is_finite() {
            return SolveStats::default();
        }
        if !alpha1.is_finite() || !alpha2.is_finite() || alpha1 < 0.0 || alpha2 < 0.0 {
            return SolveStats {
                iters: 0,
                rel_residual: 1.0,
            };
        }
        if alpha1 == 0.0 && alpha2 == 0.0 {
            for ((slot, &b), &m) in sol.iter_mut().zip(rhs).zip(mass) {
                *slot = if m > 0.0 { b / m } else { 0.0 };
            }
            return SolveStats {
                iters: 1,
                rel_residual: 0.0,
            };
        }

        let op = ScreenedOp::new(self, mass, alpha1, alpha2);
        let mut scratch = PcgScratch::new(n);
        let mut tmp_l = vec![0.0_f64; n];
        let mut tmp_m = vec![0.0_f64; n];

        let tol_sq = PCG_REL_TOL_SQ * rhs_norm_sq;
        scratch.residual.copy_from_slice(rhs);
        op.precond(&scratch.residual, &mut scratch.precond, &mut tmp_l);
        scratch.dir.copy_from_slice(&scratch.precond);
        let mut rz = dot(&scratch.residual, &scratch.precond);
        let max_iters = (2 * n).clamp(MIN_PCG_ITERS, MAX_PCG_ITERS);
        let mut iters = 0_usize;
        let mut err_norm_sq = rhs_norm_sq;
        for iter in 0..max_iters {
            if rz <= 0.0 || !rz.is_finite() {
                break;
            }
            op.mul(&scratch.dir, &mut scratch.mat_dir, &mut tmp_l, &mut tmp_m);
            let pap = dot(&scratch.dir, &scratch.mat_dir);
            if pap <= 0.0 || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            iters = iter + 1;
            err_norm_sq = 0.0;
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
            op.precond(&scratch.residual, &mut scratch.precond, &mut tmp_l);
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
        SolveStats {
            iters,
            rel_residual: (err_norm_sq / rhs_norm_sq).sqrt(),
        }
    }

    /// Solves `A sol = rhs` for a single scalar channel using SSOR-preconditioned CG.
    pub fn solve_pcg(&self, rhs: &[f64], sol: &mut [f64], scratch: &mut PcgScratch) -> SolveStats {
        sol.fill(0.0);
        if self.n_free == 0 {
            return SolveStats::default();
        }
        let rhs_norm_sq = dot(rhs, rhs);
        if rhs_norm_sq == 0.0 || !rhs_norm_sq.is_finite() {
            return SolveStats::default();
        }
        let tol_sq = PCG_REL_TOL_SQ * rhs_norm_sq;
        scratch.residual.copy_from_slice(rhs);
        self.apply_ssor(&scratch.residual, &mut scratch.precond);
        scratch.dir.copy_from_slice(&scratch.precond);
        let mut rz = dot(&scratch.residual, &scratch.precond);
        let max_iters = (2 * self.n_free).clamp(MIN_PCG_ITERS, MAX_PCG_ITERS);
        let mut iters = 0_usize;
        let mut err_norm_sq = rhs_norm_sq;
        for iter in 0..max_iters {
            if rz <= 0.0 || !rz.is_finite() {
                break;
            }
            self.mul(&scratch.dir, &mut scratch.mat_dir);
            let pap = dot(&scratch.dir, &scratch.mat_dir);
            if pap <= 0.0 || !pap.is_finite() {
                break;
            }
            let alpha = rz / pap;
            iters = iter + 1;
            err_norm_sq = 0.0;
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
        SolveStats {
            iters,
            rel_residual: (err_norm_sq / rhs_norm_sq).sqrt(),
        }
    }

    fn mul_vec3(&self, vec: &[DVec3], out: &mut [DVec3]) {
        for (row, (&diag_val, slot)) in self.diag.iter().zip(out.iter_mut()).enumerate() {
            let mut acc = vec[row] * diag_val;
            let range = self.row_ptr[row]..self.row_ptr[row + 1];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                acc = mul_add_vec3(DVec3::splat(-weight), vec[col], acc);
            }
            *slot = acc;
        }
    }

    fn apply_ssor_vec3(&self, rhs: &[DVec3], out: &mut [DVec3]) {
        for row in 0..self.n_free {
            let mut sum = rhs[row];
            let range = self.row_ptr[row]..self.split[row];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                sum = mul_add_vec3(DVec3::splat(weight), out[col], sum);
            }
            out[row] = sum * self.inv_diag[row];
        }
        for row in (0..self.n_free).rev() {
            let mut sum = DVec3::ZERO;
            let range = self.split[row]..self.row_ptr[row + 1];
            for (&col, &weight) in self.off_col[range.clone()].iter().zip(&self.off_val[range]) {
                sum = mul_add_vec3(DVec3::splat(weight), out[col], sum);
            }
            out[row] = mul_add_vec3(DVec3::splat(self.inv_diag[row]), sum, out[row]);
        }
    }

    /// Solves `A sol = rhs` for all 3 XYZ channels in one CSR sweep per PCG iteration.
    pub fn solve_pcg_vec3(&self, rhs: &[DVec3], sol: &mut [DVec3], scratch: &mut Vec3PcgScratch) -> SolveStats {
        sol.fill(DVec3::ZERO);
        if self.n_free == 0 {
            return SolveStats::default();
        }
        let rhs_arr = dot_vec3(rhs, rhs).to_array();
        let total_rhs_sq = rhs_arr[0] + rhs_arr[1] + rhs_arr[2];
        if total_rhs_sq == 0.0 || !total_rhs_sq.is_finite() {
            return SolveStats::default();
        }
        let total_tol_sq = PCG_REL_TOL_SQ * total_rhs_sq;
        let mut active = [rhs_arr[0] > 0.0, rhs_arr[1] > 0.0, rhs_arr[2] > 0.0];
        scratch.residual.copy_from_slice(rhs);
        self.apply_ssor_vec3(&scratch.residual, &mut scratch.precond);
        scratch.dir.copy_from_slice(&scratch.precond);
        let mut rz = dot_vec3(&scratch.residual, &scratch.precond).to_array();
        let max_iters = (2 * self.n_free).clamp(MIN_PCG_ITERS, MAX_PCG_ITERS);
        let mut iters = 0_usize;
        let mut err_sq_total = total_rhs_sq;
        for iter in 0..max_iters {
            self.mul_vec3(&scratch.dir, &mut scratch.mat_dir);
            let pap = dot_vec3(&scratch.dir, &scratch.mat_dir).to_array();
            let (alpha_arr, _) = axis_ratios(&mut active, rz, pap);
            if !any_active(active) {
                break;
            }
            let alpha = DVec3::from_array(alpha_arr);
            let neg_alpha = -alpha;
            iters = iter + 1;
            let mut err_vec = DVec3::ZERO;
            for ((sol_i, res_i), (&dir_i, &ap_i)) in sol
                .iter_mut()
                .zip(scratch.residual.iter_mut())
                .zip(scratch.dir.iter().zip(&scratch.mat_dir))
            {
                *sol_i = mul_add_vec3(alpha, dir_i, *sol_i);
                let next_res = mul_add_vec3(neg_alpha, ap_i, *res_i);
                *res_i = next_res;
                err_vec = mul_add_vec3(next_res, next_res, err_vec);
            }
            let err_arr = err_vec.to_array();
            err_sq_total = err_arr[0] + err_arr[1] + err_arr[2];
            for axis in 0..3 {
                if active[axis] && err_arr[axis] <= PCG_REL_TOL_SQ * rhs_arr[axis] {
                    active[axis] = false;
                }
            }
            if err_sq_total <= total_tol_sq || !any_active(active) {
                break;
            }
            self.apply_ssor_vec3(&scratch.residual, &mut scratch.precond);
            let rz_next = dot_vec3(&scratch.residual, &scratch.precond).to_array();
            let (beta_arr, mask_arr) = axis_ratios(&mut active, rz_next, rz);
            if !any_active(active) {
                break;
            }
            let beta = DVec3::from_array(beta_arr);
            let mask = DVec3::from_array(mask_arr);
            for (dir_i, &prec_i) in scratch.dir.iter_mut().zip(&scratch.precond) {
                *dir_i = mul_add_vec3(beta, *dir_i, prec_i * mask);
            }
            rz = rz_next;
        }
        SolveStats {
            iters,
            rel_residual: (err_sq_total / total_rhs_sq).sqrt(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn vec3_pcg_matches_scalar_pcg_with_diag_shift_and_zero_axis() {
        let edges = vec![(0, 1, 1.5), (0, 2, 0.7), (1, 2, 2.0), (1, 3, 1.2), (2, 3, 0.9)];
        let free_of = [Some(0), Some(1), Some(2), None];
        let shift = [0.4, 0.8, 0.2];
        let lap = FreeLaplacian::build(&edges, &free_of, 3, Some(&shift));

        let rhs = [
            DVec3::new(1.0, 0.0, -2.5),
            DVec3::new(-0.5, 0.0, 1.25),
            DVec3::new(0.75, 0.0, 0.5),
        ];
        let mut sol_vec = vec![DVec3::ZERO; 3];
        let mut scratch_vec = Vec3PcgScratch::new(3);
        let stats_vec = lap.solve_pcg_vec3(&rhs, &mut sol_vec, &mut scratch_vec);
        assert!(stats_vec.iters > 0);
        assert!(stats_vec.rel_residual < 1e-9);

        let mut scratch_scalar = PcgScratch::new(3);
        for axis in 0..3 {
            let rhs_axis: Vec<f64> = rhs.iter().map(|v| v.to_array()[axis]).collect();
            let mut sol_axis = vec![0.0; 3];
            let stats_axis = lap.solve_pcg(&rhs_axis, &mut sol_axis, &mut scratch_scalar);
            assert!(stats_axis.rel_residual < 1e-9);
            for (v, &expected) in sol_vec.iter().zip(&sol_axis) {
                assert!((v.to_array()[axis] - expected).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn build_signed_with_negative_edge_matches_dense_oracle() {
        // Free nodes 0, 1, 2; pinned nodes 3, 4. Edge (0, 1) has negative weight -0.4 (obtuse).
        let edges = vec![
            (0, 1, -0.4),
            (0, 2, 1.2),
            (0, 3, 2.0),
            (1, 2, 1.5),
            (1, 4, 2.5),
            (2, 3, 0.8),
            (2, 4, 0.9),
        ];
        let free_of = [Some(0), Some(1), Some(2), None, None];
        let lap = FreeLaplacian::build_signed(&edges, &free_of, 3, None);
        assert!(lap.has_positive_diag());

        let boundary = [
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::ZERO,
            DVec3::new(1.0, -2.0, 0.5),
            DVec3::new(-0.5, 3.0, 1.5),
        ];
        let rhs = lap.rhs_from_boundary(&boundary);
        let mut sol = vec![DVec3::ZERO; 3];
        let mut scratch = Vec3PcgScratch::new(3);
        let stats = lap.solve_pcg_vec3(&rhs, &mut sol, &mut scratch);
        assert!(stats.rel_residual < 1e-10);

        // Dense 3x3 oracle: A_ii = sum w_ij, A_ij = -w_ij.
        let dense = glam::DMat3::from_cols(
            DVec3::new(-0.4 + 1.2 + 2.0, 0.4, -1.2),
            DVec3::new(0.4, -0.4 + 1.5 + 2.5, -1.5),
            DVec3::new(-1.2, -1.5, 1.2 + 1.5 + 0.8 + 0.9),
        );
        let inv = dense.inverse();
        for axis in 0..3 {
            let b = DVec3::new(
                rhs[0].to_array()[axis],
                rhs[1].to_array()[axis],
                rhs[2].to_array()[axis],
            );
            let expected = (inv * b).to_array();
            for (row, &exp) in expected.iter().enumerate() {
                assert!((sol[row].to_array()[axis] - exp).abs() < 1e-11);
            }
        }
    }

    #[test]
    fn screened_biharmonic_matches_dense_oracle_and_preserves_constants() {
        // 3-node unpinned graph with symmetric cotangent weights and non-uniform lumped masses.
        let edges = vec![(0, 1, 1.5), (0, 2, 0.7), (1, 2, 2.0)];
        let free_of = [Some(0), Some(1), Some(2)];
        let lap = FreeLaplacian::build(&edges, &free_of, 3, None);
        let mass = [0.25, 0.5, 0.4];
        let raw = [1.2, -0.6, 0.3];
        let rhs: Vec<f64> = mass.iter().zip(&raw).map(|(&m, &h)| m * h).collect();

        // Dense L = [[2.2, -1.5, -0.7], [-1.5, 3.5, -2.0], [-0.7, -2.0, 2.7]].
        let l_mat = glam::DMat3::from_cols(
            DVec3::new(2.2, -1.5, -0.7),
            DVec3::new(-1.5, 3.5, -2.0),
            DVec3::new(-0.7, -2.0, 2.7),
        );
        let m_mat = glam::DMat3::from_diagonal(DVec3::from_array(mass));
        let m_inv = glam::DMat3::from_diagonal(DVec3::new(1.0 / mass[0], 1.0 / mass[1], 1.0 / mass[2]));
        let l2 = l_mat * m_inv * l_mat;

        for (alpha1, alpha2) in [(0.3, 0.0), (0.25, 0.08), (0.0, 0.15)] {
            let mut sol = vec![0.0; 3];
            let stats = lap.solve_screened_biharmonic(&mass, alpha1, alpha2, &rhs, &mut sol);
            assert!(stats.rel_residual < 1e-10, "res = {}", stats.rel_residual);

            let dense_a = m_mat + l_mat * alpha1 + l2 * alpha2;
            let expected = (dense_a.inverse() * DVec3::from_array(rhs.as_slice().try_into().expect("3"))).to_array();
            for (got, exp) in sol.iter().zip(expected) {
                assert!((got - exp).abs() < 1e-10, "got = {got}, exp = {exp}");
            }
        }

        // Constant signal is preserved identically since L * 1 = 0.
        let const_rhs: Vec<f64> = mass.iter().map(|&m| m * 2.5).collect();
        let mut const_sol = vec![0.0; 3];
        let stats = lap.solve_screened_biharmonic(&mass, 0.4, 0.12, &const_rhs, &mut const_sol);
        assert!(stats.rel_residual < 1e-10);
        for &val in &const_sol {
            assert!((val - 2.5).abs() < 1e-10, "val = {val}");
        }
    }

    #[test]
    fn screened_biharmonic_handles_tiny_and_non_finite_scales() {
        let edges = vec![(0, 1, 1.5), (0, 2, 0.7), (1, 2, 2.0)];
        let free_of = [Some(0), Some(1), Some(2)];
        let lap = FreeLaplacian::build(&edges, &free_of, 3, None);
        let mass = [0.25, 0.5, 0.4];
        let raw = [1.2, -0.6, 0.3];
        let rhs: Vec<f64> = mass.iter().zip(&raw).map(|(&m, &h)| m * h).collect();

        // Tiny radius r = 1e-40 => alpha1 ~ 1e-80, alpha2 ~ 1e-160 must recover h_raw without underflow collapse.
        let r = 1e-40_f64;
        let r2 = r * r;
        for (alpha1, alpha2) in [(r2, 0.0), (0.825 * r2, 0.175 * r2 * r2)] {
            let mut sol = vec![0.0; 3];
            let stats = lap.solve_screened_biharmonic(&mass, alpha1, alpha2, &rhs, &mut sol);
            assert!(stats.iters > 0);
            assert!(stats.rel_residual < 1e-10, "res = {}", stats.rel_residual);
            for (&got, &exp) in sol.iter().zip(&raw) {
                assert!((got - exp).abs() < 1e-12, "got = {got}, exp = {exp}");
            }
        }

        // Non-finite alphas bail out cleanly with finite zero solution and residual 1.0.
        let mut sol = vec![1.0; 3];
        let stats = lap.solve_screened_biharmonic(&mass, 1.0, f64::INFINITY, &rhs, &mut sol);
        assert_eq!(stats.iters, 0);
        assert!((stats.rel_residual - 1.0).abs() < 1e-12);
        assert!(sol.iter().all(|&v| v == 0.0));
    }
}
