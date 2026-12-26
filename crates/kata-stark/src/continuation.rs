//! Rigid-aware target interpolation for incremental continuation solves.
use kata_physics::{Config, Error, Problem, Reply};

const RIGID_FIT_TOL_M: f64 = 1e-5;
const JACOBI_SWEEPS: usize = 32;

fn add(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] + b[0], a[1] + b[1], a[2] + b[2]]
}

fn sub(a: [f64; 3], b: [f64; 3]) -> [f64; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}

fn scale(a: [f64; 3], s: f64) -> [f64; 3] {
    [a[0] * s, a[1] * s, a[2] * s]
}

fn lerp3(a: [f64; 3], b: [f64; 3], t: f64) -> [f64; 3] {
    let s = 1.0 - t;
    [
        s.mul_add(a[0], t * b[0]),
        s.mul_add(a[1], t * b[1]),
        s.mul_add(a[2], t * b[2]),
    ]
}

fn norm_sq(a: [f64; 3]) -> f64 {
    a[2].mul_add(a[2], a[1].mul_add(a[1], a[0] * a[0]))
}

fn quat_to_mat(quat: [f64; 4]) -> [[f64; 3]; 3] {
    let [qw, qx, qy, qz] = quat;
    let xx = qx * qx;
    let yy = qy * qy;
    let zz = qz * qz;
    let xy = qx * qy;
    let xz = qx * qz;
    let yz = qy * qz;
    let wx = qw * qx;
    let wy = qw * qy;
    let wz = qw * qz;
    [
        [2.0_f64.mul_add(-(yy + zz), 1.0), 2.0 * (xy - wz), 2.0 * (xz + wy)],
        [2.0 * (xy + wz), 2.0_f64.mul_add(-(xx + zz), 1.0), 2.0 * (yz - wx)],
        [2.0 * (xz - wy), 2.0 * (yz + wx), 2.0_f64.mul_add(-(xx + yy), 1.0)],
    ]
}

fn mat_vec(m: [[f64; 3]; 3], v: [f64; 3]) -> [f64; 3] {
    [
        m[0][2].mul_add(v[2], m[0][1].mul_add(v[1], m[0][0] * v[0])),
        m[1][2].mul_add(v[2], m[1][1].mul_add(v[1], m[1][0] * v[0])),
        m[2][2].mul_add(v[2], m[2][1].mul_add(v[1], m[2][0] * v[0])),
    ]
}

/// Largest-eigenvalue unit eigenvector of a 4x4 symmetric matrix via cyclic Jacobi rotations.
fn max_eigenvector_4x4(mut mat: [[f64; 4]; 4]) -> [f64; 4] {
    let mut vecs = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];
    for _ in 0..JACOBI_SWEEPS {
        let mut pivot_p = 0;
        let mut pivot_q = 1;
        let mut max_off = 0.0_f64;
        for (row_idx, row) in mat.iter().enumerate() {
            for (col_idx, &entry) in row.iter().enumerate().skip(row_idx + 1) {
                let val = entry.abs();
                if val > max_off {
                    max_off = val;
                    pivot_p = row_idx;
                    pivot_q = col_idx;
                }
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let app = mat[pivot_p][pivot_p];
        let aqq = mat[pivot_q][pivot_q];
        let apq = mat[pivot_p][pivot_q];
        let tau = (aqq - app) / (2.0 * apq);
        let tan_v = if tau >= 0.0 {
            1.0 / (tau + tau.hypot(1.0))
        } else {
            -1.0 / (-tau + tau.hypot(1.0))
        };
        let cos_v = 1.0 / tan_v.hypot(1.0);
        let sin_v = tan_v * cos_v;
        for row_idx in 0..4 {
            if row_idx != pivot_p && row_idx != pivot_q {
                let arp = mat[row_idx][pivot_p];
                let arq = mat[row_idx][pivot_q];
                mat[row_idx][pivot_p] = sin_v.mul_add(-arq, cos_v * arp);
                mat[pivot_p][row_idx] = mat[row_idx][pivot_p];
                mat[row_idx][pivot_q] = cos_v.mul_add(arq, sin_v * arp);
                mat[pivot_q][row_idx] = mat[row_idx][pivot_q];
            }
        }
        mat[pivot_p][pivot_p] = (sin_v * sin_v).mul_add(aqq, (cos_v * cos_v).mul_add(app, -2.0 * sin_v * cos_v * apq));
        mat[pivot_q][pivot_q] = (cos_v * cos_v).mul_add(aqq, (sin_v * sin_v).mul_add(app, 2.0 * sin_v * cos_v * apq));
        mat[pivot_p][pivot_q] = 0.0;
        mat[pivot_q][pivot_p] = 0.0;
        for row in &mut vecs {
            let vrp = row[pivot_p];
            let vrq = row[pivot_q];
            row[pivot_p] = sin_v.mul_add(-vrq, cos_v * vrp);
            row[pivot_q] = cos_v.mul_add(vrq, sin_v * vrp);
        }
    }
    let mut best = 0;
    for i in 1..4 {
        if mat[i][i] > mat[best][best] {
            best = i;
        }
    }
    let mut quat = [vecs[0][best], vecs[1][best], vecs[2][best], vecs[3][best]];
    let len = quat.iter().map(|val| val * val).sum::<f64>().sqrt();
    if len > 0.0 {
        for val in &mut quat {
            *val /= len;
        }
    }
    if quat[0] < 0.0 {
        for val in &mut quat {
            *val = -*val;
        }
    }
    quat
}

/// Fits a proper rigid rotation quaternion `q` and centroids `(c0, c1)` mapping `start` to `target`
/// via Horn's quaternion method, returning `None` if the motion is non-rigid or degenerate.
fn fit_rigid(start: &[[f64; 3]], target: &[[f64; 3]]) -> Option<([f64; 4], [f64; 3], [f64; 3])> {
    let n = start.len();
    if n < 2 || n != target.len() {
        return None;
    }
    let count = u32::try_from(n).ok()?;
    let inv_n = 1.0 / f64::from(count);
    let mut c0 = [0.0; 3];
    let mut c1 = [0.0; 3];
    for (a, b) in start.iter().zip(target) {
        c0 = add(c0, *a);
        c1 = add(c1, *b);
    }
    c0 = scale(c0, inv_n);
    c1 = scale(c1, inv_n);

    // Build cross-covariance S = sum_i (x_i - c0) (y_i - c1)^T.
    let mut s = [[0.0; 3]; 3];
    let mut spread = 0.0;
    for (&a, &b) in start.iter().zip(target) {
        let x = sub(a, c0);
        let y = sub(b, c1);
        spread += norm_sq(x);
        for r in 0..3 {
            for c in 0..3 {
                s[r][c] = x[r].mul_add(y[c], s[r][c]);
            }
        }
    }
    if spread < 1e-12 {
        return None;
    }

    // Horn's 4x4 symmetric matrix N whose maximum eigenvector is the optimal unit quaternion.
    let sxx = s[0][0];
    let sxy = s[0][1];
    let sxz = s[0][2];
    let syx = s[1][0];
    let syy = s[1][1];
    let syz = s[1][2];
    let szx = s[2][0];
    let szy = s[2][1];
    let szz = s[2][2];
    let n_mat = [
        [sxx + syy + szz, syz - szy, szx - sxz, sxy - syx],
        [syz - szy, sxx - syy - szz, sxy + syx, szx + sxz],
        [szx - sxz, sxy + syx, -sxx + syy - szz, syz + szy],
        [sxy - syx, szx + sxz, syz + szy, -sxx - syy + szz],
    ];
    let q = max_eigenvector_4x4(n_mat);
    let rot = quat_to_mat(q);
    for (&a, &b) in start.iter().zip(target) {
        let pred = add(mat_vec(rot, sub(a, c0)), c1);
        if norm_sq(sub(pred, b)) > RIGID_FIT_TOL_M * RIGID_FIT_TOL_M {
            return None;
        }
    }
    Some((q, c0, c1))
}

/// Interpolates point positions from `start` to `target` at fraction `t` in `[0, 1]`,
/// using rigid rotation SLERP when the motion is rigid and linear interpolation otherwise.
#[must_use]
pub fn interpolate_points(start: &[[f64; 3]], target: &[[f64; 3]], t: f64) -> Vec<[f64; 3]> {
    if t <= 0.0 {
        return start.to_vec();
    }
    if t >= 1.0 {
        return target.to_vec();
    }
    let unchanged = start
        .iter()
        .zip(target)
        .all(|(a, b)| (a[0] - b[0]).abs().max((a[1] - b[1]).abs()).max((a[2] - b[2]).abs()) <= 1e-12);
    if unchanged {
        return start.to_vec();
    }
    if let Some((q, c0, c1)) = fit_rigid(start, target) {
        let sin_half = q[1].hypot(q[2]).hypot(q[3]);
        let rot = if sin_half < 1e-12 {
            [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]
        } else {
            let half = sin_half.atan2(q[0]);
            let scaled = t * half;
            let k = scaled.sin() / sin_half;
            quat_to_mat([scaled.cos(), q[1] * k, q[2] * k, q[3] * k])
        };
        let ct = lerp3(c0, c1, t);
        return start.iter().map(|&p| add(mat_vec(rot, sub(p, c0)), ct)).collect();
    }
    start.iter().zip(target).map(|(&a, &b)| lerp3(a, b, t)).collect()
}

/// Builds the intermediate subproblem at continuation fraction `t` in `(0, 1]`,
/// warm-started from `current` positions.
#[must_use]
pub fn step_problem(original: &Problem, current: &[Vec<[f64; 3]>], t: f64) -> Problem {
    let mut sub = original.clone();
    for (idx, body) in sub.bodies.iter_mut().enumerate() {
        let orig = &original.bodies[idx];
        body.start.clone_from(&current[idx]);
        body.target = interpolate_points(&orig.start, &orig.target, t);
        for (g_idx, group) in body.pin_groups.iter_mut().enumerate() {
            let orig_group = &orig.pin_groups[g_idx];
            let g_start: Vec<[f64; 3]> = orig_group.points.iter().map(|&p| orig.start[p as usize]).collect();
            let g_target: Vec<[f64; 3]> = orig_group
                .points
                .iter()
                .enumerate()
                .map(|(j, &p)| orig_group.targets.get(j).copied().unwrap_or(orig.target[p as usize]))
                .collect();
            group.targets = interpolate_points(&g_start, &g_target, t);
        }
    }
    sub
}

/// Rejected Newton iterates (including exhausted inversion backtracking) never become warm starts.
pub fn solve(problem: &Problem, config: &Config) -> Result<Reply, Error> {
    let mut current: Vec<_> = problem.bodies.iter().map(|b| b.start.clone()).collect();
    let mut slide_faces = Vec::<u32>::new();
    let mut accepted = 0.;
    let mut bisections = 0;
    let mut newton = 0_u32;
    let mut retries = 0_u32;
    let mut seconds = 0.;
    let mut pending = Vec::new();
    for step in 1..=config.continuation_steps {
        pending.push(f64::from(step) / f64::from(config.continuation_steps));
        while let Some(t) = pending.pop() {
            let mut sub = step_problem(problem, &current, t);
            let mut faces = slide_faces.iter();
            for group in &mut sub.attachments {
                if matches!(group.kind, kata_physics::AttachmentKind::Slide { .. }) {
                    let triangles = &sub.bodies[group.body_b as usize].triangles;
                    for (target, &f) in group.targets_b.as_chunks_mut::<3>().0.iter_mut().zip(&mut faces) {
                        *target = triangles[f as usize];
                    }
                }
            }
            let super::wire::Attempt {
                mut reply,
                stalled,
                slide_faces: landed,
            } = super::solve_once(&sub, config)?;
            newton = newton.saturating_add(reply.newton_steps);
            retries = retries.saturating_add(reply.retries);
            seconds += reply.seconds;
            if stalled && bisections < config.max_bisections {
                bisections += 1;
                pending.push(t);
                pending.push(f64::midpoint(accepted, t));
                continue;
            }
            if !reply.converged || (step == config.continuation_steps && pending.is_empty()) {
                reply.newton_steps = newton;
                reply.retries = retries;
                reply.seconds = seconds;
                reply.bisections = bisections;
                reply.target_fraction = t;
                return Ok(reply);
            }
            slide_faces = landed;
            accepted = t;
            current = reply.positions;
        }
    }
    unreachable!("positive step count")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rigid_90_deg_rotation_interpolates_without_shrinkage() {
        let start = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
        // Rotate 90 degrees about +Z and translate by [0.2, -0.1, 0.3].
        let target: Vec<[f64; 3]> = start.iter().map(|&[x, y, z]| [-y + 0.2, x - 0.1, z + 0.3]).collect();
        let mid = interpolate_points(&start, &target, 0.5);
        // Edge lengths must remain exactly 1.0 at t=0.5 (linear lerp would shrink to ~0.707).
        for j in 1..4 {
            let len = norm_sq(sub(mid[j], mid[0])).sqrt();
            assert!((len - 1.0).abs() < 1e-10, "edge {j} length drifted to {len}");
        }
    }

    #[test]
    fn a_turning_pair_of_pins_does_not_collapse() {
        let pins = [[-1., 0., 0.], [1., 0., 0.]];
        let mid = interpolate_points(&pins, &[pins[1], pins[0]], 0.5);
        assert!((norm_sq(sub(mid[1], mid[0])) - 4.).abs() < 1e-12);
    }

    #[test]
    fn non_rigid_stretch_falls_back_to_linear_interpolation() {
        let start = vec![[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let target = vec![[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [0.0, 1.0, 0.0]];
        let mid = interpolate_points(&start, &target, 0.5);
        assert!((mid[1][0] - 1.5).abs() < 1e-12);
    }
}
