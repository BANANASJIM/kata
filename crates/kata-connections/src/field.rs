use glam::{DMat3, DVec3};

/// Eigenvalues (descending) and orthonormal eigenvectors of a symmetric 3x3 matrix.
#[must_use]
pub fn symmetric_eigen(mat: DMat3) -> [(f64, DVec3); 3] {
    let raw = mat.to_cols_array_2d();
    let mut sym = [[0.0_f64; 3]; 3];
    for row in 0..3 {
        sym[row][row] = raw[row][row];
        for col in (row + 1)..3 {
            let avg = f64::midpoint(raw[col][row], raw[row][col]);
            sym[row][col] = avg;
            sym[col][row] = avg;
        }
    }
    let mut vecs = [DVec3::X, DVec3::Y, DVec3::Z];
    for _ in 0..16 {
        let mut converged = true;
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            let off = sym[p][q];
            let scale = sym[p][p].abs() + sym[q][q].abs();
            if off.abs() <= f64::EPSILON * scale {
                continue;
            }
            converged = false;
            let diff = sym[q][q] - sym[p][p];
            let tau = diff / (2.0 * off);
            let root = tau.hypot(1.0);
            let tan = if tau >= 0.0 {
                (tau + root).recip()
            } else {
                -(root - tau).recip()
            };
            let cos = tan.hypot(1.0).recip();
            let sin = tan * cos;
            sym[p][p] = (-tan).mul_add(off, sym[p][p]);
            sym[q][q] = tan.mul_add(off, sym[q][q]);
            sym[p][q] = 0.0;
            sym[q][p] = 0.0;
            let other = 3 - p - q;
            let rp = sym[other][p];
            let rq = sym[other][q];
            let rot_first = cos.mul_add(rp, -(sin * rq));
            let rot_second = sin.mul_add(rp, cos * rq);
            sym[other][p] = rot_first;
            sym[p][other] = rot_first;
            sym[other][q] = rot_second;
            sym[q][other] = rot_second;
            let vp = vecs[p];
            let vq = vecs[q];
            vecs[p] = vp * cos - vq * sin;
            vecs[q] = vp * sin + vq * cos;
        }
        if converged {
            break;
        }
    }
    let mut pairs = [(sym[0][0], vecs[0]), (sym[1][1], vecs[1]), (sym[2][2], vecs[2])];
    if pairs[0].0 < pairs[1].0 {
        pairs.swap(0, 1);
    }
    if pairs[1].0 < pairs[2].0 {
        pairs.swap(1, 2);
    }
    if pairs[0].0 < pairs[1].0 {
        pairs.swap(0, 1);
    }
    pairs
}
