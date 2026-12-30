//! Decompositions of 3x3 matrices.

use faer::{Mat, MatRef, Side};
use glam::{DMat3, DQuat, DVec3};

fn dense(m: DMat3) -> Mat<f64> {
    Mat::from_fn(3, 3, |row, column| m.col(column)[row])
}

fn columns(m: MatRef<'_, f64>) -> [DVec3; 3] {
    std::array::from_fn(|column| DVec3::from_array(std::array::from_fn(|row| m[(row, column)])))
}

/// Eigenvalues, largest first, and orthonormal eigenvectors of a finite symmetric matrix.
#[must_use]
pub fn symmetric_eigen(m: DMat3) -> [(f64, DVec3); 3] {
    let eigen = dense(m)
        .self_adjoint_eigen(Side::Lower)
        .expect("a finite matrix converges");
    let axes = columns(eigen.U());
    [2, 1, 0].map(|k| (eigen.S()[k], axes[k]))
}

/// The mean square distance of `points` from `center` along each principal axis, largest first, with the axes.
#[must_use]
pub fn principal_axes(points: impl IntoIterator<Item = DVec3>, center: DVec3) -> [(f64, DVec3); 3] {
    let (mut sum, mut count) = (DMat3::ZERO, 0_u32);
    for point in points {
        let d = point - center;
        sum += DMat3::from_cols(d * d.x, d * d.y, d * d.z);
        count += 1;
    }
    symmetric_eigen(sum / f64::from(count.max(1)))
}

/// The rotation closest to a finite matrix, without stretch or shear.
#[must_use]
pub fn polar_rotation(m: DMat3) -> DMat3 {
    polar(m).0
}

/// The rotation closest to a finite matrix, and the matching scale: the sum of its stretches along that rotation.
#[must_use]
pub fn polar(m: DMat3) -> (DMat3, f64) {
    let svd = dense(m).svd().expect("a finite matrix converges");
    let (u, v, s) = (columns(svd.U()), columns(svd.V()), svd.S());
    if s[0] == 0. {
        return (DMat3::IDENTITY, 0.);
    }
    if s[1] <= s[0] * 1e-10 {
        return (DMat3::from_quat(DQuat::from_rotation_arc(v[0], u[0])), s[0]);
    }
    let (u, v) = (
        DMat3::from_cols_array_2d(&u.map(|c| c.to_array())),
        DMat3::from_cols_array_2d(&v.map(|c| c.to_array())),
    );
    // Of a plane the determinant fixes the missing normal. In full rank this flips the least costly direction of a
    // reflection.
    let sign = (u * v.transpose()).determinant().signum();
    let scale = sign.mul_add(s[2], s[0] + s[1]);
    // Prefer no twist when identity is also optimal (e.g. a mirror of a sphere).
    if (scale - (m.x_axis.x + m.y_axis.y + m.z_axis.z)).abs() <= 1e-14 * s[0] {
        return (DMat3::IDENTITY, scale);
    }
    (
        u * DMat3::from_diagonal(DVec3::new(1., 1., sign)) * v.transpose(),
        scale,
    )
}
