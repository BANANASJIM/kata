use glam::{DMat3, DMat4, DQuat, DVec3};

#[allow(clippy::cast_possible_truncation)]
const fn single(vector: DVec3) -> [f32; 3] {
    [vector.x as f32, vector.y as f32, vector.z as f32]
}

/// Builds a right-handed orthonormal basis from three column vectors without panicking on degenerate columns.
#[must_use]
pub fn orthonormal_right_handed(c0: DVec3, c1: DVec3, c2: DVec3) -> DMat3 {
    let pick_ortho = |u: DVec3| {
        let seed = if u.x.abs() < 0.9 { DVec3::X } else { DVec3::Y };
        (seed - u * seed.dot(u)).normalize()
    };
    if let Some(u0) = c0.try_normalize() {
        let u1 = (c1 - u0 * c1.dot(u0))
            .try_normalize()
            .or_else(|| {
                let v = (c2 - u0 * c2.dot(u0)).try_normalize()?;
                Some(v.cross(u0).normalize())
            })
            .unwrap_or_else(|| pick_ortho(u0));
        return DMat3::from_cols(u0, u1, u0.cross(u1).normalize());
    }
    if let Some(u1) = c1.try_normalize() {
        let u2 = (c2 - u1 * c2.dot(u1)).try_normalize().unwrap_or_else(|| pick_ortho(u1));
        return DMat3::from_cols(u1.cross(u2).normalize(), u1, u2);
    }
    if let Some(u2) = c2.try_normalize() {
        let u0 = pick_ortho(u2);
        return DMat3::from_cols(u0, u2.cross(u0).normalize(), u2);
    }
    DMat3::IDENTITY
}

/// Decomposes a local 4x4 bone matrix into finite TRS without panicking on reflection, shear, or singularity.
/// Returns `(translation, rotation, scale, approximate)`.
#[must_use]
pub fn decompose_local(local: DMat4) -> ([f32; 3], [f32; 4], [f32; 3], bool) {
    if !local.is_finite() {
        return ([0.0; 3], [0.0, 0.0, 0.0, 1.0], [1.0; 3], true);
    }
    let translation = single(local.w_axis.truncate());
    let c0 = local.x_axis.truncate();
    let c1 = local.y_axis.truncate();
    let c2 = local.z_axis.truncate();
    let linear = DMat3::from_cols(c0, c1, c2);
    let det = linear.determinant();
    let basis = if det < 0.0 {
        orthonormal_right_handed(-c0, c1, c2)
    } else {
        orthonormal_right_handed(c0, c1, c2)
    };
    let rotation = DQuat::from_mat3(&basis).normalize().as_quat().to_array();
    let scale = DVec3::new(basis.x_axis.dot(c0), basis.y_axis.dot(c1), basis.z_axis.dot(c2));
    let reconstructed = DMat3::from_cols(basis.x_axis * scale.x, basis.y_axis * scale.y, basis.z_axis * scale.z);
    let norm = c0.length().max(c1.length()).max(c2.length()).max(1.0);
    let err = (reconstructed.x_axis - c0)
        .length()
        .max((reconstructed.y_axis - c1).length())
        .max((reconstructed.z_axis - c2).length());
    let approximate = err > 1e-4 * norm || det.abs() <= 1e-30;
    (translation, rotation, single(scale), approximate)
}
