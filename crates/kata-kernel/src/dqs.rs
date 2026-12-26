//! Rigid handle blending with a common quaternion hemisphere at each point.
use crate::joints::Rotation;
use glam::{DQuat, DVec3, Vec3};
use nalgebra::{DualQuaternion, Point3, Quaternion, Translation3, UnitDualQuaternion, UnitQuaternion};
use serde::Deserialize;

#[derive(Default, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Handle {
    pub pivot: [f64; 3],
    pub rotation: Option<Rotation>,
    pub translation: [f64; 3],
    pub reflected: bool,
}

impl Handle {
    fn dual_quaternion(&self) -> Result<DualQuaternion<f64>, String> {
        let mut q = self.rotation.as_ref().map_or(Ok(DQuat::IDENTITY), Rotation::quat)?;
        let pivot = DVec3::from(self.pivot);
        let mut offset = pivot - q * pivot + DVec3::from(self.translation);
        if self.reflected {
            // Conjugating by the X reflection reverses the Y and Z components of the axial vector.
            q.y = -q.y;
            q.z = -q.z;
            offset.x = -offset.x;
        }
        if !q.is_normalized() || !offset.is_finite() {
            return Err("a handle needs a finite rigid transform".into());
        }
        let rotation = UnitQuaternion::new_normalize(Quaternion::new(q.w, q.x, q.y, q.z));
        let shift = Translation3::new(offset.x, offset.y, offset.z);
        Ok(UnitDualQuaternion::from_parts(shift, rotation).into_inner())
    }
}

fn blend(handles: &[DualQuaternion<f64>], weights: &[f32]) -> UnitDualQuaternion<f64> {
    let Some((k, _)) = weights
        .iter()
        .enumerate()
        .filter(|&(_, w)| *w > 0.)
        .max_by(|a, b| a.1.total_cmp(b.1))
    else {
        return UnitDualQuaternion::identity();
    };
    let reference = handles[k].real.coords;
    let mut sum = DualQuaternion::default();
    for (dq, &weight) in handles.iter().zip(weights) {
        if weight > 0. {
            let w = f64::from(weight);
            sum += dq * if reference.dot(&dq.real.coords) < 0. { -w } else { w };
        }
    }
    sum.normalize_mut();
    sum.dual -= sum.real * sum.real.coords.dot(&sum.dual.coords);
    UnitDualQuaternion::new_unchecked(sum)
}

pub struct Deformed {
    pub positions: Vec<[f32; 3]>,
    /// Row-major rotation matrices for transporting authored directions.
    pub rotations: Vec<[[f32; 3]; 3]>,
    pub max_move_m: f64,
}

/// Apply row-major point weights. A zero row leaves the point and its frame untouched.
pub fn dqs_deform(
    points: &[[f32; 3]],
    handles: &[Handle],
    weights: &[f32],
    update_normals: bool,
) -> Result<Deformed, String> {
    if handles.is_empty() || weights.len() != points.len() * handles.len() {
        return Err("expected one weight per point and handle".into());
    }
    if weights.iter().any(|w| !(0.0..=1.0).contains(w)) {
        return Err("weights must be finite and in [0, 1]".into());
    }
    let transforms: Vec<_> = handles.iter().map(Handle::dual_quaternion).collect::<Result<_, _>>()?;
    let mut positions = Vec::with_capacity(points.len());
    let mut rotations = Vec::new();
    let mut max_move_m = 0.0_f64;
    for (&point, row) in points.iter().zip(weights.chunks_exact(handles.len())) {
        let pose = blend(&transforms, row);
        let before = Vec3::from(point).as_dvec3();
        let p = pose.transform_point(&Point3::from(before.to_array()));
        let after = DVec3::new(p.x, p.y, p.z).as_vec3();
        if !after.is_finite() {
            return Err("posed positions must be finite".into());
        }
        max_move_m = max_move_m.max(before.distance(after.as_dvec3()));
        positions.push(after.to_array());
        if update_normals {
            let matrix = pose.rotation().to_rotation_matrix();
            rotations.push(matrix.matrix().transpose().cast::<f32>().into());
        }
    }
    Ok(Deformed {
        positions,
        rotations,
        max_move_m,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn twist_preserves_radius_and_pivot() {
        for degrees in [90., 150.] {
            let twist = Handle {
                pivot: [2., 0., 0.],
                rotation: Some(Rotation::Euler([0., 0., degrees])),
                ..Handle::default()
            };
            let posed = dqs_deform(&[[3., 0., 0.]], &[Handle::default(), twist], &[0.5, 0.5], true).expect("twist");
            let expected =
                Vec3::new(2., 0., 0.) + (DQuat::from_rotation_z(degrees.to_radians() / 2.).as_quat() * Vec3::X);
            assert!(expected.distance(posed.positions[0].into()) < 1e-6);
        }
    }

    #[test]
    fn opposite_representations_blend_across_the_short_arc() {
        let pair = [170., -170.].map(|angle| Handle {
            rotation: Some(Rotation::Euler([0., 0., angle])),
            translation: [0., 1., 0.],
            ..Handle::default()
        });
        let posed = dqs_deform(&[[1., 0., 0.]], &pair, &[0.5, 0.5], true).expect("half turn");
        assert!(Vec3::from(posed.positions[0]).distance(Vec3::new(-1., 1., 0.)) < 1e-6);
    }
}
