//! Local rest-relative rotation and twist constraints, including driven sources.
use glam::{Quat, Vec3};
use kata_model::{
    Skeleton,
    driver::{Axis, Driver},
};
use std::collections::BTreeMap;
use std::sync::Arc;

type Step = (usize, usize, Option<Axis>, f32);

fn order(skeleton: &Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut pending = drivers.clone();
    let id = |joint: &str| {
        skeleton
            .index(joint)
            .ok_or_else(|| format!("unknown driver joint {joint}"))
    };
    while !pending.is_empty() {
        let Some(name) = pending
            .iter()
            .find(|(_, driver)| !pending.contains_key(&driver.source))
            .map(|(k, _)| k.clone())
        else {
            return Err(format!("cycle in joint drivers {:?}", pending.keys()));
        };
        let driver = pending.remove(&name).expect("pending driver");
        if !driver.weight.is_finite() {
            return Err(format!("driver {name} needs a finite weight"));
        }
        steps.push((id(&name)?, id(&driver.source)?, driver.roll, driver.weight));
    }
    Ok(steps)
}

const TWIST_SINGULARITY_SQ: f32 = 1e-12;

fn extract_twist(rel: Quat, axis: Vec3) -> Quat {
    let v = Vec3::new(rel.x, rel.y, rel.z);
    let proj = axis * v.dot(axis);
    let norm_sq = rel.w.mul_add(rel.w, proj.length_squared());
    if norm_sq < TWIST_SINGULARITY_SQ {
        // Exact 180-degree pure swing perpendicular to `axis`: canonicalize twist to identity.
        return Quat::IDENTITY;
    }
    Quat::from_xyzw(proj.x, proj.y, proj.z, rel.w).normalize()
}

pub fn apply(rest: &Skeleton, pose: &mut Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<(), String> {
    for (target, source, roll, weight) in order(rest, drivers)? {
        let src = Quat::from_array(rest.rotations[source]);
        let dst = Quat::from_array(rest.rotations[target]);
        let current = Quat::from_array(pose.rotations[source]);
        let delta = roll.map_or_else(
            || src.inverse() * current,
            |axis| {
                let axis = match axis {
                    Axis::X => Vec3::X,
                    Axis::Y => Vec3::Y,
                    Axis::Z => Vec3::Z,
                };
                let rel = (dst.inverse() * current * src.inverse() * dst).normalize();
                extract_twist(rel, axis)
            },
        );
        let driven = dst * Quat::IDENTITY.slerp(delta.normalize(), weight);
        Arc::make_mut(&mut pose.rotations)[target] = driven.normalize().to_array();
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn near_antipodal_x_swing_yields_zero_z_twist() {
        let rest = Skeleton {
            names: vec!["src".into(), "dst".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0; 3]; 2].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0]
                ];
                2
            ]
            .into(),
            bind_reference: None,
        };
        let mut posed = rest.clone();
        let swing = Quat::from_axis_angle(Vec3::X, 179.99_f32.to_radians());
        Arc::make_mut(&mut posed.rotations)[0] = swing.to_array();
        let mut drivers = BTreeMap::new();
        drivers.insert(
            "dst".into(),
            Driver {
                source: "src".into(),
                roll: Some(Axis::Z),
                weight: 1.0,
            },
        );
        apply(&rest, &mut posed, &drivers).expect("apply driver");
        let dst_rot = Quat::from_array(posed.rotations[1]);
        let angle_deg = dst_rot.angle_between(Quat::IDENTITY).to_degrees();
        assert!(angle_deg < 1e-3, "expected ~0 deg Z twist, got {angle_deg} deg");

        // Exact 180-degree pure swing also canonicalizes to identity twist.
        Arc::make_mut(&mut posed.rotations)[0] = Quat::from_axis_angle(Vec3::X, std::f32::consts::PI).to_array();
        apply(&rest, &mut posed, &drivers).expect("apply 180");
        assert!(Quat::from_array(posed.rotations[1]).angle_between(Quat::IDENTITY) < 1e-5);

        // Combined 179.99-degree X swing + 40-degree Z twist recovers 40-degree Z twist.
        let combo = swing * Quat::from_axis_angle(Vec3::Z, 40.0_f32.to_radians());
        Arc::make_mut(&mut posed.rotations)[0] = combo.to_array();
        apply(&rest, &mut posed, &drivers).expect("apply combo");
        let recovered = Quat::from_array(posed.rotations[1]);
        let expected = Quat::from_axis_angle(Vec3::Z, 40.0_f32.to_radians());
        assert!(
            recovered.angle_between(expected).to_degrees() < 0.05,
            "got {} deg from expected",
            recovered.angle_between(expected).to_degrees()
        );
    }
}
