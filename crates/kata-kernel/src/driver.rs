//! Local rest-relative rotation, twist and aim constraints, including driven sources.
use glam::{Mat4, Quat, Vec3};
use kata_model::{
    Skeleton,
    driver::{AimAxis, Axis, Driver},
};
use std::collections::BTreeMap;
use std::sync::Arc;

enum Kind {
    Rotation,
    Roll(Axis),
    Aim(AimAxis),
}

type Step = (usize, usize, Kind, f32);

fn has_pending_ancestor(skeleton: &Skeleton, joint: usize, pending: &BTreeMap<String, Driver>) -> bool {
    skeleton
        .ancestors(joint)
        .any(|ancestor| pending.contains_key(&skeleton.names[ancestor]))
}

fn order(skeleton: &Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<Vec<Step>, String> {
    let mut steps = Vec::new();
    let mut pending = drivers.clone();
    let id = |joint: &str| {
        skeleton
            .index(joint)
            .ok_or_else(|| format!("unknown driver joint {joint}"))
    };
    let mut ids = BTreeMap::new();
    for (name, driver) in &pending {
        if !driver.weight.is_finite() {
            return Err(format!("driver {name} needs a finite weight"));
        }
        if driver.roll.is_some() && driver.aim.is_some() {
            return Err(format!("driver {name} cannot set both roll and aim"));
        }
        ids.insert(name.clone(), (id(name)?, id(&driver.source)?));
    }
    while !pending.is_empty() {
        let Some(name) = pending
            .iter()
            .find(|(name, driver)| {
                if pending.contains_key(&driver.source) {
                    return false;
                }
                let &(target_id, source_id) = &ids[*name];
                if has_pending_ancestor(skeleton, target_id, &pending) {
                    return false;
                }
                if driver.aim.is_some() && has_pending_ancestor(skeleton, source_id, &pending) {
                    return false;
                }
                true
            })
            .map(|(k, _)| k.clone())
        else {
            return Err(format!("cycle in joint drivers {:?}", pending.keys()));
        };
        let driver = pending.remove(&name).expect("pending driver");
        let (target_id, source_id) = ids[&name];
        let kind = match (driver.roll, driver.aim) {
            (Some(axis), None) => Kind::Roll(axis),
            (None, Some(axis)) => Kind::Aim(axis),
            (None, None) => Kind::Rotation,
            (Some(_), Some(_)) => unreachable!("validated above"),
        };
        steps.push((target_id, source_id, kind, driver.weight));
    }
    Ok(steps)
}

/// Joints this near to each other, in metres, are in one place.
const SAME_PLACE: f32 = 1e-4;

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

pub(crate) fn world_rot(skeleton: &Skeleton, joint: usize) -> Quat {
    let mut chain = vec![joint];
    chain.extend(skeleton.ancestors(joint));
    chain.into_iter().rev().fold(Quat::IDENTITY, |acc, idx| {
        (acc * Quat::from_array(skeleton.rotations[idx])).normalize()
    })
}

pub(crate) fn parent_world_rot(skeleton: &Skeleton, joint: usize) -> Quat {
    usize::try_from(skeleton.parents[joint]).map_or(Quat::IDENTITY, |parent| world_rot(skeleton, parent))
}

fn world_pos(skeleton: &Skeleton, joint: usize) -> Vec3 {
    let mut chain = vec![joint];
    chain.extend(skeleton.ancestors(joint));
    let world = chain.into_iter().rev().fold(Mat4::IDENTITY, |acc, idx| {
        acc * Mat4::from_scale_rotation_translation(
            Vec3::from_array(skeleton.scales[idx]),
            Quat::from_array(skeleton.rotations[idx]).normalize(),
            Vec3::from_array(skeleton.translations[idx]),
        )
    });
    world.w_axis.truncate()
}

pub fn apply(rest: &Skeleton, pose: &mut Skeleton, drivers: &BTreeMap<String, Driver>) -> Result<(), String> {
    for (target, source, kind, weight) in order(rest, drivers)? {
        let src = Quat::from_array(rest.rotations[source]).normalize();
        let dst = Quat::from_array(rest.rotations[target]).normalize();
        let current = Quat::from_array(pose.rotations[source]).normalize();
        let delta = match kind {
            Kind::Rotation => src.inverse() * current,
            Kind::Roll(axis) => {
                let axis = match axis {
                    Axis::X => Vec3::X,
                    Axis::Y => Vec3::Y,
                    Axis::Z => Vec3::Z,
                };
                // VRM 1.0 VRMC_node_constraint.roll:
                // quatDelta = inv(dstRestLocal) * srcLocal * inv(srcRestLocal) * dstRestLocal
                let rel = (dst.inverse() * current * src.inverse() * dst).normalize();
                extract_twist(rel, axis)
            }
            Kind::Aim(axis) => {
                let to_vec = world_pos(pose, source) - world_pos(pose, target);
                to_vec.try_normalize().map_or(Quat::IDENTITY, |to_dir| {
                    let rest_world_rot = (parent_world_rot(pose, target) * dst).normalize();
                    let to_local = (rest_world_rot.inverse() * to_dir).normalize();
                    Quat::from_rotation_arc(Vec3::from_array(axis.unit()), to_local)
                })
            }
        };
        let driven = dst * Quat::IDENTITY.slerp(delta.normalize(), weight);
        Arc::make_mut(&mut pose.rotations)[target] = driven.normalize().to_array();
    }
    Ok(())
}

/// Which undriven joints carry each driven one best when nothing runs the drivers, with shares that sum to 1.
///
/// A joint that copies a share of a turn lies between its source and its own parent. One that rolls or aims goes with
/// its parent, save for the root of a twist chain: it lies on a limb and aims at the end of it, so it is that limb.
pub fn carriers(
    skeleton: &Skeleton,
    drivers: &BTreeMap<String, Driver>,
) -> Result<BTreeMap<usize, Vec<(usize, f32)>>, String> {
    let parent = |of: usize| usize::try_from(skeleton.parents[of]).ok();
    // A node between driven joints only holds them: nobody turns it, so it goes where its parent goes.
    let holds = |joint: usize| {
        let mut below = (0..skeleton.names.len())
            .filter(|&of| parent(of) == Some(joint))
            .peekable();
        !drivers.contains_key(&skeleton.names[joint])
            && below.peek().is_some()
            && below.all(|of| drivers.contains_key(&skeleton.names[of]))
            && skeleton
                .ancestors(joint)
                .any(|above| drivers.contains_key(&skeleton.names[above]))
    };
    let mut known = BTreeMap::<usize, Vec<(usize, f32)>>::new();
    let carried = |mut joint: usize, known: &BTreeMap<usize, Vec<(usize, f32)>>| {
        while holds(joint) {
            joint = parent(joint).expect("a joint below a driven one");
        }
        known.get(&joint).cloned().unwrap_or_else(|| vec![(joint, 1.0)])
    };
    for (joint, source, kind, weight) in order(skeleton, drivers)? {
        let above = |of: usize| parent(of).unwrap_or(of);
        let share = weight.clamp(0.0, 1.0);
        let on_it = |limb: &usize| {
            parent(*limb) == parent(joint)
                && Vec3::from(skeleton.translations[*limb]).distance(skeleton.translations[joint].into()) < SAME_PLACE
        };
        let parts = match kind {
            Kind::Roll(_) => vec![(above(joint), 1.0)],
            Kind::Aim(_) => vec![(parent(source).filter(on_it).unwrap_or_else(|| above(joint)), 1.0)],
            Kind::Rotation => vec![(source, share), (above(joint), 1.0 - share)],
        };
        let mut row = BTreeMap::new();
        for (part, share) in parts {
            for (carrier, of_it) in carried(part, &known) {
                let sum = row.entry(carrier).or_insert(0.0);
                *sum = f32::mul_add(of_it, share, *sum);
            }
        }
        known.insert(joint, row.into_iter().filter(|&(_, share)| share > 0.0).collect());
    }
    for joint in (0..skeleton.names.len()).filter(|&joint| holds(joint)) {
        let row = carried(joint, &known);
        known.insert(joint, row);
    }
    Ok(known)
}

#[cfg(test)]
mod tests {
    use super::*;

    const ID4: [[f32; 4]; 4] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ];

    #[test]
    fn near_antipodal_x_swing_yields_zero_z_twist() {
        let rest = Skeleton {
            names: vec!["src".into(), "dst".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0; 3]; 2].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![ID4; 2].into(),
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
                aim: None,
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

    #[test]
    fn roll_matches_vrm1_local_rest_frame_semantics() {
        // VRM 1.0 VRMRollConstraint uses local rest quaternions:
        // quatDelta = inv(dstRestLocal) * srcLocal * inv(srcRestLocal) * dstRestLocal.
        let r_shoulder = Quat::from_rotation_y(35.0_f32.to_radians());
        let r_arm = Quat::from_rotation_z(45.0_f32.to_radians());
        let rest = Skeleton {
            names: vec!["shoulder".into(), "upper_arm".into(), "counter".into()].into(),
            parents: vec![-1, 0, 0].into(),
            translations: vec![[0.0; 3], [0.2, 0.0, 0.0], [0.3, 0.0, 0.0]].into(),
            rotations: vec![r_shoulder.to_array(), r_arm.to_array(), r_arm.to_array()].into(),
            scales: vec![[1.0; 3]; 3].into(),
            inverse_binds: vec![ID4; 3].into(),
            bind_reference: None,
        };
        let mut posed = rest.clone();
        // Roll `upper_arm` by 50 deg around its own local X axis.
        let roll = Quat::from_rotation_x(50.0_f32.to_radians());
        Arc::make_mut(&mut posed.rotations)[1] = (r_arm * roll).normalize().to_array();
        let drivers = BTreeMap::from([(
            "counter".into(),
            Driver {
                source: "upper_arm".into(),
                weight: 0.5,
                roll: Some(Axis::X),
                aim: None,
            },
        )]);
        apply(&rest, &mut posed, &drivers).expect("apply local-rest roll");
        let got = Quat::from_array(posed.rotations[2]);
        let want = (r_arm * Quat::from_rotation_x(25.0_f32.to_radians())).normalize();
        assert!(
            got.angle_between(want).to_degrees() < 1e-3,
            "expected 25 deg X twist in rest frame, got {} deg error",
            got.angle_between(want).to_degrees()
        );
    }

    #[test]
    fn aim_and_proximal_roll_chain_reconstructs_full_arm_rotation() {
        let r_shoulder = Quat::from_rotation_y(25.0_f32.to_radians());
        let r_arm = Quat::from_rotation_z(-20.0_f32.to_radians());
        // `swing` aims at `forearm` under `shoulder`; `frame` unrotates back to `shoulder`'s rest orientation so
        // `twist` has `dstRestLocal = r_arm`, matching VRM 1.0 VRMRollConstraint exactly.
        let rest = Skeleton {
            names: vec![
                "shoulder".into(),
                "upper_arm".into(),
                "forearm".into(),
                "swing".into(),
                "frame".into(),
                "twist".into(),
            ]
            .into(),
            parents: vec![-1, 0, 1, 0, 3, 4].into(),
            translations: vec![
                [0.0, 0.0, 0.0],
                [0.15, 0.0, 0.0],
                [0.3, 0.0, 0.0],
                [0.15, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                (r_arm * Vec3::new(0.15, 0.0, 0.0)).to_array(),
            ]
            .into(),
            rotations: vec![
                r_shoulder.to_array(),
                r_arm.to_array(),
                Quat::IDENTITY.to_array(),
                r_arm.to_array(),
                r_arm.inverse().to_array(),
                r_arm.to_array(),
            ]
            .into(),
            scales: vec![[1.0; 3]; 6].into(),
            inverse_binds: vec![ID4; 6].into(),
            bind_reference: None,
        };
        let mut posed = rest.clone();
        let swing = Quat::from_rotation_z(60.0_f32.to_radians());
        let roll = Quat::from_rotation_x(40.0_f32.to_radians());
        Arc::make_mut(&mut posed.rotations)[1] = (r_arm * swing * roll).normalize().to_array();
        let drivers = BTreeMap::from([
            (
                "swing".into(),
                Driver {
                    source: "forearm".into(),
                    weight: 1.0,
                    roll: None,
                    aim: Some(AimAxis::PositiveX),
                },
            ),
            (
                "twist".into(),
                Driver {
                    source: "upper_arm".into(),
                    weight: 1.0,
                    roll: Some(Axis::X),
                    aim: None,
                },
            ),
        ]);
        apply(&rest, &mut posed, &drivers).expect("apply proximal aim + roll");
        // `swing` aims directly at `forearm` with zero roll.
        let forearm_dir = (world_pos(&posed, 2) - world_pos(&posed, 3)).normalize();
        let swing_x = (world_rot(&posed, 3) * Vec3::X).normalize();
        assert!(
            forearm_dir.dot(swing_x) > 0.99999,
            "aim error: {}",
            forearm_dir.dot(swing_x)
        );
        // At weight=1.0, `twist`'s world rotation matches `upper_arm`'s world rotation.
        let arm_w = world_rot(&posed, 1);
        let twist_w = world_rot(&posed, 5);
        assert!(
            arm_w.angle_between(twist_w).to_degrees() < 0.05,
            "proximal twist world rotation mismatch: {} deg",
            arm_w.angle_between(twist_w).to_degrees()
        );
    }

    #[test]
    fn diagonal_thigh_proximal_twist_matches_vrm1_roll_on_x_kick() {
        // 24-degree diagonal thigh with 90-degree X-kick: weight=1.0 twist reconstructs exact thigh delta.
        let thigh_dir = Vec3::new(0.20, -0.45, 0.0).normalize();
        let q_thigh = Quat::from_rotation_arc(Vec3::NEG_Y, thigh_dir);
        let thigh_rest = Skeleton {
            names: vec![
                "hips".into(),
                "upper_leg".into(),
                "lower_leg".into(),
                "swing".into(),
                "frame".into(),
                "twist".into(),
            ]
            .into(),
            parents: vec![-1, 0, 1, 0, 3, 4].into(),
            translations: vec![
                [0.0, 0.95, 0.0],
                [0.10, 0.0, 0.0],
                [0.20, -0.45, 0.0],
                [0.10, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [0.10, -0.225, 0.0],
            ]
            .into(),
            rotations: vec![
                Quat::IDENTITY.to_array(),
                Quat::IDENTITY.to_array(),
                Quat::IDENTITY.to_array(),
                q_thigh.to_array(),
                q_thigh.inverse().to_array(),
                q_thigh.to_array(),
            ]
            .into(),
            scales: vec![[1.0; 3]; 6].into(),
            inverse_binds: vec![ID4; 6].into(),
            bind_reference: None,
        };
        let mut thigh_posed = thigh_rest.clone();
        let kick = Quat::from_rotation_x(90.0_f32.to_radians());
        Arc::make_mut(&mut thigh_posed.rotations)[1] = kick.to_array();
        let thigh_drivers = BTreeMap::from([
            (
                "swing".into(),
                Driver {
                    source: "lower_leg".into(),
                    weight: 1.0,
                    roll: None,
                    aim: Some(AimAxis::NegativeY),
                },
            ),
            (
                "twist".into(),
                Driver {
                    source: "upper_leg".into(),
                    weight: 1.0,
                    roll: Some(Axis::Y),
                    aim: None,
                },
            ),
        ]);
        apply(&thigh_rest, &mut thigh_posed, &thigh_drivers).expect("apply diagonal thigh kick");
        let thigh_delta = world_rot(&thigh_posed, 1) * world_rot(&thigh_rest, 1).inverse();
        let twist_delta = world_rot(&thigh_posed, 5) * world_rot(&thigh_rest, 5).inverse();
        assert!(
            thigh_delta.angle_between(twist_delta).to_degrees() < 0.05,
            "diagonal thigh kick delta mismatch: {} deg",
            thigh_delta.angle_between(twist_delta).to_degrees()
        );
    }

    #[test]
    fn aim_at_own_descendant_is_rejected_as_cycle() {
        let rest = Skeleton {
            names: vec!["a".into(), "a_tip".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0; 3], [1.0, 0.0, 0.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![ID4; 2].into(),
            bind_reference: None,
        };
        let drivers = BTreeMap::from([(
            "a".into(),
            Driver {
                source: "a_tip".into(),
                weight: 1.0,
                roll: None,
                aim: Some(AimAxis::PositiveX),
            },
        )]);
        let err = apply(&rest, &mut rest.clone(), &drivers).expect_err("self-descendant aim cycle");
        assert!(err.contains("cycle"), "{err}");
    }

    #[test]
    fn driver_rejects_roll_and_aim_together() {
        let rest = Skeleton {
            names: vec!["src".into(), "dst".into()].into(),
            parents: vec![-1, 0].into(),
            translations: vec![[0.0; 3]; 2].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 2].into(),
            scales: vec![[1.0; 3]; 2].into(),
            inverse_binds: vec![ID4; 2].into(),
            bind_reference: None,
        };
        let drivers = BTreeMap::from([(
            "dst".into(),
            Driver {
                source: "src".into(),
                weight: 1.0,
                roll: Some(Axis::X),
                aim: Some(AimAxis::PositiveX),
            },
        )]);
        let err = apply(&rest, &mut rest.clone(), &drivers).expect_err("mutually exclusive");
        assert!(err.contains("both roll and aim"), "{err}");
    }

    #[test]
    fn an_eye_that_looks_at_a_target_stays_in_the_head() {
        let skeleton = Skeleton {
            names: ["root", "head", "eye", "target"].map(String::from).into(),
            parents: vec![-1, 0, 1, 0].into(),
            translations: vec![[0.0; 3], [0.0, 1.5, 0.0], [0.0, 0.1, 0.1], [0.0, 1.6, 2.0]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 4].into(),
            scales: vec![[1.0; 3]; 4].into(),
            inverse_binds: vec![ID4; 4].into(),
            bind_reference: None,
        };
        let look = Driver {
            source: "target".into(),
            roll: None,
            aim: Some(AimAxis::PositiveZ),
            weight: 1.0,
        };
        let found = carriers(&skeleton, &BTreeMap::from([("eye".into(), look)])).expect("carriers");
        assert_eq!(found, BTreeMap::from([(2, vec![(1, 1.0)])]));
    }

    #[test]
    fn a_driven_joint_is_carried_by_what_it_follows() {
        let names = ["root", "arm", "hand", "swing", "frame", "twist", "helper", "ring"];
        let parents = vec![-1, 0, 1, 0, 3, 4, 0, 3];
        let skeleton = Skeleton {
            names: names.map(String::from).into(),
            parents: parents.into(),
            translations: vec![[0.0, 1.0, 0.0]; 8].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; 8].into(),
            scales: vec![[1.0; 3]; 8].into(),
            inverse_binds: vec![ID4; 8].into(),
            bind_reference: None,
        };
        let driver = |source: &str, roll, aim, weight| Driver {
            source: source.into(),
            roll,
            aim,
            weight,
        };
        let drivers = BTreeMap::from([
            ("swing".into(), driver("hand", None, Some(AimAxis::PositiveY), 1.0)),
            ("twist".into(), driver("arm", Some(Axis::Y), None, 0.5)),
            ("helper".into(), driver("swing", None, None, 0.25)),
        ]);
        let found = carriers(&skeleton, &drivers).expect("carriers");
        assert_eq!(
            found[&3],
            [(1, 1.0)],
            "an aimed joint goes with the limb that ends at its target"
        );
        assert_eq!(
            found[&4],
            [(1, 1.0)],
            "a node between driven joints goes with its parent"
        );
        assert_eq!(found[&5], [(1, 1.0)]);
        assert_eq!(found[&6], [(0, 0.75), (1, 0.25)]);
        assert_eq!(found.len(), 4, "a joint that can be turned keeps its skin: {found:?}");
    }
}
