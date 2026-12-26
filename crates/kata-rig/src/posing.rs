use glam::{DMat3, DQuat, DVec3};
use kata_kernel::{
    field,
    joints::{Joint, Joints},
};
use kata_model::Skeleton;
#[must_use]
pub fn frames(s: &Skeleton) -> Joints {
    s.names
        .iter()
        .cloned()
        .zip(kata_kernel::world_matrices(s).iter().enumerate().map(|(i, world)| {
            let m = kata_kernel::matrix(world).as_dmat4();
            let axes = field::polar_rotation(DMat3::from_mat4(m));
            Joint {
                pivot: m.w_axis.truncate().to_array(),
                x: Some(axes.x_axis.to_array()),
                y: Some(axes.y_axis.to_array()),
                parent: usize::try_from(s.parents[i]).ok().map(|parent| s.names[parent].clone()),
                inherit_scale: None,
                follow: None,
            }
        }))
        .collect()
}

#[must_use]
pub fn apply(s: &Skeleton, turns: &[DQuat], centers: &[DVec3]) -> Skeleton {
    let old = field::rest_worlds(s);
    let mut moved = s.clone();
    let mut rotations = s.rotations.to_vec();
    for (i, &turn) in turns.iter().enumerate() {
        let parent = usize::try_from(s.parents[i]).ok();
        let inherited = parent.map_or(DQuat::IDENTITY, |p| turns[p]);
        if inherited != turn {
            let frame = parent.map_or(DQuat::IDENTITY, |p| {
                DQuat::from_mat3(&field::polar_rotation(DMat3::from_mat4(old[p])))
            });
            let local = frame.inverse() * inherited.inverse() * turn * frame;
            rotations[i] = (local * DQuat::from_array(rotations[i].map(f64::from)))
                .normalize()
                .as_quat()
                .to_array();
        }
    }
    moved.rotations = rotations.into();
    let rotated = field::rest_worlds(&moved);
    moved.translations = centers
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            usize::try_from(s.parents[i])
                .map_or(p, |j| rotated[j].inverse().transform_vector3(p - centers[j]))
                .as_vec3()
                .to_array()
        })
        .collect();
    moved.bind_reference = None;
    moved
}

pub fn solve(
    s: &Skeleton,
    transforms: &kata_kernel::joints::Transforms,
    targets: &[kata_kernel::joints::Target],
) -> Result<Skeleton, String> {
    let result = kata_kernel::joints::solve(&frames(s), transforms, targets, &kata_kernel::joints::Turns::new())?;
    let turns: Vec<_> = s.names.iter().map(|n| DQuat::from_array(result.rotations[n])).collect();
    let centers: Vec<_> = s.names.iter().map(|n| DVec3::from(result.positions_m[n])).collect();
    Ok(apply(s, &turns, &centers))
}

#[cfg(test)]
mod tests {
    use glam::{DQuat, DVec3};
    use kata_model::Skeleton;

    use super::apply;

    #[test]
    fn apply_clears_bind_reference() {
        let identity_f32 = [
            [1.0_f32, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let identity_f64 = [
            [1.0_f64, 0.0, 0.0, 0.0],
            [0.0, 1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0, 0.0],
            [0.0, 0.0, 0.0, 1.0],
        ];
        let skeleton = Skeleton {
            names: vec!["root".into()].into(),
            parents: vec![-1].into(),
            translations: vec![[0.0; 3]].into(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]].into(),
            scales: vec![[1.0; 3]].into(),
            inverse_binds: vec![identity_f32].into(),
            bind_reference: Some(vec![identity_f64].into()),
        };
        let moved = apply(&skeleton, &[DQuat::from_rotation_y(0.5)], &[DVec3::new(0.0, 1.0, 0.0)]);
        assert!(moved.bind_reference.is_none());
    }

    #[test]
    fn local_turns_match_local_transforms_on_tilted_three_bone_chain() {
        use std::collections::BTreeMap;

        use glam::{Quat, Vec3};
        use kata_kernel::{TurnSpace, inverse_binds, turned_in, world_matrices};

        // Build a 3-bone tilted finger chain oriented arbitrarily in model space.
        let tilt = Quat::from_euler(glam::EulerRot::XYZ, 0.4, -0.65, 0.35).normalize();
        let rest_rotations = [
            tilt.to_array(),
            Quat::from_rotation_x(0.1).to_array(),
            Quat::from_rotation_x(0.05).to_array(),
        ];
        let mut skel = Skeleton {
            names: vec!["f1".into(), "f2".into(), "f3".into()].into(),
            parents: vec![-1, 0, 1].into(),
            translations: vec![[0.02, 0.1, -0.01], [0.0, 0.04, 0.0], [0.0, 0.03, 0.0]].into(),
            rotations: rest_rotations.into(),
            scales: vec![[1.0; 3]; 3].into(),
            inverse_binds: vec![[[0.0; 4]; 4]; 3].into(),
            bind_reference: None,
        };
        skel.inverse_binds = inverse_binds(&skel);

        let angles = [("f1", 40.0_f32), ("f2", 55.0), ("f3", 30.0)];
        let turns: BTreeMap<_, _> = angles
            .iter()
            .map(|&(name, deg)| (name.to_owned(), Quat::from_rotation_x(deg.to_radians())))
            .collect();
        let via_local_turns = turned_in(&skel, &turns, TurnSpace::Local);

        // Compute the exact analytical hierarchical world transforms:
        // R_world_child = R_world_parent * R_local_rest * R_local_turn
        let mut expected_rots = Vec::with_capacity(3);
        let mut expected_pos = Vec::with_capacity(3);
        for (j, &(_, deg)) in angles.iter().enumerate() {
            let parent_rot = if j == 0 { DQuat::IDENTITY } else { expected_rots[j - 1] };
            let parent_pos = if j == 0 { DVec3::ZERO } else { expected_pos[j - 1] };
            let rest_local = DQuat::from_array(rest_rotations[j].map(f64::from)).normalize();
            let turn_local = DQuat::from_rotation_x(f64::from(deg).to_radians());
            let world_rot = (parent_rot * rest_local * turn_local).normalize();
            let offset = DVec3::from(skel.translations[j].map(f64::from));
            let world_pos = parent_pos + parent_rot * offset;
            expected_rots.push(world_rot);
            expected_pos.push(world_pos);
        }

        // Also cross-check against `apply` using world deltas from rest frames.
        let rest_worlds = kata_kernel::field::rest_worlds(&skel);
        let world_deltas: Vec<DQuat> = (0..3)
            .map(|j| {
                let rest_rot = DQuat::from_mat3(&kata_kernel::field::polar_rotation(glam::DMat3::from_mat4(
                    rest_worlds[j],
                )));
                (expected_rots[j] * rest_rot.inverse()).normalize()
            })
            .collect();
        let via_apply = apply(&skel, &world_deltas, &expected_pos);

        let w_turns = world_matrices(&via_local_turns);
        let w_apply = world_matrices(&via_apply);
        for j in 0..3 {
            let actual_pos = Vec3::new(w_turns[j][0][3], w_turns[j][1][3], w_turns[j][2][3]);
            assert!(
                actual_pos.distance(expected_pos[j].as_vec3()) < 1e-5,
                "joint {j} pos mismatch: {actual_pos:?} vs {:?}",
                expected_pos[j]
            );
            for r in 0..4 {
                for c in 0..4 {
                    assert!(
                        (w_turns[j][r][c] - w_apply[j][r][c]).abs() < 1e-5,
                        "joint {j} [{r}][{c}]: {} vs {}",
                        w_turns[j][r][c],
                        w_apply[j][r][c]
                    );
                }
            }
        }

        // All three joints stay in the finger's anatomical curl plane (perpendicular to f1's local X axis).
        let x_plane = tilt * Vec3::X;
        let origin = Vec3::new(w_turns[0][0][3], w_turns[0][1][3], w_turns[0][2][3]);
        for j in 1..3 {
            let p = Vec3::new(w_turns[j][0][3], w_turns[j][1][3], w_turns[j][2][3]);
            assert!((p - origin).dot(x_plane).abs() < 1e-5, "joint {j} drifted off plane");
        }
    }
}
