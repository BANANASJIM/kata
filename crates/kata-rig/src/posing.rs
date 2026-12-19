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
