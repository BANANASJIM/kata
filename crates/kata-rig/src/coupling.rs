//! Sample absolute joint orientations, then remove the motion already inherited from the parent.
use std::collections::BTreeMap;

use glam::{Quat, Vec3};
use kata_kernel::{Pose, Turn};
use kata_model::{
    MorphBind, Skeleton,
    driver::{Coupling, Link},
};

type Blend = [(usize, f32); 4];

fn interval(x: f32, knots: &[f32]) -> Result<[(usize, f32); 2], String> {
    if !x.is_finite()
        || knots.is_empty()
        || knots.iter().any(|k| !k.is_finite())
        || knots.windows(2).any(|k| k[1] <= k[0])
        || x < knots[0]
        || x > knots[knots.len() - 1]
    {
        return Err(format!(
            "coordinate {x} needs a finite increasing grid spanning it, got {knots:?}"
        ));
    }
    if knots.len() == 1 {
        return Ok([(0, 1.), (0, 0.)]);
    }
    let hi = knots.partition_point(|&v| v < x).max(1);
    let t = (x - knots[hi - 1]) / (knots[hi] - knots[hi - 1]);
    Ok([(hi - 1, 1. - t), (hi, t)])
}

fn blend(grid: &[Vec<f32>; 2], [x, y]: [f32; 2]) -> Result<Blend, String> {
    let horizontal = interval(x, &grid[0])?;
    let vertical = interval(y, &grid[1])?;
    Ok(std::array::from_fn(|i| {
        let (col, wx) = horizontal[i % 2];
        let (row, wy) = vertical[i / 2];
        (col + row * grid[0].len(), wx * wy)
    }))
}

fn frame(link: &Link, weights: Blend) -> Result<Quat, String> {
    let angles = weights
        .into_iter()
        .map(|(i, w)| Vec3::from(link.angles[i]) * w)
        .sum::<Vec3>();
    link.axes
        .into_iter()
        .zip(angles.to_array())
        .try_fold(Quat::IDENTITY, |q, (axis, angle)| {
            let unit = Vec3::from(axis)
                .try_normalize()
                .ok_or_else(|| format!("zero axis on {}", link.joint))?;
            Ok(q * Quat::from_axis_angle(unit, angle.to_radians()))
        })
}

pub fn pose(
    skeleton: &Skeleton,
    couplings: &BTreeMap<String, Coupling>,
    controls: &BTreeMap<String, [f32; 2]>,
) -> Result<Pose, String> {
    let mut pose = Pose {
        name: controls.keys().cloned().collect::<Vec<_>>().join("+"),
        ..Pose::default()
    };
    for (name, &point) in controls {
        let rule = couplings.get(name).ok_or_else(|| format!("unknown coupling {name}"))?;
        let rest = blend(&rule.grid, rule.bind)?;
        let current = blend(&rule.grid, point)?;
        let mut parent = None;
        let mut frames = Vec::new();
        for link in &rule.chain {
            let joint = &link.joint;
            let id = skeleton.index(joint).ok_or_else(|| format!("unknown link {joint}"))?;
            if parent.is_some() && parent != usize::try_from(skeleton.parents[id]).ok() {
                return Err(format!("{name}: {joint} must follow its direct parent"));
            }
            if link.angles.len() != rule.grid[0].len() * rule.grid[1].len() {
                return Err(format!("{joint} needs one angle triple per grid point"));
            }
            let world = (frame(link, current)? * frame(link, rest)?.inverse()).normalize();
            frames.push((id, world));
            parent = Some(id);
        }
        if let Some(glide) = &rule.glide {
            crate::glide::apply(skeleton, &mut frames, glide)?;
        }
        let mut inherited = Quat::IDENTITY;
        for (id, world) in frames {
            let joint = &skeleton.names[id];
            let q = (inherited.inverse() * world).normalize();
            let (axis, radians) = if q.w < 0. { -q } else { q }.to_axis_angle();
            let turn = Turn {
                axis: axis.to_array(),
                degrees: radians.to_degrees(),
            };
            if pose.joints.insert(joint.clone(), turn).is_some() {
                return Err(format!("multiple controls drive {joint}"));
            }
            inherited = world;
        }
        for surface in &rule.shapes {
            if surface.keys.len() != surface.grid[0].len() * surface.grid[1].len() {
                return Err(format!("{} needs one key per shape grid point", surface.part));
            }
            for (index, weight) in blend(&surface.grid, point)? {
                if weight > 0.
                    && let Some(key) = &surface.keys[index]
                {
                    pose.morphs.push(MorphBind {
                        part: surface.part.clone(),
                        morph: key.clone(),
                        weight,
                    });
                }
            }
        }
    }
    Ok(pose)
}

#[cfg(test)]
mod tests {
    use super::interval;

    #[test]
    fn interval_rejects_nonfinite_coordinate_and_knots() {
        assert!(interval(f32::NAN, &[0.0, 1.0]).is_err());
        assert!(interval(f32::INFINITY, &[0.0, 1.0]).is_err());
        assert!(interval(0.5, &[0.0, f32::NAN, 1.0]).is_err());
        assert!(interval(0.5, &[0.0, f32::INFINITY]).is_err());
        assert!(interval(0.5, &[0.0, 1.0]).is_ok());
    }
}
