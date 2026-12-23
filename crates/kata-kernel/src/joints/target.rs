//! Two-link reach in the frame before the first rotation. An inherited stretch
//! maps the lower link's sphere to an ellipsoid, so its radius depends on direction.
use super::{Rig, Rotation, Triplet, basis, unit};
use glam::{DMat3, DQuat, DVec3};
use serde::Deserialize;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    middle: String,
    pub(super) end: String,
    pub(super) at: Triplet,
    pole: Triplet,
    normal: Option<Triplet>,
    orient: Option<Rotation>,
}

fn perpendicular(axis: DVec3, hint: DVec3) -> DVec3 {
    let flat = hint - axis * axis.dot(hint);
    if flat.length_squared() <= f64::EPSILON * hint.length_squared() {
        axis.any_orthonormal_vector()
    } else {
        flat.normalize()
    }
}

// Mirrored hinges can fold in opposite directions about their local axes.
fn hinge_side(axis: DVec3, second: DVec3, mid: &str, warnings: &mut Vec<String>) -> DVec3 {
    let angle = axis.angle_between(second).to_degrees();
    if angle <= kata_model::protocol::protocol().skeleton.straight_tolerance_deg {
        warnings.push(format!(
            "{mid} is nearly straight ({angle:.2} degrees). Kept the input bend. Give normal to specify the hinge direction."
        ));
    }
    perpendicular(axis, -second)
}

fn bend(first: DVec3, side: DVec3, inverse: DMat3, length: f64, distance: f64) -> DVec3 {
    let direction = first.normalize();
    let link = |angle: f64| {
        let (sin, cos) = angle.sin_cos();
        let d = cos * direction - sin * side;
        d * (length / (inverse * d).length())
    };
    let mut low = 0.;
    let mut high = std::f64::consts::PI;
    // Straight and folded are the two limits for a circular section.
    // Keep the best sampled reach for an eccentric section or an unreachable goal.
    let mut best = link(low);
    let error = |b: DVec3| (first + b).length() - distance;
    if error(link(high)).abs() < error(best).abs() {
        best = link(high);
    }
    for _ in 0..f64::MANTISSA_DIGITS {
        let angle = f64::midpoint(low, high);
        let b = link(angle);
        let diff = error(b);
        if diff.abs() < error(best).abs() {
            best = b;
        }
        if diff > 0. {
            low = angle;
        } else {
            high = angle;
        }
    }
    best
}

impl Rig<'_> {
    pub(super) fn reach(&mut self, target: &Target, warnings: &mut Vec<String>) -> Result<(), String> {
        let mid = target.middle.as_str();
        let end = target.end.as_str();
        let root = self
            .joints
            .get(mid)
            .and_then(|j| j.parent.as_deref())
            .ok_or_else(|| format!("give a middle joint with a parent, got {mid}"))?;
        let mut cursor = end;
        while cursor != mid {
            cursor = self
                .joints
                .get(cursor)
                .and_then(|j| j.parent.as_deref())
                .ok_or_else(|| format!("end must descend from {mid}"))?;
        }
        for name in [root, mid].into_iter().chain(target.orient.as_ref().map(|_| end)) {
            if self.joints[name].follow.is_some() {
                return Err(format!("remove follow from {name} to solve its rotation"));
            }
        }
        let origin = self.point(root);
        let inv = self.states[root].inherited.inverse();
        let first = inv * (self.point(mid) - origin);
        let second = inv * (self.point(end) - self.point(mid));
        let axis = unit(first).map_err(|_| format!("zero length from {root} to {mid}"))?;
        let middle = self.states[mid].inherited.inverse() * self.states[root].inherited;
        let from = unit(middle * second).map_err(|_| format!("zero length from {mid} to {end}"))?;
        let goal = inv * (DVec3::from(target.at) - origin);
        let aim = goal.try_normalize().unwrap_or(axis);
        let pole = perpendicular(aim, inv * (DVec3::from(target.pole) - origin));
        let side = if let Some(normal) = target.normal {
            unit(axis.cross(self.controls[root].turn * DVec3::from(normal)))?
        } else if axis.cross(second).length_squared() <= f64::EPSILON * second.length_squared() {
            warnings.push(format!(
                "{mid} has collinear links. Used the pole to set the bend plane. Give normal to specify the hinge direction."
            ));
            DQuat::from_rotation_arc(aim, axis) * pole
        } else {
            hinge_side(axis, second, mid, warnings)
        };
        let link = bend(first, side, middle, (middle * second).length(), goal.length());
        let direction = (first + link).try_normalize().unwrap_or(axis);
        let turn = basis(pole.cross(aim), aim)? * basis(side.cross(axis), direction)?.inverse();
        let flex = DQuat::from_rotation_arc(from, unit(middle * link)?);
        self.set_turn(root, turn * self.controls[root].turn);
        self.set_turn(mid, flex * self.controls[mid].turn);
        self.update()?;
        if let Some(orient) = &target.orient {
            let parent = self.joints[end].parent.as_deref().expect("descendant");
            self.set_turn(end, self.states[parent].rotation.inverse() * orient.quat()?);
            self.update()?;
        }
        Ok(())
    }
}
