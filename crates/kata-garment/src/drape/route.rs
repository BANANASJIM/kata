//! Rotation-minimizing frame along a tape. Twist is absolute relative
//! to the transported frame so adding a waypoint does not add a turn.
use super::{Cut, Point, Rest, Vec3};
use glam::Quat;
use kata_lib::strip::Profile;
use serde::{Deserialize, Serialize};
use std::borrow::Cow;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Route {
    path: Vec<Point>,
    across: Point,
    #[serde(default)]
    twist: Profile,
    width: Option<Profile>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Pull {
    pub uv: [f32; 2],
    pub to: Point,
    pub stiffness: f32,
}

impl Cut {
    pub(super) fn placement(&self) -> Result<Cow<'_, [Vec<Point>]>, String> {
        let Some(route) = &self.route else {
            return Ok(Cow::Borrowed(&self.rows));
        };
        let Rest::Rectangle([width, _]) = self.rest else {
            return Err("route needs a rectangular strip".into());
        };
        let n = route.path.len();
        if !self.rows.is_empty() || n < 2 {
            return Err("give rows or a route with at least two points".into());
        }
        let mut frame = Vec3::from(route.across);
        let mut rows = Vec::new();
        let mut last: Option<Vec3> = None;
        let point = |i: usize| Vec3::from(route.path[i]);
        let widths = route
            .width
            .as_ref()
            .unwrap_or(&Profile::Constant(width))
            .values("width", n)?;
        for (i, (w, t)) in widths.into_iter().zip(route.twist.values("twist", n)?).enumerate() {
            let tangent = (point((i + 1).min(n - 1)) - point(i.saturating_sub(1)))
                .try_normalize()
                .ok_or("route needs distinct stations around each turn")?;
            if let Some(prev) = last {
                frame = Quat::from_rotation_arc(prev, tangent) * frame;
            }
            frame = frame
                .reject_from_normalized(tangent)
                .try_normalize()
                .ok_or("across is parallel to the route")?;
            if w <= 0. {
                return Err("use positive route widths".into());
            }
            let offset = Quat::from_axis_angle(tangent, t.to_radians()) * frame * (0.5 * w);
            rows.push(vec![(point(i) - offset).to_array(), (point(i) + offset).to_array()]);
            last = Some(tangent);
        }
        Ok(Cow::Owned(rows))
    }
}
