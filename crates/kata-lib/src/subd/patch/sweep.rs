use glam::{DQuat, DVec3};
use serde_json::{Value, json};

use super::{Wire, check_axis};

struct Frame {
    center: DVec3,
    tangent: DVec3,
    x: DVec3,
    distance: f64,
}

fn tangent(rail: &Wire<'_>, t: f64) -> Result<DVec3, String> {
    let d = rail.path.direction(rail.native(t));
    let d = if rail.reverse { -d } else { d };
    d.try_normalize()
        .ok_or_else(|| format!("undefined rail tangent at v={t}"))
}

impl Frame {
    // Double reflection preserves the normal plane without a Frenet frame at inflections.
    fn advance(&self, rail: &Wire<'_>, v: f64) -> Result<Self, String> {
        let center = rail.at(v);
        let delta = center - self.center;
        let tangent = tangent(rail, v)?;
        let a = delta
            .try_normalize()
            .ok_or_else(|| format!("coincident rail stations at v={v}"))?;
        let b = (tangent - self.tangent.reflect(a))
            .try_normalize()
            .ok_or_else(|| format!("ambiguous rail turn at v={v}"))?;
        Ok(Self {
            center,
            tangent,
            x: self.x.reflect(a).reflect(b),
            distance: self.distance + delta.length(),
        })
    }
}

fn scale(law: &[[f64; 4]], v: f64) -> [f64; 3] {
    if law.is_empty() {
        return [1., 1., 0.];
    }
    let i = law.partition_point(|p| p[0] < v).max(1);
    let [a, b] = [law[i - 1], law[i]];
    let f = (v - a[0]) / (b[0] - a[0]);
    std::array::from_fn(|j| (b[j + 1] - a[j + 1]).mul_add(f, a[j + 1]))
}

fn stations(rail: &Wire<'_>) -> Result<Vec<f64>, String> {
    let mut knots = vec![0., 1.];
    for t in rail
        .path
        .arc(super::super::curve::ARC_TOLERANCE_M.parse().expect("curve tolerance"))?
        .t
    {
        let z = if rail.closed {
            (t - rail.phase).rem_euclid(1.)
        } else {
            t
        };
        let z = if rail.reverse { 1. - z } else { z };
        let i = rail.marks.partition_point(|m| m[1] < z).max(1);
        let [x, a] = rail.marks[i - 1];
        let [y, b] = rail.marks[i];
        knots.push((y - x).mul_add((z - a) / (b - a), x));
    }
    knots.sort_by(f64::total_cmp);
    knots.dedup_by(|x, y| (*x - *y).abs() <= f64::EPSILON);
    Ok(knots)
}

pub(super) fn start(rail: &Wire<'_>, across: [f64; 3], law: &[[f64; 4]]) -> Result<(DVec3, DVec3), String> {
    if !law.is_empty() {
        check_axis(&law.iter().map(|r| r[0]).collect::<Vec<_>>(), false)?;
        if law.iter().any(|p| p[1] <= 0. || p[2] <= 0.) {
            return Err("give positive sweep scales".into());
        }
        let [x, y, a] = scale(law, 0.);
        let [r, s, b] = scale(law, 1.);
        if rail.closed && ((x - r).abs() > f64::EPSILON || (y - s).abs() > f64::EPSILON || (a - b) % 360. != 0.) {
            return Err("match closed sweep scales and twist modulo a turn".into());
        }
    }
    let t = tangent(rail, 0.)?;
    let x = DVec3::from(across)
        .reject_from_normalized(t)
        .try_normalize()
        .ok_or("across must span the rail normal plane")?;
    Ok((t, x))
}

pub(super) fn sample(
    rail: &Wire<'_>,
    profile: &Wire<'_>,
    across: [f64; 3],
    law: &[[f64; 4]],
    [u, v]: [&[f64]; 2],
    report: &mut Value,
) -> Result<Vec<DVec3>, String> {
    let (t, x) = start(rail, across, law)?;
    let mut frames = vec![Frame {
        center: rail.at(0.),
        tangent: t,
        x,
        distance: 0.,
    }];
    let knots = stations(rail)?;
    for &k in &knots[1..] {
        frames.push(frames.last().expect("start").advance(rail, k)?);
    }
    let end = frames.last().expect("end");
    let correction = if rail.closed {
        t.dot(end.x.cross(x)).atan2(end.x.dot(x))
    } else {
        0.
    };
    report["transport"] =
        json!({"closure_correction_deg":correction.to_degrees(),"length_m":end.distance,"stations":frames.len()});
    let mut points = Vec::new();
    for &y in v {
        let i = knots.partition_point(|&k| k <= y) - 1;
        let sample;
        let f = if y - knots[i] <= f64::EPSILON {
            &frames[i]
        } else {
            sample = frames[i].advance(rail, y)?;
            &sample
        };
        let [sx, sy, twist] = scale(law, y);
        let angle = twist.to_radians() + correction * f.distance / end.distance;
        let across = DQuat::from_axis_angle(f.tangent, angle) * f.x;
        for &s in u {
            let p = profile.at(s);
            points.push(f.center + across * (p.x * sx) + f.tangent.cross(across) * (p.y * sy) + f.tangent * p.z);
        }
    }
    Ok(points)
}
