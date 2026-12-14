use super::{
    layout::{Net, disk},
    pinna::{Ears, Profile},
};
use glam::{DVec2, DVec3};
use serde_json::{Value, json};
use std::f64::consts::TAU;

pub(super) fn attach(net: &mut Net, points: &mut Vec<DVec3>, ear: &Ears, profile: &Profile) -> Value {
    let mut receipt = json!({});
    for (name, sign) in [("ear.L", 1.), ("ear.R", -1.)] {
        let root = net.mounts[name].clone();
        let n = root.len();
        let center = root.iter().map(|&i| points[i]).sum::<DVec3>() / n as f64;
        let mirror = DVec3::new(sign, 1., 1.);
        let sections = profile.sections(ear);
        let mut rings = vec![root.clone()];
        let first = points.len();
        let mut chart = Vec::new();
        let mut gains = Vec::new();
        let roots: Vec<_> = root.iter().map(|&i| points[i]).collect();
        let offset = if ear.crown {
            DVec3::Y * (roots.iter().map(|p| p.y).fold(f64::NEG_INFINITY, f64::max) - center.y)
        } else {
            DVec3::ZERO
        };
        let mut emit = |unit, section, from: DVec3, [gain, root]: [f64; 2]| {
            let (p, uv) = profile.sample(ear, unit, section);
            let id = points.len();
            points.push(center + (from - center) * root + (mirror * p + offset) * gain);
            chart.push(uv);
            gains.push(gain);
            id
        };
        let rows = profile
            .join(ear)
            .iter()
            .map(|&t| (sections[0], t))
            .chain(sections.iter().map(|&p| (p, [1., 0.])));
        for (section, t) in rows {
            let prev = rings.last().expect("root");
            let mut ring = Vec::new();
            for (i, &v) in roots.iter().enumerate() {
                let (y, x) = (TAU * i as f64 / n as f64).sin_cos();
                ring.push(emit(DVec2::new(-x * sign, y), section, v, t));
            }
            for i in 0..n {
                let j = (i + 1) % n;
                net.quads.push([prev[i], ring[i], ring[j], prev[j]]);
            }
            rings.push(ring);
        }
        let edge = rings.last().expect("ear rim");
        let border: Vec<_> = (0..n).map(|i| edge[(n * 3 / 4 + n - i) % n]).collect();
        let [a, b] = *sections.last().expect("ear profile");
        disk(&border, &mut net.quads, |angle, r| {
            let (x, y) = angle.sin_cos();
            let section = if ear.crown {
                [(a - 1.).mul_add(r, 1.), b * r]
            } else {
                [a * r, b]
            };
            emit(DVec2::new(x * sign, -y), section, center, [1., 0.])
        });
        let start = if ear.crown {
            0
        } else {
            (profile.join.len() + profile.roll.partition_point(|v| v[1] < 0.)) * n
        };
        for (key, &p) in &profile.marks {
            let distance = |i: usize| chart[i].distance_squared(DVec2::from_array(p));
            let id = (start..chart.len())
                .min_by(|&i, &j| distance(i).total_cmp(&distance(j)))
                .expect("ear station");
            net.ear_marks.insert(format!("{name}.{key}"), first + id);
        }
        receipt[name] = json!({"first":first,"center":center.to_array(),"uv":chart.iter().map(DVec2::to_array).collect::<Vec<_>>(),"gain":gains});
        net.rings.insert(name, rings);
    }
    receipt
}
