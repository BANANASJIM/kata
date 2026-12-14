use super::{
    layout::{Net, disk},
    pinna::{Ears, Profile},
};
use crate::{Error, input};
use glam::{DVec2, DVec3};
use kata_lib::subd::{self, curve::Curve, patch::Patch};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::f64::consts::TAU;

struct Sleeve {
    patch: Patch,
    chart: Vec<DVec2>,
    scale: Vec<f64>,
    gains: Vec<f64>,
}

fn sleeve(ear: &Ears, profile: &Profile, root: Curve, mirror: DVec3, offset: DVec3, scale: f64) -> Sleeve {
    let n = root.order.len();
    let sections = profile.sections(ear);
    let m = sections.len() as f64;
    let mut curves = BTreeMap::from([("root".to_string(), root)]);
    let mut levels = BTreeMap::from([("root".to_string(), 0.)]);
    let mut rows = vec![0.];
    let mut sizes = vec![1.];
    let mut gains = Vec::new();
    let mut chart = Vec::new();
    let columns: Vec<_> = (0..n).map(|i| i as f64 / n as f64).collect();
    for (i, &section) in sections.iter().enumerate() {
        let (points, uv): (Vec<_>, Vec<_>) = columns
            .iter()
            .map(|&u| {
                let (y, x) = (TAU * u).sin_cos();
                let (p, t) = profile.sample(ear, DVec2::new(-x * mirror.x, y), section);
                ((mirror * p + offset) * scale, t)
            })
            .unzip();
        if i == 0 {
            // The join weights encode both a position along the ruled span and a change in radius.
            for &[gain, base] in profile.join(ear) {
                sizes.push(gain + base);
                rows.push(gain / (gain + base) / m);
                gains.extend(std::iter::repeat_n(gain, n));
                chart.extend_from_slice(&uv);
            }
        }
        let name = format!("section.{i}");
        let v = (i + 1) as f64 / m;
        curves.insert(name.clone(), Curve::polyline(points, true));
        levels.insert(name, v);
        rows.push(v);
        sizes.push(1.);
        chart.extend(uv);
        gains.extend(std::iter::repeat_n(1., n));
    }
    Sleeve {
        patch: Patch::ruled(curves, levels, columns, rows),
        scale: sizes,
        gains,
        chart,
    }
}

pub(super) fn attach(
    net: &mut Net,
    points: &mut Vec<DVec3>,
    ear: &Ears,
    profile: &Profile,
    scale: f64,
    derivatives: bool,
) -> Result<(Value, Value), Error> {
    let mut receipt = json!({});
    let mut construction = Value::Null;
    for (name, sign) in [("ear.L", 1.), ("ear.R", -1.)] {
        let root = &net.mounts[name];
        let n = root.len();
        let center = root.iter().map(|&i| points[i]).sum::<DVec3>() / n as f64;
        let mirror = DVec3::new(sign, 1., 1.);
        let offset = if ear.crown {
            DVec3::Y * (root.iter().map(|&i| points[i].y).fold(f64::NEG_INFINITY, f64::max) - center.y)
        } else {
            DVec3::ZERO
        };
        let curve = Curve::polyline(root.iter().map(|&i| (points[i] - center) * scale), true);
        let Sleeve {
            patch,
            scale: sizes,
            mut chart,
            mut gains,
        } = sleeve(ear, profile, curve, mirror, offset, scale);
        let stations = patch.stations().map_err(input)?;
        let first = points.len();
        let mut rings = vec![root.clone()];
        for (row, &size) in stations.chunks_exact(n).zip(&sizes).skip(1) {
            let start = points.len();
            points.extend(row.iter().map(|&p| center + p * (size / scale)));
            rings.push((start..points.len()).collect());
        }
        net.quads.extend(
            subd::quads(n, rings.len(), true, false).map(|[a, b, c, d]| [a, d, c, b].map(|i| rings[i / n][i % n])),
        );
        if derivatives {
            construction[name] = json!({"loft":patch,"row_scale":sizes,"center_m":(center*scale).to_array()});
        }
        let edge = rings.last().expect("ear rim");
        let border: Vec<_> = (0..n).map(|i| edge[(n * 3 / 4 + n - i) % n]).collect();
        let [a, b] = *profile.sections(ear).last().expect("ear profile");
        disk(&border, &mut net.quads, |angle, r| {
            let (x, y) = angle.sin_cos();
            let section = if ear.crown {
                [(a - 1.).mul_add(r, 1.), b * r]
            } else {
                [a * r, b]
            };
            let (p, uv) = profile.sample(ear, DVec2::new(x * sign, -y), section);
            chart.push(uv);
            gains.push(1.);
            points.push(center + (mirror * p + offset));
            points.len() - 1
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
    Ok((receipt, construction))
}
