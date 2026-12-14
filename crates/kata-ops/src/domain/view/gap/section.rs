//! Landmark, rim and section-line differences, read from the anatomy of each shell.
use kata_anatomy::Found;
use serde_json::{Map, Value, json};

use super::bands::Vec3;
use super::grid::{float, index};
use super::settings::{Settings, Trace};
use super::shell::Shell;

pub(super) const ROLES: [&str; 3] = ["reference", "candidate", "baseline"];
/// Distances are reported in percent of E.
const PERCENT: f64 = 100.0;

fn scaled(a: Vec3, b: Vec3) -> Vec<f64> {
    (0..3).map(|i| (b[i] - a[i]) * PERCENT).collect()
}

pub(super) fn landmarks(shells: &[Shell]) -> Value {
    let mut result = Map::new();
    for key in shells[0].report.landmarks.keys() {
        let found: Vec<_> = shells.iter().map(|s| &s.report.landmarks[key]).collect();
        let points: Option<Vec<Vec3>> = found.iter().map(|f| f.known().map(|l| l.point.at)).collect();
        result.insert(
            key.clone(),
            points.map_or_else(
                || {
                    let reasons: Vec<_> = found
                        .iter()
                        .map(|f| match f {
                            Found::Unknown(why) => Some(&why.unknown),
                            Found::Known(_) => None,
                        })
                        .collect();
                    json!({"unknown": reasons})
                },
                |p| {
                    let mut item = json!({"reference": p[0], "candidate": p[1], "delta": scaled(p[0], p[1])});
                    if let Some(baseline) = p.get(2) {
                        item["baseline_delta"] = json!(scaled(p[0], *baseline));
                    }
                    item
                },
            ),
        );
    }
    Value::Object(result)
}

struct Rim {
    width: f64,
    height: f64,
    centre_y: f64,
    centre_z: f64,
    section: [Vec3; 2],
}

/// The centre of the rim measured at a fixed cut, whatever the extrema do.
fn rim(shell: &Shell, key: &str, cut: Option<f64>) -> Result<Rim, &'static str> {
    let Some(Found::Known(curve)) = shell.report.curves.get(key) else {
        return Err("No complete rim");
    };
    let p: Vec<Vec3> = curve.points.iter().map(|v| v.at.map(|c| c * PERCENT)).collect();
    let range = |axis: usize| {
        p.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), v| {
            (lo.min(v[axis]), hi.max(v[axis]))
        })
    };
    let (x, y) = (range(0), range(1));
    let cut = cut.unwrap_or_else(|| f64::midpoint(x.0, x.1));
    // Half-open crossings count a vertex only once, including at the symmetry plane.
    let crossings: Vec<Vec3> = p
        .iter()
        .zip(p.iter().cycle().skip(1))
        .filter(|(a, b)| (a[0] <= cut) != (b[0] <= cut))
        .map(|(a, b)| {
            let w = (cut - a[0]) / (b[0] - a[0]);
            std::array::from_fn(|i| a[i] + (b[i] - a[i]) * w)
        })
        .collect();
    let [first, second] = crossings[..] else {
        return Err("Expected two crossings of the central section");
    };
    Ok(Rim {
        width: x.1 - x.0,
        height: y.1 - y.0,
        centre_y: f64::midpoint(first[1], second[1]),
        centre_z: f64::midpoint(first[2], second[2]),
        section: [first, second],
    })
}

fn rim_json(rim: &Result<Rim, &'static str>) -> Value {
    match rim {
        Ok(r) => {
            json!({"width": r.width, "height": r.height, "centre_y": r.centre_y, "centre_z": r.centre_z, "section": r.section})
        }
        Err(why) => json!({"unknown": why}),
    }
}

pub(super) fn openings(shells: &[Shell], settings: &Settings) -> Value {
    let mut result = Map::new();
    for (key, cut) in &settings.openings {
        let rims: Vec<_> = shells.iter().map(|s| rim(s, key, *cut)).collect();
        let mut item = Map::new();
        for (role, r) in ROLES.iter().zip(&rims) {
            item.insert((*role).to_owned(), rim_json(r));
        }
        if let Ok(reference) = &rims[0] {
            for (name, r) in [("delta", rims.get(1)), ("baseline_delta", rims.get(2))] {
                if let Some(Ok(r)) = r {
                    item.insert(
                        name.to_owned(),
                        json!({
                            "width": r.width - reference.width,
                            "height": r.height - reference.height,
                            "centre_y": r.centre_y - reference.centre_y,
                            "centre_z": r.centre_z - reference.centre_z,
                        }),
                    );
                }
            }
        }
        result.insert(key.clone(), Value::Object(item));
    }
    Value::Object(result)
}

/// Linear interpolation clamped to the ends, like `numpy.interp` over increasing stations.
fn interpolate(at: f64, stations: &[f64], values: &[f64]) -> f64 {
    let after = stations.partition_point(|&s| s <= at);
    if after == 0 {
        return values[0];
    }
    if after == stations.len() {
        return values[after - 1];
    }
    let w = (at - stations[after - 1]) / (stations[after] - stations[after - 1]);
    values[after - 1] + (values[after] - values[after - 1]) * w
}

/// Heights `from..=to` in steps of one pixel.
fn levels(from: f64, to: f64, ppu: f64) -> Vec<f64> {
    let first = (from * ppu).round_ties_even();
    let count = (to * ppu).round_ties_even() - first;
    (0..=index(count)).map(|k| (first + float(k)) / ppu).collect()
}

/// The usable stations of the midline when a lip opening interrupts the complete profile.
fn partial_profile(shell: &Shell, limits: [f64; 2], ppu: f64) -> Vec<(f64, f64)> {
    let heights = levels(limits[0], limits[1], ppu);
    let mut depth = vec![f64::NAN; heights.len()];
    for (positions, indices) in shell.meshes() {
        for tri in indices {
            let corners = tri.map(|v| positions[v as usize]);
            // Each crossed triangle yields two edge hits on x=0. Interpolate only inside that segment.
            let ends: Vec<Vec3> = (0..3)
                .filter_map(|k| {
                    let (near, far) = (corners[k], corners[(k + 2) % 3]);
                    ((near[0] > 0.0) != (far[0] > 0.0)).then(|| {
                        let share = near[0] / (near[0] - far[0]);
                        std::array::from_fn(|i| near[i] + (far[i] - near[i]) * share)
                    })
                })
                .collect();
            let [start, end] = ends[..] else { continue };
            for (level, slot) in heights.iter().zip(&mut depth) {
                if (start[1] <= *level) != (end[1] <= *level) {
                    let value = start[2] + (level - start[1]) / (end[1] - start[1]) * (end[2] - start[2]);
                    *slot = slot.max(value);
                }
            }
        }
    }
    heights.into_iter().zip(depth).collect()
}

fn trace(shell: &Shell, key: &str, kind: Trace, limits: [f64; 2], ppu: f64) -> Vec<(f64, f64)> {
    let Some(Found::Known(curve)) = shell.report.curves.get(key) else {
        return if key == "profile" {
            partial_profile(shell, limits, ppu)
        } else {
            Vec::new()
        };
    };
    let (t, value): (Vec<f64>, Vec<f64>) = curve
        .points
        .iter()
        .map(|p| {
            let [x, t, z] = p.at;
            let value = match kind {
                Trace::AbsX => x.abs(),
                Trace::Diagonal => (x.abs() + z) / std::f64::consts::SQRT_2,
                Trace::Z => z,
            };
            (t, value)
        })
        .unzip();
    let low = t.iter().copied().fold(f64::INFINITY, f64::min);
    let high = t.iter().copied().fold(f64::NEG_INFINITY, f64::max);
    // Anatomy also inserts the exact tip. Compare at common heights, not point indices.
    levels(low, high, ppu)
        .into_iter()
        .map(|level| (level, interpolate(level, &t, &value)))
        .collect()
}

fn samples(values: &[f64]) -> Value {
    json!(values)
}

pub(super) fn curves(shells: &[Shell], settings: &Settings, profile: [f64; 2]) -> Value {
    let ppu = settings.grid.pixels_per_e;
    let mut result = Map::new();
    for (key, kind) in &settings.curves {
        let traces: Vec<_> = shells.iter().map(|s| trace(s, key, *kind, profile, ppu)).collect();
        if traces.iter().any(Vec::is_empty) {
            result.insert(
                key.clone(),
                json!({"unknown": "Missing section. See registration for the source."}),
            );
            continue;
        }
        if traces.iter().any(|t| t.len() != traces[0].len()) {
            result.insert(key.clone(), json!({"unknown": "The shells sample different stations"}));
            continue;
        }
        let stations: Vec<f64> = traces[0].iter().map(|s| s.0).collect();
        let mut values: Vec<Vec<f64>> = traces
            .iter()
            .map(|t| t.iter().map(|s| s.1 * PERCENT).collect())
            .collect();
        // All charts and differences use the same samples, also across a cut lip.
        for i in 0..stations.len() {
            if values.iter().any(|v| !v[i].is_finite()) {
                for v in &mut values {
                    v[i] = f64::NAN;
                }
            }
        }
        let delta = |a: &[f64], b: &[f64]| -> Vec<f64> { a.iter().zip(b).map(|(a, b)| a - b).collect() };
        let mut item = json!({
            "t": stations,
            "reference": samples(&values[0]),
            "delta": samples(&delta(&values[1], &values[0])),
        });
        // Inclination from vertical over a few stations exposes flat spots and abrupt changes of slope.
        let span = settings.slope_stations;
        let mut slopes = Map::new();
        for (role, v) in ROLES.iter().zip(&values) {
            let slope: Vec<f64> = v
                .windows(span + 1)
                .map(|w| {
                    let rise = (w[span] - w[0]) / (float(span) / ppu * PERCENT);
                    if w.iter().all(|c| c.is_finite()) {
                        rise.atan().to_degrees()
                    } else {
                        f64::NAN
                    }
                })
                .collect();
            slopes.insert((*role).to_owned(), samples(&slope));
        }
        item["slope_deg"] = Value::Object(slopes);
        if let Some(baseline) = values.get(2) {
            item["baseline_delta"] = samples(&delta(baseline, &values[0]));
        }
        result.insert(key.clone(), item);
    }
    Value::Object(result)
}
