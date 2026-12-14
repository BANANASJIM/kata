use super::{Form, Stations, Wires, check_axis, sweep};
use crate::loft;
use glam::DVec3;
use kata_model::MM_PER_M;
use serde_json::{Value, json};

fn ordered(stations: &Stations) -> (Vec<f64>, Vec<&str>) {
    let mut pairs: Vec<_> = stations.iter().map(|(k, &v)| (v, k.as_str())).collect();
    pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
    pairs.into_iter().unzip()
}

impl Form {
    #[must_use]
    pub fn sites(&self, u: f64, v: f64) -> Vec<(&str, f64)> {
        match self {
            Self::Loft {
                sections,
                guides,
                ruled,
            } => {
                let (knots, names) = ordered(sections);
                section_weights(&knots, v, *ruled)
                    .into_iter()
                    .filter(|&(_, w)| w != 0.)
                    .map(|(i, _)| (names[i], u))
                    .chain(guides.keys().map(|name| (name.as_str(), v)))
                    .collect()
            }
            Self::Coons {
                bottom,
                top,
                left,
                right,
            } => vec![(bottom, u), (top, u), (left, v), (right, v)],
            Self::Sweep { rail, profile, .. } => vec![(rail, v), (profile, u)],
            Self::Blend {
                before,
                start,
                end,
                after,
                ..
            } => vec![(before, u), (start, u), (end, u), (after, u)],
        }
    }

    pub(super) fn validate(&self, w: &Wires<'_>) -> Result<[bool; 2], String> {
        let closed = |name: &str| {
            w.get(name)
                .map(|c| c.closed)
                .ok_or_else(|| format!("missing curve {name}"))
        };
        let same = |names: &[&str]| -> Result<bool, String> {
            let ring = closed(names[0])?;
            for &name in names {
                if closed(name)? != ring {
                    return Err("match open or closed cross sections".into());
                }
            }
            Ok(ring)
        };
        Ok(match self {
            Self::Loft { sections, guides, .. } => {
                let (v, names) = ordered(sections);
                check_axis(&v, false)?;
                let ring = same(&names)?;
                let (u, rails) = ordered(guides);
                if !u.is_empty() {
                    if u[0] < 0. || u[u.len() - 1] > 1. || u.windows(2).any(|ab| ab[0] >= ab[1]) {
                        return Err("give distinct guide stations from 0 to 1".into());
                    }
                    if ring || same(&rails)? {
                        return Err("use open sections and guides for a curve network".into());
                    }
                }
                [ring, false]
            }
            Self::Coons {
                bottom,
                top,
                left,
                right,
            } => {
                if same(&[bottom, top, left, right])? {
                    return Err("Coons boundaries must be open".into());
                }
                [false, false]
            }
            Self::Blend {
                start,
                end,
                before,
                after,
                scales,
            } => {
                if scales.iter().any(|&x| x <= 0.) {
                    return Err("give two positive tangent scales".into());
                }
                [same(&[start, end, before, after])?, false]
            }
            Self::Sweep { rail, profile, .. } => [closed(profile)?, closed(rail)?],
        })
    }

    pub(super) fn sample(&self, w: &Wires<'_>, u: &[f64], v: &[f64], report: &mut Value) -> Result<Vec<DVec3>, String> {
        match self {
            Self::Loft {
                sections,
                guides,
                ruled,
            } => network(w, sections, guides, [u, v], *ruled, report),
            Self::Coons {
                bottom,
                top,
                left,
                right,
            } => {
                let sections = Stations::from([(bottom.clone(), 0.), (top.clone(), 1.)]);
                let guides = Stations::from([(left.clone(), 0.), (right.clone(), 1.)]);
                check_axis(&ordered(&sections).0, false)?;
                check_axis(&ordered(&guides).0, false)?;
                network(w, &sections, &guides, [u, v], false, report)
            }
            Self::Blend {
                start,
                end,
                before,
                after,
                scales,
            } => {
                let mut points = Vec::new();
                for &x in u {
                    let a = w[start].at(x);
                    let b = w[end].at(x);
                    let width = a.distance(b);
                    let tangent = |d: DVec3, scale: f64| {
                        d.try_normalize()
                            .map(|n| n * width * scale)
                            .ok_or_else(|| format!("missing support direction at u={x}"))
                    };
                    let m = tangent(a - w[before].at(x), scales[0])?;
                    let n = tangent(w[after].at(x) - b, scales[1])?;
                    if width == 0. {
                        return Err(format!("zero transition width at u={x}"));
                    }
                    points.push((a, b, m, n));
                }
                Ok(v.iter()
                    .flat_map(|&y| {
                        let s = 1. - y;
                        points.iter().map(move |&(a, b, m, n)| {
                            a.lerp(b, y * y * 2.0f64.mul_add(s, 1.)) + s * y * (s * m - y * n)
                        })
                    })
                    .collect())
            }
            Self::Sweep {
                rail,
                profile,
                across,
                law,
            } => sweep::sample(&w[rail], &w[profile], *across, law, [u, v], report),
        }
    }
}

fn section_weights(knots: &[f64], t: f64, ruled: bool) -> Vec<(usize, f64)> {
    if ruled || knots.len() == 2 {
        super::super::curve::linear(knots, t, knots.len())
    } else {
        loft::hermite(knots, t, true)
    }
}

// The cross-network correction reduces to the bilinear corner subtraction for four boundaries.
fn network(
    w: &Wires<'_>,
    sections: &Stations,
    guides: &Stations,
    [u, v]: [&[f64]; 2],
    ruled: bool,
    report: &mut Value,
) -> Result<Vec<DVec3>, String> {
    let (rows, names) = ordered(sections);
    let (cols, rails) = ordered(guides);
    let cross = |x: f64, y: f64| -> DVec3 {
        section_weights(&rows, y, ruled)
            .into_iter()
            .map(|(i, k)| w[names[i]].at(x) * k)
            .sum()
    };
    let mut gap = 0.0_f64;
    for (&x, &rail) in cols.iter().zip(&rails) {
        for &y in &rows {
            let p = w[rail].at(y);
            let q = cross(x, y);
            let d = p.distance(q);
            gap = gap.max(d);
            if d > f64::from(f32::EPSILON) * p.length().max(q.length()) {
                return Err(format!(
                    "guide {rail} misses section at v={y} by {} mm",
                    d * f64::from(MM_PER_M)
                ));
            }
        }
    }
    report["intersection_max_mm"] = json!(gap * f64::from(MM_PER_M));
    let mut knots = cols.clone();
    if !cols.is_empty() {
        if cols[0] > 0. {
            knots.insert(0, 0.);
        }
        if cols[cols.len() - 1] < 1. {
            knots.push(1.);
        }
    }
    let mut points = Vec::new();
    for &y in v {
        let mut residual: Vec<_> = cols
            .iter()
            .zip(&rails)
            .map(|(&x, &name)| w[name].at(y) - cross(x, y))
            .collect();
        if cols.first().is_some_and(|&x| x > 0.) {
            residual.insert(0, DVec3::ZERO);
        }
        residual.resize(knots.len(), DVec3::ZERO);
        for &x in u {
            let mut p = cross(x, y);
            if !rails.is_empty() {
                for (i, k) in section_weights(&knots, x, false) {
                    p += residual[i] * k;
                }
            }
            points.push(p);
        }
    }
    Ok(points)
}
