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
            Self::Sweep { rail, profile, .. } => vec![(rail, v), (profile, u)],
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
                    if u.iter()
                        .any(|&x| !x.is_finite() || x < 0. || if ring { x >= 1. } else { x > 1. })
                        || u.windows(2).any(|ab| ab[0] >= ab[1])
                    {
                        return Err(if ring {
                            "give distinct guide stations from 0 to 1, omitting 1 on closed sections"
                        } else {
                            "give distinct guide stations from 0 to 1"
                        }
                        .into());
                    }
                    for &rail in &rails {
                        if closed(rail)? {
                            return Err("use open guides for a curve network".into());
                        }
                    }
                }
                [ring, false]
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

struct PeriodicSpline<'a> {
    knots: &'a [f64],
    spans: Vec<f64>,
}

impl<'a> PeriodicSpline<'a> {
    fn new(knots: &'a [f64]) -> Self {
        let n = knots.len();
        let spans = (0..n)
            .map(|i| {
                if i + 1 < n {
                    knots[i + 1] - knots[i]
                } else {
                    (1. - knots[n - 1]) + knots[0]
                }
            })
            .collect();
        Self { knots, spans }
    }

    fn moments(&self, values: &[DVec3]) -> Vec<DVec3> {
        let n = values.len();
        if n < 2 {
            return vec![DVec3::ZERO; n];
        }
        let h = &self.spans;
        let rhs: Vec<DVec3> = (0..n)
            .map(|i| {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                3. * ((values[next] - values[i]) / h[i] + (values[prev] - values[i]) / h[prev])
            })
            .collect();
        let mut m: Vec<DVec3> = (0..n).map(|i| rhs[i] / (h[(i + n - 1) % n] + h[i])).collect();
        let mut next_m = vec![DVec3::ZERO; n];
        // The cyclic tridiagonal Jacobi operator has L_inf norm 0.5 for every n >= 2 and every
        // positive knot spacing, so <= 64 iterations reach f64 precision while staying symmetric.
        for _ in 0..64 {
            let mut delta = 0.0_f64;
            let mut scale = 0.0_f64;
            for i in 0..n {
                let prev = (i + n - 1) % n;
                let next = (i + 1) % n;
                let (h_prev, h_next) = (h[prev], h[i]);
                let value = (rhs[i] - 0.5 * (h_prev * m[prev] + h_next * m[next])) / (h_prev + h_next);
                delta = delta.max((value - m[i]).abs().max_element());
                scale = scale.max(value.abs().max_element());
                next_m[i] = value;
            }
            std::mem::swap(&mut m, &mut next_m);
            if delta <= scale * f64::EPSILON {
                break;
            }
        }
        m
    }

    fn eval(&self, values: &[DVec3], moments: &[DVec3], x: f64) -> DVec3 {
        let n = values.len();
        if n == 1 {
            return values[0];
        }
        let u = x.rem_euclid(1.);
        let pos = self.knots.partition_point(|&k| k <= u);
        let (i, dx) = if pos == 0 {
            (n - 1, (1. - self.knots[n - 1]) + u)
        } else {
            (pos - 1, u - self.knots[pos - 1])
        };
        let next = (i + 1) % n;
        let h = self.spans[i];
        let t = (dx / h).clamp(0., 1.);
        let s = 1. - t;
        let linear = values[i] * s + values[next] * t;
        let cubic = (moments[i] * (s + 1.) + moments[next] * (t + 1.)) * (-s * t * h * h / 6.);
        linear + cubic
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
    let ring = w[names[0]].closed;
    let cross = |x: f64, y: f64| -> DVec3 {
        section_weights(&rows, y, ruled)
            .into_iter()
            .map(|(i, k)| w[names[i]].at(x) * k)
            .sum()
    };
    let mut gap = 0.0_f64;
    for (&x, &rail) in cols.iter().zip(&rails) {
        for (&y, &section) in rows.iter().zip(&names) {
            let p = w[rail].at(y);
            let q = cross(x, y);
            let d = p.distance(q);
            gap = gap.max(d);
            if d > f64::from(f32::EPSILON) * p.length().max(q.length()).max(1.) {
                return Err(format!(
                    "guide {rail} misses section {section} at v={y} by {} mm",
                    d * f64::from(MM_PER_M)
                ));
            }
        }
    }
    report["intersection_max_mm"] = json!(gap * f64::from(MM_PER_M));
    let mut points = Vec::with_capacity(v.len() * u.len());
    if rails.is_empty() {
        for &y in v {
            for &x in u {
                points.push(cross(x, y));
            }
        }
        return Ok(points);
    }
    if ring {
        let spline = PeriodicSpline::new(&cols);
        for &y in v {
            let residual: Vec<_> = cols
                .iter()
                .zip(&rails)
                .map(|(&x, &name)| w[name].at(y) - cross(x, y))
                .collect();
            let moments = spline.moments(&residual);
            for &x in u {
                points.push(cross(x, y) + spline.eval(&residual, &moments, x));
            }
        }
        return Ok(points);
    }
    let mut knots = cols.clone();
    if cols[0] > 0. {
        knots.insert(0, 0.);
    }
    if cols[cols.len() - 1] < 1. {
        knots.push(1.);
    }
    for &y in v {
        let mut residual: Vec<_> = cols
            .iter()
            .zip(&rails)
            .map(|(&x, &name)| w[name].at(y) - cross(x, y))
            .collect();
        if cols[0] > 0. {
            residual.insert(0, DVec3::ZERO);
        }
        residual.resize(knots.len(), DVec3::ZERO);
        for &x in u {
            let mut p = cross(x, y);
            for (i, k) in section_weights(&knots, x, false) {
                p += residual[i] * k;
            }
            points.push(p);
        }
    }
    Ok(points)
}

#[cfg(test)]
mod tests {
    use super::super::super::curve::Curve;
    use super::super::{Alignment, Form, Patch, Space};
    use super::*;
    use std::collections::BTreeMap;
    use std::f64::consts::TAU;

    fn ring_curve(rx: f64, ry: f64, z: f64, count: usize) -> Curve {
        let mut order = Vec::with_capacity(count);
        let mut controls = BTreeMap::new();
        for i in 0..count {
            let angle = TAU * i as f64 / count as f64;
            let name = format!("p{i}");
            // Sine along X and cosine along Y makes u=0 (+Y front) and u=0.5 (-Y back) sit on X=0.
            controls.insert(name.clone(), [rx * angle.sin(), ry * angle.cos(), z]);
            order.push(name);
        }
        Curve {
            order,
            controls,
            closed: true,
            linear: false,
            tangents: None,
        }
    }

    fn open_cubic_curve(pts: &[[f64; 3]]) -> Curve {
        let mut order = Vec::with_capacity(pts.len());
        let mut controls = BTreeMap::new();
        for (i, &p) in pts.iter().enumerate() {
            let name = format!("g{i}");
            controls.insert(name.clone(), p);
            order.push(name);
        }
        Curve {
            order,
            controls,
            closed: false,
            linear: false,
            tangents: None,
        }
    }

    fn symmetric_periodic_patch(guide_us: &[f64], bulges: &[DVec3], space: Space, cols: usize, rows: usize) -> Patch {
        let s0 = ring_curve(0.08, 0.10, 0.0, 12);
        let s1 = ring_curve(0.10, 0.12, 0.10, 12);
        let s2 = ring_curve(0.06, 0.08, 0.20, 12);
        let mut curves = BTreeMap::new();
        let mut guides = BTreeMap::new();
        {
            let p0 = s0.path().expect("s0");
            let p1 = s1.path().expect("s1");
            let p2 = s2.path().expect("s2");
            for (idx, (&u, &bulge)) in guide_us.iter().zip(bulges).enumerate() {
                let a = p0.point(u);
                let b = p1.point(u);
                let c = p2.point(u);
                // 5-control open cubic so v=0, 0.5, 1 hit a, b, c while v=0.25 and v=0.75 bulge smoothly.
                let m01 = a.lerp(b, 0.5) + bulge;
                let m12 = b.lerp(c, 0.5) + bulge * 0.6;
                let name = format!("guide_{idx}");
                curves.insert(
                    name.clone(),
                    open_cubic_curve(&[a.to_array(), m01.to_array(), b.to_array(), m12.to_array(), c.to_array()]),
                );
                guides.insert(name, u);
            }
        }
        curves.insert("s0".into(), s0);
        curves.insert("s1".into(), s1);
        curves.insert("s2".into(), s2);

        let mut sections = BTreeMap::new();
        sections.insert("s0".into(), 0.);
        sections.insert("s1".into(), 0.5);
        sections.insert("s2".into(), 1.);

        Patch {
            curves,
            alignment: BTreeMap::<String, Alignment>::new(),
            columns: (0..cols).map(|i| i as f64 / cols as f64).collect(),
            rows: (0..=rows).map(|i| i as f64 / rows as f64).collect(),
            space,
            fairness: None,
            form: Form::Loft {
                sections,
                guides,
                ruled: false,
            },
        }
    }

    #[test]
    fn periodic_spline_interpolates_is_c2_and_phase_invariant() {
        let cases: &[(&[f64], &[DVec3])] = &[
            (&[0.25], &[DVec3::new(1.0, -2.0, 0.5)]),
            (&[0.0, 0.5], &[DVec3::new(1.0, 0.0, 0.2), DVec3::new(-0.5, 0.8, -0.3)]),
            (&[0.0, 0.2], &[DVec3::new(0.8, -0.3, 0.4), DVec3::new(-0.6, 0.9, -0.2)]),
            (&[0.15, 0.7], &[DVec3::new(0.4, 0.2, -0.1), DVec3::new(-0.7, 0.5, 0.9)]),
            (
                &[0.0, 0.2, 0.65],
                &[
                    DVec3::new(1.0, 0.0, 0.0),
                    DVec3::new(0.0, 1.0, 0.5),
                    DVec3::new(-0.5, -0.5, 0.25),
                ],
            ),
            (
                &[0.12, 0.35, 0.61, 0.91],
                &[
                    DVec3::new(0.3, -0.4, 0.7),
                    DVec3::new(-0.8, 0.2, 0.1),
                    DVec3::new(0.5, 0.9, -0.6),
                    DVec3::new(-0.1, -0.3, 0.4),
                ],
            ),
        ];

        for &(knots, values) in cases {
            let spline = PeriodicSpline::new(knots);
            let moments = spline.moments(values);

            // Exact interpolation at every knot.
            for (&u, &expected) in knots.iter().zip(values) {
                let got = spline.eval(values, &moments, u);
                assert!(
                    got.distance(expected) < 1e-13,
                    "knot mismatch at u={u}: {got} vs {expected}"
                );
            }

            // Seam periodicity at u=0 and u=1.
            assert!(
                spline
                    .eval(values, &moments, 0.)
                    .distance(spline.eval(values, &moments, 1.))
                    < 1e-14
            );

            // Partition of unity: constant values stay constant everywhere.
            let constant = vec![DVec3::new(0.7, -1.3, 2.1); values.len()];
            let const_moments = spline.moments(&constant);
            for k in 0..32 {
                let u = f64::from(k) / 32.;
                assert!(spline.eval(&constant, &const_moments, u).distance(constant[0]) < 1e-13);
            }

            // C1 and C2 continuity at every knot and across the u=0/1 seam.
            let eps = 1e-5;
            for &probe in knots.iter().chain(std::iter::once(&0.0)) {
                let left2 = spline.eval(values, &moments, 2.0_f64.mul_add(-eps, probe));
                let left1 = spline.eval(values, &moments, probe - eps);
                let center = spline.eval(values, &moments, probe);
                let right1 = spline.eval(values, &moments, probe + eps);
                let right2 = spline.eval(values, &moments, 2.0_f64.mul_add(eps, probe));

                let d1_left = (3. * center - 4. * left1 + left2) / (2. * eps);
                let d1_right = (-3. * center + 4. * right1 - right2) / (2. * eps);
                assert!(
                    d1_left.distance(d1_right) < 1e-5,
                    "C1 jump at u={probe}: {d1_left} vs {d1_right}"
                );

                let d2_left = (center - 2. * left1 + left2) / (eps * eps);
                let d2_right = (right2 - 2. * right1 + center) / (eps * eps);
                assert!(
                    d2_left.distance(d2_right) < 5e-2,
                    "C2 jump at u={probe}: {d2_left} vs {d2_right}"
                );
            }

            // Phase invariance under cyclic shift on S^1.
            let shift = 0.37;
            let mut pairs: Vec<(f64, DVec3)> = knots
                .iter()
                .zip(values)
                .map(|(&u, &v)| ((u + shift).rem_euclid(1.), v))
                .collect();
            pairs.sort_by(|a, b| a.0.total_cmp(&b.0));
            let shifted_knots: Vec<f64> = pairs.iter().map(|p| p.0).collect();
            let shifted_values: Vec<DVec3> = pairs.iter().map(|p| p.1).collect();
            let shifted = PeriodicSpline::new(&shifted_knots);
            let shifted_moments = shifted.moments(&shifted_values);
            for k in 0..29 {
                let u = f64::from(k) / 29.;
                let orig = spline.eval(values, &moments, u);
                let rot = shifted.eval(&shifted_values, &shifted_moments, (u + shift).rem_euclid(1.));
                assert!(
                    orig.distance(rot) < 1e-12,
                    "phase shift mismatch at u={u}: {orig} vs {rot}"
                );
            }
        }
    }

    #[test]
    fn periodic_loft_interpolates_sections_and_guides_in_cage_and_limit() {
        let guide_sets: &[(&[f64], &[DVec3])] = &[
            (&[0.0], &[DVec3::new(0.0, 0.015, 0.0)]),
            (&[0.0, 0.5], &[DVec3::new(0.0, 0.02, 0.0), DVec3::new(0.0, -0.015, 0.0)]),
            (
                &[0.0, 1. / 3., 2. / 3.],
                &[
                    DVec3::new(0.0, 0.02, 0.0),
                    DVec3::new(0.012, -0.005, 0.0),
                    DVec3::new(-0.012, -0.005, 0.0),
                ],
            ),
            (
                &[0.0, 0.25, 0.5, 0.75],
                &[
                    DVec3::new(0.0, 0.025, 0.0),
                    DVec3::new(0.015, 0.0, 0.0),
                    DVec3::new(0.0, -0.018, 0.0),
                    DVec3::new(-0.015, 0.0, 0.0),
                ],
            ),
            (
                &[0.125, 0.375, 0.625, 0.875],
                &[
                    DVec3::new(0.012, 0.014, 0.0),
                    DVec3::new(0.010, -0.011, 0.0),
                    DVec3::new(-0.010, -0.011, 0.0),
                    DVec3::new(-0.012, 0.014, 0.0),
                ],
            ),
        ];

        for &(guide_us, bulges) in guide_sets {
            let cols = 24;
            let rows = 8;

            // Cage space exact station interpolation.
            let patch_cage = symmetric_periodic_patch(guide_us, bulges, Space::Cage, cols, rows);
            let (mesh_cage, report_cage) = patch_cage.build().expect("cage build");
            assert_eq!(report_cage["periodic"], json!([true, false]));
            assert!(report_cage["intersection_max_mm"].as_f64().expect("gap") < 1e-6);

            let s1_path = patch_cage.curves["s1"].path().expect("s1");
            for c in 0..cols {
                let u = c as f64 / cols as f64;
                let got = DVec3::from(mesh_cage.positions[(rows / 2) * cols + c].map(f64::from));
                assert!(got.distance(s1_path.point(u)) < 1e-6);
            }
            for (idx, &gu) in guide_us.iter().enumerate() {
                let guide_path = patch_cage.curves[&format!("guide_{idx}")].path().expect("guide");
                if let Some(col_idx) = patch_cage.columns.iter().position(|&x| (x - gu).abs() < 1e-12) {
                    for r in 0..=rows {
                        let v = r as f64 / rows as f64;
                        let got = DVec3::from(mesh_cage.positions[r * cols + col_idx].map(f64::from));
                        assert!(got.distance(guide_path.point(v)) < 1e-6);
                    }
                }
            }

            // Limit space exact limit-surface interpolation of sections and guides.
            let patch_limit = symmetric_periodic_patch(guide_us, bulges, Space::Limit, cols, rows);
            let (_, report_limit) = patch_limit.build().expect("limit build");
            assert!(
                report_limit["inverse_max_mm"].as_f64().expect("inverse") < 1e-3,
                "inverse error too large: {}",
                report_limit["inverse_max_mm"]
            );
            assert!(
                report_limit["limit"]["stations_mm"]["max"].as_f64().expect("stations") < 1e-3,
                "limit station error too large: {}",
                report_limit["limit"]["stations_mm"]
            );
        }
    }

    #[test]
    fn periodic_loft_preserves_bilateral_symmetry_and_seam_continuity() {
        for &(guide_us, bulges) in &[
            (
                &[0.0, 0.25, 0.5, 0.75][..],
                &[
                    DVec3::new(0.0, 0.025, 0.0),
                    DVec3::new(0.015, 0.0, 0.0),
                    DVec3::new(0.0, -0.018, 0.0),
                    DVec3::new(-0.015, 0.0, 0.0),
                ][..],
            ),
            (
                &[0.125, 0.375, 0.625, 0.875][..],
                &[
                    DVec3::new(0.012, 0.014, 0.0),
                    DVec3::new(0.010, -0.011, 0.0),
                    DVec3::new(-0.010, -0.011, 0.0),
                    DVec3::new(-0.012, 0.014, 0.0),
                ][..],
            ),
        ] {
            let cols = 16;
            let rows = 8;
            for space in [Space::Cage, Space::Limit] {
                let patch = symmetric_periodic_patch(guide_us, bulges, space, cols, rows);
                let (mesh, _) = patch.build().expect("symmetric build");
                for r in 0..=rows {
                    let row = &mesh.positions[r * cols..(r + 1) * cols];
                    assert!(row[0][0].abs() < 1e-6, "front seam x drift: {}", row[0][0]);
                    assert!(row[cols / 2][0].abs() < 1e-6, "back seam x drift: {}", row[cols / 2][0]);
                    for c in 1..cols / 2 {
                        let a = row[c];
                        let b = row[cols - c];
                        assert!(
                            (a[0] + b[0]).abs() < 1e-6,
                            "x asymmetry at r={r}, c={c}: {a:?} vs {b:?}"
                        );
                        assert!(
                            (a[1] - b[1]).abs() < 1e-6,
                            "y asymmetry at r={r}, c={c}: {a:?} vs {b:?}"
                        );
                        assert!(
                            (a[2] - b[2]).abs() < 1e-6,
                            "z asymmetry at r={r}, c={c}: {a:?} vs {b:?}"
                        );
                    }
                }
                // Seam continuity across u=0/1 on an off-section row (v=0.25, peak guide residual).
                let ring: Vec<DVec3> = mesh.positions[2 * cols..3 * cols]
                    .iter()
                    .map(|p| DVec3::from(p.map(f64::from)))
                    .collect();
                let curv: Vec<f64> = (0..cols)
                    .map(|c| {
                        let a = ring[(c + cols - 1) % cols] - ring[c];
                        let b = ring[(c + 1) % cols] - ring[c];
                        2. * b.cross(a).length() / (a.length() * b.length() * a.distance(b))
                    })
                    .collect();
                let seam_jump = (curv[0] - curv[1]).abs().max((curv[0] - curv[cols - 1]).abs());
                let max_interior = (1..cols - 2)
                    .map(|c| (curv[c] - curv[c + 1]).abs())
                    .fold(0.0_f64, f64::max);
                assert!(
                    seam_jump <= max_interior.mul_add(1.5, 1e-4),
                    "seam curvature jump {seam_jump} exceeds interior {max_interior}"
                );
            }
        }

        // Stable point and face IDs stay unchanged when editing a guide control point.
        let base_patch = symmetric_periodic_patch(
            &[0.0, 0.25, 0.5, 0.75],
            &[
                DVec3::new(0.0, 0.025, 0.0),
                DVec3::new(0.015, 0.0, 0.0),
                DVec3::new(0.0, -0.018, 0.0),
                DVec3::new(-0.015, 0.0, 0.0),
            ],
            Space::Limit,
            16,
            8,
        );
        let edited_patch = symmetric_periodic_patch(
            &[0.0, 0.25, 0.5, 0.75],
            &[
                DVec3::new(0.0, 0.035, 0.0),
                DVec3::new(0.015, 0.0, 0.0),
                DVec3::new(0.0, -0.018, 0.0),
                DVec3::new(-0.015, 0.0, 0.0),
            ],
            Space::Limit,
            16,
            8,
        );
        let (base_mesh, _) = base_patch.build().expect("base build");
        let (edited_mesh, _) = edited_patch.build().expect("edited build");
        assert_eq!(base_mesh.point_ids, edited_mesh.point_ids);
        assert_eq!(base_mesh.face_ids, edited_mesh.face_ids);
        assert_ne!(base_mesh.positions, edited_mesh.positions);
    }

    #[test]
    fn periodic_loft_rejects_invalid_guides() {
        let mut base = symmetric_periodic_patch(&[0.0, 0.5], &[DVec3::ZERO, DVec3::ZERO], Space::Cage, 8, 4);

        // Closed guide curve rejected.
        base.curves
            .insert("closed_guide".into(), ring_curve(0.05, 0.05, 0.0, 6));
        if let Form::Loft { guides, .. } = &mut base.form {
            guides.insert("closed_guide".into(), 0.25);
        }
        let err = base.validate().expect_err("closed guide");
        assert!(err.contains("open guides"), "unexpected error: {err}");

        // Guide at u = 1.0 rejected on closed sections.
        let mut at_one = symmetric_periodic_patch(&[0.0, 0.5], &[DVec3::ZERO, DVec3::ZERO], Space::Cage, 8, 4);
        if let Form::Loft { guides, .. } = &mut at_one.form {
            guides.insert("guide_1".into(), 1.0);
        }
        let err = at_one.validate().expect_err("u = 1 on closed");
        assert!(err.contains("omitting 1"), "unexpected error: {err}");

        // Duplicate guide stations rejected.
        let mut dup = symmetric_periodic_patch(&[0.0, 0.5], &[DVec3::ZERO, DVec3::ZERO], Space::Cage, 8, 4);
        if let Form::Loft { guides, .. } = &mut dup.form {
            guides.insert("guide_1".into(), 0.0);
        }
        let err = dup.validate().expect_err("duplicate stations");
        assert!(err.contains("distinct guide stations"), "unexpected error: {err}");

        // Negative and NaN guide stations rejected.
        for bad_u in [-0.1, f64::NAN] {
            let mut bad_station = symmetric_periodic_patch(&[0.0, 0.5], &[DVec3::ZERO, DVec3::ZERO], Space::Cage, 8, 4);
            if let Form::Loft { guides, .. } = &mut bad_station.form {
                guides.insert("guide_1".into(), bad_u);
            }
            let err = bad_station.validate().expect_err("invalid guide station");
            assert!(err.contains("distinct guide stations"), "unexpected error: {err}");
        }

        // Intersection mismatch rejected with actionable message.
        let mut missed = symmetric_periodic_patch(&[0.0, 0.5], &[DVec3::ZERO, DVec3::ZERO], Space::Cage, 8, 4);
        if let Some(ctrl) = missed.curves.get_mut("guide_0").and_then(|c| c.controls.get_mut("g0")) {
            ctrl[0] += 0.01;
        }
        let err = missed.validate().expect_err("intersection mismatch");
        assert!(err.contains("misses section"), "unexpected error: {err}");
    }

    #[test]
    fn loft_and_sweep_emit_named_edge_regions() {
        use kata_model::{Carry, Level, Values};

        // Periodic loft with matching and off-grid guide stations.
        let patch = symmetric_periodic_patch(
            &[0.0, 0.2, 0.5],
            &[
                DVec3::new(0.0, 0.015, 0.0),
                DVec3::new(0.008, 0.005, 0.0),
                DVec3::new(0.0, -0.012, 0.0),
            ],
            Space::Limit,
            8,
            4,
        );
        let (mesh, _) = patch.build().expect("periodic loft build");
        mesh.validate().expect("valid mesh");

        for sec in ["s0", "s1", "s2"] {
            let attr = mesh
                .column(Level::Edge, &format!("region/{sec}"))
                .unwrap_or_else(|| panic!("missing edge region/{sec}"));
            assert_eq!(attr.carry, Carry::EdgeSplit);
            let edges = attr.edges.as_ref().expect("edges");
            assert_eq!(edges.len(), 8, "closed section {sec} has 8 loop edges");
            assert_eq!(attr.values, Values::I32(vec![1; 8].into()));
        }
        for guide in ["guide_0", "guide_2"] {
            let attr = mesh
                .column(Level::Edge, &format!("region/{guide}"))
                .unwrap_or_else(|| panic!("missing edge region/{guide}"));
            assert_eq!(attr.carry, Carry::EdgeSplit);
            assert_eq!(attr.edges.as_ref().expect("edges").len(), 4);
        }
        // u=0.2 is off-grid on an 8-column grid (0.125 spacing), so no fake edges are tagged.
        assert!(mesh.column(Level::Edge, "region/guide_1").is_none());

        // Open loft with sections and a guide.
        let mut open_curves = BTreeMap::new();
        open_curves.insert("low".into(), open_cubic_curve(&[[0., 0., 0.], [1., 0., 0.]]));
        open_curves.insert("high".into(), open_cubic_curve(&[[0., 1., 0.], [1., 1., 0.]]));
        open_curves.insert("spine".into(), open_cubic_curve(&[[0.5, 0., 0.], [0.5, 1., 0.]]));
        let open_patch = Patch {
            curves: open_curves,
            alignment: BTreeMap::new(),
            columns: vec![0.0, 0.5, 1.0],
            rows: vec![0.0, 0.5, 1.0],
            space: Space::Cage,
            fairness: None,
            form: Form::Loft {
                sections: BTreeMap::from([("low".into(), 0.0), ("high".into(), 1.0)]),
                guides: BTreeMap::from([("spine".into(), 0.5)]),
                ruled: true,
            },
        };
        let (open_mesh, _) = open_patch.build().expect("open loft build");
        for name in ["low", "high", "spine"] {
            let attr = open_mesh
                .column(Level::Edge, &format!("region/{name}"))
                .unwrap_or_else(|| panic!("missing open region/{name}"));
            assert_eq!(attr.edges.as_ref().expect("edges").len(), 2);
        }

        // Sweep tags row v=0 as edge["region/<profile>"].
        let sweep_patch = Patch {
            curves: BTreeMap::from([
                ("rail".into(), open_cubic_curve(&[[0., 0., 0.], [0., 0., 1.]])),
                ("rim".into(), open_cubic_curve(&[[-1., 0., 0.], [1., 0., 0.]])),
            ]),
            alignment: BTreeMap::new(),
            columns: vec![0.0, 0.5, 1.0],
            rows: vec![0.0, 0.5, 1.0],
            space: Space::Cage,
            fairness: None,
            form: Form::Sweep {
                rail: "rail".into(),
                profile: "rim".into(),
                across: [1., 0., 0.],
                law: Vec::new(),
            },
        };
        let (sweep_mesh, _) = sweep_patch.build().expect("sweep build");
        let rim_attr = sweep_mesh
            .column(Level::Edge, "region/rim")
            .expect("sweep profile region");
        assert_eq!(rim_attr.edges.as_ref().expect("edges").len(), 2);
        assert!(sweep_mesh.column(Level::Edge, "region/rail").is_none());
    }

    #[test]
    fn loft_and_sweep_reject_colliding_or_empty_curve_region_names() {
        // Colliding normalized names ("mid" vs "region/mid") across sections.
        let colliding_sections = Patch {
            curves: BTreeMap::from([
                ("low".into(), open_cubic_curve(&[[0., 0., 0.], [1., 0., 0.]])),
                ("mid".into(), open_cubic_curve(&[[0., 0.5, 0.], [1., 0.5, 0.]])),
                ("region/mid".into(), open_cubic_curve(&[[0., 1., 0.], [1., 1., 0.]])),
            ]),
            alignment: BTreeMap::new(),
            columns: vec![0.0, 0.5, 1.0],
            rows: vec![0.0, 0.5, 1.0],
            space: Space::Cage,
            fairness: None,
            form: Form::Loft {
                sections: BTreeMap::from([("low".into(), 0.0), ("mid".into(), 0.5), ("region/mid".into(), 1.0)]),
                guides: BTreeMap::new(),
                ruled: true,
            },
        };
        let err = colliding_sections.build().expect_err("colliding normalized names");
        assert!(err.contains("collide on edge region"), "unexpected error: {err}");

        // Same curve name in both sections and guides.
        let shared_name = Patch {
            curves: BTreeMap::from([
                ("bot".into(), open_cubic_curve(&[[0., 0., 0.], [1., 0., 0.]])),
                ("top".into(), open_cubic_curve(&[[0., 1., 0.], [1., 1., 0.]])),
            ]),
            alignment: BTreeMap::new(),
            columns: vec![0.0, 0.5, 1.0],
            rows: vec![0.0, 0.5, 1.0],
            space: Space::Cage,
            fairness: None,
            form: Form::Loft {
                sections: BTreeMap::from([("bot".into(), 0.0), ("top".into(), 1.0)]),
                guides: BTreeMap::from([("bot".into(), 0.0)]),
                ruled: true,
            },
        };
        let err = shared_name.validate().expect_err("section/guide collision");
        assert!(err.contains("collide on edge region"), "unexpected error: {err}");

        // Curve name normalizing to empty ("region/").
        let empty_region = Patch {
            curves: BTreeMap::from([
                ("rail".into(), open_cubic_curve(&[[0., 0., 0.], [0., 0., 1.]])),
                ("region/".into(), open_cubic_curve(&[[-1., 0., 0.], [1., 0., 0.]])),
            ]),
            alignment: BTreeMap::new(),
            columns: vec![0.0, 0.5, 1.0],
            rows: vec![0.0, 0.5, 1.0],
            space: Space::Cage,
            fairness: None,
            form: Form::Sweep {
                rail: "rail".into(),
                profile: "region/".into(),
                across: [1., 0., 0.],
                law: Vec::new(),
            },
        };
        let err = empty_region.build().expect_err("empty normalized region name");
        assert!(err.contains("empty edge region name"), "unexpected error: {err}");
    }
}
