//! A few picked points on a surface made into one smooth line that lies on it.
//!
//! The line is a natural cubic spline laid on the surface by repeated midpoint projection (Wallner and Dyn,
//! "Convergence and C1 Analysis of Subdivision Schemes on Manifolds by Proximity", 2005). To follow a groove or a ridge
//! it slides sideways to where the cross section turns most, and dynamic programming picks one path through the
//! candidates of all sections (Amini et al., "Using Dynamic Programming for Solving Variational Problems in Vision",
//! 1990). geometry-central's geodesics do not serve here: they need a manifold mesh and kink at every pick.
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::many_single_char_names
)]
mod ground;
mod line;
mod report;
mod slide;

use glam::DVec3;
use kata_model::Mesh;
use serde::Deserialize;

use self::{
    ground::{Ground, single},
    line::{Ends, Place, arc, nearest},
    report::{Pick, Report, disorder, mostly},
    slide::{Found, Search},
};
use crate::subd::{
    TOLERANCE_M,
    curve::{self, Curve},
};

/// How far from the picks to look for a groove or ridge, in distances between picks.
const REACH: f64 = 0.5;
/// Length on both sides over which a turn is measured, in reaches. Longer ones move the place of a turn beside another.
const WINDOW: f64 = 0.5;
/// How near to x = 0 a pick lies in the mirror plane, in distances between picks.
const ON_PLANE: f64 = 0.1;
/// How far past x = 0 an end may lie that was meant to be on it, in distances between picks.
const PAST: f64 = 0.5;
/// Stretches between places where a slid line is compared with the picked one.
const LOOKS: usize = 20;
/// One part in this many of the line has to have a border beside it to be worth a word.
const BESIDE: usize = 5;

#[derive(Clone, Copy, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "lowercase")]
pub enum Follow {
    Groove,
    Ridge,
}

impl Follow {
    const fn name(self) -> &'static str {
        match self {
            Self::Groove => "groove",
            Self::Ridge => "ridge",
        }
    }
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spec {
    pub name: String,
    pub points: Vec<[f64; 3]>,
    #[serde(default)]
    pub follow: Option<Follow>,
    #[serde(default)]
    pub closed: bool,
    /// The surface is mirrored across x = 0.
    #[serde(default)]
    pub mirror: bool,
    pub reach_m: Option<f64>,
    pub tolerance_m: Option<f64>,
}

pub struct Traced {
    pub curve: Curve,
    /// The dense line the curve was fitted to, and the way the surface faces there.
    pub points: Vec<[f32; 3]>,
    pub normals: Vec<[f32; 3]>,
    /// The line lies in the mirror plane, so that it is its own mirror image.
    pub flat: bool,
    pub report: Report,
}

fn distinct(points: &[DVec3], closed: bool) -> Result<(), String> {
    if points.len() < 2 + usize::from(closed) {
        return Err("give at least two points, or three for a closed line".into());
    }
    if let Some(i) = points.iter().position(|p| !p.is_finite()) {
        return Err(format!("point {i} is not finite"));
    }
    let next = points.iter().cycle().skip(1);
    let pairs = points.len() - usize::from(!closed);
    match points.iter().zip(next).take(pairs).position(|(a, b)| a == b) {
        Some(i) if i + 1 == points.len() => Err("the last point repeats the first; leave it out".into()),
        Some(i) => Err(format!("points {i} and {} are the same", i + 1)),
        None => Ok(()),
    }
}

/// Lengths that follow from how far apart the picks are.
struct Scale {
    reach: f64,
    window: f64,
    on_plane: f64,
    past: f64,
}

impl Scale {
    fn new(picked: &[DVec3], reach: Option<f64>) -> Result<Self, String> {
        let chords: f64 = picked.windows(2).map(|w| w[0].distance(w[1])).sum();
        let spacing = chords / (picked.len() - 1) as f64;
        let reach = reach.unwrap_or(REACH * spacing);
        if !(reach.is_finite() && reach > 0.) {
            return Err("reach_m must be positive".into());
        }
        Ok(Self {
            reach,
            window: WINDOW * reach,
            on_plane: ON_PLANE * spacing,
            past: PAST * spacing,
        })
    }
}

/// The picks on the surface, and how far each was from it. Ends in the mirror plane are put in it.
fn land(ground: &Ground, picked: &[DVec3], on_plane: [bool; 2]) -> Result<(Vec<Place>, Vec<f64>), String> {
    let mut places: Vec<_> = picked.iter().map(|&p| ground.lay(p, None)).collect();
    let off = picked
        .iter()
        .zip(&places)
        .map(|(p, place)| place.point.distance(*p))
        .collect();
    for (end, i) in [0, picked.len() - 1].into_iter().enumerate() {
        if on_plane[end] {
            places[i] = ground.lay_on_plane(picked[i], places[i].normal);
        }
    }
    if let Some(i) = places.windows(2).position(|w| w[0].point == w[1].point) {
        return Err(format!(
            "points {i} and {} meet at one place of the surface; leave one out",
            i + 1
        ));
    }
    Ok((places, off))
}

/// What following a groove or ridge came to.
struct Slid {
    line: Vec<Place>,
    found: Vec<Found>,
    /// Places along the line, as parts of it, where a border lay nearer than the groove or ridge.
    past: Vec<f64>,
}

/// The line moved to the groove or ridge beside it. It stays where little was found.
fn slid(ground: &Ground, line: &[Place], ends: Ends, follow: Follow, scale: &Scale) -> Result<Slid, String> {
    let search = Search {
        follow,
        window: scale.window,
        reach: scale.reach,
        home: line.iter().map(|p| p.point).collect(),
    };
    let (mut now, mut found) = (line.to_vec(), Vec::new());
    // The later passes have sections square to the groove instead of to the picks.
    for range in [scale.reach, scale.window, scale.window] {
        let stations;
        (stations, found) = ground.slide(&now, ends, &search, range)?;
        now = ground.fill(stations, ends).0;
    }
    if !mostly(&found, Found::Turn) {
        now = line.to_vec();
    }
    let past = (0..=LOOKS)
        .map(|k| k as f64 / LOOKS as f64)
        .filter(|s| ground.skipped(line, (s * (line.len() - 1) as f64) as usize, ends, &now, scale.window))
        .collect();
    Ok(Slid { line: now, found, past })
}

/// The mirror plane: whether each end lies on it, and whether the whole line does. An end a little past it was meant to
/// be on it.
fn plane(picked: &[DVec3], scale: &Scale, closed: bool) -> Result<([bool; 2], bool), String> {
    let near = |p: &DVec3| p.x.abs() <= scale.on_plane;
    let far = picked.iter().map(|p| p.x).max_by(|a, b| a.abs().total_cmp(&b.abs()));
    let side = far.unwrap_or(0.).signum();
    let last = picked.len() - 1;
    let end = |i: usize| i == 0 || i == last;
    let across = |p: &DVec3| !near(p) && p.x * side < 0.;
    let past = |i: usize| !closed && end(i) && picked[i].x.abs() <= scale.past;
    if let Some(i) = (0..=last).find(|&i| across(&picked[i]) && !past(i)) {
        return Err(format!(
            "with mirror, give points of one side only: point {i} is {:.1} mm across x = 0. A line that crosses it needs the half from there on; one that differs on the two sides needs no mirror",
            picked[i].x.abs() * 1e3
        ));
    }
    let on = |i: usize| !closed && (near(&picked[i]) || across(&picked[i]));
    Ok(([on(0), on(last)], picked.iter().all(near)))
}

pub fn trace(mesh: &Mesh, spec: &Spec) -> Result<Traced, String> {
    let picked: Vec<_> = spec.points.iter().map(|&p| DVec3::from(p)).collect();
    distinct(&picked, spec.closed)?;
    let scale = Scale::new(&picked, spec.reach_m)?;
    let (on_plane, flat) = if spec.mirror {
        plane(&picked, &scale, spec.closed)?
    } else {
        ([false; 2], false)
    };
    let ground = Ground::new(mesh, flat)?;
    let ends = Ends {
        closed: spec.closed,
        mirrored: on_plane.map(|end| end && !ground.flat),
    };
    let (start, off) = land(&ground, &picked, on_plane)?;
    let (mut line, strays) = ground.fill(start, ends);
    let slid = spec
        .follow
        .map(|follow| slid(&ground, &line, ends, follow, &scale))
        .transpose()?;
    if let Some(slid) = &slid {
        line.clone_from(&slid.line);
    }
    for (end, i, next) in [(0, 0, 1), (1, line.len() - 1, line.len() - 2)] {
        if ends.mirrored[end] {
            // The first step square to the plane gives the curve its direction there.
            line[next].point = line[i].point.with_x(line[next].point.x);
        }
    }
    let (s, length_m) = arc(&line, ends);
    let tolerance = spec.tolerance_m.unwrap_or(TOLERANCE_M);
    let points: Vec<_> = line.iter().map(|p| p.point.to_array()).collect();
    let fitted = curve::fit_within(&points, &spec.name, spec.closed, None, tolerance)?;
    let curve = fitted.curve;
    let (off_surface_m, worst) = ground.farthest(&curve)?;
    let mirrored = spec.mirror.then(|| ground.farthest(&curve.mirrored())).transpose()?;
    let pick = |(&p, off_surface_m): (&DVec3, f64)| {
        let i = nearest(&line, p);
        Pick {
            off_surface_m,
            moved_m: line[i].point.distance(p),
            across_deg: ground.across(&line, i, ends, scale.window),
            s_m: s[i],
        }
    };
    let mut report = Report {
        length_m,
        off_surface_m,
        worst: control(&curve, worst).to_owned(),
        reach_m: scale.reach,
        picks: picked.iter().zip(off).map(pick).collect(),
        warnings: disorder(&picked, spec.closed),
    };
    report.warn(&strays, mirrored.map(|m| m.0), tolerance);
    if fitted.max_m > tolerance {
        report.warnings.push(format!(
            "{} controls leave the curve {:.2} mm off the line near {}, more than tolerance_m allows; trace it in parts, or raise tolerance_m",
            curve.order.len(),
            fitted.max_m * 1e3,
            control(&curve, fitted.t[fitted.worst])
        ));
    }
    if let (Some(follow), Some(slid)) = (spec.follow, &slid) {
        report.warn_lost(follow, &slid.found);
        // A border across the end of the line, where the surface stops, is not a gap beside it.
        if slid.past.len() * BESIDE > LOOKS {
            report.warn_past(follow, &slid.past);
        }
    }
    Ok(Traced {
        curve,
        points: line.iter().map(|p| single(p.point)).collect(),
        normals: line.iter().map(|p| single(p.normal)).collect(),
        flat: ground.flat,
        report,
    })
}

/// Name of the control nearest to the parameter `t`.
fn control(curve: &Curve, t: f64) -> &str {
    let spans = curve.order.len() - usize::from(!curve.closed);
    &curve.order[(t * spans as f64).round() as usize % curve.order.len()]
}
