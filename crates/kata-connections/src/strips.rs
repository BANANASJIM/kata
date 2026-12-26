//! Strips of a surface as directed curves that keep to its shape, its width and its outer side.

use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use kata_lib::curve::{fullness, natural_thickness, to_f32};
use kata_lib::loft;
use kata_lib::signed_surface::SignedSurface;
use kata_model::{Mesh, element_id};
use serde::{Deserialize, Serialize};

use crate::outside::{Facing, Wearer};
use crate::sheet::{Place, Sheet};
use crate::surface_curves::CurveChain;

/// Stretch of the surface below its root edge over which lift and lean grow to their full size.
const RISE: f64 = 0.15;
/// How far a strip reaches past the root edge by default. It closes the slits that the square ends of locks leave along a
/// parting or around a whorl.
const ROOT_TUCK_M: f64 = 0.002;
/// Points on which a strip is worked out before its stations are taken.
const FINE: usize = 129;
/// Stretch of a strip, in fine points, within which the surface below it may not turn over.
const TURN: usize = FINE / 4;
/// Exponent that moves the stations closer together towards the tip.
const TIP_CROWDING: f64 = 1.3;
/// Length, in strips, that a curl of one radian counts for when the stations are shared out.
const CURL_CROWDING: f64 = 0.25;
const NARROW_M: f64 = 5e-4;
/// A strip pinches where it is narrower than this share of the places before and after it. Lines that only meet at an end,
/// at a parting or in a tie, are meant to.
const PINCH: f64 = 0.1;

/// One strip, as its author writes it.
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Strip {
    pub across: [Place; 2],
    #[serde(default)]
    pub tip: Option<(Place, f64)>,
    /// The places `across` that `tip` was meant for: it moves along if the strip lies elsewhere.
    #[serde(default)]
    pub tip_from: Option<[Place; 2]>,
    #[serde(default)]
    pub root: Option<f64>,
    #[serde(default)]
    pub lift_m: f64,
    #[serde(default)]
    pub curl_deg: Curl,
    /// Share of its length above which it runs straight down and keeps to the surface.
    #[serde(default)]
    pub bend_from: Option<f64>,
    /// Share of its length above which it keeps its width.
    #[serde(default)]
    pub taper_from: Option<f64>,
    /// Share of its width that is left at its tip.
    #[serde(default)]
    pub tip_width: Option<f64>,
    /// Its width as a multiple of that of the surface it covers.
    #[serde(default)]
    pub width: Option<Along>,
    /// Its height as a share of its width.
    #[serde(default)]
    pub thickness: Option<Along>,
    /// Outline of its end: shares of its width from left to right as seen from outside, and of its length.
    #[serde(default)]
    pub cut: Option<Vec<[f64; 2]>>,
}

/// Share of a strip above which it keeps to the surface by default. It leaves its lines from the root on.
const CURL_FROM: f64 = 0.4;

/// Angles that the lower end of a strip reaches one after the other, the last one at its tip.
#[derive(Clone, Debug, Deserialize)]
#[serde(
    untagged,
    expecting = "`curl_deg` is an angle, or the angles to reach one after the other such as [50, -20]"
)]
pub enum Curl {
    Once(f64),
    Through(Vec<f64>),
}

impl Default for Curl {
    fn default() -> Self {
        Self::Once(0.0)
    }
}

impl Curl {
    fn angles(&self) -> Vec<f64> {
        match self {
            Self::Once(angle) => vec![*angle],
            Self::Through(angles) => angles.clone(),
        }
    }
}

/// A number for a whole strip, or numbers evenly from its root to its tip.
#[derive(Clone, Debug, Deserialize)]
#[serde(
    untagged,
    expecting = "a number, or numbers evenly from root to tip such as [0.7, 1, 1.3, 0.4]"
)]
pub enum Along {
    One(f64),
    Evenly(Vec<f64>),
}

impl Along {
    pub fn check(&self, key: &str) -> Result<(), String> {
        let numbers = match self {
            Self::One(number) => std::slice::from_ref(number),
            Self::Evenly(numbers) => numbers,
        };
        let some = numbers.iter().any(|&x| x > 0.0);
        if !some
            || numbers.iter().any(|&x| !x.is_finite() || x < 0.0)
            || matches!(self, Self::Evenly(all) if all.len() < 2)
        {
            return Err(format!(
                "`{key}` is a number above 0, or two or more from root to tip of which none is below 0"
            ));
        }
        Ok(())
    }

    /// The numbers run smoothly into one another and never past them.
    pub fn at(&self, share: f64) -> f64 {
        let numbers = match self {
            Self::One(number) => return *number,
            Self::Evenly(numbers) => numbers,
        };
        let last = numbers.len() - 1;
        #[allow(clippy::cast_precision_loss)]
        let place = share.clamp(0.0, 1.0) * last as f64;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = (place as usize).min(last - 1);
        #[allow(clippy::cast_precision_loss)]
        let t = place - i as f64;
        let rise = |k: usize| numbers[k + 1] - numbers[k];
        // No slope where the numbers turn, and otherwise the gentler of the two, so that none is overshot.
        let slope = |k: usize| match k {
            0 => rise(0),
            k if k == last => rise(last - 1),
            k if rise(k - 1) * rise(k) <= 0.0 => 0.0,
            k => 2.0 * rise(k - 1) * rise(k) / (rise(k - 1) + rise(k)),
        };
        let s = 1.0 - t;
        let ends = numbers[i].mul_add(
            s * s * t.mul_add(2.0, 1.0),
            numbers[i + 1] * t * t * s.mul_add(2.0, 1.0),
        );
        (slope(i + 1) * t * t).mul_add(-s, (slope(i) * t * s).mul_add(s, ends))
    }
}

/// What all strips of one call share.
pub struct Layer {
    pub steps: usize,
    pub width_overlap: f64,
    /// Height of a strip as a share of its width; `None` uses the natural thickness for its width.
    pub thickness: Option<Along>,
    pub lift_m: f64,
    pub tilt_deg: f64,
}

#[derive(Debug, Serialize)]
pub struct StripSize {
    pub length_m: f64,
    /// At its widest.
    pub width_m: f64,
}

#[derive(Debug, Default, Serialize)]
pub struct StripsReport {
    /// The surface's lines by number.
    pub lines: Vec<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub outer: Option<Facing>,
    pub strips: BTreeMap<String, StripSize>,
    pub warnings: Vec<String>,
}

/// A strip in line numbers across the surface and in lengths of the surface from its root edge.
struct Course {
    name: String,
    across: [f64; 2],
    tip: [f64; 2],
    root: Option<f64>,
    lift_m: f64,
    curl_deg: Vec<f64>,
    bend_from: Option<f64>,
    taper_from: Option<f64>,
    tip_width: Option<f64>,
    width: Option<Along>,
    thickness: Option<Along>,
    cut: Option<Vec<[f64; 2]>>,
}

impl Course {
    fn new(name: &str, strip: &Strip, sheet: &Sheet) -> Result<Self, String> {
        let number = |place: &Place| sheet.number(place).map_err(|e| format!("strip {name}: {e}"));
        let [a, mut b] = [number(&strip.across[0])?, number(&strip.across[1])?];
        if sheet.is_closed() && b <= a {
            b += sheet.span;
        }
        let middle = f64::midpoint(a, b);
        let mut tip = match &strip.tip {
            Some((place, length)) => [number(place)?, *length],
            None => [middle, 1.0],
        };
        if strip.tip.is_some()
            && let Some([from, to]) = &strip.tip_from
        {
            let [from, mut to] = [number(from)?, number(to)?];
            if sheet.is_closed() && to <= from {
                to += sheet.span;
            }
            tip[0] += middle - f64::midpoint(from, to);
        }
        if sheet.is_closed() {
            // Around a closed surface a line has a number for every turn. The tip lies on the near one.
            tip[0] = sheet.span.mul_add(((middle - tip[0]) / sheet.span).round(), tip[0]);
        }
        let curl_deg = strip.curl_deg.angles();
        let root = strip.root.unwrap_or(0.0);
        let bend_from = strip.bend_from.unwrap_or(0.0);
        let mut numbers = [a, b, tip[0], tip[1], root, strip.lift_m, bend_from]
            .into_iter()
            .chain(curl_deg.iter().copied());
        if numbers.any(|x| !x.is_finite()) || curl_deg.is_empty() {
            return Err(format!(
                "strip {name}: every number must be finite, and `curl_deg` needs one"
            ));
        }
        if a >= b {
            let [from, to] = &strip.across;
            return Err(format!(
                "strip {name}: `across` runs from a lower to a higher line, not {a} to {b}: write [{to}, {from}]. The \
                 lines run {}",
                sheet.lines.join(", ")
            ));
        }
        if sheet.is_closed() && b - a > sheet.span {
            return Err(format!(
                "strip {name}: `across` {a} to {b} goes more than once round the surface, which has {} lines",
                sheet.span
            ));
        }
        if !sheet.is_closed() && (b <= 0.0 || a >= sheet.span) {
            return Err(format!(
                "strip {name}: `across` {a} to {b} lies beside the surface, whose lines run from 0 ({}) to {} ({})",
                sheet.lines[0],
                sheet.span,
                sheet.lines[sheet.lines.len() - 1]
            ));
        }
        if tip[1] <= root.max(0.0) {
            return Err(format!(
                "strip {name}: its tip at length {} must lie below its root at {root}",
                tip[1]
            ));
        }
        for (key, share) in [("bend_from", strip.bend_from), ("taper_from", strip.taper_from)] {
            if share.is_some_and(|share| !(0.0..1.0).contains(&share)) {
                return Err(format!(
                    "strip {name}: `{key}` is a share of its length from 0 to below 1"
                ));
            }
        }
        if strip.tip_width.is_some_and(|share| !(0.0..=1.0).contains(&share)) {
            return Err(format!("strip {name}: `tip_width` is a share of its width from 0 to 1"));
        }
        for (key, along) in [("width", &strip.width), ("thickness", &strip.thickness)] {
            along.as_ref().map_or(Ok(()), |along| {
                along.check(key).map_err(|e| format!("strip {name}: {e}"))
            })?;
        }
        Ok(Self {
            name: name.to_owned(),
            across: [a, b],
            tip,
            root: strip.root,
            lift_m: strip.lift_m,
            curl_deg,
            bend_from: strip.bend_from,
            taper_from: strip.taper_from,
            tip_width: strip.tip_width,
            width: strip.width.clone(),
            thickness: strip.thickness.clone(),
            cut: strip.cut.clone(),
        })
    }

    const fn middle(&self) -> f64 {
        f64::midpoint(self.across[0], self.across[1])
    }

    /// The place at `share` of the length, in lines across and in lengths along.
    fn place(&self, share: f64) -> [f64; 2] {
        let sideways = below(share, self.bend_from.unwrap_or(0.0)).powi(2);
        let root = self.root.unwrap_or(0.0).max(0.0);
        [
            (self.tip[0] - self.middle()).mul_add(sideways, self.middle()),
            (self.tip[1] - root).mul_add(share, root),
        ]
    }

    /// The turn away from the surface at `share` of the length, in radians. It starts gently, rests at every angle on the
    /// way and is still turning at the tip.
    fn curl(&self, share: f64) -> f64 {
        #[allow(clippy::cast_precision_loss)]
        let count = self.curl_deg.len() as f64;
        let at = below(share, self.bend_from.unwrap_or(CURL_FROM)) * count;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let k = (at as usize).min(self.curl_deg.len() - 1);
        #[allow(clippy::cast_precision_loss)]
        let t = at - k as f64;
        let from = if k == 0 { 0.0 } else { self.curl_deg[k - 1] };
        let eased = if k + 1 == self.curl_deg.len() {
            t * t
        } else {
            loft::step(0.0, 1.0, t)
        };
        (self.curl_deg[k] - from).mul_add(eased, from).to_radians()
    }
}

/// How far `share` lies on the way from `from` to 1.
fn below(share: f64, from: f64) -> f64 {
    ((share - from) / (1.0 - from)).max(0.0)
}

/// Which edge of a strip rises, as the sign of its twist: the one away from the middle of the surface. On a closed surface
/// all strips lean the same way. A strip on the middle line or beside all others does not lean.
fn lean(sheet: &Sheet, strips: &[Course], number: usize) -> f64 {
    let [from, to] = strips[number].across;
    let overlaps = strips
        .iter()
        .enumerate()
        .filter(|(i, _)| *i != number)
        .any(|(_, other)| {
            let turns: &[f64] = if sheet.is_closed() { &[-1.0, 0.0, 1.0] } else { &[0.0] };
            turns.iter().any(|turn| {
                let [start, end] = other.across.map(|x| turn.mul_add(sheet.span, x));
                to.min(end) - from.max(start) > 1e-6
            })
        });
    let off_middle = from + to - sheet.span;
    if !overlaps || (off_middle.abs() < 1e-6 && !sheet.is_closed()) {
        0.0
    } else if sheet.is_closed() {
        sheet.outer
    } else {
        sheet.outer * off_middle.signum()
    }
}

/// A strip on [`FINE`] points.
struct Fine {
    points: Vec<DVec3>,
    normals: Vec<DVec3>,
    widths: Vec<f64>,
    thicknesses: Vec<f64>,
    leans: Vec<f64>,
    /// Turn away from the surface, in radians.
    curls: Vec<f64>,
    /// Where the surface below turns over or its lines cross.
    turned: Option<f64>,
}

fn trace(sheet: &Sheet, strip: &Course, layer: &Layer, lean: f64) -> Fine {
    let [a, b] = strip.across;
    let tip = strip.tip;
    let root = strip.root.unwrap_or(0.0).max(0.0);
    let half = 0.5 * (b - a);
    #[allow(clippy::cast_precision_loss)]
    let shares: Vec<f64> = (0..FINE).map(|i| i as f64 / (FINE - 1) as f64).collect();
    let places: Vec<[f64; 2]> = shares.iter().map(|&share| strip.place(share)).collect();
    let rise: Vec<f64> = places.iter().map(|at| loft::step(0.0, RISE, at[1])).collect();
    let mut normals: Vec<DVec3> = places.iter().map(|at| sheet.normal(at[0], at[1])).collect();
    let on_surface: Vec<DVec3> = places.iter().map(|at| sheet.at(at[0], at[1])).collect();
    let rights: Vec<DVec3> = places
        .iter()
        .map(|at| sheet.at(at[0] + half, at[1]) - sheet.at(at[0] - half, at[1]))
        .collect();
    let tangents: Vec<DVec3> = (0..FINE)
        .map(|i| (on_surface[(i + 1).min(FINE - 1)] - on_surface[i.saturating_sub(1)]).normalize_or_zero())
        .collect();
    let widths: Vec<f64> = rights
        .iter()
        .zip(&tangents)
        .zip(&shares)
        .map(|((right, t), &share)| {
            let own = strip.width.as_ref().map_or(1.0, |width| width.at(share));
            (*right - *t * right.dot(*t)).length() * layer.width_overlap * own
        })
        .collect();
    let thickness = strip.thickness.as_ref().or(layer.thickness.as_ref());
    let thicknesses: Vec<f64> = widths
        .iter()
        .zip(&shares)
        .map(|(&width, &share)| match thickness {
            None => natural_thickness(width) * fullness(share),
            Some(Along::One(of_width)) => of_width * width * fullness(share),
            Some(along) => along.at(share) * width,
        })
        .collect();
    let widest = widths.iter().copied().fold(0.0, f64::max);

    // Around a bent tube the outer side drifts away from a normal that is carried along without twist. Where the surface
    // turns over, that happens within a short stretch.
    let turned = (1..FINE)
        .filter(|&i| widths[i] > PINCH * widest)
        .find(|&i| {
            let start = i.saturating_sub(TURN);
            let carried = (start..i).fold(normals[start], |normal, k| {
                DQuat::from_rotation_arc(tangents[k], tangents[k + 1]) * normal
            });
            normals[i].dot(carried) < 0.0
        })
        .map(|i| shares[i]);

    // A strip that starts on the surface comes out from under its neighbors, which hides its square end.
    let depth = |i: usize| {
        if root > 0.0 {
            thicknesses[i] * (1.0 - loft::step(root, root + RISE, strip.place(shares[i])[1]))
        } else {
            0.0
        }
    };
    let lifted: Vec<DVec3> = (0..FINE)
        .map(|i| on_surface[i] + normals[i] * (layer.lift_m + strip.lift_m).mul_add(rise[i], -depth(i)))
        .collect();
    let curls: Vec<f64> = shares.iter().map(|&share| strip.curl(share)).collect();
    let mut points = vec![lifted[0]];
    for i in 1..FINE {
        let step = lifted[i] - lifted[i - 1];
        let (sin, cos) = curls[i].sin_cos();
        let normal = normals[i];
        points.push(points[i - 1] + step * cos + normal * (step.length() * sin));
        normals[i] = normal * cos - tangents[i] * sin;
    }
    let length: f64 = points.windows(2).map(|pair| pair[0].distance(pair[1])).sum();
    let past = strip
        .root
        .map_or(ROOT_TUCK_M, |given| length * (root - given) / (tip[1] - root));
    points[0] -= tangents[0] * past;
    Fine {
        points,
        normals,
        widths,
        thicknesses,
        curls,
        leans: rise.iter().map(|r| lean * layer.tilt_deg * r).collect(),
        turned,
    }
}

impl Fine {
    fn chain(&self, name: &str, named: bool, layer: &Layer) -> (CurveChain, f64) {
        let mut reached = vec![0.0; FINE];
        for i in 1..FINE {
            reached[i] = reached[i - 1] + self.points[i].distance(self.points[i - 1]);
        }
        let length = reached[FINE - 1];
        // Stations lie closer together towards the tip, and closer still where the strip curls.
        let mut crowd = vec![0.0; FINE];
        for i in 1..FINE {
            let crowded = |k: usize| 1.0 - (1.0 - (reached[k] / length).min(1.0)).powf(1.0 / TIP_CROWDING);
            crowd[i] = CURL_CROWDING.mul_add(
                (self.curls[i] - self.curls[i - 1]).abs(),
                crowded(i) - crowded(i - 1) + crowd[i - 1],
            );
        }
        let mut chain = CurveChain {
            name: named.then(|| name.to_owned()),
            ids: Some(station_ids(name, layer.steps)),
            untapered: true,
            outside: true,
            ..CurveChain::default()
        };
        for k in 0..layer.steps {
            #[allow(clippy::cast_precision_loss)]
            let even = k as f64 / (layer.steps - 1) as f64;
            let at = crowd[FINE - 1] * even;
            let i = crowd.partition_point(|&s| s < at).clamp(1, FINE - 1);
            let t = ((at - crowd[i - 1]) / (crowd[i] - crowd[i - 1])).clamp(0.0, 1.0);
            let mix = |values: &[f64]| (values[i] - values[i - 1]).mul_add(t, values[i - 1]);
            chain.points.push(self.points[i - 1].lerp(self.points[i], t));
            chain.normals.push(self.normals[i - 1].lerp(self.normals[i], t));
            chain.widths.push(to_f32(mix(&self.widths)));
            chain.thicknesses.push(to_f32(mix(&self.thicknesses)));
            chain.twists.push(to_f32(mix(&self.leans)));
        }
        (chain, length)
    }

    /// The narrowest place between two much wider ones.
    fn pinch(&self) -> Option<usize> {
        let widest = |range: &[f64]| range.iter().copied().fold(0.0, f64::max);
        (1..FINE - 1)
            .filter(|&i| self.widths[i] < PINCH * widest(&self.widths[..i]).min(widest(&self.widths[i + 1..])))
            .min_by(|&i, &j| self.widths[i].total_cmp(&self.widths[j]))
    }

    fn warnings(&self, name: &str) -> Vec<String> {
        #[allow(clippy::cast_precision_loss)]
        let share = |i: usize| i as f64 / (FINE - 1) as f64;
        let widest = self.widths.iter().copied().fold(0.0, f64::max);
        let mut out = Vec::new();
        if widest < NARROW_M {
            out.push(format!("strip {name} is at most {:.2} mm wide", widest * 1e3));
        } else if let Some(i) = self.pinch() {
            out.push(format!(
                "strip {name} pinches to {:.2} mm at {:.2} of its length; the surface's lines run together there",
                self.widths[i] * 1e3,
                share(i)
            ));
        }
        if let Some(at) = self.turned {
            out.push(format!(
                "strip {name} turns over at {at:.2} of its length; the surface folds or its lines cross there"
            ));
        }
        out
    }
}

/// IDs that depend on the strip's name alone, so that later edits of one strip survive changes to the others.
fn station_ids(name: &str, steps: usize) -> Vec<u64> {
    let words: Vec<u64> = name
        .as_bytes()
        .chunks(8)
        .map(|chunk| chunk.iter().fold(0, |word, &byte| (word << 8) | u64::from(byte)))
        .collect();
    let strip = element_id(&words);
    (0..steps as u64).map(|k| element_id(&[strip, k])).collect()
}

/// Which strips to cut: named ones, or a number of equal ones side by side.
pub enum Cut<'a> {
    Named(&'a BTreeMap<String, Strip>),
    Equal(usize),
}

pub fn cut(
    surface: &Mesh,
    root_point: Option<[f64; 3]>,
    wearer: Wearer<'_>,
    cut: &Cut<'_>,
    layer: &Layer,
) -> Result<(Vec<CurveChain>, StripsReport), String> {
    let mut sheet = Sheet::new(surface, root_point, wearer)?;
    let mut courses = match *cut {
        Cut::Named(strips) => strips
            .iter()
            .map(|(name, strip)| Course::new(name, strip, &sheet))
            .collect::<Result<Vec<_>, _>>()?,
        Cut::Equal(count) => {
            #[allow(clippy::cast_precision_loss)]
            let edge = |k: usize| sheet.span * k as f64 / count as f64;
            (0..count)
                .map(|k| Course {
                    name: k.to_string(),
                    across: [edge(k), edge(k + 1)],
                    tip: [f64::midpoint(edge(k), edge(k + 1)), 1.0],
                    root: None,
                    lift_m: 0.0,
                    curl_deg: vec![0.0],
                    bend_from: None,
                    taper_from: None,
                    tip_width: None,
                    width: None,
                    thickness: None,
                    cut: None,
                })
                .collect()
        }
    };
    if courses.is_empty() {
        return Err("give at least one strip".into());
    }
    // Side by side as they lie on the surface, which is how a canopy sews them.
    let place = |course: &Course| {
        if sheet.is_closed() {
            course.middle().rem_euclid(sheet.span)
        } else {
            course.middle()
        }
    };
    courses.sort_by(|a, b| place(a).total_cmp(&place(b)).then_with(|| a.name.cmp(&b.name)));
    let mut report = StripsReport {
        warnings: std::mem::take(&mut sheet.warnings),
        lines: sheet.lines.clone(),
        ..StripsReport::default()
    };
    let named = matches!(cut, Cut::Named(_));
    let mut chains = Vec::with_capacity(courses.len());
    for (k, strip) in courses.iter().enumerate() {
        let fine = trace(&sheet, strip, layer, lean(&sheet, &courses, k));
        report.warnings.extend(fine.warnings(&strip.name));
        let (mut chain, length_m) = fine.chain(&strip.name, named, layer);
        (chain.taper_from, chain.tip_width) = (strip.taper_from, strip.tip_width);
        // Widths that run on to the tip say themselves what is left there.
        if let Some(Along::Evenly(widths)) = &strip.width {
            chain.untapered = false;
            chain.tip_width = chain
                .tip_width
                .or_else(|| widths.last().filter(|&&last| last > 0.0).map(|_| 1.0));
        }
        chain.cut.clone_from(&strip.cut);
        let width_m = fine.widths.iter().copied().fold(0.0, f64::max);
        report
            .strips
            .insert(strip.name.clone(), StripSize { length_m, width_m });
        chains.push(chain);
    }
    let mut outer = sheet.facing;
    if let Some(body) = wearer.body {
        let skin = SignedSurface::from_region(body, None)?.surface;
        let heights: Vec<f64> = chains
            .iter()
            .flat_map(|chain| &chain.points)
            .filter_map(|&point| skin.signed_clearance(point).map(|(height, _, _)| height))
            .collect();
        #[allow(clippy::cast_precision_loss)]
        let count = heights.len() as f64;
        outer.from_body_m = (count > 0.0).then(|| heights.iter().sum::<f64>() / count);
    }
    report.outer = Some(outer);
    Ok((chains, report))
}
