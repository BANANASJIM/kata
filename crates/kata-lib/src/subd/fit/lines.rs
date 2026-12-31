//! Named curves the fitted surface should pass through, each with the line on the start that goes there.
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};

use super::{Cage, EVEN_PULL, Edge, float, outer, regularize::Fans};
use crate::project::Projector;
use crate::subd::{
    Row, Surface, apply, blend,
    curve::{ArcTable, Curve, Path, project_segment},
    double,
};
use crate::topology::edge_key;

/// How far a surface may stay from a curve where nobody says, as a part of the cage edges there. Curves measured on a
/// reference disagree a little where they cross, and a coarse part of a cage that follows each to a hair shows it as dents.
pub(super) const TOLERANCE: f64 = 0.1;
/// Part of a curve's extent below which nothing on it matters.
const FINE: f64 = 1e-3;
/// Part of its tolerance that a place is brought within once it is pulled harder.
const WITHIN: f64 = 0.8;
/// Most times harder that one place is pulled, and the pull that any place may get however loose its tolerance. Without
/// an end curves that contradict each other would tear the surface.
const FIRMEST: f64 = 100.;
pub(super) const HARDEST: f64 = 1e3;
/// Part of a curve that a place may slide in all.
const SLIDE: f64 = 0.4;
/// Rounds of closest points between two curves. Each takes the pair nearer to where the curves meet.
const MEET: usize = 20;
const NORMAL_TOLERANCE_DEG: f64 = 5.;
/// Sine of the smallest angle between a normal and its curve that still says which way the surface turns.
const ALONG: f64 = 1e-6;
/// Places to try as the start of a loop on a closed curve, and again around the best of them.
const STARTS: u32 = 256;
/// Part of a face within which a place counts as on its edge.
const EDGE: f64 = 1e-3;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    curve: Curve,
    /// The line on the start as a chain of cage vertices.
    #[serde(default)]
    pub(super) chain: Option<Vec<usize>>,
    /// The line on the start as a curve that lies on it.
    #[serde(default)]
    drawn: Option<Curve>,
    #[serde(default)]
    pub(super) fold: bool,
    /// The cage point of the chain that goes to a control.
    #[serde(default)]
    at: BTreeMap<String, usize>,
    #[serde(default)]
    normals: BTreeMap<String, [f64; 3]>,
    tolerance_m: Option<f64>,
    normal_tolerance_deg: Option<f64>,
}

impl Spec {
    pub(super) const fn on(chain: Vec<usize>, curve: Curve, tolerance_m: f64) -> Self {
        Self {
            curve,
            chain: Some(chain),
            drawn: None,
            fold: false,
            at: BTreeMap::new(),
            normals: BTreeMap::new(),
            tolerance_m: Some(tolerance_m),
            normal_tolerance_deg: None,
        }
    }
}

/// Where a curve sits on the start.
pub(super) enum Start<'a> {
    /// Controls of the cage.
    Chain(Vec<usize>),
    Drawn(Path<'a>, ArcTable),
    /// Nobody says.
    Nearest,
}

pub(super) struct Line<'a> {
    pub(super) name: &'a str,
    spec: &'a Spec,
    pub(super) start: Start<'a>,
    path: Path<'a>,
    arc: ArcTable,
    /// Dense points on the curve, one for each entry of `arc.t`.
    points: Vec<DVec3>,
    /// Closed, as only the curve says: an open one may end where it starts, as a line round two lips.
    looped: bool,
    /// Given normals with their distance along the curve, counted in controls.
    normals: Vec<(f64, DVec3)>,
    /// Diagonal of the box around its controls.
    pub(super) extent: f64,
    /// Places in the chain whose station the curve names.
    pins: Vec<(usize, f64)>,
    normal_tolerance: f64,
}

/// A place on the surface that a curve holds.
pub(super) struct Site {
    pub(super) line: usize,
    pub(super) row: Row,
    /// Chords that lie in the tangent plane here to second order. Their weights make the squares of the components along
    /// a normal add up to the squared sine of the tilt, at the lengths they had where the curve was bound. Current
    /// lengths would reward the solve for shrinking them.
    pub(super) tangents: Vec<(Row, f64)>,
    /// Cage faces owning this sample: the hit parent face for drawn/nearest curves, or the incident cage faces of the
    /// chain edge(s) for chain curves.
    pub(super) faces: Vec<usize>,
    /// On the border of the cage, which is as near to the curve as the surface gets.
    pub(super) border: bool,
    /// For an endpoint of an open chain, the cage control it sits on.
    pub(super) end_control: Option<usize>,
    /// Station of the curve that belongs here, as a part of its length. On a loop it may leave 0..1 and wraps around.
    pub(super) home: f64,
    hold: Hold,
    /// How far the surface may stay from the curve here.
    pub(super) tolerance: f64,
    /// How far the place was from the line that looked for it.
    pub(super) off: f64,
    /// How strongly the curve pulls here at first.
    pub(super) pull: f64,
    /// Length on the start that this site stands for, in cage edges.
    pub(super) weight: f64,
}

/// How a site keeps to its curve.
#[derive(Clone, Copy, PartialEq)]
enum Hold {
    /// The surface may slide under the curve.
    Under,
    /// The place may slide along the curve but not leave it.
    Along,
    /// An end of the curve.
    End,
}

/// What a curve wants at a site.
pub(super) struct Aim {
    pub(super) point: DVec3,
    /// Way along the curve back to the spacing of the start.
    pub(super) back: DVec3,
    /// Directions of the distance to `point`: onto the curve, and along it where the place may slide.
    pub(super) onto: DMat3,
    pub(super) along: DMat3,
    pub(super) normal: Option<DVec3>,
    pub(super) station: f64,
    /// It ran off along the curve, as where curves contradict each other, and keeps to the spacing of the start since.
    pub(super) strayed: bool,
    /// How many times harder than at first the site is pulled.
    pub(super) firm: f64,
    /// Outside its tolerance, and pulled harder in the next step.
    pub(super) short: bool,
}

/// A place on a curve, with the normal wanted there.
#[derive(Clone, Copy)]
pub(super) struct Mark {
    pub(super) point: DVec3,
    pub(super) normal: Option<DVec3>,
    pub(super) t: f64,
}

pub(super) fn tighten(firm: &mut f64, miss: f64, pull: f64, still: bool) -> bool {
    if miss <= 1. {
        return false;
    }
    // Once the site stops sliding it only waits for this, so it goes twice as fast.
    let more = if still { (miss / WITHIN).powi(2) } else { miss / WITHIN };
    let next = (*firm * more).min(FIRMEST.max(HARDEST / pull));
    let harder = next > *firm;
    *firm = next;
    harder
}

/// Controls along a chain that can serve as a curve's start, in the supplied order.
pub(super) fn checked_chain(
    cage: &Cage,
    vertices: &[usize],
    has_edge: impl Fn(&Edge) -> bool,
) -> Result<Vec<usize>, String> {
    if vertices.len() < 2 {
        return Err("its start needs at least two cage points".into());
    }
    let chain = cage.controls(vertices)?;
    let mut seen = BTreeSet::new();
    for (k, e) in chain.windows(2).enumerate() {
        let edge = edge_key(e[0], e[1]);
        let [a, b] = [e[0], e[1]].map(|i| cage.point_ids[i]);
        let place = format!("points {a} and {b}, {k} and {} in its list", k + 1);
        if a == b {
            return Err(format!(
                "its start has point {a} twice in a row, {k} and {} in its list",
                k + 1
            ));
        }
        if !has_edge(&edge) {
            return Err(format!("its start must follow cage edges, and none joins {place}"));
        }
        if !seen.insert(edge) {
            return Err(format!(
                "its start runs over one cage edge twice, the second time at {place}"
            ));
        }
    }
    Ok(chain)
}

impl<'a> Line<'a> {
    pub(super) fn new(name: &'a str, spec: &'a Spec, cage: &Cage) -> Result<Self, String> {
        let fail = |e: String| format!("curve {name}: {e}");
        let degrees = spec.normal_tolerance_deg.unwrap_or(NORMAL_TOLERANCE_DEG);
        if !(spec.tolerance_m.is_none_or(|m| m > 0.) && degrees > 0.) {
            return Err(fail("tolerance_m and normal_tolerance_deg must be positive".into()));
        }
        let path = spec.curve.path().map_err(fail)?;
        let controls = || spec.curve.controls.values().map(|&p| DVec3::from(p));
        let ends = [
            controls().fold(DVec3::INFINITY, DVec3::min),
            controls().fold(DVec3::NEG_INFINITY, DVec3::max),
        ];
        let extent = ends[0].distance(ends[1]);
        if extent.is_nan() || extent <= 0. {
            return Err(fail("its controls all lie in one place".into()));
        }
        let arc = path.arc(extent * FINE * 0.1).map_err(fail)?;
        let points: Vec<_> = arc.t.iter().map(|&t| path.point(t)).collect();
        let mut line = Self {
            name,
            spec,
            start: Start::Nearest,
            path,
            arc,
            looped: spec.curve.closed,
            points,
            normals: Vec::new(),
            extent,
            pins: Vec::new(),
            normal_tolerance: degrees.to_radians(),
        };
        line.normals = line.place(&spec.normals).map_err(fail)?;
        if let Some(chain) = &spec.chain {
            let chain = line.chain(chain, cage).map_err(fail)?;
            line.pins = line.pins(&chain, cage).map_err(fail)?;
            line.start = Start::Chain(chain);
        } else if let Some(drawn) = &spec.drawn {
            let path = drawn.path().map_err(|e| fail(format!("its start: {e}")))?;
            if line.looped != drawn.closed {
                return Err(fail("it and its start must both be closed, or both open".into()));
            }
            let arc = path.arc(extent * FINE * 0.1).map_err(fail)?;
            line.start = Start::Drawn(path, arc);
        }
        if line.pins.len() < spec.at.len() {
            return Err(fail(
                "at names points of its start, so give the start as a chain of cage points".into(),
            ));
        }
        Ok(line)
    }

    pub(super) fn cage_chain(&self) -> Option<Vec<usize>> {
        match &self.start {
            Start::Chain(chain) => Some(chain.clone()),
            _ => None,
        }
    }

    fn chain(&self, vertices: &[usize], cage: &Cage) -> Result<Vec<usize>, String> {
        let edges = cage.edges();
        let mut chain = checked_chain(cage, vertices, |edge| edges.contains(edge))?;
        let [first, last] = [chain[0], chain[chain.len() - 1]];
        // A loop may come with its first point repeated or not, as from topology.trace_loop.
        if self.looped && chain.len() > 2 && edges.contains(&edge_key(first, last)) {
            chain.push(first);
        }
        if self.looped != (chain[0] == chain[chain.len() - 1]) {
            return Err(if self.looped {
                "it is closed, but its start is not a closed chain of cage edges; add the missing points, or give an open curve"
            } else {
                "its start closes into a loop, but it is open; close the curve, or give the points of one stretch"
            }
            .into());
        }
        let sharp = self.spec.fold || chain.windows(2).any(|e| cage.creased(e[0], e[1]));
        if !self.normals.is_empty() && sharp {
            return Err(
                "its start follows a fold or crease, where the surface has two normals; remove the normals or the fold"
                    .into(),
            );
        }
        Ok(chain)
    }

    /// Stations for the points of the chain that the curve names, in the order of the chain.
    fn pins(&self, chain: &[usize], cage: &Cage) -> Result<Vec<(usize, f64)>, String> {
        let order = &self.spec.curve.order;
        let mut out = Vec::new();
        for (control, vertex) in &self.spec.at {
            let i = cage.controls(&[*vertex])?[0];
            let k = chain.iter().position(|&j| j == i).ok_or_else(|| {
                format!(
                    "at sends point {} to {control}, but its start does not pass it",
                    cage.point_ids[i]
                )
            })?;
            let place = order
                .iter()
                .position(|name| name == control)
                .ok_or_else(|| format!("at names unknown control {control}, available: {order:?}"))?;
            let t = place as f64 / self.path.spans() as f64;
            out.push((k, self.arc.distance(t) / self.arc.length()));
        }
        out.sort_by_key(|pin| pin.0);
        // Around a loop the stations start over once.
        let turns = out.windows(2).map(|pair| pair[1].1 - pair[0].1);
        let [rises, falls] = [1., -1.].map(|way| turns.clone().filter(|turn| turn * way > 0.).count());
        if rises.min(falls) > usize::from(self.looped) || rises + falls + 1 < out.len() {
            return Err("the points in at follow each other in another order than their controls".into());
        }
        Ok(out)
    }

    /// Order the given normals along the curve. On a closed one the first and last repeat, to blend across the seam.
    fn place(&self, given: &BTreeMap<String, [f64; 3]>) -> Result<Vec<(f64, DVec3)>, String> {
        let curve = &self.spec.curve;
        if let Some(extra) = given.keys().find(|k| !curve.controls.contains_key(*k)) {
            return Err(format!(
                "normal at unknown control {extra}, available: {:?}",
                curve.order
            ));
        }
        let spans = self.path.spans() as f64;
        let mut out = Vec::new();
        for (i, control) in curve.order.iter().enumerate() {
            if let Some(&n) = given.get(control) {
                let n = across(DVec3::from(n), self.tangent(i as f64 / spans))
                    .ok_or_else(|| format!("the normal at control {control} is zero or runs along the curve"))?;
                out.push((i as f64, n));
            }
        }
        if let (true, &[first, .., last]) = (curve.closed, &out[..]) {
            out.insert(0, (last.0 - spans, last.1));
            out.push((first.0 + spans, first.1));
        }
        Ok(out)
    }

    /// Direction of the curve, taken over a short piece around `t`: one side alone would favor it at a corner.
    fn tangent(&self, t: f64) -> DVec3 {
        let s = self.arc.distance(t) / self.arc.length();
        let step = self.extent * FINE / self.arc.length();
        let at = |f: f64| {
            self.path
                .point(self.at_fraction(if self.looped { f } else { f.clamp(0., 1.) }))
        };
        (at(s + step) - at(s - step)).normalize_or_zero()
    }

    /// Stations of the curve for places that follow each other along the start, with the spacing they have there. The
    /// direction, and for two loops the first place, are those in which the two lines are most alike.
    pub(super) fn spread(&self, places: &[DVec3]) -> Vec<f64> {
        let mut along = vec![0.];
        for pair in places.windows(2) {
            along.push(along[along.len() - 1] + pair[0].distance(pair[1]));
        }
        let length = along[along.len() - 1].max(f64::MIN_POSITIVE);
        let center = places.iter().sum::<DVec3>() / places.len() as f64;
        let lay = |shift: f64, forward: bool| -> Vec<f64> {
            let part = |s: &f64| shift + if forward { s / length } else { 1. - s / length };
            along.iter().map(part).collect()
        };
        let alike = |stations: &[f64]| -> f64 {
            let pairs = places.iter().zip(stations);
            pairs.map(|(&p, &f)| (p - center).dot(self.station(f))).sum()
        };
        let best = |shifts: &mut dyn Iterator<Item = f64>, ways: &[bool]| {
            shifts
                .flat_map(|shift| ways.iter().map(move |&way| (shift, way)))
                .map(|(shift, way)| (alike(&lay(shift, way)), shift, way))
                .max_by(|a, b| a.0.total_cmp(&b.0))
                .expect("at least two layouts")
        };
        let turn = 1. / f64::from(STARTS);
        let rises = self.pins.windows(2).filter(|pair| pair[1].1 > pair[0].1).count();
        let ways: &[bool] = if self.pins.len() < 2 + usize::from(self.looped) {
            &[true, false]
        } else {
            &[2 * rises >= self.pins.len() - 1]
        };
        let (_, mut shift, way) = if self.looped {
            best(&mut (0..STARTS).map(|k| f64::from(k) * turn), ways)
        } else {
            best(&mut std::iter::once(0.), ways)
        };
        if self.looped {
            let near = shift;
            (_, shift, _) = best(
                &mut (0..=2 * STARTS).map(|k| f64::from(k).mul_add(turn, -1.).mul_add(turn, near)),
                &[way],
            );
        }
        lay(shift, way)
    }

    /// How to move the `stations` of the points of the chain so that points come to the ones they are said to have, and
    /// the others follow evenly. `meets` holds places in the chain with their stations. One that would turn the order of
    /// the points around is left out.
    pub(super) fn pin(&self, stations: &[f64], meets: &[(usize, f64)]) -> Smooth {
        let knot = |&(k, s): &(usize, f64)| {
            let turns = if self.looped { (stations[k] - s).round() } else { 0. };
            (stations[k], s + turns)
        };
        let mut knots: Vec<_> = self.pins.iter().map(knot).collect();
        if !self.looped {
            for end in [0., 1.] {
                if knots.iter().all(|knot| (knot.0 - end).abs() > f64::EPSILON) {
                    knots.push((end, end));
                }
            }
        }
        knots.sort_by(|a, b| a.0.total_cmp(&b.0));
        let turns: &[f64] = if self.looped { &[-1., 0., 1.] } else { &[0.] };
        for (u, v) in meets.iter().map(knot) {
            let after = |other: &(f64, f64), turn: f64| (v - other.1 - turn) * (u - other.0 - turn) > 0.;
            if knots.iter().all(|other| turns.iter().all(|&turn| after(other, turn))) {
                knots.insert(knots.partition_point(|other| other.0 < u), (u, v));
            }
        }
        Smooth::new(knots, self.looped)
    }

    /// The nearest places of two curves around a place on this one, by their parameters.
    pub(super) fn meet(&self, other: &Self, t: f64) -> (Mark, Mark) {
        let (mut one, mut two) = (self.path.point(t), DVec3::ZERO);
        let (mut t, mut u) = (t, 0.);
        for _ in 0..MEET {
            (two, u) = other.closest(one);
            (one, t) = self.closest(two);
        }
        let mark = |point, t| Mark { point, normal: None, t };
        (mark(one, t), mark(two, u))
    }

    /// Two rows drawn to the same line are meant to touch, even if drawn in opposite directions.
    pub(super) fn coincides(&self, other: &Self) -> bool {
        let near = FINE * self.extent;
        let same = |(a, b): (&DVec3, &DVec3)| a.distance(*b) <= near;
        self.points.len() == other.points.len()
            && (self.points.iter().zip(&other.points).all(same)
                || self.points.iter().zip(other.points.iter().rev()).all(same))
    }

    /// Places all along the curve.
    pub(super) fn marks(&self) -> impl Iterator<Item = Mark> {
        let marks = self.points.iter().zip(&self.arc.t);
        marks.map(|(&point, &t)| Mark { point, normal: None, t })
    }

    pub(super) const fn looped(&self) -> bool {
        self.looped
    }

    /// Parameter at a station, and the other way.
    pub(super) fn parameter(&self, station: f64) -> f64 {
        self.at_fraction(station)
    }

    pub(super) fn fraction(&self, t: f64) -> f64 {
        self.arc.distance(t) / self.arc.length()
    }

    /// The point at a part of the length, wrapping around.
    pub(super) fn station(&self, f: f64) -> DVec3 {
        self.path.point(self.at_fraction(f))
    }

    /// Parameter at a fraction of the length, wrapping around.
    fn at_fraction(&self, f: f64) -> f64 {
        let f = if (0. ..=1.).contains(&f) { f } else { f.rem_euclid(1.) };
        self.arc
            .parameter(f * self.arc.length())
            .expect("a fraction of the length")
    }

    /// Blend between the controls that have a normal. The outermost ones hold for half a control further.
    fn normal(&self, t: f64) -> Option<DVec3> {
        let s = t * self.path.spans() as f64;
        let next = self.normals.partition_point(|k| k.0 <= s);
        let n = match (next.checked_sub(1).map(|i| self.normals[i]), self.normals.get(next)) {
            (Some(a), Some(b)) => a.1.lerp(b.1, (s - a.0) / (b.0 - a.0)),
            (Some(k), None) if s - k.0 <= 0.5 => k.1,
            (None, Some(k)) if k.0 - s <= 0.5 => k.1,
            _ => return None,
        };
        across(n, self.tangent(t))
    }

    /// What the solve pulls a site to with the cage at `x`. `last` is what it was pulled to before, and `slack` the
    /// weight of directions in which the surface may slide under a curve. `before` is the home and the station of the
    /// site before this one, which it may not pass. A `still` site keeps its place, and only how hard it pulls changes.
    pub(super) fn aim(
        &self,
        site: &Site,
        x: &[DVec3],
        last: Option<Aim>,
        slack: f64,
        before: Option<[f64; 2]>,
        still: bool,
    ) -> Aim {
        let p = apply(&site.row, x);
        let away = |aim: &Aim| {
            let gap = p - aim.point;
            gap.dot(aim.onto * gap).sqrt() / site.tolerance
        };
        let (mut aim, first) = match last {
            Some(last) if still => (last, false),
            last => {
                let first = last.is_none();
                (self.find(site, x, p, last, slack, before), first)
            }
        };
        // The first answer is not near anything yet.
        let miss = if first { 0. } else { away(&aim) };
        aim.short = tighten(&mut aim.firm, miss, site.pull, still);
        aim
    }

    fn find(&self, site: &Site, x: &[DVec3], p: DVec3, last: Option<Aim>, slack: f64, before: Option<[f64; 2]>) -> Aim {
        let mut station = last.as_ref().map_or(site.home, |aim| aim.station);
        let mut strayed = last.as_ref().is_some_and(|aim| aim.strayed);
        if site.hold == Hold::Along && last.is_some() && !strayed {
            let t = self.at_fraction(station);
            let step = (p - self.path.point(t)).dot(self.tangent(t)) / self.arc.length();
            station += step;
            strayed = (station - site.home).abs() > SLIDE;
            if let Some([home, other]) = before {
                station = if home <= site.home {
                    station.max(other)
                } else {
                    station.min(other)
                };
            }
        }
        if strayed {
            station = site.home;
        } else if !self.looped {
            station = station.clamp(0., 1.);
        }
        let t = self.at_fraction(station);
        let (point, tangent, normal) = (self.path.point(t), self.tangent(t), self.normal(t));
        let slides = site.hold == Hold::Along && !strayed;
        let onto = match site.hold {
            Hold::Under => {
                let n = normal.unwrap_or_else(|| site.normal(x));
                DMat3::IDENTITY * slack + outer(n) * (1. - slack)
            }
            Hold::Along if slides => DMat3::IDENTITY - outer(tangent),
            Hold::Along | Hold::End => DMat3::IDENTITY,
        };
        Aim {
            point,
            back: tangent * ((site.home - station) * self.arc.length()),
            onto,
            along: if slides { outer(tangent) } else { DMat3::ZERO },
            normal,
            station,
            strayed,
            firm: last.map_or(1., |aim| aim.firm),
            short: false,
        }
    }

    /// Hold explicit pins at their stations while the other sites settle towards the closest curve points.
    pub(super) fn anchor(&self, site: &Site, p: DVec3) -> Mark {
        if site.hold == Hold::End {
            let t = self.at_fraction(site.home);
            Mark {
                point: self.path.point(t),
                t,
                normal: self.normal(t),
            }
        } else {
            self.compare(site, p)
        }
    }

    /// The point of the curve that a report compares `p` with, and the wanted normal and parameter there. The line on
    /// the surface may lie anywhere along the curve. Past a border it ends, but the curve goes on.
    pub(super) fn compare(&self, site: &Site, p: DVec3) -> Mark {
        let (point, t) = if site.hold == Hold::Under && site.border {
            let t = self.at_fraction(site.home);
            (self.path.point(t), t)
        } else {
            self.closest(p)
        };
        Mark {
            point,
            normal: self.normal(t),
            t,
        }
    }

    pub(super) fn closest(&self, p: DVec3) -> (DVec3, f64) {
        let nearest = self.beside(p).min_by(|a, b| a.0.total_cmp(&b.0));
        nearest.map(|(_, q, t)| (q, t)).expect("a curve has pieces")
    }

    /// The nearest place to `p` on each dense piece of the curve, in order: how far, where, and its parameter.
    fn beside(&self, p: DVec3) -> impl Iterator<Item = (f64, DVec3, f64)> {
        self.points.windows(2).zip(self.arc.t.windows(2)).map(move |(pair, t)| {
            let edge = pair[1] - pair[0];
            let along = project_segment(p - pair[0], edge);
            let f = along.length() / edge.length().max(f64::MIN_POSITIVE);
            let q = pair[0] + along;
            (q.distance(p), q, (t[1] - t[0]).mul_add(f, t[0]))
        })
    }

    /// The station at which this curve meets another one, given the `stations` of both that the start suggests. They may
    /// meet more than once, and a curve may come back to where it has been, as one that runs in between two rims that
    /// touch and out again. Where they come as near to each other at several places, but for `apart`, the start says
    /// which is meant.
    pub(super) fn crossing(&self, other: &Self, stations: [f64; 2], apart: f64) -> f64 {
        let away = |s: f64| {
            let d = (s - stations[0]).abs();
            if self.looped { (d - d.round()).abs() } else { d }
        };
        let (two, one) = other.meet(self, other.parameter(stations[1]));
        let seen = [(one, two), self.meet(other, self.parameter(stations[0]))];
        let mut near = Vec::new();
        for (own, theirs) in seen {
            let pieces: Vec<_> = self.beside(own.point).collect();
            for time in pieces.chunk_by(|a, b| (a.0 > apart) == (b.0 > apart)) {
                let &(d, _, t) = time.iter().min_by(|a, b| a.0.total_cmp(&b.0)).expect("not empty");
                if d <= apart {
                    near.push((own.point.distance(theirs.point), self.fraction(t)));
                }
            }
        }
        // A place counts as another one, and a gap as wider, by more than the curves may be off.
        let nearer = |best: (f64, f64), k: (f64, f64)| {
            let same = k.0 <= best.0 + apart;
            if k.0 + apart < best.0 || same && away(k.1) + apart / self.length() < away(best.1) {
                k
            } else {
                best
            }
        };
        near.into_iter().reduce(nearer).expect("a curve passes its own point").1
    }

    /// The control nearest to a parameter.
    pub(super) fn control(&self, t: f64) -> &str {
        let order = &self.spec.curve.order;
        let away = |i: usize| (i as f64 / self.path.spans() as f64 - t).abs();
        let nearest = (0..=self.path.spans()).min_by(|&a, &b| away(a).total_cmp(&away(b)));
        &order[nearest.expect("a curve has spans") % order.len()]
    }

    /// The controls that were given, with their stations. Those of a line through points have more between them, which are
    /// called by a fraction.
    pub(super) fn given(&self) -> Vec<(&str, f64)> {
        let whole = |name: &str| name.parse::<f64>().is_err() || name.parse::<usize>().is_ok();
        let spans = self.path.spans() as f64;
        let stations = self.spec.curve.order.iter().enumerate();
        let stations = stations.map(|(i, name)| (name.as_str(), self.fraction(i as f64 / spans)));
        stations.filter(|k| whole(k.0)).collect()
    }

    /// Sites for a chain of cage edges, at its `samples` on the refined surface.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn along(
        &self,
        line: usize,
        chain: &[usize],
        samples: &[usize],
        grid: &super::Grid,
        edge_faces: &BTreeMap<super::Edge, Vec<usize>>,
        x: &[DVec3],
        pins: &Smooth,
    ) -> Vec<Site> {
        let surface = &grid.surface;
        let n_edges = chain.len() - 1;
        let stride = (samples.len() - 1) / n_edges;
        let mut tangents = BTreeMap::<usize, Vec<Row>>::new();
        if !self.normals.is_empty() {
            let on: BTreeSet<_> = samples.iter().collect();
            for face in &surface.faces {
                for (k, i) in face.iter().enumerate().filter(|(_, i)| on.contains(i)) {
                    let [a, b] = [face[(k + 1) % 4], face[(k + 3) % 4]].map(|j| &surface.rows[j]);
                    tangents.entry(*i).or_default().push(blend([(1., b), (-1., a)]));
                }
            }
        }
        let sample_faces = |idx: usize| -> Vec<usize> {
            if !idx.is_multiple_of(stride) {
                let e = idx / stride;
                return edge_faces
                    .get(&edge_key(chain[e], chain[e + 1]))
                    .cloned()
                    .unwrap_or_default();
            }
            let v = idx / stride;
            let mut adj = Vec::with_capacity(2);
            if v > 0 {
                adj.push(v - 1);
            } else if self.looped {
                adj.push(n_edges - 1);
            }
            if v < n_edges {
                adj.push(v);
            } else if self.looped {
                adj.push(0);
            }
            let mut faces = Vec::new();
            for e in adj {
                if let Some(inc) = edge_faces.get(&edge_key(chain[e], chain[e + 1])) {
                    faces.extend_from_slice(inc);
                }
            }
            faces.sort_unstable();
            faces.dedup();
            faces
        };
        let places = samples.iter().enumerate().map(|(idx, &sample)| Place {
            row: surface.rows[sample].clone(),
            tangents: weigh(tangents.remove(&sample).unwrap_or_default(), x),
            faces: sample_faces(idx),
            border: false,
            off: 0.,
        });
        let on: Vec<_> = samples.iter().map(|&k| apply(&grid.source_rows()[k], x)).collect();
        let homes: Vec<_> = self.spread(&on).into_iter().map(|u| pins.at(u)).collect();
        let mut sites = self.sites(line, places.collect(), &homes, 1. / stride as f64, Hold::Along);
        if !self.looped {
            sites[0].end_control = Some(chain[0]);
            if let Some(last) = sites.last_mut() {
                last.end_control = Some(chain[chain.len() - 1]);
            }
        }
        for &(k, _) in &self.pins {
            sites[k * stride].hold = Hold::End;
        }
        sites
    }

    /// Sites for a curve that has no chain, each at the nearest place on a surface: evenly along its start, or under
    /// the curve itself where it has none.
    /// `rest` is the start brought to the size of the curves.
    pub(super) fn upon(
        &self,
        line: usize,
        edge_m: f64,
        level: u32,
        view: &View,
        rest: &[DVec3],
    ) -> Result<Vec<Site>, String> {
        let (path, arc) = if let Start::Drawn(path, arc) = &self.start {
            (path, arc)
        } else {
            (&self.path, &self.arc)
        };
        let length = arc.length();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (length / edge_m * f64::from(1_u32 << level)).ceil().max(2.) as usize;
        let points = (0..=steps)
            .map(|k| Ok(path.point(arc.parameter((length * k as f64 / steps as f64).min(length))?)))
            .collect::<Result<Vec<_>, String>>()?;
        let places: Vec<_> = points.into_iter().map(|p| view.place(p)).collect();
        let (homes, hold) = if matches!(self.start, Start::Drawn(..)) {
            let along: Vec<_> = places.iter().map(|place| apply(&place.row, rest)).collect();
            (self.spread(&along), Hold::Along)
        } else {
            ((0..=steps).map(|k| k as f64 / steps as f64).collect(), Hold::Under)
        };
        Ok(self.sites(line, places, &homes, length / edge_m / steps as f64, hold))
    }

    fn sites(&self, line: usize, places: Vec<Place>, homes: &[f64], weight: f64, hold: Hold) -> Vec<Site> {
        let last = homes.len() - 1;
        places
            .into_iter()
            .zip(homes)
            .enumerate()
            .map(|(k, (place, &home))| {
                let end = k == 0 || k == last;
                Site {
                    line,
                    row: place.row,
                    tangents: place.tangents,
                    faces: place.faces,
                    border: place.border,
                    end_control: None,
                    off: place.off,
                    tolerance: f64::INFINITY,
                    pull: 0.,
                    home,
                    hold: if end && hold == Hold::Along && !self.looped {
                        Hold::End
                    } else {
                        hold
                    },
                    weight: if end { weight / 2. } else { weight },
                }
            })
            .collect()
    }

    /// Pull that turns the surface to a normal, with cage edges of this length.
    pub(super) fn tilt_pull(&self, edge_m: f64) -> f64 {
        (EVEN_PULL * edge_m / self.normal_tolerance).powi(2)
    }

    /// The tolerance that the curve itself gives.
    pub(super) const fn given_m(&self) -> Option<f64> {
        self.spec.tolerance_m
    }

    pub(super) const fn normal_tolerance_deg(&self) -> f64 {
        self.normal_tolerance.to_degrees()
    }

    pub(super) fn length(&self) -> f64 {
        self.arc.length()
    }
}

struct Place {
    row: Row,
    tangents: Vec<(Row, f64)>,
    faces: Vec<usize>,
    border: bool,
    off: f64,
}

/// A surface at given controls, to look up places on it.
pub(super) struct View<'a> {
    surface: &'a Surface,
    x: &'a [DVec3],
    projector: Projector,
    fans: Fans,
}

impl<'a> View<'a> {
    pub(super) fn new(surface: &'a Surface, x: &'a [DVec3]) -> Result<Self, String> {
        Self::from_positions(surface, x, surface.positions(x))
    }

    pub(super) fn from_positions(surface: &'a Surface, x: &'a [DVec3], positions: Vec<DVec3>) -> Result<Self, String> {
        let points: Vec<_> = positions.into_iter().map(float).collect();
        Ok(Self {
            surface,
            x,
            projector: Projector::from_triangles(&points, surface.triangles()?, None)?,
            fans: Fans::new(&surface.faces, surface.rows.len()),
        })
    }

    /// Normal of the surface at the place nearest to `p`.
    pub(super) fn normal(&self, p: DVec3) -> DVec3 {
        self.projector
            .oriented(float(p))
            .1
            .map_or(DVec3::ZERO, glam::Vec3::as_dvec3)
    }

    pub(super) fn closest(&self, p: DVec3) -> DVec3 {
        double(self.projector.closest(float(p)).point)
    }

    fn place(&self, p: DVec3) -> Place {
        let hit = self.projector.closest(float(p));
        let off = double(hit.point).distance(p);
        let hit = hit.anchor;
        let [_, q, r] = hit.barycentric.map(f64::from);
        let (u, v) = if hit.face.is_multiple_of(2) {
            (q + r, r)
        } else {
            (q, q + r)
        };
        let quad = hit.face as usize / 2;
        let face = &self.surface.faces[quad];
        let parent_face = self.surface.parents[quad];
        let weights = [(1. - u) * (1. - v), u * (1. - v), u * v, (1. - u) * v];
        let rows = &self.surface.rows;
        // Central differences at the corners, blended. The slope of one quad would jump at its edges and favor a side.
        let along = |neighbors: [(usize, f64); 4]| {
            let mut parts = Vec::new();
            for ((&i, w), (j, sign)) in face.iter().zip(weights).zip(neighbors) {
                let j = face[j];
                match self.fans.opposite(i, j) {
                    Some(k) => parts.extend([(w * sign, &rows[j]), (-w * sign, &rows[k])]),
                    None => parts.extend([(2. * w * sign, &rows[j]), (-2. * w * sign, &rows[i])]),
                }
            }
            blend(parts)
        };
        let border = (0..4).any(|k| {
            weights[(k + 2) % 4] + weights[(k + 3) % 4] < EDGE && self.fans.border(face[k], face[(k + 1) % 4])
        });
        Place {
            row: blend(weights.into_iter().zip(face.iter().map(|&i| &rows[i]))),
            tangents: weigh(
                vec![
                    along([(1, 1.), (0, -1.), (3, -1.), (2, 1.)]),
                    along([(3, 1.), (2, 1.), (1, -1.), (0, -1.)]),
                ],
                self.x,
            ),
            faces: vec![parent_face],
            border,
            off,
        }
    }
}

impl Site {
    /// Leave the surface free here, whatever the curve says.
    pub(super) const fn release(&mut self) {
        self.tolerance = f64::INFINITY;
        self.pull = 0.;
    }

    /// Whether the curve has a say here.
    pub(super) const fn counts(&self) -> bool {
        self.tolerance.is_finite()
    }

    pub(super) fn anchor_weight(&self) -> f64 {
        if self.hold == Hold::End {
            // A pinned sample represents a whole control regardless of the subdivision level.
            self.weight.max(1.)
        } else {
            self.weight
        }
    }

    /// Whether the place may run along its curve.
    pub(super) fn runs(&self) -> bool {
        self.hold != Hold::Under
    }

    /// Unit normal of the surface where two tangents describe it.
    pub(super) fn normal(&self, x: &[DVec3]) -> DVec3 {
        let [(u, _), (v, _)] = &self.tangents[..] else {
            return DVec3::ZERO;
        };
        apply(u, x).cross(apply(v, x)).normalize_or_zero()
    }

    /// Angle in degrees between the surface normal here and `n`, whichever side `n` points to.
    pub(super) fn tilt(&self, x: &[DVec3], n: DVec3) -> f64 {
        self.tangents
            .iter()
            .map(|(row, w)| w * apply(row, x).dot(n).powi(2))
            .sum::<f64>()
            .sqrt()
            .min(1.)
            .asin()
            .to_degrees()
    }
}

/// A rising curve through given knots, without waves between them.
pub(super) struct Smooth {
    knots: Vec<(f64, f64)>,
    slopes: Vec<f64>,
    looped: bool,
}

impl Smooth {
    /// Slopes after Fritsch and Butland, which keep it rising. On a loop the knots repeat, one length further on.
    fn new(mut knots: Vec<(f64, f64)>, looped: bool) -> Self {
        if looped {
            knots = knots.into_iter().map(|(u, v)| (u - u.floor(), v - u.floor())).collect();
            knots.sort_by(|a, b| a.0.total_cmp(&b.0));
            let turned = |turn: f64| move |&(u, v): &(f64, f64)| (u + turn, v + turn);
            let next: Vec<_> = knots.iter().map(turned(1.)).collect();
            let before: Vec<_> = knots.iter().map(turned(-1.)).collect();
            knots = [before, knots, next].concat();
        }
        let steps: Vec<_> = knots.windows(2).map(|k| (k[1].0 - k[0].0, k[1].1 - k[0].1)).collect();
        let slope = |k: usize| steps[k].1 / steps[k].0;
        let slopes = (0..knots.len())
            .map(|k| match (k.checked_sub(1), steps.get(k)) {
                (Some(j), Some(_)) => {
                    let (a, b) = (steps[j].0, steps[k].0);
                    let (one, two) = (b + b + a, a + a + b);
                    (one + two) / (one / slope(j) + two / slope(k))
                }
                (None, _) => slope(0),
                (Some(j), None) => slope(j),
            })
            .collect();
        Self { knots, slopes, looped }
    }

    pub(super) fn at(&self, u: f64) -> f64 {
        if self.knots.is_empty() {
            return u;
        }
        let turns = if self.looped { u.floor() } else { 0. };
        let u = u - turns;
        let k = self
            .knots
            .partition_point(|knot| knot.0 <= u)
            .clamp(1, self.knots.len() - 1);
        let ((a, p), (b, q)) = (self.knots[k - 1], self.knots[k]);
        let (h, f) = (b - a, (u - a) / (b - a));
        let bend = |f: f64, slope: f64| f * (1. - f).powi(2) * h * slope;
        let rise = f * f * 2.0_f64.mul_add(-f, 3.);
        (q - p).mul_add(rise, p) + bend(f, self.slopes[k - 1]) - bend(1. - f, self.slopes[k]) + turns
    }
}

fn weigh(chords: Vec<Row>, x: &[DVec3]) -> Vec<(Row, f64)> {
    let share = 2. / chords.len() as f64;
    chords
        .into_iter()
        .map(|row| {
            let length = apply(&row, x).length_squared();
            (row, if length > 0. { share / length } else { 0. })
        })
        .collect()
}

/// The part of a normal that is perpendicular to the curve. The curve itself already sets the rest.
fn across(n: DVec3, tangent: DVec3) -> Option<DVec3> {
    let n = n.try_normalize()?;
    let Some(tangent) = tangent.try_normalize() else {
        return Some(n);
    };
    let side = n - tangent * n.dot(tangent);
    (side.length() > ALONG).then(|| side.normalize())
}
