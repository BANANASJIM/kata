//! Where the lid edges go in each state, from lines drawn corner to corner.
use std::collections::BTreeMap;

use glam::{DVec2, DVec3, FloatExt};
use serde::{Deserialize, Deserializer, Serialize, de::Error as _};
use serde_json::Value;

use super::{frame::Eye, opening::SIDES, rim};
use crate::{Error, input};

/// A lid line from the inner to the outer corner: `[x, y]` or `[x, y, z]` per point.
type Line = Vec<Vec<f64>>;

/// One line where both lids meet, or a line of its own for each lid that moves.
#[derive(Clone, Debug, Serialize)]
#[serde(untagged)]
pub enum Lid {
    Both(Line),
    Each(Each),
}

impl<'de> Deserialize<'de> for Lid {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = Value::deserialize(deserializer)?;
        let read = if value.is_object() {
            serde_json::from_value(value).map(Self::Each)
        } else {
            serde_json::from_value(value).map(Self::Both)
        };
        read.map_err(|e| {
            D::Error::custom(format!(
                "give one line of points from the inner to the outer corner, such as [[0.02, 0.08], [0.05, 0.08]], or \
                 {{\"upper\": line, \"lower\": line}} ({e})"
            ))
        })
    }
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Each {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub upper: Option<Line>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lower: Option<Line>,
}

/// States by name. `None` leaves a default state out.
pub type Lids = BTreeMap<String, Option<Lid>>;

/// A name without the end that keeps it to one eye, and that eye.
#[must_use]
pub fn parted(name: &str) -> (&str, Option<&'static str>) {
    SIDES
        .iter()
        .find_map(|&(side, _)| Some((name.strip_suffix(side)?.strip_suffix('.')?, Some(side))))
        .unwrap_or((name, None))
}

/// Lines given now over the ones a face already has. One for both eyes takes the place of one for each.
pub fn over(known: &mut Lids, given: &Lids) {
    known.retain(|name, _| !given.contains_key(parted(name).0));
    known.extend(given.iter().map(|(name, lid)| (name.clone(), lid.clone())));
}

/// Every point of every line moved by `to`.
pub fn moved(lids: &mut Lids, to: impl Fn(DVec3) -> DVec3) {
    for lid in lids.values_mut().flatten() {
        let lines = match lid {
            Lid::Both(line) => vec![line],
            Lid::Each(each) => each.upper.iter_mut().chain(each.lower.iter_mut()).collect(),
        };
        for p in lines.into_iter().flatten() {
            let q = to(DVec3::new(p[0], p[1], p.get(2).copied().unwrap_or_default()));
            for (value, moved) in p.iter_mut().zip(q.to_array()) {
                *value = moved;
            }
        }
    }
}

/// Where a state takes the rim, upper lid first. `None` for a lid that stays.
pub type Ends = [Option<Vec<DVec3>>; 2];

/// What one eye does in one state.
pub struct State {
    pub lid: Lid,
    /// Drawn in metres by the caller. A default line is in shares of the opening: across it, then up from the lower lid.
    drawn: bool,
    /// The line belongs to the left eye and this is the right one.
    mirrored: bool,
}

impl State {
    /// A non-blink state whose depth the tool chooses, so it may lift the lids clear of the eye.
    #[must_use]
    pub fn raises(&self, name: &str) -> bool {
        let moves = match &self.lid {
            Lid::Both(_) => true,
            Lid::Each(each) => each.upper.is_some() || each.lower.is_some(),
        };
        moves && ![BLINK, HALF].contains(&name) && !self.fixed(name)
    }

    /// The caller drew the depth too, so the line stays where it is whatever shows through the lids.
    #[must_use]
    pub fn fixed(&self, name: &str) -> bool {
        let deep = |line: &Line| line.iter().any(|p| p.len() == 3);
        self.drawn
            && ![BLINK, HALF].contains(&name)
            && match &self.lid {
                Lid::Both(line) => deep(line),
                Lid::Each(each) => [&each.upper, &each.lower].into_iter().flatten().any(deep),
            }
    }
}

/// The drawn states over the default ones, for one side. `kept` are states the face already has of its own.
pub fn states(
    defaults: &BTreeMap<String, Lid>,
    drawn: &Lids,
    side: &str,
    kept: impl Fn(&str) -> bool,
) -> BTreeMap<String, State> {
    let mut found: BTreeMap<String, State> = defaults
        .iter()
        .filter(|(name, _)| !kept(name))
        .map(|(name, lid)| {
            let lid = lid.clone();
            (
                name.clone(),
                State {
                    lid,
                    drawn: false,
                    mirrored: false,
                },
            )
        })
        .collect();
    let names = drawn.keys().map(|name| parted(name));
    for (name, _) in names.filter(|&(name, of)| name != REST && of.is_none_or(|of| of == side)) {
        match line(drawn, name, side) {
            Some(state) => found.insert(name.to_owned(), state),
            None => found.remove(name),
        };
    }
    found
}

/// What is drawn for one eye in a state. A line for that eye alone wins over one for both.
#[must_use]
pub fn line(drawn: &Lids, name: &str, side: &str) -> Option<State> {
    let own = drawn.get(&sided(name, side));
    let mirrored = own.is_none() && side == "R";
    own.or_else(|| drawn.get(name))?.clone().map(|lid| State {
        lid,
        drawn: true,
        mirrored,
    })
}

/// How far a place on a chain is from the inner corner to the outer one, by width. `steep` is how much height counts
/// beside it: nothing where lids meet, to keep their points over one another.
fn across(points: &[DVec3], steep: f64) -> Vec<f64> {
    let mut at = vec![0.];
    // A lid that swings out past a corner gets no further by it, or a smooth line and the points it goes through would
    // not agree.
    let mut reached = points[0].x;
    let end = if steep > 0. {
        points[points.len() - 1].x
    } else {
        f64::INFINITY
    };
    for pair in points.windows(2) {
        let on = (pair[1].x.min(end) - reached).max(0.);
        reached += on;
        at.push(at[at.len() - 1] + on + steep * (pair[1].y - pair[0].y).abs());
    }
    let whole = at[at.len() - 1];
    at.iter().map(|s| s / whole).collect()
}

/// Enough on a line for one lid that points one above the other, as at a steep corner, stay apart.
const STEEP: f64 = 0.004;

fn read(at: &[f64], values: &[DVec3], u: f64) -> DVec3 {
    let i = at.partition_point(|&a| a <= u).clamp(1, at.len() - 1);
    let span = at[i] - at[i - 1];
    let f = if span > 0. {
        ((u - at[i - 1]) / span).clamp(0., 1.)
    } else {
        0.
    };
    values[i - 1].lerp(values[i], f)
}

/// Places read off a line between two of its points.
const STEPS: usize = 24;

/// A smooth line through points as places close together, and how far along it each is, 0 to 1.
struct Smooth {
    points: Vec<DVec3>,
    at: Vec<f64>,
}

impl Smooth {
    fn through(points: &[DVec3]) -> Result<Self, Error> {
        let curve = rim::arc(points);
        let path = curve.path().map_err(input)?;
        let steps = STEPS * path.spans();
        let points: Vec<_> = (0..=steps).map(|i| path.point(i as f64 / steps as f64)).collect();
        let mut at = vec![0.];
        for pair in points.windows(2) {
            // In front view, so that a change of depth does not slide a place along the lid.
            at.push(at[at.len() - 1] + pair[0].truncate().distance(pair[1].truncate()));
        }
        let whole = at[at.len() - 1];
        for s in &mut at {
            *s /= whole;
        }
        Ok(Self { points, at })
    }

    /// How far along each of the points it was drawn through is.
    fn knots(&self) -> impl Iterator<Item = f64> {
        self.at.iter().copied().step_by(STEPS)
    }
}

struct Track {
    at: Vec<f64>,
    points: Vec<DVec3>,
    /// The caller gave the depth too.
    deep: bool,
}

/// One lid at rest, inner to outer.
struct Chain {
    at: Vec<f64>,
    points: Vec<DVec3>,
}

fn stations(points: &[DVec3]) -> Vec<f64> {
    let mut at = vec![0.];
    for edge in points.windows(2) {
        at.push(at[at.len() - 1] + edge[0].distance(edge[1]));
    }
    let length = at[at.len() - 1];
    at.into_iter().map(|s| s / length).collect()
}

fn nearest(at: &[f64], u: f64) -> usize {
    let i = at.partition_point(|&v| v < u).clamp(1, at.len() - 1);
    if u - at[i - 1] <= at[i] - u { i - 1 } else { i }
}

fn read_scalar(at: &[f64], values: &[f64], u: f64) -> f64 {
    let i = at.partition_point(|&a| a <= u).clamp(1, at.len() - 1);
    let span = at[i] - at[i - 1];
    let f = if span > 0. {
        ((u - at[i - 1]) / span).clamp(0., 1.)
    } else {
        0.
    };
    values[i - 1].lerp(values[i], f)
}

fn seal_knots(chains: [&Chain; 2]) -> ([Vec<f64>; 2], [Vec<f64>; 2], Vec<f64>) {
    let at = chains.map(|chain| stations(&chain.points));
    let mut matched = [Vec::new(), Vec::new()];
    let mut across_u = Vec::new();
    for (i, &u) in at[0].iter().enumerate() {
        let j = nearest(&at[1], u);
        if nearest(&at[0], at[1][j]) == i {
            matched[0].push(u);
            matched[1].push(at[1][j]);
            across_u.push(chains[0].at[i].midpoint(chains[1].at[j]));
        }
    }
    // Keep at least one interior knot when interior stations fail to pair mutually.
    if across_u.len() == 2 && at[0].len() > 2 && at[1].len() > 2 {
        let (i, j) = (1..at[0].len() - 1)
            .flat_map(|i| (1..at[1].len() - 1).map(move |j| (i, j)))
            .min_by(|&(i1, j1), &(i2, j2)| {
                (at[0][i1] - at[1][j1])
                    .abs()
                    .total_cmp(&(at[0][i2] - at[1][j2]).abs())
                    .then_with(|| {
                        (at[0][i1].midpoint(at[1][j1]) - 0.5)
                            .abs()
                            .total_cmp(&(at[0][i2].midpoint(at[1][j2]) - 0.5).abs())
                    })
            })
            .expect("interior stations");
        matched[0].insert(1, at[0][i]);
        matched[1].insert(1, at[1][j]);
        across_u.insert(1, chains[0].at[i].midpoint(chains[1].at[j]));
    }
    (at, matched, across_u)
}

fn seal_taper(chains: [&Chain; 2]) -> [Vec<f64>; 2] {
    let (at, matched, _) = seal_knots(chains);
    std::array::from_fn(|k| {
        let mut weights = vec![1.; matched[k].len()];
        weights[0] = 0.;
        *weights.last_mut().expect("corners") = 0.;
        at[k].iter().map(|&u| read_scalar(&matched[k], &weights, u)).collect()
    })
}

/// Only mutual stations may bend the seal. Both chains subdivide the same
/// chords, including the taper of the separation into the shared corners.
fn seal(chains: [&Chain; 2], gap: DVec3, place: impl Fn(f64) -> DVec3) -> Ends {
    let (at, matched, across_u) = seal_knots(chains);
    let knots: Vec<DVec3> = across_u.into_iter().map(place).collect();
    std::array::from_fn(|k| {
        let mut line = knots.clone();
        let last = line.len() - 1;
        for p in &mut line[1..last] {
            *p += gap * (0.5 - k as f64);
        }
        Some(at[k].iter().map(|&u| read(&matched[k], &line, u)).collect())
    })
}

impl Eye<'_> {
    fn blink_gap(&self) -> DVec3 {
        DVec3::Z * (self.d.seal_gap_m / self.o.width)
    }

    fn seal_gap(&self, name: &str) -> DVec3 {
        if name == BLINK {
            self.blink_gap()
        } else {
            // Non-blink shared-chord closures separate vertically in Y by a dimensionless gap so
            // face scaling stays invariant and rolled-in upper/lower lid margins do not shear across Z.
            DVec3::Y * super::motion::CLEAR
        }
    }

    fn chain(&self, ids: &[usize]) -> Chain {
        let points: Vec<_> = ids.iter().map(|&v| self.xyz[v]).collect();
        Chain {
            at: across(&points, 0.),
            points,
        }
    }

    /// The points of a line, and whether the caller gave their depth.
    fn read_line(&self, name: &str, line: &Line, state: &State) -> Result<(Vec<DVec3>, bool), Error> {
        let count = line.first().map_or(0, Vec::len);
        if line.len() < 2 || !(2..=3).contains(&count) || line.iter().any(|p| p.len() != count) {
            return Err(input(format!(
                "lids {name}: give at least two points from the inner to the outer corner, each [x, y] or each [x, y, z]"
            )));
        }
        let mut points: Vec<DVec3> = line
            .iter()
            .map(|p| DVec3::new(p[0], p[1], p.get(2).copied().unwrap_or_default()))
            .collect();
        if state.drawn {
            for p in &mut points {
                if state.mirrored {
                    p.x = -p.x;
                }
                *p = (*p - self.center) / self.scale;
                if !p.is_finite() || p.truncate().abs().max_element() > self.t.envelope.max_radius {
                    return Err(input(format!(
                        "lids {name}: a point is far from eye.{}. Give metres where the head is, on the left eye \
                         unless the name ends in .R",
                        self.o.side
                    )));
                }
            }
            if points[0].x >= points[points.len() - 1].x {
                return Err(input(format!(
                    "lids {name}: draw the line from the inner corner to the outer corner, on the left eye unless the \
                     name ends in .R"
                )));
            }
        }
        Ok((points, count == 3))
    }

    /// A line drawn in head space, or a default one that meets on places between the resting lids.
    fn track(&self, name: &str, line: &Line, state: &State, rest: [&Chain; 2], steep: f64) -> Result<Track, Error> {
        let (mut points, deep) = self.read_line(name, line, state)?;
        if !state.drawn && matches!(state.lid, Lid::Both(_)) {
            // The lids share their corners, so a line through such places starts and ends in them.
            for p in &mut points {
                let [top, bottom] = rest.map(|chain| read(&chain.at, &chain.points, p.x));
                *p = bottom.lerp(top, p.y);
            }
        }
        let Smooth { points, .. } = Smooth::through(&points)?;
        Ok(Track {
            at: across(&points, steep),
            points,
            deep: deep && state.drawn,
        })
    }

    fn uses_seal(name: &str, state: &State) -> bool {
        name == BLINK || (name != HALF && !state.fixed(name))
    }

    /// Where each rim vertex goes in a state, upper lid first. `None` for a lid that stays.
    pub(super) fn shut(&self, name: &str, state: &State) -> Result<Ends, Error> {
        let (upper, lower) = (self.chain(&self.o.upper), self.chain(&self.o.lower));
        let (lines, meet) = match &state.lid {
            Lid::Both(line) => ([Some(line), Some(line)], true),
            Lid::Each(each) => ([each.upper.as_ref(), each.lower.as_ref()], false),
        };
        let steep = if state.drawn && !meet { STEEP } else { 0. };
        let mut result = [None, None];
        for ((out, line), chain) in result.iter_mut().zip(lines).zip([&upper, &lower]) {
            let Some(line) = line else { continue };
            let track = self.track(name, line, state, [&upper, &lower], steep)?;
            let place = |u: f64, p: DVec3| -> DVec3 {
                let (top, bottom) = (read(&upper.at, &upper.points, u), read(&lower.at, &lower.points, u));
                let drawn = read(&track.at, &track.points, u);
                let xy = if state.drawn || meet {
                    drawn.truncate()
                } else {
                    // Up or down, eased in from the corners, which the lids share and which stay.
                    let ease = (std::f64::consts::PI * u).sin().max(0.);
                    DVec2::new(p.x, p.y.lerp(bottom.y.lerp(top.y, drawn.y), ease))
                };
                if track.deep {
                    return xy.extend(drawn.z);
                }
                // Lids that meet take one depth, between those they had, so no slit opens from the side.
                let gap = top.y - bottom.y;
                let share = if gap > f64::EPSILON {
                    ((xy.y - bottom.y) / gap).clamp(0., 1.)
                } else {
                    0.5
                };
                let (from, off) = if meet {
                    (
                        top,
                        self.standoff(bottom) + (self.standoff(top) - self.standoff(bottom)) * share,
                    )
                } else {
                    (p, self.standoff(p))
                };
                let mut q = xy.extend(self.support.depth(from, xy, off));
                if meet && name != BLINK {
                    // A morph moves straight and would cut through the ball. Only the blink has a second morph for
                    // the way there, so the others end far enough forward to clear it halfway.
                    q.z += 2. * self.support.rise(bottom, q);
                }
                q
            };
            if meet && Self::uses_seal(name, state) {
                return Ok(seal([&upper, &lower], self.seal_gap(name), |u| place(u, DVec3::ZERO)));
            }
            // An explicit 3D closure sampled at every station already supplies
            // the correspondence, including any horizontal slide of the rim.
            if meet && track.deep && line.len() == chain.points.len() {
                *out = Some(track.points.iter().step_by(STEPS).copied().collect());
                continue;
            }
            let at = across(&chain.points, steep);
            *out = Some(at.iter().zip(&chain.points).map(|(&u, &p)| place(u, p)).collect());
        }
        Ok(result)
    }
}

pub const BLINK: &str = "eye.blink";
/// The lids halfway through a blink.
pub const HALF: &str = "eye.half";

/// The lids where nothing moves them.
pub const REST: &str = "rest";
/// How far apart both resting lines may have a corner, in opening widths, and still mean the same one.
const CORNER: f64 = 0.03;
/// How closely the lines the report has come back to where the lids were, in metres.
pub(super) const CLOSE: f64 = 1e-4;

impl Eye<'_> {
    /// How far a lid edge stands in front of what it slides over.
    fn standoff(&self, p: DVec3) -> f64 {
        p.z - self.support.front(p.truncate()).unwrap_or(p.z)
    }

    /// The rim on the lines drawn for the resting lids, upper lid first.
    pub(super) fn redrawn(&self, state: &State) -> Result<[Vec<DVec3>; 2], Error> {
        let Lid::Each(each) = &state.lid else {
            return Err(input(
                "lids rest: an eye at rest is open. Give {\"upper\": line, \"lower\": line}, or the one that changes",
            ));
        };
        let mut lines = [None, None];
        for (found, line) in lines.iter_mut().zip([&each.upper, &each.lower]) {
            if let Some(line) = line {
                *found = Some(self.read_line(REST, line, state)?);
            }
        }
        if let [Some((upper, a)), Some((lower, b))] = &mut lines {
            if a != b {
                return Err(input("lids rest: give both lids as [x, y] or both as [x, y, z]"));
            }
            for (which, i, j) in [("inner", 0, 0), ("outer", upper.len() - 1, lower.len() - 1)] {
                if upper[i].distance(lower[j]) > CORNER {
                    let [p, q] = [upper[i], lower[j]].map(|p| self.told(p, 2));
                    return Err(input(format!(
                        "lids rest: the lids meet at the {which} corner, but the upper line has it at {p:?} and the \
                         lower one at {q:?}"
                    )));
                }
                let middle = upper[i].midpoint(lower[j]);
                (upper[i], lower[j]) = (middle, middle);
            }
        }
        let rest = [&self.o.upper, &self.o.lower].map(|ids| ids.iter().map(|&v| self.xyz[v]).collect::<Vec<_>>());
        let mut ends = [None, None];
        for ((end, line), points) in ends.iter_mut().zip(&lines).zip(&rest) {
            let Some((line, deep)) = line else { continue };
            let drawn = Smooth::through(line)?;
            // Points keep their share of the way, so the lids stay as even as they were.
            let place = |(&p, s): (&DVec3, f64)| {
                let q = read(&drawn.at, &drawn.points, s);
                if *deep {
                    return q;
                }
                q.truncate()
                    .extend(self.support.depth(p, q.truncate(), self.standoff(p)))
            };
            *end = Some(points.iter().zip(Smooth::through(points)?.knots()).map(place).collect());
        }
        // A lid without a line goes along with the corners.
        let moved = |end: &Option<Vec<DVec3>>, points: &Vec<DVec3>| {
            let end = end.as_ref()?;
            Some([0, points.len() - 1].map(|i| end[i] - points[i]))
        };
        let corners = moved(&ends[0], &rest[0]).or_else(|| moved(&ends[1], &rest[1]));
        let [a, b] = corners.ok_or_else(|| input("lids rest: give a line for the upper lid, the lower lid or both"))?;
        let mut whole = Vec::new();
        for (end, points) in ends.into_iter().zip(&rest) {
            whole.push(match end {
                Some(end) => end,
                None => points
                    .iter()
                    .zip(Smooth::through(points)?.knots())
                    .map(|(&p, s)| p + a.lerp(b, s))
                    .collect(),
            });
        }
        let [upper, lower]: [Vec<DVec3>; 2] = whole.try_into().expect("two lids");
        let area = |lid: &[DVec3]| {
            lid.windows(2)
                .map(|p| (p[1].x - p[0].x) * (p[1].y + p[0].y))
                .sum::<f64>()
        };
        if area(&upper) <= area(&lower) {
            return Err(input("lids rest: draw the upper lid above the lower one"));
        }
        Ok([upper, lower])
    }

    /// Where the upper lid of a rim runs below the lower one: from and to which x in the head, and how far at most.
    pub(super) fn crossing(&self, [upper, lower]: &[Vec<DVec3>; 2]) -> Option<([f64; 2], f64)> {
        let mut found: Option<([f64; 2], f64)> = None;
        for around in upper.windows(3) {
            let p = around[1];
            let under = lower
                .windows(2)
                .filter(|pair| (pair[0].x - p.x) * (pair[1].x - p.x) <= 0. && pair[0].x < pair[1].x)
                .map(|pair| pair[0].lerp(pair[1], (p.x - pair[0].x) / (pair[1].x - pair[0].x)).y - p.y)
                .fold(f64::NEG_INFINITY, f64::max)
                * self.o.width;
            if under > CLOSE {
                let [before, after] = [around[0], around[2]].map(|p| self.told(p, 1)[0]);
                let ([from, _], most) = found.unwrap_or(([before, after], under));
                found = Some(([from, after], most.max(under)));
            }
        }
        found
    }

    /// A place in head space as the report has it.
    fn told(&self, p: DVec3, count: usize) -> Vec<f64> {
        let p = self.center + self.scale * p;
        p.to_array()[..count].iter().map(|x| (x * 1e6).round() / 1e6).collect()
    }

    /// The line through as few of `candidates` as bring every vertex back to `ends`, by what `back` makes of it.
    fn few(
        &self,
        ends: &[Vec<DVec3>],
        candidates: &[Vec<DVec3>],
        count: usize,
        back: impl Fn(Line) -> Result<Vec<Vec<DVec3>>, Error>,
    ) -> Result<Line, Error> {
        // On a line for both lids, the points of either are places on it.
        let mut picks: Vec<(usize, usize)> = vec![(0, 0), (0, ends[0].len() - 1)];
        let at: Vec<_> = candidates.iter().map(|end| across(end, STEEP)).collect();
        loop {
            picks.sort_by(|&(a, i), &(b, j)| at[a][i].total_cmp(&at[b][j]).then(i.cmp(&j)));
            let line: Line = picks
                .iter()
                .map(|&(lid, i)| self.told(candidates[lid][i], count))
                .collect();
            let made = back(line.clone())?;
            let off = |lid: usize, i: usize| {
                let off = made[lid][i] - ends[lid][i];
                self.o.width
                    * if count == 3 {
                        off.length()
                    } else {
                        off.truncate().length()
                    }
            };
            let duplicate = |lid: usize, i: usize| {
                picks.iter().any(|&(a, b)| {
                    candidates[a][b].truncate().distance(candidates[lid][i].truncate()) * self.o.width <= CLOSE / 10.
                })
            };
            let worst = (0..ends.len())
                .flat_map(|lid| (0..ends[lid].len()).map(move |i| (lid, i)))
                .filter(|&(lid, i)| !picks.contains(&(lid, i)) && !duplicate(lid, i))
                .max_by(|&(a, i), &(b, j)| off(a, i).total_cmp(&off(b, j)));
            match worst {
                Some((lid, i)) if off(lid, i) > CLOSE => picks.push((lid, i)),
                _ => return Ok(line),
            }
        }
    }

    /// The lines of a state in head space, in the form they are given in.
    pub(super) fn lines(&self, name: &str, state: &State, ends: &Ends) -> Result<Lid, Error> {
        let flat = |line: &Line| !state.drawn || line.iter().all(|p| p.len() == 2);
        let again = |lid: Lid| {
            self.shut(
                name,
                &State {
                    lid,
                    drawn: true,
                    mirrored: false,
                },
            )
        };
        Ok(match (&state.lid, ends) {
            (Lid::Both(line), [Some(upper), Some(lower)]) => {
                let count = if flat(line) { 2 } else { 3 };
                let both = [upper.clone(), lower.clone()];
                let gap = self.seal_gap(name);
                let candidates = if Self::uses_seal(name, state) && gap.length_squared() > 0. {
                    let rest = [self.chain(&self.o.upper), self.chain(&self.o.lower)];
                    let tapers = seal_taper([&rest[0], &rest[1]]);
                    std::array::from_fn(|k| {
                        both[k]
                            .iter()
                            .zip(&tapers[k])
                            .map(|(&p, &taper)| p - gap * ((0.5 - k as f64) * taper))
                            .collect()
                    })
                } else {
                    both.clone()
                };
                Lid::Both(self.few(&both, &candidates, count, |line| {
                    Ok(again(Lid::Both(line))?.into_iter().flatten().collect())
                })?)
            }
            (Lid::Both(_), _) => unreachable!("both lids meet on one line"),
            (Lid::Each(each), [upper, lower]) => {
                let one = |end: &Option<Vec<DVec3>>, given: &Option<Line>, wrap: fn(Line) -> Each| {
                    let Some(end) = end else { return Ok(None) };
                    let count = if given.as_ref().is_none_or(flat) { 2 } else { 3 };
                    let back = |line| Ok(again(Lid::Each(wrap(line)))?.into_iter().flatten().collect());
                    self.few(std::slice::from_ref(end), std::slice::from_ref(end), count, back)
                        .map(Some)
                };
                Lid::Each(Each {
                    upper: one(upper, &each.upper, |line| Each {
                        upper: Some(line),
                        lower: None,
                    })?,
                    lower: one(lower, &each.lower, |line| Each {
                        upper: None,
                        lower: Some(line),
                    })?,
                })
            }
        })
    }

    /// The resting lids in the form `lids` takes them in.
    pub(super) fn resting(&self) -> Result<Lid, Error> {
        let mut told = Each::default();
        for (ids, upper) in [(&self.o.upper, true), (&self.o.lower, false)] {
            let end: Vec<_> = ids.iter().map(|&v| self.xyz[v]).collect();
            let wrap = |line| {
                let (upper, lower) = if upper { (Some(line), None) } else { (None, Some(line)) };
                Lid::Each(Each { upper, lower })
            };
            let back = |line| {
                let lid = wrap(line);
                let state = State {
                    lid,
                    drawn: true,
                    mirrored: false,
                };
                let [a, b] = self.redrawn(&state)?;
                Ok(vec![if upper { a } else { b }])
            };
            let slice = std::slice::from_ref(&end);
            let line = self.few(slice, slice, 2, back)?;
            if upper {
                told.upper = Some(line);
            } else {
                told.lower = Some(line);
            }
        }
        Ok(Lid::Each(told))
    }

    /// Whether the lines told for the left eye put the lids of this one where they are.
    pub(super) fn mirrors(&self, name: &str, lid: &Lid, ends: &Ends) -> bool {
        let deep = match lid {
            Lid::Both(line) => line.iter().any(|p| p.len() == 3),
            Lid::Each(each) => [&each.upper, &each.lower]
                .into_iter()
                .flatten()
                .any(|line| line.iter().any(|p| p.len() == 3)),
        };
        let state = State {
            lid: lid.clone(),
            drawn: true,
            mirrored: self.o.side == "R",
        };
        let again = if name == REST {
            self.redrawn(&state).map(|lids| lids.map(Some))
        } else {
            self.shut(name, &state)
        };
        again.is_ok_and(|again| {
            again.iter().zip(ends).all(|pair| match pair {
                (Some(a), Some(b)) => a.iter().zip(b).all(|(p, q)| {
                    let delta = if deep {
                        p.distance(*q)
                    } else {
                        p.truncate().distance(q.truncate())
                    };
                    delta * self.o.width < 4. * CLOSE
                }),
                (None, None) => true,
                _ => false,
            })
        })
    }
}

/// The end of a morph name on one side.
#[must_use]
pub fn sided(name: &str, side: &str) -> String {
    format!("{name}.{side}")
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn one_eye_wins_over_both_and_none_drops_a_default() {
        let line = |y: f64| Lid::Both(vec![vec![0., y], vec![1., y]]);
        let defaults = BTreeMap::from([("eye.blink".to_owned(), line(0.3)), ("eye.sad".to_owned(), line(0.9))]);
        let drawn: Lids = BTreeMap::from([
            ("eye.blink".into(), Some(line(1.))),
            ("eye.blink.R".into(), Some(line(2.))),
            ("eye.sad".into(), None),
        ]);
        let y = |side: &str| {
            let found = states(&defaults, &drawn, side, |_| false);
            assert!(!found.contains_key("eye.sad"));
            let Lid::Both(line) = &found["eye.blink"].lid else {
                unreachable!()
            };
            (line[0][1], found["eye.blink"].mirrored)
        };
        assert_eq!(y("L"), (1., false));
        assert_eq!(y("R"), (2., false));
    }

    #[test]
    fn a_line_for_both_eyes_takes_the_place_of_older_ones_for_each() {
        let line = |y: f64| Some(Lid::Both(vec![vec![0., y], vec![1., y]]));
        let mut known: Lids = BTreeMap::from([
            ("eye.blink".into(), line(1.)),
            ("eye.blink.R".into(), line(2.)),
            ("eye.smile.R".into(), line(3.)),
        ]);
        over(&mut known, &BTreeMap::from([("eye.smile.L".into(), line(4.))]));
        assert_eq!(known.len(), 4, "one eye leaves the other");
        over(&mut known, &BTreeMap::from([("eye.blink".into(), line(5.))]));
        let y = |side: &str| match super::line(&known, "eye.blink", side).expect("a line").lid {
            Lid::Both(line) => line[0][1],
            Lid::Each(_) => unreachable!(),
        };
        assert_eq!((y("L"), y("R")), (5., 5.));
        assert!(known.contains_key("eye.smile.R"));
    }

    #[test]
    fn a_state_of_the_face_itself_stays() {
        let defaults = BTreeMap::from([("eye.sad".to_owned(), Lid::Both(vec![vec![0., 0.], vec![1., 0.]]))]);
        assert!(states(&defaults, &Lids::new(), "L", |name| name == "eye.sad").is_empty());
    }

    #[test]
    fn unmatched_stations_subdivide_both_sides_of_a_curved_seal() {
        let chain = |at: Vec<f64>| Chain {
            points: at.iter().map(|&u| DVec3::X * u).collect(),
            at,
        };
        let a = chain(vec![0., 0.25, 0.375, 0.5, 0.75, 1.]);
        let b = chain(vec![0., 0.25, 0.5, 0.625, 0.75, 0.875, 1.]);
        let gap = DVec3::Y * 0.001;
        let [top, bottom] = seal([&a, &b], gap, |u| DVec3::new(u, u * u, u * u * u)).map(Option::unwrap);
        assert!(top[2].abs_diff_eq(bottom[1].midpoint(bottom[2]) + gap, f64::EPSILON));
        assert!(bottom[3].abs_diff_eq(top[3].midpoint(top[4]) - gap, f64::EPSILON));
        assert!(bottom[5].abs_diff_eq(top[4].midpoint(top[5]) - gap / 2., f64::EPSILON));
    }

    #[test]
    fn skewed_three_point_chains_keep_curve_and_gap() {
        let chain = |at: Vec<f64>| Chain {
            points: at.iter().map(|&u| DVec3::X * u).collect(),
            at,
        };
        let a = chain(vec![0., 0.2, 1.]);
        let b = chain(vec![0., 0.8, 1.]);
        let gap = DVec3::Y * 0.001;
        let curve = |u: f64| DVec3::new(u, 0.2 * (4. * u * (1. - u)), 0.);
        let [top, bottom] = seal([&a, &b], gap, curve).map(Option::unwrap);
        assert!(top[1].abs_diff_eq(curve(0.5) + gap / 2., f64::EPSILON));
        assert!(bottom[1].abs_diff_eq(curve(0.5) - gap / 2., f64::EPSILON));
    }

    #[test]
    fn reading_a_chain_passes_its_points_and_a_steep_stretch() {
        let points = [DVec2::ZERO, DVec2::new(0., 1.), DVec2::new(2., 1.)].map(|p| p.extend(0.));
        let at = across(&points, 0.);
        assert_eq!(at, [0., 0., 1.]);
        assert_eq!(read(&at, &points, 0.5), DVec3::new(1., 1., 0.));
        assert_eq!(read(&at, &points, 1.), points[2]);
    }

    #[test]
    fn raises_covers_shallow_both_and_each_states_only() {
        let line2 = || vec![vec![0., 0.], vec![1., 0.]];
        let line3 = || vec![vec![0., 0., 0.], vec![1., 0., 0.]];
        let make = |lid, drawn| State {
            lid,
            drawn,
            mirrored: false,
        };
        assert!(make(Lid::Both(line2()), false).raises("eye.smile"));
        assert!(
            make(
                Lid::Each(Each {
                    upper: Some(line2()),
                    lower: Some(line2())
                }),
                false
            )
            .raises("eye.wide")
        );
        assert!(
            make(
                Lid::Each(Each {
                    upper: Some(line2()),
                    lower: None
                }),
                true
            )
            .raises("eye.wide")
        );
        assert!(
            !make(
                Lid::Each(Each {
                    upper: Some(line3()),
                    lower: None
                }),
                true
            )
            .raises("eye.wide")
        );
        assert!(
            !make(
                Lid::Each(Each {
                    upper: None,
                    lower: None
                }),
                true
            )
            .raises("eye.wide")
        );
        assert!(!make(Lid::Both(line2()), false).raises(BLINK));
        assert!(!make(Lid::Both(line2()), false).raises(HALF));
    }
}
