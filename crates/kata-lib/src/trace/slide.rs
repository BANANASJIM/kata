//! Sliding a line sideways to the groove or ridge beside it.
use glam::{DMat3, DVec3};

use super::{
    Follow,
    ground::{Ground, Section},
    line::{Ends, Place, arc, direction, nearest},
};
use crate::subd::{Row, solve};

/// Places tried across the line at each station, on each side.
const PLACES: usize = 20;
const LEAST_STATIONS: usize = 8;
const MOST_STATIONS: usize = 400;
/// Pull towards the picked line, relative to the strongest turn. It decides only between equal places.
const HOMING: f64 = 0.1;
/// A groove or ridge that turns less than this part of the line's median has faded out.
const FADED: f64 = 0.25;
/// Turn, in degrees, below which a cross section counts as straight.
const STRAIGHT_DEG: f64 = 2.;
/// Weight of a straight way from station to station, beside a sharp turn with 1. The less the turn stands out, the more
/// stations around it decide.
const STIFF: f64 = 8.;
/// Weight of the line as it was where there is no turn to go by.
const KEPT: f64 = 0.02;
/// Least weight of a turn that stands out so little that the stations around it decide.
const GENTLE: f64 = 1e-3;
/// Move, in windows, from which a border passed on the way matters.
const SKIPPED: f64 = 0.25;

/// What a cross section has within reach.
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Found {
    Turn,
    Nothing,
    /// No turn, on a surface that ends within reach.
    Border,
}

/// What to slide a line to, and how far from where it was drawn.
pub(super) struct Search {
    pub(super) follow: Follow,
    pub(super) window: f64,
    pub(super) reach: f64,
    pub(super) home: Vec<DVec3>,
}

impl Search {
    fn near(&self, point: DVec3) -> bool {
        self.home
            .iter()
            .any(|h| h.distance_squared(point) <= self.reach * self.reach)
    }
}

/// One place at each station, by its strength there and how little the path swerves.
fn path(strength: &[Vec<Option<f64>>], step: f64, spacing: f64) -> Vec<usize> {
    let count = strength[0].len();
    let cost = |row: &[Option<f64>], k: usize| {
        let home = (k as f64 / (count - 1) as f64).mul_add(2., -1.);
        HOMING.mul_add(home * home, 1. - row[k].unwrap_or(0.))
    };
    let mut total: Vec<_> = (0..count).map(|k| cost(&strength[0], k)).collect();
    let mut back = Vec::new();
    for row in &strength[1..] {
        let best: Vec<_> = (0..count)
            .map(|k| {
                (0..count)
                    .map(|j| {
                        let swerve = k.abs_diff(j) as f64 * step / spacing;
                        (swerve.mul_add(swerve, total[j]), j)
                    })
                    .min_by(|a, b| a.0.total_cmp(&b.0))
                    .expect("places")
            })
            .collect();
        total = best.iter().enumerate().map(|(k, b)| b.0 + cost(row, k)).collect();
        back.push(best.into_iter().map(|b| b.1).collect::<Vec<_>>());
    }
    let mut at = (0..count)
        .min_by(|&a, &b| total[a].total_cmp(&total[b]))
        .expect("places");
    let mut path = vec![at];
    for row in back.iter().rev() {
        at = row[at];
        path.push(at);
    }
    path.reverse();
    path
}

/// Where a cross section turns most.
#[derive(Clone, Copy)]
struct Peak {
    turn: f64,
    offset: f64,
    /// How much less it turns a little to the side, from 0 where it turns alike to 1.
    sharp: f64,
}

/// The turn each station moves to, or none where the groove or ridge has faded out. `side` is how many places away to
/// see how sharp a turn is.
fn peaks(turns: &[Vec<Option<f64>>], step: f64, spacing: f64, side: usize) -> Vec<Option<Peak>> {
    let strength: Vec<Vec<_>> = turns
        .iter()
        .map(|row| {
            let most = row.iter().flatten().copied().fold(STRAIGHT_DEG, f64::max);
            row.iter().map(|t| t.map(|t| t.max(0.) / most)).collect()
        })
        .collect();
    let half = (turns[0].len() / 2) as f64;
    // A place counts only where the turn is less on both sides. Otherwise the strongest one lies out of reach.
    let peaks: Vec<_> = path(&strength, step, spacing)
        .into_iter()
        .zip(turns)
        .map(|(mut top, row)| {
            let value = |i: usize| row.get(i).copied().flatten();
            while let Some(up) = [top.wrapping_sub(1), top + 1]
                .into_iter()
                .find(|&i| value(i) > value(top))
            {
                top = up;
            }
            let (a, b, c) = (value(top.wrapping_sub(1))?, value(top)?, value(top + 1)?);
            let curve = 2f64.mul_add(-b, a + c);
            let beside: Vec<_> = [top.wrapping_sub(side), top + side]
                .into_iter()
                .filter_map(value)
                .collect();
            let less = beside.iter().sum::<f64>() / beside.len().max(1) as f64;
            (curve < 0.).then(|| Peak {
                turn: b,
                offset: (top as f64 - half + (a - c) / (2. * curve)) * step,
                sharp: (1. - less / b).clamp(0., 1.),
            })
        })
        .collect();
    let mut sizes: Vec<_> = peaks.iter().flatten().map(|p| p.turn).collect();
    sizes.sort_by(f64::total_cmp);
    let least = sizes.get(sizes.len() / 2).map_or(0., |m| m * FADED).max(STRAIGHT_DEG);
    peaks.into_iter().map(|p| p.filter(|p| p.turn >= least)).collect()
}

/// Where a station wants to be: across the line, on the surface, as much as its weight says, and otherwise in any case.
struct Target {
    point: DVec3,
    weight: f64,
    across: DVec3,
}

impl Target {
    fn metric(&self) -> DMat3 {
        let [x, y, z] = self.across.to_array().map(|v| self.across * v);
        DMat3::IDENTITY - DMat3::from_cols(x, y, z) * (1. - self.weight)
    }
}

/// The stations moved to a line as straight as their targets allow.
fn settle(targets: &[Target], ends: Ends) -> Result<Vec<DVec3>, String> {
    let count = targets.len();
    let mut free = vec![DMat3::IDENTITY; count];
    let mut rows: Vec<(Row, DMat3)> = targets
        .iter()
        .enumerate()
        .map(|(k, target)| (vec![(k, 1.)], target.metric()))
        .collect();
    let bend = DMat3::IDENTITY * STIFF;
    let inner = if ends.closed { 0..count } else { 1..count - 1 };
    rows.extend(inner.map(|k| {
        (
            vec![((k + count - 1) % count, 1.), (k, -2.), ((k + 1) % count, 1.)],
            bend,
        )
    }));
    for (end, k, next) in [(0, 0, 1), (1, count - 1, count - 2)] {
        if ends.mirrored[end] {
            // Its other neighbour is the mirror image of this one, and it stays between them.
            free[k] = DMat3::from_diagonal(DVec3::new(0., 1., 1.));
            rows.push((
                vec![(next, 2.), (k, -2.)],
                DMat3::from_diagonal(DVec3::new(0., STIFF, STIFF)),
            ));
        }
    }
    let terms: Vec<_> = rows
        .iter()
        .enumerate()
        .map(|(i, (row, metric))| solve::Term {
            row,
            metric: *metric,
            goal: targets.get(i).map_or(DVec3::ZERO, |t| t.point),
        })
        .collect();
    let start: Vec<_> = targets.iter().map(|t| t.point).collect();
    let moves = solve::step(&terms, &free, &start)?;
    Ok(start.iter().zip(moves).map(|(&p, d)| p + d).collect())
}

impl Ground {
    /// Slide the line sideways to the groove or ridge, looking up to `range` away. Returns stations along it, and what
    /// each of them found.
    pub(super) fn slide(
        &self,
        line: &[Place],
        ends: Ends,
        search: &Search,
        range: f64,
    ) -> Result<(Vec<Place>, Vec<Found>), String> {
        let (s, length) = arc(line, ends);
        let window = search.window;
        let wanted = ((2. * length / window).ceil() as usize).clamp(LEAST_STATIONS, MOST_STATIONS);
        let spacing = length / (wanted - usize::from(!ends.closed)) as f64;
        let mut picks: Vec<_> = (0..wanted)
            .map(|k| s.partition_point(|&v| v < k as f64 * spacing).min(s.len() - 1))
            .collect();
        picks.dedup();
        let step = range / PLACES as f64;
        let span = (window / length * line.len() as f64).round() as usize;
        let sections: Vec<_> = picks
            .iter()
            .map(|&i| self.section(line[i], direction(line, i, ends, span), 2f64.mul_add(window, range)))
            .collect();
        let turn = |cut: &Section, k: usize| {
            let offset = (k as f64 - PLACES as f64) * step;
            let turn = cut.turn(offset, window)?;
            search
                .near(cut.point(offset)?)
                .then_some(if search.follow == Follow::Ridge { turn } else { -turn })
        };
        let turns: Vec<Vec<_>> = sections
            .iter()
            .map(|cut| (0..=2 * PLACES).map(|k| turn(cut, k)).collect())
            .collect();
        let side = (window / 2. / step).round() as usize;
        let found = peaks(&turns, step, spacing, side);
        let targets: Vec<_> = found
            .iter()
            .zip(&sections)
            .zip(&picks)
            .map(|((peak, cut), &i)| {
                let at = peak.and_then(|p| Some((cut.point(p.offset)?, p.offset, p.sharp.max(GENTLE))));
                let (point, offset, weight) = at.unwrap_or((line[i].point, 0., KEPT));
                Target {
                    point,
                    weight,
                    across: cut.across(offset, step),
                }
            })
            .collect();
        let places = settle(&targets, ends)?
            .into_iter()
            .zip(&picks)
            .map(|(p, &i)| {
                let end = [i == 0, i + 1 == line.len()];
                if (0..2).any(|k| end[k] && ends.mirrored[k]) {
                    return self.lay_on_plane(p, line[i].normal);
                }
                self.lay(p, Some(line[i].normal))
            })
            .collect();
        let found = found.iter().zip(&sections).map(|(peak, cut)| match peak {
            Some(_) => Found::Turn,
            None if cut.spans(range + window) => Found::Nothing,
            None => Found::Border,
        });
        Ok((places, found.collect()))
    }

    /// Whether an open border lies nearer to the picked line at `i` than the line it slid to.
    pub(super) fn skipped(&self, line: &[Place], i: usize, ends: Ends, slid: &[Place], window: f64) -> bool {
        let moved = slid[nearest(slid, line[i].point)].point.distance(line[i].point);
        moved > SKIPPED * window && !self.section(line[i], direction(line, i, ends, 1), moved).spans(moved)
    }

    pub(super) fn across(&self, line: &[Place], i: usize, ends: Ends, window: f64) -> Option<f64> {
        self.section(line[i], direction(line, i, ends, 1), 2. * window)
            .turn(0., window)
    }
}
