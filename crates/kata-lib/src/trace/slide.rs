//! Sliding a line sideways to the groove or ridge beside it.
use glam::DVec3;

use super::{
    Follow,
    ground::{Ground, Section},
    line::{Ends, Place, arc, direction},
};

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
const SMOOTHING: usize = 8;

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

/// Each station with its sideways move, or none where the groove or ridge has faded out.
fn offsets(turns: &[Vec<Option<f64>>], step: f64, spacing: f64) -> Vec<Option<f64>> {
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
            (curve < 0.).then(|| (b, (top as f64 - half + (a - c) / (2. * curve)) * step))
        })
        .collect();
    let mut sizes: Vec<_> = peaks.iter().flatten().map(|p| p.0).collect();
    sizes.sort_by(f64::total_cmp);
    let least = sizes.get(sizes.len() / 2).map_or(0., |m| m * FADED).max(STRAIGHT_DEG);
    peaks
        .into_iter()
        .map(|p| p.filter(|p| p.0 >= least).map(|p| p.1))
        .collect()
}

/// Fill gaps from their two sides, then smooth.
fn even(offsets: &[Option<f64>], closed: bool) -> Vec<f64> {
    let known: Vec<_> = offsets
        .iter()
        .enumerate()
        .filter_map(|(i, o)| o.map(|o| (i, o)))
        .collect();
    if known.is_empty() {
        return vec![0.; offsets.len()];
    }
    let mut row: Vec<_> = (0..offsets.len())
        .map(|i| {
            let after = known.partition_point(|&(k, _)| k < i);
            match (after.checked_sub(1).map(|k| known[k]), known.get(after)) {
                (Some((a, x)), Some(&(b, y))) => (y - x).mul_add((i - a) as f64 / (b - a) as f64, x),
                (Some((_, x)), None) | (None, Some(&(_, x))) => x,
                (None, None) => 0.,
            }
        })
        .collect();
    let last = row.len() - 1;
    for _ in 0..SMOOTHING {
        let count = row.len();
        row = (0..count)
            .map(|i| {
                // The ends of an open line stay.
                if !closed && (i == 0 || i == last) {
                    return row[i];
                }
                row[i].mul_add(0.5, (row[(i + count - 1) % count] + row[(i + 1) % count]) / 4.)
            })
            .collect();
    }
    row
}

impl Ground {
    /// Slide the line sideways to the groove or ridge, looking up to `range` away. Returns stations along it, and what
    /// each of them found.
    pub(super) fn slide(&self, line: &[Place], ends: Ends, search: &Search, range: f64) -> (Vec<Place>, Vec<Found>) {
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
        let found = offsets(&turns, step, spacing);
        let places = even(&found, ends.closed)
            .into_iter()
            .zip(&sections)
            .zip(&picks)
            .map(|((offset, cut), &i)| self.lay(cut.point(offset).unwrap_or(line[i].point), Some(line[i].normal)))
            .collect();
        let found = found.iter().zip(&sections).map(|(offset, cut)| match offset {
            Some(_) => Found::Turn,
            None if cut.spans(range + window) => Found::Nothing,
            None => Found::Border,
        });
        (places, found.collect())
    }

    pub(super) fn across(&self, line: &[Place], i: usize, ends: Ends, window: f64) -> Option<f64> {
        self.section(line[i], direction(line, i, ends, 1), 2. * window)
            .turn(0., window)
    }
}
