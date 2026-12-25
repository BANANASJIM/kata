//! A quad-grid surface addressed by its named lines and by length from its root edge, with a known outer side.

use std::collections::{BTreeMap, BTreeSet};
use std::f64::consts::{PI, TAU};

use glam::DVec3;
use kata_lib::signed_surface::SignedSurface;
use kata_lib::subd::patch::SURFACE_PLACE;
use kata_model::{Level, Mesh, Values, bare_name};
use serde::Deserialize;

use crate::quad_grid::QuadGrid;

/// Least turn of the surface around its lines, in radians, that tells its outer side: hair goes round a head, a skirt
/// round a waist. How the lines run says nothing, for they swing out and in.
const ROUND: f64 = 0.25;
/// Turn around its lines, in radians, from which a surface wraps round a middle of its own, like a tail or a tied lock.
/// Such a middle lies inside, wherever the body is. The steps of a coarse grid turn a little less than the shape, so
/// this is less than half a turn.
const WRAPS: f64 = 2.5;
/// Turn, in radians, up to which a surface may bend towards the body without a word: hair that lies in a hollow.
const HOLLOW: f64 = 1.0;
/// Least mean cosine between the surface and the way out of the body that tells its outer side.
const AWAY: f64 = 0.1;
/// Distance from the body, in metres, at which a point of the surface counts half as much as on the skin.
const NEAR_M: f64 = 0.01;

/// A place across the surface.
#[derive(Clone, Debug, Deserialize)]
#[serde(
    untagged,
    expecting = "a place is a line number, the name of a line, or a name and an offset in lines such as [\"mid\", 0.5]"
)]
pub enum Place {
    Number(f64),
    Line(String),
    Beside(String, f64),
}

/// One direction of the grid, with the mean share of the way that every column or row lies at.
struct Axis {
    knots: Vec<f64>,
    /// Grid index of every knot.
    index: Vec<usize>,
}

impl Axis {
    fn open(knots: Vec<f64>) -> Self {
        Self {
            index: (0..knots.len()).collect(),
            knots,
        }
    }

    /// Repeats the ends of one turn, so that every place has the neighbors its interpolation needs.
    fn ring(knots: &[f64]) -> Self {
        let n = knots.len();
        let around = |k: usize| {
            #[allow(clippy::cast_precision_loss)]
            let turn = (k / n) as f64 - 1.0;
            (knots[k % n] + turn, k % n)
        };
        let (knots, index) = (n - 2..2 * n + 2).map(around).unzip();
        Self { knots, index }
    }

    /// Weights of the slope at knot `k`: that of the parabola through it and its neighbors.
    fn slope(&self, k: usize) -> Vec<(usize, f64)> {
        let last = self.knots.len() - 1;
        let secant = |i: usize, w: f64| {
            let h = self.knots[i + 1] - self.knots[i];
            [(i, -w / h), (i + 1, w / h)]
        };
        if last == 1 {
            return secant(0, 1.0).to_vec();
        }
        let i = k.clamp(1, last - 1);
        let [before, after] = [self.knots[i] - self.knots[i - 1], self.knots[i + 1] - self.knots[i]];
        // Share of the span after `i` in the slope at `k`.
        let share = (self.knots[k] - self.knots[i]).mul_add(2.0, before) / (before + after);
        [secant(i - 1, 1.0 - share), secant(i, share)].concat()
    }

    /// Grid indices and weights at `x`. Past an open end the surface carries on straight.
    fn at(&self, x: f64) -> Vec<(usize, f64)> {
        let last = self.knots.len() - 1;
        let inside = x.clamp(self.knots[0], self.knots[last]);
        let i = self.knots.partition_point(|&k| k < inside).clamp(1, last) - 1;
        let span = self.knots[i + 1] - self.knots[i];
        let t = (inside - self.knots[i]) / span;
        let s = 1.0 - t;
        let mut weights = vec![(i, s * s * t.mul_add(2.0, 1.0)), (i + 1, t * t * s.mul_add(2.0, 1.0))];
        let mut add = |k: usize, by: f64| weights.extend(self.slope(k).into_iter().map(|(j, w)| (j, w * by)));
        add(i, span * t * s * s);
        add(i + 1, -span * t * t * s);
        if x < inside {
            add(0, x - inside);
        } else if x > inside {
            add(last, x - inside);
        }
        weights.into_iter().map(|(k, w)| (self.index[k], w)).collect()
    }
}

pub struct Sheet {
    grid: QuadGrid,
    across: Axis,
    along: Axis,
    /// Names of the lines by number.
    pub lines: Vec<String>,
    /// Places of the lines on the axis across. Around a closed surface the first one comes again at the end.
    stops: Vec<f64>,
    /// Number of the last line, or of lines around a closed surface.
    pub span: f64,
    /// Sign that turns the cross product of along and across to the outer side.
    pub outer: f64,
    pub warnings: Vec<String>,
}

fn mean(values: impl ExactSizeIterator<Item = f64>) -> f64 {
    #[allow(clippy::cast_precision_loss)]
    let count = values.len() as f64;
    values.sum::<f64>() / count
}

/// Cumulative mean share of the way from the first to the last item of `count`, given the length of each step on each of
/// `tracks` tracks.
fn mean_shares(count: usize, tracks: usize, step: impl Fn(usize, usize) -> f64) -> Vec<f64> {
    let mut shares = vec![0.0; count];
    let mut counted = 0.0;
    for track in 0..tracks {
        let mut reached = vec![0.0; count];
        for k in 1..count {
            reached[k] = reached[k - 1] + step(track, k);
        }
        let total = reached[count - 1];
        if total > 0.0 {
            counted += 1.0;
            for (share, value) in shares.iter_mut().zip(reached) {
                *share += value / total;
            }
        }
    }
    shares.into_iter().map(|share| share / counted).collect()
}

/// The names of the edge regions that hold whole columns of the grid, by column.
fn named_columns(surface: &Mesh, grid: &QuadGrid) -> BTreeMap<usize, String> {
    let rows: BTreeMap<u64, usize> = surface.point_keys().iter().copied().zip(0..).collect();
    let mut named = BTreeMap::new();
    for (key, column) in &surface.attributes {
        let (Level::Edge, Some(name), Some(edges)) = (
            column.level,
            bare_name(key, column.level).strip_prefix("region/"),
            &column.edges,
        ) else {
            continue;
        };
        let held = |i: usize| match &column.values {
            Values::I32(values) => values[i] != 0,
            Values::F32(values) => values[i] != 0.0,
        };
        let marked: BTreeSet<[usize; 2]> = edges
            .iter()
            .enumerate()
            .filter(|&(i, _)| held(i))
            .filter_map(|(_, ends)| {
                let [a, b] = [rows.get(&ends[0])?, rows.get(&ends[1])?].map(|&row| grid.vertex_of[row]);
                Some([a.min(b), a.max(b)])
            })
            .collect();
        for c in 0..grid.grid[0].len() {
            let whole = grid.grid.windows(2).all(|pair| {
                let (a, b) = (pair[0][c], pair[1][c]);
                marked.contains(&[a.min(b), a.max(b)])
            });
            if whole {
                named.entry(c).or_insert_with(|| name.to_owned());
            }
        }
    }
    named
}

/// Mean angle by which the surface turns outward from its first line to its last, as its normals see it.
fn turn_across(grid: &QuadGrid) -> f64 {
    let columns = grid.grid[0].len();
    let steps = columns - usize::from(!grid.periodic);
    let (mut turn, mut width) = (0.0, 0.0);
    for row in &grid.grid {
        let mut row_turn = 0.0;
        let mut row_width = 0.0;
        for c in 0..steps {
            let [a, b] = [row[c], row[(c + 1) % columns]];
            let step = grid.positions[b] - grid.positions[a];
            row_turn += (grid.normals[b] - grid.normals[a]).dot(step.normalize_or_zero());
            row_width += step.length();
        }
        turn = row_width.mul_add(row_turn, turn);
        width += row_width;
    }
    turn / width
}

/// How far the normals of a grid point away from `body`, from -1 to 1, most of all where it is near.
fn away_from(grid: &QuadGrid, body: &Mesh) -> Result<f64, String> {
    let skin = SignedSurface::from_region(body, None)?.surface;
    let (mut away, mut weight) = (0.0, 0.0);
    for &v in grid.grid.iter().flatten() {
        if let Some((height, _, out)) = skin.signed_clearance(grid.positions[v]) {
            let near = NEAR_M / (NEAR_M + height.abs());
            away = near.mul_add(grid.normals[v].dot(out), away);
            weight += near;
        }
    }
    Ok(if weight > 0.0 { away / weight } else { 0.0 })
}

/// 1 where the normals of the grid point to its outer side and -1 where they point inward, with a warning where the body
/// and the shape say the opposite. `None` where neither tells.
///
/// A surface that wraps round a middle of its own tells by itself. The body cannot: the near side of a tail faces it.
/// Less curved ones lie on the body, which then knows better than their bend.
fn outer_side(grid: &QuadGrid, body: Option<&Mesh>) -> Result<(Option<f64>, Option<&'static str>), String> {
    let turn = turn_across(grid);
    if let Some(body) = body
        && turn.abs() < WRAPS
    {
        let away = away_from(grid, body)?;
        if away.abs() > AWAY {
            let unsure = turn * away < 0.0 && turn.abs() > HOLLOW;
            let warning = unsure.then_some(
                "the surface bends round its lines with its hollow side away from `body`, so its outer side is a guess: \
                 the hollow one, away from `body`. To have the strips face the other way, leave `body` out here",
            );
            return Ok((Some(away.signum()), warning));
        }
    }
    Ok(((turn.abs() > ROUND).then(|| turn.signum()), None))
}

impl Sheet {
    pub fn new(surface: &Mesh, root_point: Option<[f64; 3]>, body: Option<&Mesh>) -> Result<Self, String> {
        let places = surface.column(Level::Point, SURFACE_PLACE).and_then(|column| {
            if let Values::F32(values) = &column.values {
                Some(values.as_chunks::<3>().0)
            } else {
                None
            }
        });
        let place_of = |vertex: usize, vertex_of: &[usize]| -> Option<[f64; 3]> {
            let row = vertex_of.iter().position(|&v| v == vertex)?;
            places.map(|places| places[row].map(f64::from))
        };
        let mut grid = QuadGrid::new(surface, |side, positions, vertex_of| {
            if let Some(point) = root_point.map(DVec3::from) {
                #[allow(clippy::cast_precision_loss)]
                let middle = side.iter().map(|&v| positions[v]).sum::<DVec3>() / side.len() as f64;
                return middle.distance_squared(point);
            }
            mean(
                side.iter()
                    .map(|&v| place_of(v, vertex_of).map_or(-positions[v].y, |place| place[2])),
            )
        })?;
        let lofted: Option<Vec<[f64; 3]>> = grid.grid[0].iter().map(|&v| place_of(v, &grid.vertex_of)).collect();
        // Seen from the side its normals point to, with the root on top: whether the columns run from left to right.
        let rightward: f64 = (1..grid.grid[0].len())
            .map(|c| {
                let [a, b, below] = [grid.grid[0][c - 1], grid.grid[0][c], grid.grid[1][c]].map(|v| grid.positions[v]);
                grid.normals[grid.grid[0][c]].dot((below - b).cross(b - a))
            })
            .sum();
        let (known, unsure) = outer_side(&grid, body)?;
        let start = lofted.as_deref().map(|places| loft_order(places, grid.periodic));
        // Where nothing tells the outer side, the lines run from left to right on it. That holds while the shape is edited.
        let guess = rightward.signum()
            * if start.is_some_and(|(_, forward)| !forward) {
                -1.0
            } else {
                1.0
            };
        let side = known.unwrap_or(guess);
        let (first, forward) = start.unwrap_or((0, rightward * side > 0.0));
        for row in &mut grid.grid {
            row.rotate_left(first);
            if !forward {
                row.reverse();
                if grid.periodic {
                    row.rotate_right(1);
                }
            }
        }
        let mut sheet = Self::measured(surface, grid, side)?;
        sheet.warnings.extend(unsure.map(str::to_owned));
        if known.is_none() {
            sheet.warnings.push(
                "the surface is flat across its lines, so its outer side is a guess: the one on which the lines count \
                 from left to right with the root edge on top. Give `body`, and the strips face away from it"
                    .into(),
            );
        }
        Ok(sheet)
    }

    fn measured(surface: &Mesh, mut grid: QuadGrid, side: f64) -> Result<Self, String> {
        let mut named = named_columns(surface, &grid);
        let columns = grid.grid[0].len();
        if grid.periodic {
            let first = named.keys().next().copied().unwrap_or(0);
            for row in &mut grid.grid {
                row.rotate_left(first);
            }
            named = named.into_iter().map(|(c, name)| (c - first, name)).collect();
            named.entry(0).or_insert_with(|| "seam".to_owned());
        } else {
            for c in [0, columns - 1] {
                named.entry(c).or_insert_with(|| "border".to_owned());
            }
        }
        let place = |r: usize, c: usize| grid.positions[grid.grid[r][c % columns]];
        let rows = grid.grid.len();
        let around = columns + usize::from(grid.periodic);
        let mut across = mean_shares(around, rows, |r, c| place(r, c - 1).distance(place(r, c)));
        let stops: Vec<f64> = named
            .keys()
            .map(|&c| across[c])
            .chain(grid.periodic.then_some(1.0))
            .collect();
        let across = if grid.periodic {
            across.pop();
            Axis::ring(&across)
        } else {
            Axis::open(across)
        };
        let along = mean_shares(rows, columns, |c, r| place(r - 1, c).distance(place(r, c)));
        if across.knots.iter().chain(&along).any(|x| !x.is_finite())
            || [&across.knots, &along]
                .iter()
                .any(|knots| knots.windows(2).any(|pair| pair[1] <= pair[0]))
        {
            return Err("strips need a surface whose neighboring lines lie apart, and two of these coincide".into());
        }
        let turn: f64 = (1..rows)
            .flat_map(|r| (1..columns).map(move |c| (r, c)))
            .map(|(r, c)| {
                let down = place(r, c) - place(r - 1, c);
                let right = place(r, c) - place(r, c - 1);
                grid.normals[grid.grid[r][c]].dot(down.cross(right))
            })
            .sum();
        Ok(Self {
            along: Axis::open(along),
            across,
            lines: named.into_values().collect(),
            #[allow(clippy::cast_precision_loss)]
            span: (stops.len() - 1) as f64,
            stops,
            outer: side * turn.signum(),
            grid,
            warnings: Vec::new(),
        })
    }

    /// The line number of a place.
    pub fn number(&self, place: &Place) -> Result<f64, String> {
        let (name, offset) = match place {
            Place::Number(number) => return Ok(*number),
            Place::Line(name) => (name, 0.0),
            Place::Beside(name, offset) => (name, *offset),
        };
        let mut found = (0..).zip(&self.lines).filter(|(_, line)| *line == name);
        let (number, _) = found
            .next()
            .ok_or_else(|| format!("no line is named {name:?}; the lines are {}", self.lines.join(", ")))?;
        if found.next().is_some() {
            return Err(format!("two lines are named {name:?}; use a line number"));
        }
        Ok(f64::from(number) + offset)
    }

    pub const fn is_closed(&self) -> bool {
        self.grid.periodic
    }

    /// The place of a line number on the axis across, even between two lines and beyond the last ones.
    fn place(&self, line: f64) -> f64 {
        let line = if self.grid.periodic {
            line.rem_euclid(self.span)
        } else {
            line
        };
        let last = self.stops.len() - 2;
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let i = (line.max(0.0) as usize).min(last);
        #[allow(clippy::cast_precision_loss)]
        let share = line - i as f64;
        (self.stops[i + 1] - self.stops[i]).mul_add(share, self.stops[i])
    }

    pub fn at(&self, across: f64, along: f64) -> DVec3 {
        let columns = self.across.at(self.place(across));
        self.along
            .at(along)
            .into_iter()
            .flat_map(|(r, w)| columns.iter().map(move |&(c, k)| (r, c, w * k)))
            .map(|(r, c, w)| self.grid.positions[self.grid.grid[r][c]] * w)
            .sum()
    }

    pub fn normal(&self, across: f64, along: f64) -> DVec3 {
        const STEP: f64 = 0.02;
        let down = self.at(across, along + STEP) - self.at(across, along - STEP);
        // Lines may meet in a point at either end.
        let inside = along.clamp(STEP, 1.0 - STEP);
        let right = self.at(across + STEP, inside) - self.at(across - STEP, inside);
        down.cross(right).normalize_or_zero() * self.outer
    }
}

/// The column a loft counts from, and whether it counts on in the order of the columns.
fn loft_order(places: &[[f64; 3]], closed: bool) -> (usize, bool) {
    let angles: Vec<f64> = places.iter().map(|[cos, sin, _]| sin.atan2(*cos)).collect();
    if !closed {
        return (0, angles[0] < angles[angles.len() - 1]);
    }
    let first = (0..angles.len())
        .min_by(|&a, &b| angles[a].abs().total_cmp(&angles[b].abs()))
        .unwrap_or(0);
    let step = |c: usize| {
        let turn = angles[(c + 1) % angles.len()] - angles[c];
        (turn + PI).rem_euclid(TAU) - PI
    };
    (first, (0..angles.len()).map(step).sum::<f64>() > 0.0)
}
