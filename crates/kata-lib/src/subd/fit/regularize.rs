use super::{Cage, Edge, Row, Stage, apply};
use crate::topology::edge_key;
use faer::Mat;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

/// Short support edges must not dominate the pull on a crowded patch.
const MAX_STRETCH_FACTOR: f64 = 4.;

/// A nearly singular fan can need unbounded weights to reproduce its centre.
/// Scale the whole equation together so the affine null space stays intact.
fn stencil(i: usize, around: &[usize], weights: &[f64]) -> Option<Row> {
    let sum = weights.iter().sum::<f64>();
    let norm = weights.iter().map(|w| w * w).sum::<f64>().sqrt();
    if norm <= f64::EPSILON.sqrt() {
        return None;
    }
    let scale = sum.max(norm);
    let mut row = vec![(i, sum / scale)];
    row.extend(around.iter().zip(weights).map(|(&j, w)| (j, -w / scale)));
    Some(row)
}

/// Project the mean off the rest-coordinate columns. A weighted sum of edge
/// vectors that vanishes in the start also vanishes after any affine move.
fn bend(i: usize, around: &[usize], x: &[DVec3], stage: &Stage, rows: &mut Vec<(Row, f64)>) {
    let edges = Mat::from_fn(around.len(), 3, |k, axis| (x[around[k]] - x[i])[axis]);
    let Ok(svd) = edges.thin_svd() else { return };
    let mut weights = vec![1.; around.len()];
    let span = svd.S()[0];
    // Control positions were rounded to f32 before the edge subtraction.
    // A distant origin can make that noise larger than an ulp of the span.
    let tolerance = f64::from(f32::EPSILON) * (x[i].length() + span) * (around.len() as f64).sqrt();
    let mut bend = stage.bend;
    for axis in 0..svd.U().ncols() {
        if svd.S()[axis] <= tolerance {
            break;
        }
        // Across a curved ring the tangent stencil also measures stretch
        // through its height. A unit change there costs stretch / height².
        // Share the weight with that term so a shallow fold stays smooth.
        if axis + 1 == svd.U().ncols()
            && stage.stretch > 0.
            && let Some(row) = stencil(i, around, &weights)
        {
            let height = apply(&row, x).length() / span;
            let cost = bend * stage.stretch / bend.mul_add(height.powi(2), stage.stretch);
            rows.push((row, cost));
            bend -= cost;
        }
        let column = svd.U().col(axis);
        let sum = column.sum();
        for (k, weight) in weights.iter_mut().enumerate() {
            *weight = column[k].mul_add(-sum, *weight);
        }
    }
    if bend > 0.
        && let Some(row) = stencil(i, around, &weights)
    {
        rows.push((row, bend));
    }
}

pub(super) fn barrier_edges(cage: &Cage, folds: &BTreeSet<Edge>, chains: &[Vec<usize>]) -> BTreeSet<Edge> {
    let mut barriers: BTreeSet<Edge> = cage
        .sharp
        .edges
        .iter()
        .filter(|(_, sharpness)| **sharpness > 0.)
        .map(|(&(a, b), _)| edge_key(a, b))
        .collect();
    barriers.extend(folds.iter().map(|&(a, b)| edge_key(a, b)));
    for chain in chains {
        barriers.extend(chain.windows(2).map(|e| edge_key(e[0], e[1])));
    }
    barriers
}

pub(super) fn regularizers(cage: &Cage, stage: &Stage, barriers: &BTreeSet<Edge>) -> Vec<(Row, f64)> {
    let fans = Fans::new(&cage.faces, cage.first.len());
    let edge = cage.mean_edge();
    let mut rows = Vec::new();
    for (i, ring) in fans.0.iter().enumerate() {
        if !ring.is_empty() && stage.bend > 0. {
            // The displacement may bend freely across a crease or fold and ends freely at a border, so a control there
            // only looks along them. At a corner it has nothing to look along.
            let along: Vec<_> = ring
                .keys()
                .copied()
                .filter(|&j| fans.border(i, j) || barriers.contains(&edge_key(i, j)))
                .collect();
            let around = match along.len() {
                0 | 1 => ring.keys().copied().collect(),
                2 if ring.len() > 2 => along,
                _ => Vec::new(),
            };
            if !around.is_empty() {
                bend(i, &around, &cage.positions, stage, &mut rows);
            }
        }
        if stage.stretch > 0. {
            // Integrate squared displacement gradient along the edge. Equal
            // forces then meet at an unevenly spaced point on a straight line.
            for &j in ring.keys().filter(|&&j| j > i) {
                let length = cage.positions[i].distance(cage.positions[j]);
                let scale = (edge / length).min(MAX_STRETCH_FACTOR);
                rows.push((vec![(i, 1.), (j, -1.)], stage.stretch * scale));
            }
        }
    }
    rows
}

// A difference of two consecutive second divided differences, in rest arc
// length or in even steps, which give [-1, 3, -3, 1]. Penalize the shape
// itself, unlike the displacement priors above.
fn third(ids: [usize; 4], x: &[DVec3], even: bool) -> Option<Row> {
    let [a, b, c, d] = ids.map(|i| x[i]);
    let h = b.distance(c);
    let t = if even {
        [-1., 0., 1., 2.]
    } else {
        [-a.distance(b) / h, 0., 1., 1. + c.distance(d) / h]
    };
    let mut row = Row::new();
    for (i, &time) in t.iter().enumerate() {
        let denom: f64 = t
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, u)| time - u)
            .product();
        if !denom.is_normal() {
            return None;
        }
        row.push((ids[i], 1. / denom));
    }
    let scale = row.iter().map(|(_, v)| v.abs()).fold(0., f64::max);
    for (_, v) in &mut row {
        *v = (*v / scale) * 3.;
    }
    Some(row)
}

/// For each point, its neighbors and the ones they share a face corner with.
pub(super) struct Fans(Vec<BTreeMap<usize, Vec<usize>>>);

impl Fans {
    pub(super) fn new(faces: &[Vec<usize>], points: usize) -> Self {
        let mut rings = vec![BTreeMap::<usize, Vec<usize>>::new(); points];
        for f in faces {
            for (k, &i) in f.iter().enumerate() {
                let a = f[(k + 1) % f.len()];
                let b = f[(k + f.len() - 1) % f.len()];
                rings[i].entry(a).or_default().push(b);
                rings[i].entry(b).or_default().push(a);
            }
        }
        Self(rings)
    }

    /// Whether only one face has the edge between two neighbors.
    pub(super) fn border(&self, i: usize, j: usize) -> bool {
        self.0[i][&j].len() == 1
    }

    /// The straight continuation of edge `j`, `i` past `i`: the only neighbor not in a common corner. None at a pole.
    pub(super) fn opposite(&self, i: usize, j: usize) -> Option<usize> {
        let ring = &self.0[i];
        let mut options = ring.keys().copied().filter(|&k| k != j && !ring[&j].contains(&k));
        options.next().filter(|_| options.next().is_none())
    }

    pub(super) fn neighbors(&self, i: usize) -> impl Iterator<Item = &usize> {
        self.0[i].keys()
    }
}

pub(in crate::subd) fn fair_strips(cage: &Cage, chains: &[Vec<usize>]) -> Vec<Row> {
    let barriers = barrier_edges(cage, &BTreeSet::new(), chains);
    fair_strips_with_barriers(cage, &barriers, |_| false)
}

/// The part of a point with three edges, its neighbors and the far corners of its faces that one step of subdivision
/// wipes out. What is left when it is zero bends one way all around.
fn tripod<'a>(i: usize, neighbors: impl Iterator<Item = &'a usize>, corners: &[usize]) -> Row {
    let around = neighbors.map(|&j| (j, -4. / 9.));
    let across = corners.iter().map(|&j| (j, 1. / 9.));
    std::iter::once((i, 1.)).chain(around).chain(across).collect()
}

/// Strips of four points whose shape should turn evenly, in the spacing of the start, whose narrow rows are meant. Those
/// that may slide are measured in `even` steps instead, as the surface sees its controls: once curves have pulled narrow
/// rows apart, their old spacing would bend it across them. On a smooth surface a point with three edges is far from where
/// a strip that ends there would have it, which shows as a dent, so it gets a row of its own instead. With five edges and
/// more the difference is small.
pub(super) fn fair_strips_with_barriers(
    cage: &Cage,
    barriers: &BTreeSet<Edge>,
    even: impl Fn(&[usize]) -> bool,
) -> Vec<Row> {
    let fans = Fans::new(&cage.faces, cage.first.len());
    let mut guided = vec![false; cage.first.len()];
    for &(a, b) in barriers {
        guided[a] = true;
        guided[b] = true;
    }
    let mut corners = vec![Vec::new(); cage.first.len()];
    for f in cage.faces.iter().filter(|f| f.len() == 4) {
        for k in 0..4 {
            corners[f[k]].push(f[(k + 2) % 4]);
        }
    }
    let tripods: BTreeMap<_, _> = (0..corners.len())
        .filter(|&i| corners[i].len() == 3 && fans.0[i].len() == 3 && !guided[i])
        .map(|i| (i, tripod(i, fans.neighbors(i), &corners[i])))
        .filter(|(_, row)| even(&row.iter().map(|k| k.0).collect::<Vec<_>>()))
        .collect();
    let opposite = |i: usize, j: usize| {
        // Stop across creases, folds and protected guides.
        fans.opposite(i, j)
            .filter(|&k| !guided[i] || barriers.contains(&edge_key(i, j)) && barriers.contains(&edge_key(i, k)))
            .filter(|k| !tripods.contains_key(k))
    };
    let mut out = Vec::new();
    for (i, ring) in fans.0.iter().enumerate() {
        for &j in ring.keys().filter(|&&j| j > i) {
            if let (Some(a), Some(b)) = (opposite(i, j), opposite(j, i))
                && let ids = [a, i, j, b]
                && let Some(row) = third(ids, &cage.positions, even(&ids))
            {
                out.push(row);
            }
        }
    }
    out.extend(tripods.into_values());
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::subd::cage;

    #[test]
    fn a_nonplanar_ring_reproduces_the_centre_only_when_it_spans_it() {
        let points = [DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::Z, DVec3::splat(-2.)];
        let stage = Stage {
            stretch: 0.,
            ..Stage::default()
        };
        let mut rows = Vec::new();
        bend(0, &[1, 2, 3], &points, &stage, &mut rows);
        assert_eq!(rows, []);
        bend(0, &[1, 2, 3, 4], &points, &stage, &mut rows);
        let row = &rows[0].0;
        assert!(apply(row, &points).length() < 1e-12);
        assert!((row[0].1 - 1.).abs() < 1e-12);
    }

    #[test]
    fn uneven_grid_has_no_bend_under_affine_motion() {
        let axis = [0., 10., 20., 30., 53., 76., 99.];
        let points: Vec<_> = axis.iter().flat_map(|&y| axis.map(|x| [x, y, x + y])).collect();
        let grid = Cage::new(&cage(&points, axis.len(), false).expect("grid")).expect("cage");
        let stage = Stage {
            stretch: 0.,
            ..Stage::default()
        };
        let rows = regularizers(&grid, &stage, &BTreeSet::new());
        assert_eq!(rows.len(), points.len() - 4);
        let moved: Vec<_> = grid
            .positions
            .iter()
            .map(|&p| p * DVec3::new(1.3, 0.85, 1.1) + DVec3::new(1., 2., 3.))
            .collect();
        for (row, _) in rows {
            assert!(apply(&row, &moved).distance(apply(&row, &grid.positions)) < 1e-11);
            assert!((row[0].1 - 1.).abs() < 1e-12);
        }
    }
}
