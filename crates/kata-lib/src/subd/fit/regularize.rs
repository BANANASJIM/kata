use super::{Cage, Edge, Row, Stage};
use crate::topology::edge_key;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn regularizers(cage: &Cage, stage: &Stage, folds: &BTreeSet<Edge>) -> Vec<(Row, f64)> {
    let mut neighbors = vec![BTreeSet::new(); cage.first.len()];
    let mut border = BTreeSet::new();
    for face in &cage.faces {
        for (k, &i) in face.iter().enumerate() {
            let j = face[(k + 1) % face.len()];
            neighbors[i].insert(j);
            neighbors[j].insert(i);
            // Two faces share an edge inside the cage.
            if !border.insert(edge_key(i, j)) {
                border.remove(&edge_key(i, j));
            }
        }
    }
    let mut rows = Vec::new();
    for (i, ring) in neighbors.iter().enumerate() {
        if !ring.is_empty() && stage.bend > 0. {
            // The displacement may bend freely across a crease or fold and ends freely at a border, so a control there
            // only looks along them. At a corner it has nothing to look along.
            let along: Vec<_> = ring
                .iter()
                .copied()
                .filter(|&j| cage.creased(i, j) || border.contains(&edge_key(i, j)) || folds.contains(&edge_key(i, j)))
                .collect();
            let around = match along.len() {
                0 | 1 => ring.iter().copied().collect(),
                2 if ring.len() > 2 => along,
                _ => Vec::new(),
            };
            let mut row = vec![(i, 1.)];
            row.extend(around.iter().map(|&j| (j, -1. / around.len() as f64)));
            if !around.is_empty() {
                rows.push((row, stage.bend));
            }
        }
        if stage.stretch > 0. {
            rows.extend(
                ring.iter()
                    .filter(|&&j| j > i)
                    .map(|&j| (vec![(i, 1.), (j, -1.)], stage.stretch)),
            );
        }
    }
    rows
}

// A difference of two consecutive second divided differences in rest
// arc length. The normalization gives [-1, 3, -3, 1] on a uniform strip.
// Penalize the shape itself, unlike the displacement priors above.
fn third(ids: [usize; 4], x: &[DVec3]) -> Option<Row> {
    let [a, b, c, d] = ids.map(|i| x[i]);
    let h = b.distance(c);
    let t = [-a.distance(b) / h, 0., 1., 1. + c.distance(d) / h];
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
}

pub(in crate::subd) fn fair_strips(cage: &Cage, chains: &[Vec<usize>]) -> Vec<Row> {
    let fans = Fans::new(&cage.faces, cage.first.len());
    let mut guided = vec![false; cage.first.len()];
    let mut along = BTreeSet::new();
    for &(a, b) in cage.sharp.edges.keys() {
        guided[a] = true;
        guided[b] = true;
        along.insert((a, b));
    }
    for chain in chains {
        for &i in chain {
            guided[i] = true;
        }
        for pair in chain.windows(2) {
            along.insert(edge_key(pair[0], pair[1]));
        }
    }
    let opposite = |i: usize, j: usize| {
        // Stop across guides.
        fans.opposite(i, j)
            .filter(|&k| !guided[i] || along.contains(&edge_key(i, j)) && along.contains(&edge_key(i, k)))
    };
    let mut out = Vec::new();
    for (i, ring) in fans.0.iter().enumerate() {
        for &j in ring.keys().filter(|&&j| j > i) {
            if let (Some(a), Some(b)) = (opposite(i, j), opposite(j, i))
                && let Some(row) = third([a, i, j, b], &cage.positions)
            {
                out.push(row);
            }
        }
    }
    out
}
