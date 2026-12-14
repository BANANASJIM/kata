use super::{Cage, Row, Stage};
use crate::topology::edge_key;
use glam::DVec3;
use std::collections::{BTreeMap, BTreeSet};

pub(super) fn regularizers(cage: &Cage, stage: &Stage) -> Vec<(Row, f64)> {
    let mut neighbors = vec![BTreeSet::new(); cage.first.len()];
    for face in &cage.faces {
        for (k, &i) in face.iter().enumerate() {
            let j = face[(k + 1) % face.len()];
            neighbors[i].insert(j);
            neighbors[j].insert(i);
        }
    }
    let mut rows = Vec::new();
    for (i, ring) in neighbors.iter().enumerate() {
        if !ring.is_empty() && stage.bend > 0. {
            let mut row = vec![(i, 1.)];
            row.extend(ring.iter().map(|&j| (j, -1. / ring.len() as f64)));
            rows.push((row, stage.bend));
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

pub(in crate::subd) fn fair_strips(cage: &Cage, chains: &[Vec<usize>]) -> Vec<Row> {
    // At either end of an edge, its straight continuation is the unique
    // neighbor not in a common corner. Stop at poles and across guides.
    let mut rings = vec![BTreeMap::<usize, Vec<usize>>::new(); cage.first.len()];
    for f in &cage.faces {
        for (k, &i) in f.iter().enumerate() {
            let a = f[(k + 1) % f.len()];
            let b = f[(k + f.len() - 1) % f.len()];
            rings[i].entry(a).or_default().push(b);
            rings[i].entry(b).or_default().push(a);
        }
    }
    let mut guided = vec![false; rings.len()];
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
        let mut options = rings[i]
            .keys()
            .copied()
            .filter(|&k| k != j && !rings[i][&j].contains(&k));
        let k = options.next()?;
        if options.next().is_some()
            || guided[i] && !(along.contains(&edge_key(i, j)) && along.contains(&edge_key(i, k)))
        {
            return None;
        }
        Some(k)
    };
    let mut out = Vec::new();
    for (i, ring) in rings.iter().enumerate() {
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
