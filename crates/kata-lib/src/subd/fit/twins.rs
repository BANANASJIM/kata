//! The two sides of a cage that is the same on both sides of x = 0.
use glam::{DMat3, DVec3};

use super::{Cage, Row};
use crate::topology::edge_key;

/// Part of an edge by which a point may lie beside the mirror image of its twin.
const BESIDE: f64 = 1e-2;
const FLIP: DVec3 = DVec3::new(-1., 1., 1.);

pub(super) fn flip(p: DVec3) -> DVec3 {
    p * FLIP
}

fn flipped(m: DMat3) -> DMat3 {
    let flip = DMat3::from_diagonal(FLIP);
    flip * m * flip
}

pub(super) struct Twins(Vec<usize>);

impl Twins {
    pub(super) fn new(cage: &Cage) -> Result<Self, String> {
        let x = &cage.positions;
        let near = cage.mean_edge() * BESIDE;
        let mut order: Vec<_> = (0..x.len()).collect();
        order.sort_by(|&a, &b| x[a].y.total_cmp(&x[b].y));
        let twin = |p: DVec3| -> Vec<usize> {
            let from = order.partition_point(|&j| x[j].y < p.y - near);
            let row = order[from..].iter().take_while(|&&j| x[j].y <= p.y + near);
            row.copied().filter(|&j| x[j].distance(p) <= near).collect()
        };
        let lonely = |i: usize| {
            format!(
                "mirror needs a cage that is the same on both sides of x = 0, but nothing matches point {}; run shape.symmetrize first, or give both sides without mirror",
                cage.point_ids[i]
            )
        };
        let all: Vec<_> = (0..x.len()).map(|i| twin(flip(x[i]))).collect();
        if let Some(i) = all.iter().position(Vec::is_empty) {
            return Err(lonely(i));
        }
        let edges = cage.edges();
        let mut rings = vec![Vec::new(); x.len()];
        for &(a, b) in &edges {
            rings[a].push(b);
            rings[b].push(a);
        }
        // Points may lie on each other, as where two lips touch. Their neighbors tell which is which.
        let mut twins: Vec<_> = all.iter().map(|js| (js.len() == 1).then(|| js[0])).collect();
        loop {
            let found: Vec<_> = (0..x.len())
                .filter(|&i| twins[i].is_none())
                .filter_map(|i| {
                    let fits = |&&j: &&usize| rings[i].iter().filter_map(|&k| twins[k]).all(|k| rings[j].contains(&k));
                    let known = rings[i].iter().any(|&k| twins[k].is_some());
                    let mut fitting = all[i].iter().filter(fits);
                    let j = fitting.next().filter(|_| known && fitting.next().is_none())?;
                    Some((i, *j))
                })
                .collect();
            if found.is_empty() {
                break;
            }
            for (i, j) in found {
                twins[i] = Some(j);
            }
        }
        if let Some(i) = twins.iter().position(Option::is_none) {
            return Err(format!(
                "mirror cannot tell which point across x = 0 belongs to point {}, because {} lie on each other there; move them apart a little",
                cage.point_ids[i],
                all[i].len()
            ));
        }
        let twins: Vec<_> = twins.into_iter().flatten().collect();
        for &(a, b) in &edges {
            if twins[twins[a]] != a || !edges.contains(&edge_key(twins[a], twins[b])) {
                return Err(lonely(a));
            }
        }
        Ok(Self(twins))
    }

    pub(super) fn of(&self, i: usize) -> usize {
        self.0[i]
    }

    pub(super) fn all(&self) -> &[usize] {
        &self.0
    }

    /// Hold on both sides what is held on one.
    pub(super) fn share(&self, free: &mut [DMat3]) {
        let given = free.to_vec();
        for (free, &twin) in free.iter_mut().zip(&self.0) {
            let other = flipped(given[twin]);
            if *free == DMat3::IDENTITY || other == DMat3::ZERO {
                *free = other;
            }
        }
    }

    /// Remove what is left between the two sides, but for what is held.
    pub(super) fn even(&self, x: &mut [DVec3], free: &[DMat3]) {
        let given = x.to_vec();
        for ((p, &twin), _) in x
            .iter_mut()
            .zip(&self.0)
            .zip(free)
            .filter(|(_, free)| **free == DMat3::IDENTITY)
        {
            *p = (*p + flip(given[twin])) / 2.;
        }
    }

    pub(super) fn image(&self, (row, metric, goal): &(Row, DMat3, DVec3)) -> (Row, DMat3, DVec3) {
        let mut row: Row = row.iter().map(|&(i, w)| (self.0[i], w)).collect();
        row.sort_by_key(|&(i, _)| i);
        (row, flipped(*metric), flip(*goal))
    }
}
