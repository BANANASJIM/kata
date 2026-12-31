//! The two sides of a cage that is the same on both sides of x = 0.
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DVec3};

use super::{Cage, Edge, Row};
use crate::topology::{MirrorPairError, edge_key, pair_mirror_vertices_x};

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
        let edges = cage.edges();
        let near = cage.mean_edge() * BESIDE;
        let twins = pair_mirror_vertices_x(&cage.positions, &edges, near).map_err(|err| match err {
            MirrorPairError::Unmatched(i) => format!(
                "mirror needs a cage that is the same on both sides of x = 0, but nothing matches point {}; run shape.symmetrize first, or give both sides without mirror",
                cage.point_ids[i]
            ),
            MirrorPairError::Ambiguous { index, candidates } => format!(
                "mirror cannot tell which point across x = 0 belongs to point {}, because {} lie on each other there; move them apart a little",
                cage.point_ids[index], candidates
            ),
        })?;
        Ok(Self(twins))
    }

    pub(super) fn of(&self, i: usize) -> usize {
        self.0[i]
    }

    pub(super) fn all(&self) -> &[usize] {
        &self.0
    }

    /// For each cage face, the unique reflected twin face across `x = 0`.
    pub(super) fn face_twins(&self, cage: &Cage) -> Vec<Option<usize>> {
        let mut by_verts: BTreeMap<Vec<usize>, Option<usize>> = BTreeMap::new();
        for (fi, face) in cage.faces.iter().enumerate() {
            let mut sorted = face.clone();
            sorted.sort_unstable();
            by_verts
                .entry(sorted)
                .and_modify(|slot| *slot = None)
                .or_insert(Some(fi));
        }
        cage.faces
            .iter()
            .map(|face| {
                let mut mirrored: Vec<usize> = face.iter().map(|&v| self.0[v]).collect();
                mirrored.sort_unstable();
                by_verts.get(&mirrored).copied().flatten()
            })
            .collect()
    }

    pub(super) fn share_edges(&self, edges: &mut BTreeSet<Edge>) {
        edges.extend(edges.clone().into_iter().map(|(a, b)| edge_key(self.of(a), self.of(b))));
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

    /// A restriction on either side limits both moves.
    pub(super) fn limit(&self, part: &mut [f64]) {
        for (i, &j) in self.0.iter().enumerate() {
            if i < j {
                part[i] = part[i].min(part[j]);
                part[j] = part[i];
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
