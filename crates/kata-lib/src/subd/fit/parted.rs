//! Where separate pieces of a target pass through each other, as an ear that is stuck into a head does in the groove
//! behind it. Both walls cannot be had there, so the target lets go of a cage that came through itself beside it.
use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Mesh, Sets};

use super::{Goal, Site, crossings, double, guard::TIGHT};
use crate::intersect::{self_intersecting_faces, surface};
use crate::mesh::position_remap;
use crate::subd::curve::project_segment;

/// Part of a piece of the cage that the target may let go of.
const SMALL: f64 = 0.1;

/// The lines along which pieces of a target that do not hang together pass through each other.
pub(super) fn seams(target: &Mesh) -> Vec<[DVec3; 2]> {
    let places = position_remap(&target.positions);
    let mut sets = Sets::new(target.positions.len());
    for t in target.indices.iter() {
        let [a, b, c] = t.map(|i| places[i as usize] as usize);
        sets.join(a, b);
        sets.join(a, c);
    }
    let mut pieces = Vec::with_capacity(target.indices.len());
    for t in target.indices.iter() {
        pieces.push(sets.root(places[t[0] as usize] as usize));
    }
    if pieces.iter().all(|piece| *piece == pieces[0]) {
        return Vec::new();
    }
    let Some(whole) = surface(&target.positions, &target.indices) else {
        return Vec::new();
    };
    let corners = |k: u32| target.indices[k as usize].map(|i| double(target.positions[i as usize]));
    let passes = self_intersecting_faces(&whole, 0.).crossing.into_iter();
    let apart = passes.filter(|[a, b]| pieces[*a as usize] != pieces[*b as usize]);
    apart.filter_map(|[a, b]| shared(corners(a), corners(b))).collect()
}

/// The stretch that two triangles which pass through each other share.
fn shared(a: [DVec3; 3], b: [DVec3; 3]) -> Option<[DVec3; 2]> {
    let ends: Vec<_> = pierced(a, b).chain(pierced(b, a)).collect();
    let from = *ends.first()?;
    let far = ends
        .iter()
        .copied()
        .max_by(|p, q| p.distance(from).total_cmp(&q.distance(from)))?;
    Some([from, far])
}

/// Where the edges of one triangle go through another.
fn pierced(edges: [DVec3; 3], [a, b, c]: [DVec3; 3]) -> impl Iterator<Item = DVec3> {
    let up = (b - a).cross(c - a);
    (0..3).filter_map(move |k| {
        let (p, q) = (edges[k], edges[(k + 1) % 3]);
        let [from, to] = [p, q].map(|p| (p - a).dot(up));
        if from * to > 0. || from.total_cmp(&to).is_eq() {
            return None;
        }
        let place = p.lerp(q, from / (from - to));
        let within = [(a, b), (b, c), (c, a)]
            .iter()
            .all(|(s, e)| (*e - *s).cross(place - *s).dot(up) >= 0.);
        within.then_some(place)
    })
}

impl Goal<'_> {
    /// Pairs of cage faces on the target that came through each other in the pull. Where curves hold both, as the lips,
    /// they say how the two meet. Looked for one step finer than the pull does, for a drawing shows it.
    pub(super) fn came_through(
        &self,
        level: u32,
        sites: &[Site],
        x: &[DVec3],
    ) -> Result<BTreeMap<[usize; 2], DVec3>, String> {
        let laid: Vec<_> = self
            .owner
            .iter()
            .map(|&patch| self.patches[patch].weight > 0.)
            .collect();
        let drawn: BTreeSet<_> = sites.iter().flat_map(|site| &site.faces).collect();
        let surface = self.cage.surface(level + 1, Vec::new(), false)?;
        let triangles = crossings::Triangles::new(&surface.faces, |f| surface.parents[f], |_, owner| laid[owner])?;
        let passing = |x| triangles.pairs(&surface.positions(x));
        let mut now = passing(x);
        now.retain(|pair, _| !pair.iter().all(|f| drawn.contains(f)));
        if !now.is_empty() {
            let start = passing(&self.cage.positions);
            now.retain(|pair, _| !start.contains_key(pair));
        }
        Ok(now)
    }

    pub(super) fn beside_seam(&self, at: DVec3) -> bool {
        let reach = self.edge * self.whole.size;
        self.seams
            .iter()
            .any(|&[a, b]| project_segment(at - a, b - a).distance(at - a) < reach)
    }

    /// The target lets go of the faces that came through each other within an edge of where its own pieces do, and of
    /// those around them. False if there are no more of them.
    pub(super) fn let_go(&mut self, through: &BTreeMap<[usize; 2], DVec3>) -> bool {
        let here = through.iter().filter(|(_, at)| self.beside_seam(**at));
        let mut near: BTreeSet<_> = here.flat_map(|(pair, _)| *pair).collect();
        for _ in 0..TIGHT {
            let on: BTreeSet<_> = near.iter().flat_map(|&f| &self.cage.faces[f]).collect();
            let touches = |&f: &usize| self.cage.faces[f].iter().any(|i| on.contains(i));
            near = (0..self.cage.faces.len()).filter(touches).collect();
        }
        let faces: BTreeSet<_> = self.parted.union(&near).copied().collect();
        let more = faces.len() > self.parted.len() && self.small(&faces);
        if more {
            self.parted = faces;
        }
        more
    }

    /// Whether these faces are a small part of each piece of the cage that they belong to. Without a target the rest would
    /// not hold the shape, and a whole collar would stay where it was.
    fn small(&self, faces: &BTreeSet<usize>) -> bool {
        let mut sets = Sets::new(self.cage.positions.len());
        for (a, b) in self.cage.edges() {
            sets.join(a, b);
        }
        let mut count = BTreeMap::<usize, [usize; 2]>::new();
        for (f, face) in self.cage.faces.iter().enumerate() {
            let [own, all] = count.entry(sets.root(face[0])).or_default();
            *own += usize::from(faces.contains(&f));
            *all += 1;
        }
        count.values().all(|[own, all]| *own as f64 <= SMALL * *all as f64)
    }

    /// Say where the target let go.
    pub(super) fn parted_warning(&self, x: &[DVec3]) -> Option<String> {
        let faces = &self.parted;
        let mut regions = BTreeMap::<&str, Vec<DVec3>>::new();
        for &f in faces {
            let corners = &self.cage.faces[f];
            let middle = corners.iter().map(|&i| x[i]).sum::<DVec3>() / corners.len() as f64;
            if self.counts(middle) {
                regions
                    .entry(&self.patches[self.owner[f]].name)
                    .or_default()
                    .push(middle);
            }
        }
        let place = |(name, at): (&str, Vec<DVec3>)| {
            let middle = at.iter().sum::<DVec3>() / at.len() as f64;
            format!("{} faces of {name} {}", at.len(), self.whereabouts(middle))
        };
        (!faces.is_empty()).then(|| {
            format!(
                "pieces of the target pass through each other, and the surface came through itself there, so the target let go of {}, where the start says the shape; draw a line there to say it yourself",
                super::report::list(regions.into_iter().map(place).collect())
            )
        })
    }
}
