//! Where two surfaces pass through each other, and how far.
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use glam::Vec2;
use parry3d::math::Vector;
use parry3d::query::PointQueryWithLocation;
use parry3d::shape::TrianglePointLocation;

use crate::intersect::{Surface, depth};
use crate::mesh::position_remap;

/// How the faces of a surface join, with vertices at one rest position counted as one. It holds in every pose.
pub struct Topology {
    faces: Vec<[u32; 3]>,
    around: HashMap<u32, Vec<u32>>,
    /// Vertices and edges where the surface ends.
    rim: HashSet<u32>,
    open: HashSet<[u32; 2]>,
}

const EDGES: [[usize; 2]; 3] = [[0, 1], [1, 2], [0, 2]];

fn edge(face: [u32; 3], [a, b]: [usize; 2]) -> [u32; 2] {
    [face[a].min(face[b]), face[a].max(face[b])]
}

impl Topology {
    #[must_use]
    pub fn new(positions: &[[f32; 3]], indices: &[[u32; 3]]) -> Self {
        let first = position_remap(positions);
        let faces: Vec<_> = indices.iter().map(|face| face.map(|v| first[v as usize])).collect();
        let mut around: HashMap<u32, Vec<u32>> = HashMap::new();
        let mut open = HashSet::new();
        let mut shared = HashSet::new();
        for (id, &face) in (0..).zip(&faces) {
            for vertex in face {
                around.entry(vertex).or_default().push(id);
            }
            for corners in EDGES {
                let edge = edge(face, corners);
                if shared.insert(edge) {
                    open.insert(edge);
                } else {
                    open.remove(&edge);
                }
            }
        }
        Self {
            rim: open.iter().flatten().copied().collect(),
            faces,
            around,
            open,
        }
    }

    /// Whether the surface ends where a straight line in a picture leaves it, at an open edge or a cut, rather than
    /// turning away from the viewer. The line starts on `face`; `flat` gives a vertex in the picture.
    #[must_use]
    pub fn ends(&self, mut face: u32, [from, to]: [[f32; 2]; 2], flat: impl Fn(u32) -> [f32; 2]) -> bool {
        let turn = |corners: [[f32; 2]; 3]| {
            let [a, b, c] = corners.map(Vec2::from);
            (b - a).perp_dot(c - a)
        };
        let facing = |face: u32| turn(self.faces[face as usize].map(&flat)) > 0.0;
        let front = facing(face);
        let mut came = HashSet::new();
        loop {
            let corners = self.faces[face as usize];
            let exit = EDGES.iter().map(|&side| edge(corners, side)).find(|edge| {
                let [a, b] = edge.map(&flat);
                !came.contains(edge)
                    && (turn([from, to, a]) > 0.0) != (turn([from, to, b]) > 0.0)
                    && (turn([a, b, from]) > 0.0) != (turn([a, b, to]) > 0.0)
            });
            let Some(exit) = exit else { return true };
            came.insert(exit);
            let across = |&&next: &&u32| next != face && self.faces[next as usize].contains(&exit[1]);
            let Some(&next) = self.around[&exit[0]].iter().find(across) else {
                return true;
            };
            if facing(next) != front {
                return false;
            }
            face = next;
        }
    }

    fn ends_at(&self, face: u32, location: &TrianglePointLocation) -> bool {
        let face = self.faces[face as usize];
        match location {
            TrianglePointLocation::OnVertex(v) => self.rim.contains(&face[*v as usize]),
            TrianglePointLocation::OnEdge(e, _) => self.open.contains(&edge(face, EDGES[*e as usize])),
            _ => false,
        }
    }
}

/// One posed surface with its topology.
#[derive(Clone, Copy)]
pub struct Posed<'a> {
    pub surface: &'a Surface,
    pub topology: &'a Topology,
    pub positions: &'a [[f32; 3]],
}

impl Posed<'_> {
    /// Distance to a point, negative behind the closest face; None past the end of an open surface.
    fn side(&self, point: [f32; 3]) -> Option<f32> {
        let p = Vector::from(point);
        let (hit, (face, location)) = self.surface.0.project_local_point_and_get_location(p, false);
        if self.topology.ends_at(face, &location) {
            return None;
        }
        let normal = self.surface.0.triangle(face).normal()?;
        let away = p - hit.point;
        Some(away.length().copysign(away.dot(normal)))
    }

    /// The smaller piece of this surface that its crossed faces cut off beyond `other`: how far it reaches and where.
    fn piece(&self, crossed: &BTreeSet<u32>, barrier: &HashSet<u32>, other: &Self) -> Option<(f32, [f32; 3])> {
        let mut seen = HashSet::new();
        let mut sides = [const { Vec::new() }, const { Vec::new() }];
        let mut reach = [(0.0_f32, [0.0; 3]); 2];
        let mut visit = |vertex: u32, sides: &mut [Vec<u32>; 2], only: Option<usize>| {
            if !seen.insert(vertex) {
                return;
            }
            let point = self.positions[vertex as usize];
            let Some(away) = other.side(point) else { return };
            let side = usize::from(away < 0.0);
            if only.is_none_or(|only| only == side) {
                sides[side].push(vertex);
                if away.abs() > reach[side].0 {
                    reach[side] = (away.abs(), point);
                }
            }
        };
        for &face in crossed {
            for vertex in self.topology.faces[face as usize] {
                visit(vertex, &mut sides, None);
            }
        }
        if sides.iter().any(Vec::is_empty) {
            return None;
        }
        // Grow both pieces in step, so the work stays near the size of the smaller one. The other gets twice that to
        // end as well, as a piece with more vertices can still be the shallower.
        let mut at = [0; 2];
        let mut whole: Option<usize> = None;
        loop {
            for side in 0..2 {
                if whole == Some(side) {
                    continue;
                }
                let Some(&vertex) = sides[side].get(at[side]) else {
                    let Some(first) = whole else {
                        whole = Some(side);
                        continue;
                    };
                    return Some(if reach[side].0 < reach[first].0 {
                        reach[side]
                    } else {
                        reach[first]
                    });
                };
                at[side] += 1;
                for &face in &self.topology.around[&vertex] {
                    if !barrier.contains(&face) {
                        for next in self.topology.faces[face as usize] {
                            visit(next, &mut sides, Some(side));
                        }
                    }
                }
            }
            if let Some(first) = whole
                && at[1 - first] > 2 * at[first]
            {
                return Some(reach[first]);
            }
        }
    }
}

/// One place where two surfaces pass through each other.
#[derive(Clone, Debug)]
pub struct Place {
    pub faces: [BTreeSet<u32>; 2],
    /// How far the smaller piece reaches past the other surface, to its nearest point. Where neither surface has a
    /// vertex past the other, or one surface crosses itself, the extent of the crossing triangles alone.
    pub depth: f32,
    pub at: [f32; 3],
}

/// Groups crossing face pairs into places. None for `b` is `a` crossing itself.
#[must_use]
pub fn places(a: Posed, b: Option<Posed>, crossing: &[[u32; 2]]) -> Vec<Place> {
    let other = b.unwrap_or(a);
    let mut groups = Groups::new(crossing.len());
    let mut known = HashMap::new();
    // Neighbours along a crossing line meet on both surfaces. Two posts through one large face meet on one only.
    for (pair, faces) in crossing.iter().enumerate() {
        for u in a.topology.faces[faces[0] as usize] {
            for v in other.topology.faces[faces[1] as usize] {
                let ends = if b.is_some() { [u, v] } else { [u.min(v), u.max(v)] };
                groups.join(pair, *known.entry(ends).or_insert(pair));
            }
        }
    }
    let barriers = [0, 1].map(|k| crossing.iter().map(|pair| pair[k]).collect::<HashSet<_>>());
    groups
        .members()
        .into_iter()
        .map(|pairs| {
            let faces = [0, 1].map(|k| pairs.iter().map(|&pair| crossing[pair][k]).collect::<BTreeSet<_>>());
            let pieces = b.and_then(|b| {
                let pieces = [
                    a.piece(&faces[0], &barriers[0], &b),
                    b.piece(&faces[1], &barriers[1], &a),
                ];
                pieces.into_iter().flatten().min_by(|a, b| a.0.total_cmp(&b.0))
            });
            let (depth, at) = pieces.unwrap_or_else(|| {
                pairs
                    .iter()
                    .map(|&pair| {
                        let corners = a.surface.0.triangle(crossing[pair][0]);
                        let center = (corners.a + corners.b + corners.c) / 3.0;
                        (depth(a.surface, other.surface, crossing[pair]), center.into())
                    })
                    .max_by(|a, b| a.0.total_cmp(&b.0))
                    .expect("a place has pairs")
            });
            Place { faces, depth, at }
        })
        .collect()
}

/// Disjoint groups of `0..count` that join as links turn up.
pub struct Groups(Vec<usize>);

impl Groups {
    #[must_use]
    pub fn new(count: usize) -> Self {
        Self((0..count).collect())
    }

    fn root(&mut self, mut at: usize) -> usize {
        while self.0[at] != at {
            self.0[at] = self.0[self.0[at]];
            at = self.0[at];
        }
        at
    }

    pub fn join(&mut self, a: usize, b: usize) {
        let (a, b) = (self.root(a), self.root(b));
        self.0[a.max(b)] = a.min(b);
    }

    #[must_use]
    pub fn members(mut self) -> Vec<Vec<usize>> {
        let mut members: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for at in 0..self.0.len() {
            members.entry(self.root(at)).or_default().push(at);
        }
        members.into_values().collect()
    }
}
