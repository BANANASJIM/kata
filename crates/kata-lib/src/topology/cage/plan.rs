use super::{Cage, Sources, Stencil};
use glam::Vec3;
use kata_model::{Polygon, element_id};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

pub type Edge = [u32; 2];
pub type Key = [u64; 2];

pub fn sides(row: &[u32]) -> impl Iterator<Item = Edge> {
    row.iter()
        .copied()
        .zip(row.iter().copied().cycle().skip(1))
        .map(Into::into)
}

pub struct VertexFan {
    pub faces: Vec<usize>,
    pub closed: bool,
}

pub struct Plan<'a> {
    pub old: &'a Cage,
    pub faces: Vec<Polygon>,
    pub ids: Vec<u64>,
    pub positions: Vec<[f32; 3]>,
    pub around: BTreeMap<Key, Vec<usize>>,
    pub step: u64,
    pub details: Value,
    pub region: Option<String>,
    /// Old edges that new ones come from, where the sources of their points do not say it.
    pub edge_origins: BTreeMap<Key, BTreeSet<Key>>,
    fresh: BTreeSet<u64>,
    removed: BTreeSet<usize>,
    added: Vec<(Vec<u32>, Vec<u32>)>,
    pub(super) rows: Vec<Vec<(u32, f32)>>,
    pub(super) row: Vec<u32>,
}

impl<'a> Plan<'a> {
    pub fn new(old: &'a Cage, faces: Vec<Polygon>, name: &str) -> Self {
        let mut plan = Self {
            old,
            faces,
            ids: old.point_ids.clone(),
            positions: old.positions.clone(),
            around: BTreeMap::new(),
            step: element_id(&name.bytes().map(u64::from).collect::<Vec<_>>()),
            removed: BTreeSet::new(),
            added: Vec::new(),
            row: Vec::new(),
            rows: (0..).take(old.positions.len()).map(|i| vec![(i, 1.)]).collect(),
            details: json!({}),
            region: None,
            edge_origins: BTreeMap::new(),
            fresh: BTreeSet::new(),
        };
        for (i, poly) in plan.faces.iter().enumerate() {
            for edge in sides(&poly.corners) {
                let key = plan.key(edge);
                plan.around.entry(key).or_default().push(i);
            }
        }
        plan
    }

    pub fn key(&self, edge: Edge) -> Key {
        let mut key = edge.map(|i| self.ids[i as usize]);
        key.sort_unstable();
        key
    }

    pub fn incident(&self, edge: Edge) -> Result<&[usize], String> {
        if edge.iter().any(|&i| i as usize >= self.old.positions.len()) {
            return Err("edge references an unknown point".into());
        }
        self.around
            .get(&self.key(edge))
            .map(Vec::as_slice)
            .ok_or_else(|| format!("missing cage edge {:?}", self.stable(&edge)))
    }

    pub fn point(&mut self, weights: Vec<(u32, f32)>, id: u64, p: [f32; 3]) -> u32 {
        let i = self.rows.len() as u32;
        self.positions.push(p);
        self.ids.push(id);
        self.rows.push(weights);
        i
    }

    /// A point whose edges are new, so that they take no crease, seam or name from the edges beside them.
    pub fn fresh_point(&mut self, weights: Vec<(u32, f32)>, id: u64, p: [f32; 3]) -> u32 {
        self.fresh.insert(id);
        self.point(weights, id, p)
    }

    pub fn blend(&mut self, weights: &[(u32, f32)], id: u64) -> u32 {
        let pos: Vec3 = weights
            .iter()
            .map(|&(row, w)| Vec3::from(self.positions[row as usize]) * w)
            .sum();
        let mut sources = BTreeMap::new();
        for &(row, w) in weights {
            for &(parent, factor) in &self.rows[row as usize] {
                let total = sources.entry(parent).or_default();
                *total = w.mul_add(factor, *total);
            }
        }
        self.point(sources.into_iter().collect(), id, pos.to_array())
    }

    pub fn split(&mut self, [a, b]: Edge, t: f32, ordinal: u64) -> u32 {
        let (a, b, t) = if self.ids[a as usize] < self.ids[b as usize] {
            (a, b, t)
        } else {
            (b, a, 1. - t)
        };
        let [u, v] = self.key([a, b]);
        let p = Vec3::from(self.positions[a as usize]).lerp(self.positions[b as usize].into(), t);
        self.point(
            vec![(a, 1. - t), (b, t)],
            element_id(&[self.step, u, v, ordinal]),
            p.to_array(),
        )
    }

    pub fn remove(&mut self, i: usize) -> Result<(), String> {
        if !self.removed.insert(i) {
            return Err(format!("strips overlap at polygon {}", self.old.face_ids[i]));
        }
        Ok(())
    }

    pub fn remaining_faces(&self, vertex: u32) -> usize {
        self.faces
            .iter()
            .enumerate()
            .filter(|(i, f)| !self.removed.contains(i) && f.corners.contains(&vertex))
            .count()
    }

    pub fn add(&mut self, corners: Vec<u32>, parents: &[usize]) {
        self.added.push((corners, parents.iter().map(|&i| i as u32).collect()));
    }

    pub fn add_id(&mut self, corners: Vec<u32>, parents: &[usize]) -> u64 {
        let key: Vec<_> = std::iter::once(self.step)
            .chain(corners.iter().map(|&i| self.ids[i as usize]))
            .collect();
        let id = element_id(&key);
        self.add(corners, parents);
        id
    }

    pub fn vertex_faces(&self) -> Vec<Vec<usize>> {
        let mut incident = vec![Vec::new(); self.old.positions.len()];
        for (f, poly) in self.faces.iter().enumerate() {
            for &v in &poly.corners {
                incident[v as usize].push(f);
            }
        }
        incident
    }

    pub fn face_neighbors(&self, f: usize, v: u32) -> (u32, u32) {
        let corners = &self.faces[f].corners;
        let n = corners.len();
        let pos = corners.iter().position(|&c| c == v).expect("vertex in face");
        (corners[(pos + n - 1) % n], corners[(pos + 1) % n])
    }

    pub fn face_normal_area(&self, f: usize) -> Vec3 {
        let corners = &self.faces[f].corners;
        let mut sum = Vec3::ZERO;
        for [a, b, c] in super::fan(corners) {
            let pa = Vec3::from(self.old.positions[a as usize]);
            let pb = Vec3::from(self.old.positions[b as usize]);
            let pc = Vec3::from(self.old.positions[c as usize]);
            sum += (pb - pa).cross(pc - pa);
        }
        sum
    }

    pub fn uv_uniform_flags(&self, vert_faces: &[Vec<usize>]) -> Vec<bool> {
        let mut uniform = vec![true; self.old.positions.len()];
        for (v, faces) in vert_faces.iter().enumerate() {
            if let Some(&first_f) = faces.first() {
                let g0 = self.old.corner_groups[self.corner(first_f, v as u32)];
                uniform[v] = faces
                    .iter()
                    .all(|&f| self.old.corner_groups[self.corner(f, v as u32)] == g0);
            }
        }
        uniform
    }

    pub fn sector_uv_consistent(&self, v: u32, faces: &[usize]) -> bool {
        let Some(&first) = faces.first() else {
            return true;
        };
        let first_group = self.old.corner_groups[self.corner(first, v)];
        if faces
            .iter()
            .any(|&f| self.old.corner_groups[self.corner(f, v)] != first_group)
        {
            return false;
        }
        for pair in faces.windows(2) {
            let (f0, f1) = (pair[0], pair[1]);
            let (shared, _) = self.face_neighbors(f0, v);
            if self.old.corner_groups[self.corner(f0, shared)] != self.old.corner_groups[self.corner(f1, shared)] {
                return false;
            }
        }
        true
    }

    pub fn vertex_fan(&self, v: u32, vert_faces: &[Vec<usize>]) -> Result<VertexFan, String> {
        let mut by_next: BTreeMap<u32, (usize, u32)> = BTreeMap::new();
        for &f in &vert_faces[v as usize] {
            let (prev_u, next_u) = self.face_neighbors(f, v);
            if by_next.insert(next_u, (f, prev_u)).is_some() {
                return Err(format!("non-manifold vertex fan at point {}", self.ids[v as usize]));
            }
        }
        if by_next.is_empty() {
            return Err(format!("isolated vertex {}", self.ids[v as usize]));
        }
        let open_start = by_next
            .keys()
            .copied()
            .find(|&next_u| self.around.get(&self.key([v, next_u])).map_or(0, Vec::len) == 1);
        let (closed, mut cur_next) = open_start.map_or_else(
            || (true, *by_next.keys().next().expect("non-empty fan")),
            |start| (false, start),
        );
        let mut faces = Vec::with_capacity(by_next.len());
        while let Some(&(f, prev_u)) = by_next.get(&cur_next) {
            faces.push(f);
            cur_next = prev_u;
            if faces.len() == by_next.len() {
                break;
            }
        }
        if faces.len() != by_next.len() {
            return Err(format!("non-manifold vertex fan at point {}", self.ids[v as usize]));
        }
        Ok(VertexFan { faces, closed })
    }

    pub fn stable(&self, row: &[u32]) -> Vec<u64> {
        row.iter().map(|&v| self.ids[v as usize]).collect()
    }

    pub fn check_seam(&self, edge: Edge) -> Result<(), String> {
        if let &[a, b] = self.incident(edge)? {
            for v in edge {
                if self.old.corner_groups[self.corner(a, v)] != self.old.corner_groups[self.corner(b, v)] {
                    return Err("cannot edit across a UV seam".into());
                }
            }
        }
        Ok(())
    }

    pub(super) fn corner(&self, f: usize, v: u32) -> usize {
        let poly = &self.faces[f];
        poly.triangles.start + 2 * f + poly.corners.iter().position(|&i| i == v).expect("edge endpoint")
    }

    fn corners(&self) -> Vec<BTreeMap<u32, u32>> {
        let mut lookup = vec![BTreeMap::new(); self.old.positions.len()];
        for (f, poly) in self.faces.iter().enumerate() {
            for &v in &poly.corners {
                lookup[v as usize].insert(f as u32, self.corner(f, v) as u32);
            }
        }
        lookup
    }
    // Coarsening can leave a face without a direct child. Its center identifies
    // the replacement polygon that should receive its attributes and landmarks.
    fn assign_parents(&mut self) -> Result<(), String> {
        let mut missing = self.removed.clone();
        for (_, parents) in &self.added {
            for &i in parents {
                missing.remove(&(i as usize));
            }
        }
        if missing.is_empty() {
            return Ok(());
        }
        let mut owners = Vec::new();
        let mut indices = Vec::new();
        for (i, (face, _)) in self.added.iter().enumerate() {
            for t in super::fan(face) {
                indices.push(t);
                owners.push(i);
            }
        }
        let target = kata_model::Mesh {
            positions: self.positions.clone().into(),
            indices: indices.into(),
            ..kata_model::Mesh::default()
        };
        let projector = crate::project::Projector::new(&target, None)?;
        for i in missing {
            let face = &self.faces[i].corners;
            let center = face
                .iter()
                .map(|&v| Vec3::from(self.positions[v as usize]))
                .sum::<Vec3>()
                / face.len() as f32;
            let triangle = projector.closest(center.to_array()).anchor.face;
            self.added[owners[triangle as usize]].1.push(i as u32);
        }
        Ok(())
    }

    pub fn finish(mut self) -> Result<(Stencil, Value), String> {
        self.assign_parents()?;
        let lookup = self.corners();
        if !self.row.is_empty() {
            self.details["row"] = json!(self.stable(&self.row));
        }
        let old_ids = &self.old.face_ids;
        let mut polys = Vec::new();
        let mut ids = Vec::new();
        let mut unused = BTreeSet::new();
        for (i, f) in self.faces.into_iter().enumerate() {
            if self.removed.contains(&i) {
                unused.extend(f.corners);
            } else {
                polys.push((f.corners, vec![i as u32]));
                ids.push(old_ids[i]);
            }
        }
        let first = polys.len();
        for (corners, _) in &self.added {
            let key: Vec<_> = std::iter::once(self.step)
                .chain(corners.iter().map(|&i| self.ids[i as usize]))
                .collect();
            ids.push(element_id(&key));
        }
        polys.extend(self.added);
        for (f, _) in &polys {
            for i in f {
                unused.remove(i);
            }
        }
        let mut remap = vec![None; self.rows.len()];
        let mut rows = Vec::new();
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for (i, row) in self.rows.into_iter().enumerate() {
            if !unused.contains(&(i as u32)) {
                remap[i] = Some(rows.len() as u32);
                rows.push(row);
                positions.push(self.positions[i]);
                point_ids.push(self.ids[i]);
            }
        }

        let mut cage = Cage {
            positions,
            point_ids,
            face_ids: ids,
            ..Cage::default()
        };
        let mut corners = Vec::new();
        let mut parents = Vec::new();
        for (face, from) in polys {
            cage.face_sizes.push(face.len() as u32);
            for i in face {
                let j = remap[i as usize].expect("used corner");
                cage.corner_points.push(j);
                let mut row = Vec::new();
                for &(v, w) in &rows[j as usize] {
                    let options = &lookup[v as usize];
                    let source = from
                        .iter()
                        .find_map(|f| options.get(f))
                        .or_else(|| options.values().next())
                        .ok_or("missing source corner")?;
                    row.push((*source, w));
                }
                corners.push(row);
            }
            parents.push(from);
        }
        let kept = remap[..self.old.positions.len()].iter().flatten().count();
        self.details["new_vertices"] = json!(cage.point_ids[kept..]);
        self.details["removed_vertices"] = json!(
            remap
                .iter()
                .zip(self.old.point_ids.iter())
                .filter_map(|(r, id)| r.is_none().then_some(id))
                .collect::<Vec<_>>()
        );
        let point_origins = rows
            .iter()
            .zip(&cage.point_ids)
            .map(|(row, &id)| {
                let sources = row.iter().filter(|(_, w)| *w != 0. && !self.fresh.contains(&id));
                let ids: Vec<_> = sources.map(|&(i, _)| self.ids[i as usize]).collect();
                if ids.is_empty() { vec![id] } else { ids }
            })
            .collect();
        Ok((
            Stencil {
                cage,
                point_sources: Sources::new(rows),
                point_origins,
                edge_origins: self.edge_origins.into_iter().collect(),
                corner_sources: Sources::new(corners),
                face_parents: parents,
                new_region: self.region.map(|name| (name, first)),
            },
            self.details,
        ))
    }
}
