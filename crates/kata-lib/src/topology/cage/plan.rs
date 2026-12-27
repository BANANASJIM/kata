use super::symmetry;
use super::{Cage, Sources, Stencil};
use glam::Vec3;
use kata_model::{Polygon, element_id};
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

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
    pub mirror_snap: bool,
    seam_crossings: BTreeSet<Key>,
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
            mirror_snap: false,
            seam_crossings: BTreeSet::new(),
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

    pub fn is_seam(&self, edge: Edge) -> bool {
        if let Ok(&[a, b]) = self.incident(edge) {
            for v in edge {
                if self.old.corner_groups[self.corner(a, v)] != self.old.corner_groups[self.corner(b, v)] {
                    return true;
                }
            }
        }
        false
    }

    pub fn note_seam_crossing(&mut self, edge: Edge) {
        if self.is_seam(edge) {
            self.seam_crossings.insert(self.key(edge));
        }
    }

    /// Assign each old face a UV island ID and build the non-seam face adjacency graph.
    pub(super) fn face_islands_and_adj(&self) -> (Vec<usize>, Vec<Vec<usize>>) {
        let n_faces = self.faces.len();
        let mut islands = vec![usize::MAX; n_faces];
        let mut adj: Vec<Vec<usize>> = vec![Vec::new(); n_faces];
        for (&key, inc) in &self.around {
            if let &[a, b] = inc.as_slice()
                && let Some([u, v]) = sides(&self.faces[a].corners).find(|&e| self.key(e) == key)
            {
                let same_uv = self.old.corner_groups[self.corner(a, u)] == self.old.corner_groups[self.corner(b, u)]
                    && self.old.corner_groups[self.corner(a, v)] == self.old.corner_groups[self.corner(b, v)];
                if same_uv {
                    adj[a].push(b);
                    adj[b].push(a);
                }
            }
        }
        for neighbors in &mut adj {
            neighbors.sort_unstable();
            neighbors.dedup();
        }
        let mut next_island = 0usize;
        let mut queue = VecDeque::new();
        for start in 0..n_faces {
            if islands[start] != usize::MAX {
                continue;
            }
            islands[start] = next_island;
            queue.push_back(start);
            while let Some(f) = queue.pop_front() {
                for &nb in &adj[f] {
                    if islands[nb] == usize::MAX {
                        islands[nb] = next_island;
                        queue.push_back(nb);
                    }
                }
            }
            next_island += 1;
        }
        (islands, adj)
    }

    fn nearest_non_seam_face(
        anchor_face: usize,
        non_seam_adj: &[Vec<usize>],
        mut accept: impl FnMut(usize) -> bool,
    ) -> Option<usize> {
        let mut visited = BTreeSet::new();
        let mut queue = VecDeque::new();
        visited.insert(anchor_face);
        queue.push_back(anchor_face);
        while let Some(f) = queue.pop_front() {
            if accept(f) {
                return Some(f);
            }
            for &nb in &non_seam_adj[f] {
                if visited.insert(nb) {
                    queue.push_back(nb);
                }
            }
        }
        None
    }

    #[allow(clippy::too_many_arguments)]
    fn find_corner_for_anchor(
        &self,
        v: u32,
        isl: usize,
        anchor_face: Option<u32>,
        src_row: &[(u32, f32)],
        lookup: &[BTreeMap<u32, u32>],
        face_island: &[usize],
        non_seam_adj: &[Vec<usize>],
    ) -> Option<u32> {
        let options = &lookup[v as usize];
        let Some(af) = anchor_face.filter(|&f| face_island[f as usize] == isl) else {
            return options
                .iter()
                .find_map(|(&f, &c)| (face_island[f as usize] == isl).then_some(c));
        };
        if let Some(&c) = options.get(&af) {
            return Some(c);
        }
        let anchor_groups: BTreeMap<u32, u32> = self.faces[af as usize]
            .corners
            .iter()
            .map(|&u| (u, self.old.corner_groups[self.corner(af as usize, u)]))
            .collect();
        let has_dart_conflict = |f: usize| -> bool {
            self.faces[f].corners.iter().any(|&u| {
                anchor_groups
                    .get(&u)
                    .is_some_and(|&ag| self.old.corner_groups[self.corner(f, u)] != ag)
            })
        };

        // If `v` shares a face with an anchor vertex `u` in `src_row`, it must connect
        // through a face whose corner group at `u` agrees with `anchor_face`; otherwise
        // `v` lies strictly across a UV seam (including a single-island cylindrical seam).
        let mut restricted: Option<BTreeSet<usize>> = None;
        for &(u, _) in src_row {
            if u == v {
                continue;
            }
            let Some(&g_u) = anchor_groups.get(&u) else {
                continue;
            };
            let mut shared_any = false;
            let mut compatible = BTreeSet::new();
            for &f in options.keys() {
                if lookup[u as usize].contains_key(&f) {
                    shared_any = true;
                    let fi = f as usize;
                    if face_island[fi] == isl
                        && self.old.corner_groups[self.corner(fi, u)] == g_u
                        && !has_dart_conflict(fi)
                    {
                        compatible.insert(fi);
                    }
                }
            }
            if shared_any {
                if compatible.is_empty() {
                    return None;
                }
                restricted = Some(match restricted {
                    Some(prev) => prev.intersection(&compatible).copied().collect(),
                    None => compatible,
                });
            }
        }
        if let Some(cands) = restricted {
            if cands.is_empty() {
                return None;
            }
            if cands.len() == 1 {
                let fi = *cands.iter().next().expect("single candidate") as u32;
                return options.get(&fi).copied();
            }
            let chosen = Self::nearest_non_seam_face(af as usize, non_seam_adj, |f| cands.contains(&f))?;
            return options.get(&(chosen as u32)).copied();
        }

        // Walk only across non-seam edges starting from `anchor_face` so single-island
        // cylindrical seams resolve to the local side of the seam instead of wrapping around.
        let chosen = Self::nearest_non_seam_face(af as usize, non_seam_adj, |f| {
            options.contains_key(&(f as u32)) && !has_dart_conflict(f)
        })?;
        options.get(&(chosen as u32)).copied()
    }

    fn resolve_corner_row(
        &self,
        src_row: &[(u32, f32)],
        from: &[u32],
        lookup: &[BTreeMap<u32, u32>],
        face_island: &[usize],
        non_seam_adj: &[Vec<usize>],
    ) -> Result<Vec<(u32, f32)>, String> {
        let collect_island = |isl: usize, anchor_face: Option<u32>| -> Vec<(u32, f32)> {
            let mut matched = Vec::with_capacity(src_row.len());
            for &(v, w) in src_row {
                if let Some(c) =
                    self.find_corner_for_anchor(v, isl, anchor_face, src_row, lookup, face_island, non_seam_adj)
                {
                    matched.push((c, w));
                }
            }
            matched
        };

        let normalize = |mut matched: Vec<(u32, f32)>| -> Vec<(u32, f32)> {
            if matched.len() < src_row.len() {
                let sum: f32 = matched.iter().map(|&(_, w)| w).sum();
                if sum > 0.0 && sum.is_finite() {
                    for (_, w) in &mut matched {
                        *w /= sum;
                    }
                }
            }
            matched
        };

        // Prefer parent faces that directly contain at least one source vertex before
        // falling back to other parent faces (e.g., faces merged across a UV seam).
        for direct_only in [true, false] {
            for &f in from {
                if direct_only && !src_row.iter().any(|&(v, _)| lookup[v as usize].contains_key(&f)) {
                    continue;
                }
                let isl = face_island[f as usize];
                let matched = collect_island(isl, Some(f));
                if !matched.is_empty() {
                    return Ok(normalize(matched));
                }
            }
        }

        // Fall back to the single UV island carrying the largest weight share of `src_row`.
        let mut island_weights: BTreeMap<usize, f32> = BTreeMap::new();
        for &(v, w) in src_row {
            let mut seen_isl = BTreeSet::new();
            for &f in lookup[v as usize].keys() {
                let isl = face_island[f as usize];
                if seen_isl.insert(isl) {
                    *island_weights.entry(isl).or_default() += w.abs();
                }
            }
        }
        if let Some((best_isl, _)) = island_weights.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            let matched = collect_island(best_isl, None);
            if !matched.is_empty() {
                return Ok(normalize(matched));
            }
        }
        Err("missing source corner".into())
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

    fn record_finish_metadata(&mut self, cage: &Cage, remap: &[Option<u32>]) {
        if !self.seam_crossings.is_empty() {
            let msg = format!(
                "edit crossed {} UV seam edge(s); UV islands were kept separated without cross-island blending \
                 (merged or re-wired faces spanning the seam may need re-unwrapping)",
                self.seam_crossings.len()
            );
            match self.details.get_mut("warnings").and_then(Value::as_array_mut) {
                Some(arr) => arr.push(json!(msg)),
                None => self.details["warnings"] = json!([msg]),
            }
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
    }

    pub fn finish(mut self) -> Result<(Stencil, Value), String> {
        self.assign_parents()?;
        let lookup = self.corners();
        let (face_island, non_seam_adj) = self.face_islands_and_adj();
        if !self.row.is_empty() {
            self.details["row"] = json!(self.stable(&self.row));
        }
        let old_ids = &self.old.face_ids;
        let mut polys = Vec::new();
        let mut ids = Vec::new();
        let mut unused = BTreeSet::new();
        for (i, f) in self.faces.iter().enumerate() {
            if self.removed.contains(&i) {
                unused.extend(f.corners.iter().copied());
            } else {
                polys.push((f.corners.clone(), vec![i as u32]));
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
        polys.extend(std::mem::take(&mut self.added));
        for (f, _) in &polys {
            for i in f {
                unused.remove(i);
            }
        }
        let mut remap = vec![None; self.rows.len()];
        let mut rows = Vec::new();
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for (i, row) in std::mem::take(&mut self.rows).into_iter().enumerate() {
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
        let mut remapped_polys = Vec::with_capacity(polys.len());
        for (face, from) in polys {
            cage.face_sizes.push(face.len() as u32);
            let mut remapped_face = Vec::with_capacity(face.len());
            for i in face {
                let j = remap[i as usize].expect("used corner");
                cage.corner_points.push(j);
                remapped_face.push(j);
                corners.push(self.resolve_corner_row(
                    &rows[j as usize],
                    &from,
                    &lookup,
                    &face_island,
                    &non_seam_adj,
                )?);
            }
            remapped_polys.push(Polygon {
                corners: remapped_face,
                triangles: 0..0,
            });
            parents.push(from);
        }
        if self.mirror_snap {
            symmetry::snap_x_symmetry_f32(&mut cage.positions, &remapped_polys)?;
        }
        self.record_finish_metadata(&cage, &remap);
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
