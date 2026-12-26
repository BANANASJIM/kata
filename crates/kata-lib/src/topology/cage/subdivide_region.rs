use glam::DVec3;
use kata_model::element_id;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet, VecDeque};

use super::plan::{Edge, Key, Plan, sides};
use super::{Cage, Sources, Stencil, inspect};
use crate::bvh::Aabb;

const MAX_LEVELS: usize = 3;
const MAX_MIRROR_GAP_M: f64 = 1e-4;
const RELATIVE_MIRROR_GAP: f64 = 1e-5;
const BOUNDARY_NODE: usize = usize::MAX;
const HIGH_ASPECT_WARN: f64 = 6.0;

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Deserialize)]
pub enum SubdivideMode {
    #[default]
    #[serde(rename = "3x")]
    X3,
    #[serde(rename = "2x")]
    X2,
}

impl SubdivideMode {
    const fn as_str(self) -> &'static str {
        match self {
            Self::X3 => "3x",
            Self::X2 => "2x",
        }
    }
}

const fn default_one() -> usize {
    1
}

const fn default_true() -> bool {
    true
}

#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SubdivideRegionSpec {
    pub polygons: Vec<usize>,
    #[serde(default = "default_one")]
    pub levels: usize,
    #[serde(default)]
    pub mode: SubdivideMode,
    #[serde(default = "default_true")]
    pub smooth: bool,
    #[serde(default = "default_true")]
    pub preserve_boundary: bool,
    #[serde(default)]
    pub creased_edges: Vec<Edge>,
}

struct WorkCage {
    positions: Vec<DVec3>,
    point_ids: Vec<u64>,
    point_rows: Vec<Vec<(u32, f32)>>,
    faces: Vec<[u32; 4]>,
    face_ids: Vec<u64>,
    face_orig_parent: Vec<usize>,
    face_is_refined: Vec<bool>,
    face_is_transition: Vec<bool>,
    creased_edges: BTreeSet<Key>,
}

impl WorkCage {
    fn key(&self, [a, b]: Edge) -> Key {
        let mut k = [self.point_ids[a as usize], self.point_ids[b as usize]];
        k.sort_unstable();
        k
    }

    fn around(&self) -> BTreeMap<Key, Vec<usize>> {
        let mut map: BTreeMap<Key, Vec<usize>> = BTreeMap::new();
        for (fi, quad) in self.faces.iter().enumerate() {
            for e in sides(quad) {
                map.entry(self.key(e)).or_default().push(fi);
            }
        }
        map
    }
}

/// Bit-exact symmetric floating-point sum: negating all values negates the result identically,
/// and opposite pairs cancel to exact 0.0.
fn sym_sum(values: &[f64]) -> f64 {
    let mut pos: Vec<f64> = Vec::new();
    let mut neg: Vec<f64> = Vec::new();
    for &v in values {
        if v > 0.0 {
            pos.push(v);
        } else if v < 0.0 {
            neg.push(-v);
        }
    }
    pos.sort_by(f64::total_cmp);
    neg.sort_by(f64::total_cmp);
    let p_sum: f64 = pos.into_iter().sum();
    let n_sum: f64 = neg.into_iter().sum();
    p_sum - n_sum
}

fn sym_weighted_vec3(terms: &[(DVec3, f64)]) -> DVec3 {
    let xs: Vec<f64> = terms.iter().map(|&(p, w)| p.x * w).collect();
    let ys: Vec<f64> = terms.iter().map(|&(p, w)| p.y * w).collect();
    let zs: Vec<f64> = terms.iter().map(|&(p, w)| p.z * w).collect();
    DVec3::new(sym_sum(&xs), sym_sum(&ys), sym_sum(&zs))
}

fn combine_rows(terms: &[(&[(u32, f32)], f64)]) -> Vec<(u32, f32)> {
    let mut acc: BTreeMap<u32, f64> = BTreeMap::new();
    for &(row, weight) in terms {
        if weight == 0.0 {
            continue;
        }
        for &(orig, w) in row {
            let entry = acc.entry(orig).or_default();
            *entry = weight.mul_add(f64::from(w), *entry);
        }
    }
    let total: f64 = acc.values().sum();
    let inv = if total > 0.0 { 1.0 / total } else { 1.0 };
    acc.into_iter()
        .filter_map(|(idx, w)| {
            let scaled = (w * inv) as f32;
            (scaled > 0.0).then_some((idx, scaled))
        })
        .collect()
}

struct SymmetryMap {
    mirror_vert: Vec<u32>,
    mirror_face: Vec<usize>,
}

impl SymmetryMap {
    fn mirror_key(&self, work: &WorkCage, [a, b]: Edge) -> Key {
        work.key([self.mirror_vert[a as usize], self.mirror_vert[b as usize]])
    }

    fn is_self_symmetric_edge(&self, work: &WorkCage, key: Key, key_edge: &BTreeMap<Key, Edge>) -> bool {
        key_edge.get(&key).is_some_and(|&e| self.mirror_key(work, e) == key)
    }
}

fn detect_x_symmetry(work: &WorkCage) -> Option<SymmetryMap> {
    let n_pts = work.positions.len();
    // Bound the pairing error before the subdivision stencils can snap self-paired controls to X=0.
    let bounds = Aabb::from_points(work.positions.iter().copied());
    let span = (bounds.max - bounds.min).max_element();
    let tolerance = MAX_MIRROR_GAP_M.min(span * RELATIVE_MIRROR_GAP);
    let scale = 1.0 / MAX_MIRROR_GAP_M;
    let mut buckets: BTreeMap<(i64, i64, i64), Vec<u32>> = BTreeMap::new();
    for (i, p) in work.positions.iter().enumerate() {
        let b = (
            (p.x * scale).round() as i64,
            (p.y * scale).round() as i64,
            (p.z * scale).round() as i64,
        );
        buckets.entry(b).or_default().push(i as u32);
    }

    let mut mirror_vert = vec![u32::MAX; n_pts];
    for (i, p) in work.positions.iter().enumerate() {
        let target = DVec3::new(-p.x, p.y, p.z);
        let bx = (target.x * scale).round() as i64;
        let by = (target.y * scale).round() as i64;
        let bz = (target.z * scale).round() as i64;
        let mut best: Option<(u32, f64)> = None;
        for dx in -1..=1 {
            for dy in -1..=1 {
                for dz in -1..=1 {
                    if let Some(cands) = buckets.get(&(bx + dx, by + dy, bz + dz)) {
                        for &c in cands {
                            let d = (work.positions[c as usize] - target).abs().max_element();
                            if d <= tolerance && best.is_none_or(|(_, bd)| d < bd) {
                                best = Some((c, d));
                            }
                        }
                    }
                }
            }
        }
        mirror_vert[i] = best?.0;
    }
    if mirror_vert
        .iter()
        .enumerate()
        .any(|(i, &m)| mirror_vert[m as usize] != i as u32)
    {
        return None;
    }

    let mut face_by_verts: BTreeMap<[u32; 4], usize> = BTreeMap::new();
    for (fi, &quad) in work.faces.iter().enumerate() {
        let mut sorted = quad;
        sorted.sort_unstable();
        if face_by_verts.insert(sorted, fi).is_some() {
            return None;
        }
    }
    let mut mirror_face = vec![usize::MAX; work.faces.len()];
    for (fi, &quad) in work.faces.iter().enumerate() {
        let mut mq = quad.map(|v| mirror_vert[v as usize]);
        mq.sort_unstable();
        let &mf = face_by_verts.get(&mq)?;
        if work.face_is_refined[fi] != work.face_is_refined[mf] {
            return None;
        }
        mirror_face[fi] = mf;
    }
    Some(SymmetryMap {
        mirror_vert,
        mirror_face,
    })
}

struct ParityState<'a> {
    work: &'a WorkCage,
    around: &'a BTreeMap<Key, Vec<usize>>,
    locked: BTreeSet<Key>,
    face_keys: Vec<[Key; 4]>,
    key_edge: BTreeMap<Key, Edge>,
    split_edges: &'a mut BTreeSet<Key>,
    odd_faces: BTreeSet<usize>,
}

impl ParityState<'_> {
    fn toggle(&mut self, key: Key) {
        if !self.split_edges.remove(&key) {
            self.split_edges.insert(key);
        }
        if let Some(inc) = self.around.get(&key) {
            for &f in inc {
                if !self.odd_faces.remove(&f) {
                    self.odd_faces.insert(f);
                }
            }
        }
    }

    fn toggle_symmetric_xor(&mut self, edges: &[Key], extra: Option<Key>, sym: &SymmetryMap) {
        let mut xor_set: BTreeSet<Key> = BTreeSet::new();
        let mut flip = |k: Key| {
            if !xor_set.remove(&k) {
                xor_set.insert(k);
            }
        };
        for &k in edges {
            flip(k);
            let mk = sym.mirror_key(self.work, self.key_edge[&k]);
            flip(mk);
        }
        if let Some(k) = extra {
            flip(k);
        }
        for k in xor_set {
            self.toggle(k);
        }
    }

    fn try_symmetric_pair_step(&mut self, start: usize, sym: &SymmetryMap) -> bool {
        let mirror_start = sym.mirror_face[start];
        let mut parent: BTreeMap<usize, (usize, Key)> = BTreeMap::new();
        let mut visited: BTreeSet<usize> = BTreeSet::from([start]);
        let mut queue: VecDeque<usize> = VecDeque::from([start]);

        while let Some(u) = queue.pop_front() {
            for &key in &self.face_keys[u] {
                if self.locked.contains(&key) {
                    continue;
                }
                let inc = &self.around[&key];
                if inc.len() == 1 {
                    let mut path = trace_path(&parent, u, start);
                    path.push(key);
                    self.toggle_symmetric_xor(&path, None, sym);
                    return true;
                }
                let v = if inc[0] == u { inc[1] } else { inc[0] };
                if sym.mirror_face[u] == v && u != v {
                    let path = trace_path(&parent, u, start);
                    self.toggle_symmetric_xor(&path, Some(key), sym);
                    return true;
                }
                if !visited.insert(v) {
                    continue;
                }
                parent.insert(v, (u, key));
                let is_other_paired_odd = v != mirror_start && self.odd_faces.contains(&v) && sym.mirror_face[v] != v;
                let is_midline_face = sym.mirror_face[v] == v;
                if is_other_paired_odd || is_midline_face {
                    let path = trace_path(&parent, v, start);
                    self.toggle_symmetric_xor(&path, None, sym);
                    return true;
                }
                queue.push_back(v);
            }
        }
        false
    }

    fn try_midline_step(&mut self, start: usize, sym: &SymmetryMap) -> bool {
        let mut parent: BTreeMap<usize, (usize, Key)> = BTreeMap::new();
        let mut visited: BTreeSet<usize> = BTreeSet::from([start]);
        let mut queue: VecDeque<usize> = VecDeque::from([start]);

        while let Some(u) = queue.pop_front() {
            for &key in &self.face_keys[u] {
                if self.locked.contains(&key) || !sym.is_self_symmetric_edge(self.work, key, &self.key_edge) {
                    continue;
                }
                let inc = &self.around[&key];
                if inc.len() == 1 {
                    let mut path = trace_path(&parent, u, start);
                    path.push(key);
                    for k in path {
                        self.toggle(k);
                    }
                    return true;
                }
                let v = if inc[0] == u { inc[1] } else { inc[0] };
                if !visited.insert(v) {
                    continue;
                }
                parent.insert(v, (u, key));
                if self.odd_faces.contains(&v) {
                    let path = trace_path(&parent, v, start);
                    for k in path {
                        self.toggle(k);
                    }
                    return true;
                }
                queue.push_back(v);
            }
        }
        false
    }

    fn general_step(&mut self, start: usize) -> Result<(), String> {
        let mut parent: BTreeMap<usize, (usize, Key)> = BTreeMap::new();
        let mut visited: BTreeSet<usize> = BTreeSet::from([start]);
        let mut queue: VecDeque<usize> = VecDeque::from([start]);

        while let Some(u) = queue.pop_front() {
            for &key in &self.face_keys[u] {
                if self.locked.contains(&key) {
                    continue;
                }
                let inc = &self.around[&key];
                if inc.len() == 1 {
                    let mut path = trace_path(&parent, u, start);
                    path.push(key);
                    for k in path {
                        self.toggle(k);
                    }
                    return Ok(());
                }
                let v = if inc[0] == u { inc[1] } else { inc[0] };
                if v == BOUNDARY_NODE || !visited.insert(v) {
                    continue;
                }
                parent.insert(v, (u, key));
                if self.odd_faces.contains(&v) {
                    let path = trace_path(&parent, v, start);
                    for k in path {
                        self.toggle(k);
                    }
                    return Ok(());
                }
                queue.push_back(v);
            }
        }
        Err("unable to close odd-parity transition faces in 2x mode".into())
    }
}

fn trace_path(parent: &BTreeMap<usize, (usize, Key)>, mut cur: usize, start: usize) -> Vec<Key> {
    let mut path = Vec::new();
    while cur != start {
        let &(prev, key) = parent.get(&cur).expect("bfs parent");
        path.push(key);
        cur = prev;
    }
    path
}

fn solve_2x_parity(
    work: &WorkCage,
    around: &BTreeMap<Key, Vec<usize>>,
    sym: Option<&SymmetryMap>,
    split_edges: &mut BTreeSet<Key>,
) -> Result<(usize, bool), String> {
    let locked = split_edges.clone();
    let face_keys: Vec<[Key; 4]> = work
        .faces
        .iter()
        .map(|q| {
            [
                work.key([q[0], q[1]]),
                work.key([q[1], q[2]]),
                work.key([q[2], q[3]]),
                work.key([q[3], q[0]]),
            ]
        })
        .collect();
    let mut key_edge: BTreeMap<Key, Edge> = BTreeMap::new();
    for q in &work.faces {
        for e in sides(q) {
            key_edge.entry(work.key(e)).or_insert(e);
        }
    }

    let mut initial_one_ring: BTreeSet<usize> = BTreeSet::new();
    let mut odd_faces: BTreeSet<usize> = BTreeSet::new();
    for (fi, keys) in face_keys.iter().enumerate() {
        let count = keys.iter().filter(|&&k| split_edges.contains(&k)).count();
        if !work.face_is_refined[fi] && count > 0 {
            initial_one_ring.insert(fi);
        }
        if count % 2 == 1 {
            odd_faces.insert(fi);
        }
    }

    let mut state = ParityState {
        work,
        around,
        locked,
        face_keys,
        key_edge,
        split_edges,
        odd_faces,
    };

    let mut broke_symmetry = false;
    while !state.odd_faces.is_empty() {
        if let Some(s) = sym {
            if let Some(&f) = state.odd_faces.iter().find(|&&f| {
                let mf = s.mirror_face[f];
                mf != f && state.odd_faces.contains(&mf)
            }) && state.try_symmetric_pair_step(f, s)
            {
                continue;
            }
            if let Some(&f) = state.odd_faces.iter().find(|&&f| s.mirror_face[f] == f)
                && state.try_midline_step(f, s)
            {
                continue;
            }
            broke_symmetry = true;
        }
        let start = *state.odd_faces.iter().next().expect("non-empty odd_faces");
        state.general_step(start)?;
    }

    let expanded = state
        .face_keys
        .iter()
        .enumerate()
        .filter(|(fi, keys)| {
            !work.face_is_refined[*fi]
                && !initial_one_ring.contains(fi)
                && keys.iter().any(|k| state.split_edges.contains(k))
        })
        .count();
    Ok((expanded, broke_symmetry))
}

struct CcNet {
    face_centers: Vec<DVec3>,
    edge_mids: BTreeMap<Key, DVec3>,
    verts: Vec<DVec3>,
}

impl CcNet {
    fn eval(&self, work: &WorkCage, f: usize, quad: [u32; 4], s: f64, t: f64) -> DVec3 {
        let v = quad.map(|i| self.verts[i as usize]);
        let e = [
            self.edge_mids[&work.key([quad[0], quad[1]])],
            self.edge_mids[&work.key([quad[1], quad[2]])],
            self.edge_mids[&work.key([quad[2], quad[3]])],
            self.edge_mids[&work.key([quad[3], quad[0]])],
        ];
        let c = self.face_centers[f];
        let (p00, p10, p11, p01, u, w) = match (s <= 0.5, t <= 0.5) {
            (true, true) => (v[0], e[0], c, e[3], 2.0 * s, 2.0 * t),
            (false, true) => (e[0], v[1], e[1], c, 2.0f64.mul_add(s, -1.0), 2.0 * t),
            (false, false) => (c, e[1], v[2], e[2], 2.0f64.mul_add(s, -1.0), 2.0f64.mul_add(t, -1.0)),
            (true, false) => (e[3], c, e[2], v[3], 2.0 * s, 2.0f64.mul_add(t, -1.0)),
        };
        sym_weighted_vec3(&[
            (p00, (1.0 - u) * (1.0 - w)),
            (p10, u * (1.0 - w)),
            (p11, u * w),
            (p01, (1.0 - u) * w),
        ])
    }
}

struct VertexRings {
    faces: Vec<Vec<usize>>,
    nbrs: Vec<BTreeSet<u32>>,
    boundary: Vec<Vec<u32>>,
    crease: Vec<Vec<u32>>,
}

fn smooth_cc_vertices(
    work: &WorkCage,
    rings: &VertexRings,
    face_centers: &[DVec3],
    preserve_boundary: bool,
) -> Vec<DVec3> {
    let mut verts = work.positions.clone();
    for (v, faces) in rings.faces.iter().enumerate() {
        if faces.is_empty() || !faces.iter().any(|&f| work.face_is_refined[f]) {
            continue;
        }
        let all_refined = faces.iter().all(|&f| work.face_is_refined[f]);
        if !rings.boundary[v].is_empty() {
            if !preserve_boundary && all_refined && rings.boundary[v].len() == 2 && rings.nbrs[v].len() >= 3 {
                let b0 = rings.boundary[v][0] as usize;
                let b1 = rings.boundary[v][1] as usize;
                verts[v] = sym_weighted_vec3(&[
                    (work.positions[v], 0.75),
                    (work.positions[b0], 0.125),
                    (work.positions[b1], 0.125),
                ]);
            }
            continue;
        }
        if preserve_boundary && !all_refined {
            continue;
        }
        if rings.crease[v].len() >= 3 {
            continue;
        }
        if rings.crease[v].len() == 2 {
            let c0 = rings.crease[v][0] as usize;
            let c1 = rings.crease[v][1] as usize;
            verts[v] = sym_weighted_vec3(&[
                (work.positions[v], 0.75),
                (work.positions[c0], 0.125),
                (work.positions[c1], 0.125),
            ]);
            continue;
        }
        let n = rings.nbrs[v].len() as f64;
        if n < 3.0 {
            continue;
        }
        let inv_n2 = 1.0 / (n * n);
        let mut terms = Vec::with_capacity(1 + rings.nbrs[v].len() + faces.len());
        terms.push((work.positions[v], (n - 2.0) / n));
        for &u in &rings.nbrs[v] {
            terms.push((work.positions[u as usize], inv_n2));
        }
        for &f in faces {
            terms.push((face_centers[f], inv_n2));
        }
        verts[v] = sym_weighted_vec3(&terms);
    }
    verts
}

fn compute_cc_net(work: &WorkCage, around: &BTreeMap<Key, Vec<usize>>, smooth: bool, preserve_boundary: bool) -> CcNet {
    let n_pts = work.positions.len();
    let face_centers: Vec<DVec3> = work
        .faces
        .iter()
        .map(|q| sym_weighted_vec3(&q.map(|v| (work.positions[v as usize], 0.25))))
        .collect();

    let mut edge_endpoints: BTreeMap<Key, Edge> = BTreeMap::new();
    let mut rings = VertexRings {
        faces: vec![Vec::new(); n_pts],
        nbrs: vec![BTreeSet::new(); n_pts],
        boundary: vec![Vec::new(); n_pts],
        crease: vec![Vec::new(); n_pts],
    };

    for (fi, quad) in work.faces.iter().enumerate() {
        for &v in quad {
            rings.faces[v as usize].push(fi);
        }
        for e in sides(quad) {
            edge_endpoints.entry(work.key(e)).or_insert(e);
            rings.nbrs[e[0] as usize].insert(e[1]);
            rings.nbrs[e[1] as usize].insert(e[0]);
        }
    }
    for (&key, inc) in around {
        let [a, b] = edge_endpoints[&key];
        if inc.len() == 1 {
            rings.boundary[a as usize].push(b);
            rings.boundary[b as usize].push(a);
        } else if work.creased_edges.contains(&key) {
            rings.crease[a as usize].push(b);
            rings.crease[b as usize].push(a);
        }
    }

    let mut edge_mids: BTreeMap<Key, DVec3> = BTreeMap::new();
    for (&key, inc) in around {
        let [a, b] = edge_endpoints[&key];
        let pa = work.positions[a as usize];
        let pb = work.positions[b as usize];
        let is_creased = work.creased_edges.contains(&key);
        let smooth_edge = smooth
            && !is_creased
            && inc.len() == 2
            && (if preserve_boundary {
                work.face_is_refined[inc[0]] && work.face_is_refined[inc[1]]
            } else {
                work.face_is_refined[inc[0]] || work.face_is_refined[inc[1]]
            });
        let mid = if smooth_edge {
            sym_weighted_vec3(&[
                (pa, 0.25),
                (pb, 0.25),
                (face_centers[inc[0]], 0.25),
                (face_centers[inc[1]], 0.25),
            ])
        } else {
            sym_weighted_vec3(&[(pa, 0.5), (pb, 0.5)])
        };
        edge_mids.insert(key, mid);
    }

    let verts = if smooth {
        smooth_cc_vertices(work, &rings, &face_centers, preserve_boundary)
    } else {
        work.positions.clone()
    };

    CcNet {
        face_centers,
        edge_mids,
        verts,
    }
}

struct LevelBuilder<'a> {
    work: &'a WorkCage,
    cc: &'a CcNet,
    level_step: u64,
    positions: Vec<DVec3>,
    point_ids: Vec<u64>,
    point_rows: Vec<Vec<(u32, f32)>>,
    faces: Vec<[u32; 4]>,
    face_ids: Vec<u64>,
    face_orig_parent: Vec<usize>,
    face_is_refined: Vec<bool>,
    face_is_transition: Vec<bool>,
    edge_splits: BTreeMap<Key, (u32, Vec<u32>)>,
}

impl<'a> LevelBuilder<'a> {
    fn new(work: &'a WorkCage, cc: &'a CcNet, level_step: u64) -> Self {
        Self {
            work,
            cc,
            level_step,
            positions: cc.verts.clone(),
            point_ids: work.point_ids.clone(),
            point_rows: work.point_rows.clone(),
            faces: Vec::new(),
            face_ids: Vec::new(),
            face_orig_parent: Vec::new(),
            face_is_refined: Vec::new(),
            face_is_transition: Vec::new(),
            edge_splits: BTreeMap::new(),
        }
    }

    fn push_vertex(&mut self, pos: DVec3, id: u64, row: Vec<(u32, f32)>) -> u32 {
        let idx = self.positions.len() as u32;
        self.positions.push(pos);
        self.point_ids.push(id);
        self.point_rows.push(row);
        idx
    }

    fn add_face(&mut self, quad: [u32; 4], parent: usize, is_refined: bool, is_transition: bool) {
        let id = element_id(&[
            self.level_step,
            self.point_ids[quad[0] as usize],
            self.point_ids[quad[1] as usize],
            self.point_ids[quad[2] as usize],
            self.point_ids[quad[3] as usize],
        ]);
        self.faces.push(quad);
        self.face_ids.push(id);
        self.face_orig_parent.push(parent);
        self.face_is_refined.push(is_refined);
        self.face_is_transition.push(is_transition);
    }

    fn keep_face(&mut self, fi: usize) {
        self.faces.push(self.work.faces[fi]);
        self.face_ids.push(self.work.face_ids[fi]);
        self.face_orig_parent.push(self.work.face_orig_parent[fi]);
        self.face_is_refined.push(false);
        self.face_is_transition.push(self.work.face_is_transition[fi]);
    }

    fn face_interior_vertex(&mut self, fi: usize, quad: [u32; 4], s: f64, t: f64, slot: u64) -> u32 {
        let pos = self.cc.eval(self.work, fi, quad, s, t);
        let id = element_id(&[self.level_step, self.work.face_ids[fi], slot]);
        let row = combine_rows(&[
            (&self.work.point_rows[quad[0] as usize], (1.0 - s) * (1.0 - t)),
            (&self.work.point_rows[quad[1] as usize], s * (1.0 - t)),
            (&self.work.point_rows[quad[2] as usize], s * t),
            (&self.work.point_rows[quad[3] as usize], (1.0 - s) * t),
        ]);
        self.push_vertex(pos, id, row)
    }

    fn split_verts_oriented(&self, [a, b]: Edge) -> Vec<u32> {
        let key = self.work.key([a, b]);
        let (lo, verts) = &self.edge_splits[&key];
        if a == *lo {
            verts.clone()
        } else {
            verts.iter().copied().rev().collect()
        }
    }

    fn populate_edge_splits(&mut self, split_edges: &BTreeSet<Key>, mode: SubdivideMode) -> BTreeSet<Key> {
        let mut edge_endpoints: BTreeMap<Key, Edge> = BTreeMap::new();
        for quad in &self.work.faces {
            for e in sides(quad) {
                edge_endpoints.entry(self.work.key(e)).or_insert(e);
            }
        }
        let mut next_creases = BTreeSet::new();
        for (&key, &edge) in &edge_endpoints {
            if !split_edges.contains(&key) {
                if self.work.creased_edges.contains(&key) {
                    next_creases.insert(key);
                }
                continue;
            }
            let (lo, hi) = if self.work.point_ids[edge[0] as usize] < self.work.point_ids[edge[1] as usize] {
                edge.into()
            } else {
                (edge[1], edge[0])
            };
            let id_lo = self.work.point_ids[lo as usize];
            let id_hi = self.work.point_ids[hi as usize];
            let e_mid = self.cc.edge_mids[&key];
            let verts = match mode {
                SubdivideMode::X2 => {
                    let id = element_id(&[self.level_step, id_lo, id_hi, 1]);
                    let row = combine_rows(&[
                        (&self.work.point_rows[lo as usize], 0.5),
                        (&self.work.point_rows[hi as usize], 0.5),
                    ]);
                    vec![self.push_vertex(e_mid, id, row)]
                }
                SubdivideMode::X3 => {
                    let v_lo = self.cc.verts[lo as usize];
                    let v_hi = self.cc.verts[hi as usize];
                    let p1 = sym_weighted_vec3(&[(v_lo, 1.0 / 3.0), (e_mid, 2.0 / 3.0)]);
                    let p2 = sym_weighted_vec3(&[(v_hi, 1.0 / 3.0), (e_mid, 2.0 / 3.0)]);
                    let id1 = element_id(&[self.level_step, id_lo, id_hi, 1]);
                    let id2 = element_id(&[self.level_step, id_lo, id_hi, 2]);
                    let r1 = combine_rows(&[
                        (&self.work.point_rows[lo as usize], 2.0 / 3.0),
                        (&self.work.point_rows[hi as usize], 1.0 / 3.0),
                    ]);
                    let r2 = combine_rows(&[
                        (&self.work.point_rows[lo as usize], 1.0 / 3.0),
                        (&self.work.point_rows[hi as usize], 2.0 / 3.0),
                    ]);
                    vec![self.push_vertex(p1, id1, r1), self.push_vertex(p2, id2, r2)]
                }
            };
            if self.work.creased_edges.contains(&key) {
                let mut chain = Vec::with_capacity(verts.len() + 2);
                chain.push(lo);
                chain.extend_from_slice(&verts);
                chain.push(hi);
                for seg in chain.windows(2) {
                    let mut sk = [self.point_ids[seg[0] as usize], self.point_ids[seg[1] as usize]];
                    sk.sort_unstable();
                    next_creases.insert(sk);
                }
            }
            self.edge_splits.insert(key, (lo, verts));
        }
        next_creases
    }

    fn emit_3x_face(&mut self, fi: usize, mut q: [u32; 4], mask: u8) {
        let reverse = sides(&self.work.faces[fi]).any(|e| e == [q[1], q[0]]);
        let parent = self.work.face_orig_parent[fi];
        let is_ref = self.work.face_is_refined[fi];
        let is_tr = !is_ref;
        let rot = canonical_rotation(mask);
        q.rotate_left(rot);
        let [v0, v1, v2, v3] = q;
        let count = mask.count_ones();
        let e_pair = |this: &Self, a: u32, b: u32| -> [u32; 2] {
            let s = this.split_verts_oriented([a, b]);
            [s[0], s[1]]
        };

        let emit = |this: &mut Self, mut quad: [u32; 4]| {
            if reverse {
                // Keep the fan diagonal while restoring the parent winding.
                quad.swap(1, 3);
            }
            this.add_face(quad, parent, is_ref, is_tr);
        };

        match count {
            1 => {
                let [u0, w0] = e_pair(self, v0, v1);
                let p = self.face_interior_vertex(fi, q, 1.0 / 3.0, 0.5, 1);
                let r = self.face_interior_vertex(fi, q, 2.0 / 3.0, 0.5, 2);
                for quad in [[v0, u0, p, v3], [u0, w0, r, p], [w0, v1, v2, r], [v3, p, r, v2]] {
                    emit(self, quad);
                }
            }
            2 if is_opposite_pair(mask) => {
                let [u0, w0] = e_pair(self, v0, v1);
                let [u2, w2] = e_pair(self, v2, v3);
                for quad in [[v0, u0, w2, v3], [u0, w0, u2, w2], [w0, v1, v2, u2]] {
                    emit(self, quad);
                }
            }
            2 => {
                let [u0, w0] = e_pair(self, v0, v1);
                let [u1, w1] = e_pair(self, v1, v2);
                let a = self.face_interior_vertex(fi, q, 2.0 / 3.0, 1.0 / 3.0, 1);
                let d = self.face_interior_vertex(fi, q, 1.0 / 3.0, 2.0 / 3.0, 2);
                for quad in [
                    [w0, v1, u1, a],
                    [u0, w0, a, d],
                    [v0, u0, d, v3],
                    [a, u1, w1, d],
                    [d, w1, v2, v3],
                ] {
                    emit(self, quad);
                }
            }
            3 => {
                let [u0, w0] = e_pair(self, v0, v1);
                let [u1, w1] = e_pair(self, v1, v2);
                let [u2, w2] = e_pair(self, v2, v3);
                let q1 = self.face_interior_vertex(fi, q, 0.25, 1.0 / 3.0, 1);
                let q2 = self.face_interior_vertex(fi, q, 0.25, 2.0 / 3.0, 2);
                let p1 = self.face_interior_vertex(fi, q, 0.5, 1.0 / 3.0, 3);
                let p2 = self.face_interior_vertex(fi, q, 0.5, 2.0 / 3.0, 4);
                let c21 = self.face_interior_vertex(fi, q, 0.75, 1.0 / 3.0, 5);
                let c22 = self.face_interior_vertex(fi, q, 0.75, 2.0 / 3.0, 6);
                for quad in [
                    [w0, v1, u1, c21],
                    [c21, u1, w1, c22],
                    [c22, w1, v2, u2],
                    [u0, w0, c21, p1],
                    [p1, c21, c22, p2],
                    [p2, c22, u2, w2],
                    [v0, u0, p1, q1],
                    [q1, p1, p2, q2],
                    [q2, p2, w2, v3],
                    [v3, v0, q1, q2],
                ] {
                    emit(self, quad);
                }
            }
            4 => {
                let [u0, w0] = e_pair(self, v0, v1);
                let [u1, w1] = e_pair(self, v1, v2);
                let [u2, w2] = e_pair(self, v2, v3);
                let [u3, w3] = e_pair(self, v3, v0);
                let c11 = self.face_interior_vertex(fi, q, 1.0 / 3.0, 1.0 / 3.0, 1);
                let c21 = self.face_interior_vertex(fi, q, 2.0 / 3.0, 1.0 / 3.0, 2);
                let c22 = self.face_interior_vertex(fi, q, 2.0 / 3.0, 2.0 / 3.0, 3);
                let c12 = self.face_interior_vertex(fi, q, 1.0 / 3.0, 2.0 / 3.0, 4);
                for quad in [
                    [v0, u0, c11, w3],
                    [u0, w0, c21, c11],
                    [w0, v1, u1, c21],
                    [w3, c11, c12, u3],
                    [c11, c21, c22, c12],
                    [c21, u1, w1, c22],
                    [u3, c12, w2, v3],
                    [c12, c22, u2, w2],
                    [c22, w1, v2, u2],
                ] {
                    emit(self, quad);
                }
            }
            _ => unreachable!("handled mask == 0 before emit"),
        }
    }

    fn emit_2x_face(&mut self, fi: usize, mask: u8) {
        let orig = self.work.faces[fi];
        let parent = self.work.face_orig_parent[fi];
        let is_ref = self.work.face_is_refined[fi];
        let is_tr = !is_ref;
        let rot = canonical_rotation(mask);
        let mut q = orig;
        q.rotate_left(rot);
        let [v0, v1, v2, v3] = q;
        let mid = |this: &Self, a: u32, b: u32| -> u32 { this.split_verts_oriented([a, b])[0] };

        match mask.count_ones() {
            2 if is_opposite_pair(mask) => {
                let m0 = mid(self, v0, v1);
                let m2 = mid(self, v2, v3);
                for quad in [[v0, m0, m2, v3], [m0, v1, v2, m2]] {
                    self.add_face(quad, parent, is_ref, is_tr);
                }
            }
            2 => {
                let m0 = mid(self, v0, v1);
                let m1 = mid(self, v1, v2);
                let c = self.face_interior_vertex(fi, q, 0.5, 0.5, 1);
                for quad in [[m0, v1, m1, c], [v0, m0, c, v3], [c, m1, v2, v3]] {
                    self.add_face(quad, parent, is_ref, is_tr);
                }
            }
            4 => {
                let m0 = mid(self, v0, v1);
                let m1 = mid(self, v1, v2);
                let m2 = mid(self, v2, v3);
                let m3 = mid(self, v3, v0);
                let c = self.face_interior_vertex(fi, q, 0.5, 0.5, 1);
                for quad in [[v0, m0, c, m3], [m0, v1, m1, c], [c, m1, v2, m2], [m3, c, m2, v3]] {
                    self.add_face(quad, parent, is_ref, is_tr);
                }
            }
            _ => unreachable!("2x parity closure guarantees even mask"),
        }
    }
}

const fn is_opposite_pair(mask: u8) -> bool {
    mask == 0b0101 || mask == 0b1010
}

const fn canonical_rotation(mask: u8) -> usize {
    match mask {
        0b0010 | 0b1010 | 0b0110 | 0b1110 => 1,
        0b0100 | 0b1100 | 0b1101 => 2,
        0b1000 | 0b1001 | 0b1011 => 3,
        _ => 0,
    }
}

fn snap_x_symmetry(work: &mut WorkCage, orig_len: usize, mode: SubdivideMode) {
    let Some(sym) = detect_x_symmetry(work) else {
        return;
    };
    for i in 0..work.positions.len() {
        let m = sym.mirror_vert[i] as usize;
        if m == i {
            work.positions[i].x = 0.0;
        } else if i < m {
            let a = work.positions[i];
            let b = work.positions[m].with_x(-work.positions[m].x);
            // Evaluated controls may differ by one f32 rounding step. Keep authored offsets on existing points.
            let rounding = a.abs().max(b.abs()) * f64::from(f32::EPSILON);
            if m < orig_len && (mode != SubdivideMode::X3 || (a - b).abs().cmpgt(rounding).any()) {
                continue;
            }
            let p = (a + b) * 0.5;
            work.positions[i] = p;
            work.positions[m] = p.with_x(-p.x);
        }
    }
}

fn refine_once(
    work: &WorkCage,
    spec: &SubdivideRegionSpec,
    level: usize,
    base_step: u64,
    input_symmetric: bool,
) -> Result<(WorkCage, usize, bool), String> {
    let around = work.around();
    let mut split_edges: BTreeSet<Key> = BTreeSet::new();
    for (fi, quad) in work.faces.iter().enumerate() {
        if work.face_is_refined[fi] {
            for e in sides(quad) {
                split_edges.insert(work.key(e));
            }
        }
    }

    let sym = detect_x_symmetry(work);
    let (expanded, broke_sym) = if spec.mode == SubdivideMode::X2 {
        solve_2x_parity(work, &around, sym.as_ref(), &mut split_edges)?
    } else {
        (0, false)
    };

    let mut cc = compute_cc_net(work, &around, spec.smooth, spec.preserve_boundary);
    if let Some(ref s) = sym {
        for (v, &m) in s.mirror_vert.iter().enumerate() {
            if m as usize == v {
                cc.verts[v].x = 0.0;
            }
        }
        for (fi, &mf) in s.mirror_face.iter().enumerate() {
            if mf == fi {
                cc.face_centers[fi].x = 0.0;
            }
        }
        for quad in &work.faces {
            for e in sides(quad) {
                let key = work.key(e);
                if s.mirror_key(work, e) == key
                    && let Some(mid) = cc.edge_mids.get_mut(&key)
                {
                    mid.x = 0.0;
                }
            }
        }
    }

    let level_step = element_id(&[base_step, level as u64]);
    let mut builder = LevelBuilder::new(work, &cc, level_step);
    let next_creases = builder.populate_edge_splits(&split_edges, spec.mode);

    for (fi, &quad) in work.faces.iter().enumerate() {
        // Evaluate both templates in the same corner order, even when either parent was cyclically rotated.
        let quad = if spec.mode == SubdivideMode::X3
            && let Some(s) = &sym
            && let mate = s.mirror_face[fi]
            && work.face_ids[mate] < work.face_ids[fi]
        {
            work.faces[mate].map(|i| s.mirror_vert[i as usize])
        } else {
            quad
        };
        let mut mask = 0u8;
        for (k, e) in sides(&quad).enumerate() {
            if split_edges.contains(&work.key(e)) {
                mask |= 1 << k;
            }
        }
        if mask == 0 {
            builder.keep_face(fi);
        } else {
            match spec.mode {
                SubdivideMode::X3 => builder.emit_3x_face(fi, quad, mask),
                SubdivideMode::X2 => builder.emit_2x_face(fi, mask),
            }
        }
    }

    let mut next_work = WorkCage {
        positions: builder.positions,
        point_ids: builder.point_ids,
        point_rows: builder.point_rows,
        faces: builder.faces,
        face_ids: builder.face_ids,
        face_orig_parent: builder.face_orig_parent,
        face_is_refined: builder.face_is_refined,
        face_is_transition: builder.face_is_transition,
        creased_edges: next_creases,
    };
    if input_symmetric || sym.is_some() {
        snap_x_symmetry(&mut next_work, work.positions.len(), spec.mode);
    }

    Ok((next_work, expanded, broke_sym))
}

fn validate_spec(cage: &Cage, spec: &SubdivideRegionSpec) -> Result<BTreeSet<usize>, String> {
    if !(1..=MAX_LEVELS).contains(&spec.levels) {
        return Err(format!("levels must be in 1..={MAX_LEVELS}, got {}", spec.levels));
    }
    if spec.polygons.is_empty() {
        return Err("select at least one face to subdivide".into());
    }
    let non_quads: Vec<u64> = cage
        .face_sizes
        .iter()
        .enumerate()
        .filter_map(|(i, &sz)| (sz != 4).then_some(cage.face_ids[i]))
        .collect();
    if !non_quads.is_empty() {
        return Err(format!(
            "subdivide_region requires a pure-quad mesh; non-quad face IDs: {non_quads:?}"
        ));
    }
    let mut selected = BTreeSet::new();
    for &f in &spec.polygons {
        if f >= cage.face_sizes.len() {
            return Err(format!("face index {f} is out of range"));
        }
        if !selected.insert(f) {
            return Err(format!("duplicate face {}", cage.face_ids[f]));
        }
    }
    Ok(selected)
}

fn build_stencil(cage: &Cage, orig_plan: &Plan<'_>, work: WorkCage) -> Result<Stencil, String> {
    let mut orig_corner_lookup: Vec<BTreeMap<u32, u32>> = vec![BTreeMap::new(); cage.positions.len()];
    for (f, poly) in orig_plan.faces.iter().enumerate() {
        for &v in &poly.corners {
            orig_corner_lookup[v as usize].insert(f as u32, orig_plan.corner(f, v) as u32);
        }
    }

    let positions: Vec<[f32; 3]> = work
        .positions
        .iter()
        .map(|p| [p.x as f32, p.y as f32, p.z as f32])
        .collect();
    let mut corner_points = Vec::with_capacity(work.faces.len() * 4);
    let mut corner_rows = Vec::with_capacity(work.faces.len() * 4);
    let mut face_parents = Vec::with_capacity(work.faces.len());
    let face_sizes = vec![4u32; work.faces.len()];

    for (fi, quad) in work.faces.iter().enumerate() {
        let parent = work.face_orig_parent[fi] as u32;
        face_parents.push(vec![parent]);
        for &v in quad {
            corner_points.push(v);
            let mut row = Vec::with_capacity(work.point_rows[v as usize].len());
            for &(orig_v, w) in &work.point_rows[v as usize] {
                let options = &orig_corner_lookup[orig_v as usize];
                let corner_idx = options
                    .get(&parent)
                    .or_else(|| options.values().next())
                    .ok_or("missing source corner")?;
                row.push((*corner_idx, w));
            }
            corner_rows.push(row);
        }
    }

    let point_origins: Vec<Vec<u64>> = work
        .point_rows
        .iter()
        .map(|row| {
            row.iter()
                .filter(|(_, w)| *w > 0.0)
                .map(|&(orig_v, _)| cage.point_ids[orig_v as usize])
                .collect()
        })
        .collect();

    Ok(Stencil {
        cage: Cage {
            positions,
            point_ids: work.point_ids,
            corner_points,
            corner_groups: Vec::new(),
            face_sizes,
            face_ids: work.face_ids,
            face_regions: BTreeMap::new(),
        },
        point_sources: Sources::new(work.point_rows),
        point_origins,
        edge_origins: Vec::new(),
        corner_sources: Sources::new(corner_rows),
        face_parents,
        new_region: None,
    })
}

pub fn subdivide_region(cage: &Cage, spec: &SubdivideRegionSpec) -> Result<(Stencil, Value), String> {
    let orig_faces = cage.validated()?;
    if cage.corner_groups.len() != cage.corner_points.len() {
        return Err("need one group per corner".into());
    }
    let selected = validate_spec(cage, spec)?;
    let orig_plan = Plan::new(cage, orig_faces, "subdivide_region");
    let before = inspect::metrics(&orig_plan);

    let mut creased_edges = BTreeSet::new();
    for &[a, b] in &spec.creased_edges {
        if a as usize >= cage.positions.len() || b as usize >= cage.positions.len() {
            return Err("creased edge references an unknown point".into());
        }
        creased_edges.insert(orig_plan.key([a, b]));
    }

    let faces: Vec<[u32; 4]> = orig_plan
        .faces
        .iter()
        .map(|p| [p.corners[0], p.corners[1], p.corners[2], p.corners[3]])
        .collect();
    let n_pts = cage.positions.len();
    let n_faces = faces.len();

    let mut work = WorkCage {
        positions: cage
            .positions
            .iter()
            .map(|p| DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2])))
            .collect(),
        point_ids: cage.point_ids.clone(),
        point_rows: (0..n_pts as u32).map(|i| vec![(i, 1.0)]).collect(),
        faces,
        face_ids: cage.face_ids.clone(),
        face_orig_parent: (0..n_faces).collect(),
        face_is_refined: (0..n_faces).map(|i| selected.contains(&i)).collect(),
        face_is_transition: vec![false; n_faces],
        creased_edges,
    };

    let input_symmetric = detect_x_symmetry(&work).is_some();
    let base_step = element_id(&b"subdivide_region".iter().map(|&b| u64::from(b)).collect::<Vec<_>>());
    let mut total_parity_expanded = 0usize;
    let mut any_broke_sym = false;
    for level in 1..=spec.levels {
        let (next_work, expanded, broke_sym) = refine_once(&work, spec, level, base_step, input_symmetric)?;
        total_parity_expanded += expanded;
        any_broke_sym |= broke_sym;
        work = next_work;
    }

    let selected_faces: Vec<u64> = selected.iter().map(|&f| cage.face_ids[f]).collect();
    let refined_faces: Vec<u64> = work
        .face_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| work.face_is_refined[i].then_some(id))
        .collect();
    let transition_faces: Vec<u64> = work
        .face_ids
        .iter()
        .enumerate()
        .filter_map(|(i, &id)| work.face_is_transition[i].then_some(id))
        .collect();
    let new_vertices: Vec<u64> = work.point_ids[n_pts..].to_vec();

    let stencil = build_stencil(cage, &orig_plan, work)?;
    let after = stencil.cage.metrics()?;

    let mut warnings: Vec<String> = Vec::new();
    if total_parity_expanded > 0 {
        warnings.push(format!(
            "2x parity closure expanded {total_parity_expanded} additional transition face(s)"
        ));
    }
    if any_broke_sym {
        warnings.push("2x parity closure could not preserve exact X=0 symmetry for obstructed midline".into());
    }
    if let Some(aspect) = after["quad_aspect_max"].as_f64()
        && aspect > HIGH_ASPECT_WARN
    {
        warnings.push(format!("quad_aspect_max is {aspect:.2} (>{HIGH_ASPECT_WARN:.1})"));
    }

    let report = json!({
        "operation": "subdivide_region",
        "mode": spec.mode.as_str(),
        "levels": spec.levels,
        "smooth": spec.smooth,
        "preserve_boundary": spec.preserve_boundary,
        "selected_faces": selected_faces,
        "refined_faces": refined_faces,
        "transition_faces": transition_faces,
        "parity_expanded_faces": total_parity_expanded,
        "faces_before": before["polygons"],
        "faces_after": after["polygons"],
        "points_before": before["points"],
        "points_after": after["points"],
        "max_valence": after["max_valence"],
        "quad_aspect_max": after["quad_aspect_max"],
        "warnings": warnings,
        "new_vertices": new_vertices,
        "removed_vertices": [],
        "before": before,
        "after": after,
    });
    Ok((stencil, report))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn centered_grid(n: usize) -> Cage {
        let half = (n - 1) as f32 * 0.5;
        let mut positions = Vec::new();
        let mut point_ids = Vec::new();
        for y in 0..n {
            for x in 0..n {
                positions.push([x as f32 - half, y as f32 - half, 0.0]);
                point_ids.push((100 + y * n + x) as u64);
            }
        }
        let mut corner_points = Vec::new();
        let mut face_sizes = Vec::new();
        let mut face_ids = Vec::new();
        for y in 0..(n - 1) {
            for x in 0..(n - 1) {
                let i = (y * n + x) as u32;
                corner_points.extend([i, i + 1, i + n as u32 + 1, i + n as u32]);
                face_sizes.push(4);
                face_ids.push((700 + y * (n - 1) + x) as u64);
            }
        }
        let corner_groups = corner_points.clone();
        Cage {
            positions,
            point_ids,
            corner_points,
            corner_groups,
            face_sizes,
            face_ids,
            face_regions: BTreeMap::new(),
        }
    }

    fn assert_clean_all_quad(report: &Value) {
        assert_eq!(report["after"]["valid"], true);
        assert_eq!(report["after"]["tri_count"], 0);
        assert_eq!(report["after"]["ngon_count"], 0);
        assert_eq!(report["after"]["non_manifold_edges"], json!([]));
        assert_eq!(report["after"]["flipped_faces"], json!([]));
    }

    fn assert_x_symmetric(cage: &Cage) {
        for p in &cage.positions {
            let target = [-p[0], p[1], p[2]];
            let min_err = cage
                .positions
                .iter()
                .map(|q| {
                    (q[0] - target[0])
                        .abs()
                        .max((q[1] - target[1]).abs())
                        .max((q[2] - target[2]).abs())
                })
                .fold(f32::INFINITY, f32::min);
            assert!(min_err == 0.0, "asymmetric point {p:?}, min mirror err = {min_err}");
        }
    }

    #[test]
    fn single_quad_l_concave_disconnected_both_modes() {
        let grid = centered_grid(6); // 5x5 faces
        let selections: Vec<(&str, Vec<usize>)> = vec![
            ("single", vec![12]),
            ("l_shape", vec![6, 7, 11]),
            ("concave_u", vec![6, 7, 8, 11, 13]),
            ("disconnected", vec![6, 18]),
            ("open_boundary", vec![2, 7]),
        ];
        for (name, polys) in selections {
            for mode in [SubdivideMode::X3, SubdivideMode::X2] {
                let spec = SubdivideRegionSpec {
                    polygons: polys.clone(),
                    levels: 1,
                    mode,
                    smooth: true,
                    preserve_boundary: true,
                    creased_edges: Vec::new(),
                };
                let (stencil, rep) = subdivide_region(&grid, &spec).unwrap_or_else(|e| panic!("{name} {mode:?}: {e}"));
                assert_clean_all_quad(&rep);
                assert_eq!(
                    rep["after"]["loops"].as_array().expect("loops").len(),
                    rep["before"]["loops"].as_array().expect("loops").len(),
                    "{name} {mode:?} changed open_loops"
                );
                assert!(stencil.cage.face_sizes.iter().all(|&s| s == 4));
            }
        }
    }

    #[test]
    fn bit_exact_x_symmetry_across_modes_and_levels() {
        let grid = centered_grid(6); // 5x5 faces centered on X=0
        for mode in [SubdivideMode::X3, SubdivideMode::X2] {
            for levels in 1..=2 {
                let spec = SubdivideRegionSpec {
                    polygons: vec![12],
                    levels,
                    mode,
                    smooth: true,
                    preserve_boundary: true,
                    creased_edges: Vec::new(),
                };
                let (stencil, rep) = subdivide_region(&grid, &spec).expect("symmetric subdivide");
                assert_clean_all_quad(&rep);
                assert_x_symmetric(&stencil.cage);
            }
        }
    }

    #[test]
    #[allow(clippy::float_cmp)]
    fn paired_templates_share_diagonals_despite_rotated_parents() {
        let mut grid = centered_grid(5);
        grid.corner_points[4..8].rotate_left(1);
        let spec = SubdivideRegionSpec {
            polygons: vec![0, 1, 2, 3, 4, 7, 9, 10, 12, 13, 14, 15],
            levels: 1,
            mode: SubdivideMode::X3,
            smooth: true,
            preserve_boundary: true,
            creased_edges: Vec::new(),
        };
        let (stencil, report) = subdivide_region(&grid, &spec).expect("mirrored templates");
        assert_clean_all_quad(&report);
        let cage = &stencil.cage;
        let mirror = |i: u32| {
            let [x, y, z] = cage.positions[i as usize];
            cage.positions
                .iter()
                .position(|&p| p == [-x, y, z])
                .expect("mirror point") as u32
        };
        let faces: BTreeSet<_> = cage.corner_points.as_chunks::<4>().0.iter().collect();
        for q in &faces {
            let reflected = [q[0], q[3], q[2], q[1]].map(mirror);
            assert!(faces.contains(&reflected));
        }
    }

    #[test]
    fn midline_snap_distinguishes_roundoff_from_a_small_grid_offset() {
        let spec = SubdivideRegionSpec {
            polygons: vec![5, 6],
            levels: 2,
            mode: SubdivideMode::X3,
            smooth: false,
            preserve_boundary: true,
            creased_edges: Vec::new(),
        };
        for (spacing, shift, expected) in [(0.25, 3e-6, 0.), (0.001, 40e-6, 40e-6)] {
            let mut grid = centered_grid(5);
            for point in &mut grid.positions {
                *point = point.map(|x| x * spacing);
            }
            grid.positions[2][0] = shift;
            let (out, _) = subdivide_region(&grid, &spec).expect("refine a grid");
            assert_eq!(out.cage.positions[2][0].to_bits(), f32::to_bits(expected));
        }
    }
}
