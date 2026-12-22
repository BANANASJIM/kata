//! Part-agnostic directed-tree edge-curve IR, Wang 2008 double-reflection RMF, and curve modifiers.

pub mod braid;
pub mod bundle;
pub mod deform;
pub mod fair;
pub mod overlap;
pub mod rmf;
pub mod sub_strands;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use glam::{DVec3, Vec3};
use kata_model::{Attribute, Carry, Level, Mesh, Values};

pub const DEFAULT_CURVE_WIDTH: f32 = 0.02;
pub const DEFAULT_CURVE_THICKNESS: f32 = 0.005;
const MIN_EDGE_LEN: f64 = 1e-9;

#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub const fn to_f32(value: f64) -> f32 {
    value as f32
}

#[must_use]
pub const fn to_f32_3(value: [f64; 3]) -> [f32; 3] {
    [to_f32(value[0]), to_f32(value[1]), to_f32(value[2])]
}

/// Directed-tree curve graph parsed from an edge-curve `Mesh`.
#[derive(Clone, Debug)]
pub struct CurveGraph {
    pub positions: Vec<DVec3>,
    pub widths: Vec<f32>,
    pub thicknesses: Vec<f32>,
    pub twists: Vec<f32>,
    pub normals: Vec<DVec3>,
    pub has_normals: bool,
    pub edges: Vec<[usize; 2]>,
    pub edge_regions: BTreeMap<String, Vec<bool>>,
    pub in_deg: Vec<usize>,
    pub out_edges: Vec<Vec<usize>>,
    pub out_edge_ids: Vec<Vec<usize>>,
    pub roots: Vec<usize>,
}

/// One maximal unbranched directed segment between `degree != 2` endpoints (roots, junctions, tips).
#[derive(Clone, Debug)]
pub struct Segment {
    pub vertices: Vec<usize>,
    pub edge_indices: Vec<usize>,
    pub parent_segment: Option<usize>,
}

/// Extracted single directed path from root to tip (for unbranched operations or path queries).
#[derive(Clone, Debug)]
pub struct Chain {
    pub vertices: Vec<usize>,
    pub edge_indices: Vec<usize>,
}

fn read_point_f32(mesh: &Mesh, name: &str, default: f32, nonnegative: bool) -> Result<Vec<f32>, String> {
    let n = mesh.positions.len();
    let Some(attr) = mesh.attributes.get(name) else {
        return Ok(vec![default; n]);
    };
    if attr.width != 1 {
        return Err(format!("{name} must have width 1, got {}", attr.width));
    }
    let Some(vals) = attr.as_floats() else {
        return Err(format!("{name} must hold float32 values"));
    };
    if vals.len() != n {
        return Err(format!("{name} has {} rows; expected {n}", vals.len()));
    }
    if vals.iter().any(|v| !v.is_finite()) {
        return Err(format!("{name} contains non-finite values"));
    }
    if nonnegative && vals.iter().any(|&v| v < 0.0) {
        return Err(format!("{name} must be nonnegative"));
    }
    Ok(vals.to_vec())
}

fn read_point_normals(mesh: &Mesh) -> Result<(Vec<DVec3>, bool), String> {
    let n = mesh.positions.len();
    let Some(attr) = mesh.attributes.get("curve_normal") else {
        return Ok((vec![DVec3::ZERO; n], false));
    };
    if attr.width != 3 {
        return Err(format!("curve_normal must have width 3, got {}", attr.width));
    }
    let Some(vals) = attr.as_floats() else {
        return Err("curve_normal must hold float32 values".into());
    };
    if vals.len() != n * 3 {
        return Err(format!("curve_normal has {} rows; expected {n}", vals.len() / 3));
    }
    let mut out = Vec::with_capacity(n);
    for (i, chunk) in vals.as_chunks::<3>().0.iter().enumerate() {
        let v = DVec3::new(f64::from(chunk[0]), f64::from(chunk[1]), f64::from(chunk[2]));
        if !v.is_finite() {
            return Err(format!("curve_normal[{i}] must be finite"));
        }
        out.push(v.try_normalize().unwrap_or(DVec3::ZERO));
    }
    Ok((out, true))
}

fn read_directed_edges(mesh: &Mesh) -> Result<Vec<[usize; 2]>, String> {
    let n = mesh.positions.len();
    let Some(attr) = mesh.attributes.get("point") else {
        return Err("curve geometry must contain edge['point'] directed edges".into());
    };
    if attr.level != Level::Edge {
        return Err("attributes['point'] must be edge-level".into());
    }
    let mut id_to_row: HashMap<u64, usize> = HashMap::with_capacity(n);
    if let Some(ids) = &mesh.point_ids {
        for (row, &pid) in ids.iter().enumerate() {
            id_to_row.entry(pid).or_insert(row);
        }
    }
    let mut edges = Vec::new();
    if let Some(edge_ids) = &attr.edges
        && !id_to_row.is_empty()
    {
        edges.reserve(edge_ids.len());
        for (ei, &[u_id, v_id]) in edge_ids.iter().enumerate() {
            let Some(&u) = id_to_row.get(&u_id) else {
                return Err(format!("edge {ei} references unknown point ID {u_id}"));
            };
            let Some(&v) = id_to_row.get(&v_id) else {
                return Err(format!("edge {ei} references unknown point ID {v_id}"));
            };
            edges.push([u, v]);
        }
        return Ok(edges);
    }
    match &attr.values {
        Values::I32(vals) if attr.width == 2 => {
            edges.reserve(vals.len() / 2);
            for (ei, pair) in vals.as_chunks::<2>().0.iter().enumerate() {
                let u = usize::try_from(pair[0]).map_err(|_| format!("edge {ei} has negative index {}", pair[0]))?;
                let v = usize::try_from(pair[1]).map_err(|_| format!("edge {ei} has negative index {}", pair[1]))?;
                if u >= n || v >= n {
                    return Err(format!(
                        "edge {ei} references vertex out of range ({u}, {v}) for {n} points"
                    ));
                }
                edges.push([u, v]);
            }
            Ok(edges)
        }
        _ => Err("edge['point'] must have width 2 integer indices or point ID pairs".into()),
    }
}

fn read_edge_regions(mesh: &Mesh, edges: &[[usize; 2]]) -> BTreeMap<String, Vec<bool>> {
    let mut regions = BTreeMap::new();
    let mut id_to_row: HashMap<u64, usize> = HashMap::with_capacity(mesh.positions.len());
    if let Some(ids) = &mesh.point_ids {
        for (row, &pid) in ids.iter().enumerate() {
            id_to_row.entry(pid).or_insert(row);
        }
    }
    let mut undirected_to_edges: HashMap<[usize; 2], Vec<usize>> = HashMap::with_capacity(edges.len());
    for (ei, &[u, v]) in edges.iter().enumerate() {
        let key = if u <= v { [u, v] } else { [v, u] };
        undirected_to_edges.entry(key).or_default().push(ei);
    }

    for (name, attr) in &mesh.attributes {
        if attr.level != Level::Edge || !name.starts_with("region/") {
            continue;
        }
        let mut mask = vec![false; edges.len()];
        let Some(edge_ids) = &attr.edges else {
            continue;
        };
        let flags: Vec<bool> = match &attr.values {
            Values::I32(v) => v.iter().map(|&x| x != 0).collect(),
            Values::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
        };
        for (&[a_id, b_id], &flag) in edge_ids.iter().zip(&flags) {
            if !flag {
                continue;
            }
            let (Some(&a), Some(&b)) = (id_to_row.get(&a_id), id_to_row.get(&b_id)) else {
                continue;
            };
            let key = if a <= b { [a, b] } else { [b, a] };
            if let Some(indices) = undirected_to_edges.get(&key) {
                for &ei in indices {
                    mask[ei] = true;
                }
            }
        }
        if mask.iter().any(|&b| b) {
            regions.insert(name.clone(), mask);
        }
    }
    regions
}

impl CurveGraph {
    /// Parse and validate a directed-forest edge-curve `Mesh`.
    pub fn from_mesh(mesh: &Mesh) -> Result<Self, String> {
        let n = mesh.positions.len();
        if n < 2 {
            return Err("curve geometry must have at least two points".into());
        }
        let mut positions = Vec::with_capacity(n);
        for (i, &p) in mesh.positions.iter().enumerate() {
            let v = DVec3::new(f64::from(p[0]), f64::from(p[1]), f64::from(p[2]));
            if !v.is_finite() {
                return Err(format!("curve point {i} has non-finite coordinates"));
            }
            positions.push(v);
        }
        let edges = read_directed_edges(mesh)?;
        if edges.is_empty() {
            return Err("curve geometry must contain at least one edge".into());
        }
        let widths = read_point_f32(mesh, "curve_width", DEFAULT_CURVE_WIDTH, true)?;
        let thicknesses = read_point_f32(mesh, "curve_thickness", DEFAULT_CURVE_THICKNESS, true)?;
        let twists = read_point_f32(mesh, "curve_twist", 0.0, false)?;
        let (normals, has_normals) = read_point_normals(mesh)?;
        let edge_regions = read_edge_regions(mesh, &edges);

        Self::from_parts(
            positions,
            widths,
            thicknesses,
            twists,
            normals,
            has_normals,
            edges,
            edge_regions,
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub fn from_parts(
        positions: Vec<DVec3>,
        widths: Vec<f32>,
        thicknesses: Vec<f32>,
        twists: Vec<f32>,
        normals: Vec<DVec3>,
        has_normals: bool,
        edges: Vec<[usize; 2]>,
        edge_regions: BTreeMap<String, Vec<bool>>,
    ) -> Result<Self, String> {
        let n = positions.len();
        if edges.is_empty() {
            return Err("curve graph must contain at least one edge".into());
        }
        if widths.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err("curve_width must be finite and nonnegative".into());
        }
        if thicknesses.iter().any(|&v| !v.is_finite() || v < 0.0) {
            return Err("curve_thickness must be finite and nonnegative".into());
        }
        let mut in_deg = vec![0_usize; n];
        let mut out_edges = vec![Vec::new(); n];
        let mut out_edge_ids = vec![Vec::new(); n];
        let mut seen = BTreeSet::new();
        for (ei, &[u, v]) in edges.iter().enumerate() {
            if u >= n || v >= n {
                return Err(format!(
                    "edge {ei} references vertex out of range ({u}, {v}) for {n} points"
                ));
            }
            if u == v {
                return Err(format!("edge {ei} is a self-loop on vertex {u}"));
            }
            if !seen.insert((u, v)) {
                return Err(format!("duplicate directed edge ({u}, {v})"));
            }
            in_deg[v] += 1;
            if in_deg[v] > 1 {
                return Err(format!(
                    "curve topology must be a directed forest: vertex {v} has in-degree {} > 1",
                    in_deg[v]
                ));
            }
            out_edges[u].push(v);
            out_edge_ids[u].push(ei);
        }

        let roots: Vec<usize> = (0..n).filter(|&u| in_deg[u] == 0 && !out_edges[u].is_empty()).collect();
        let active_verts = (0..n).filter(|&u| in_deg[u] > 0 || !out_edges[u].is_empty()).count();
        if roots.is_empty() {
            return Err("curve topology contains a cycle with no root vertex".into());
        }
        // BFS from all roots to verify acyclicity (every active vertex reached exactly once).
        let mut visited = vec![false; n];
        let mut queue = VecDeque::new();
        let mut reached = 0_usize;
        for &r in &roots {
            visited[r] = true;
            queue.push_back(r);
        }
        while let Some(u) = queue.pop_front() {
            reached += 1;
            for &v in &out_edges[u] {
                if visited[v] {
                    return Err(format!("curve topology contains a cycle at vertex {v}"));
                }
                visited[v] = true;
                queue.push_back(v);
            }
        }
        if reached != active_verts {
            return Err("curve topology contains a disconnected cycle with no root".into());
        }

        Ok(Self {
            positions,
            widths,
            thicknesses,
            twists,
            normals,
            has_normals,
            edges,
            edge_regions,
            in_deg,
            out_edges,
            out_edge_ids,
            roots,
        })
    }

    /// Returns `true` if any vertex has `out_degree >= 2`.
    #[must_use]
    pub fn has_branches(&self) -> bool {
        self.out_edges.iter().any(|children| children.len() >= 2)
    }

    /// Returns vertices sorted in root-to-tip topological order (each tree root before its descendants).
    #[must_use]
    pub fn topological_order(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.positions.len());
        let mut queue: VecDeque<usize> = self.roots.iter().copied().collect();
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in &self.out_edges[u] {
                queue.push_back(v);
            }
        }
        order
    }

    /// Decomposes the directed forest into maximal unbranched segments between `degree != 2` vertices.
    ///
    /// Parent segments always precede their child segments in the returned vector.
    #[must_use]
    pub fn segments(&self) -> Vec<Segment> {
        let mut segments = Vec::new();
        let mut stack: Vec<(usize, Option<usize>)> = self.roots.iter().rev().map(|&r| (r, None)).collect();
        while let Some((start, parent_seg)) = stack.pop() {
            let children = &self.out_edges[start];
            let child_eids = &self.out_edge_ids[start];
            let mut next_starts = Vec::new();
            for (&first_next, &first_eid) in children.iter().zip(child_eids.iter()) {
                let mut verts = vec![start, first_next];
                let mut eids = vec![first_eid];
                let mut cur = first_next;
                while self.in_deg[cur] == 1 && self.out_edges[cur].len() == 1 {
                    let nxt = self.out_edges[cur][0];
                    let eid = self.out_edge_ids[cur][0];
                    verts.push(nxt);
                    eids.push(eid);
                    cur = nxt;
                }
                let seg_idx = segments.len();
                segments.push(Segment {
                    vertices: verts,
                    edge_indices: eids,
                    parent_segment: parent_seg,
                });
                if !self.out_edges[cur].is_empty() {
                    next_starts.push((cur, Some(seg_idx)));
                }
            }
            for item in next_starts.into_iter().rev() {
                stack.push(item);
            }
        }
        segments
    }

    /// Extracts unbranched single chains; fails if any vertex has `out_degree >= 2`.
    pub fn unbranched_chains(&self) -> Result<Vec<Chain>, String> {
        for (v, children) in self.out_edges.iter().enumerate() {
            if children.len() >= 2 {
                return Err(format!(
                    "unbranched single chains required; vertex {v} has out-degree {}",
                    children.len()
                ));
            }
        }
        let mut chains = Vec::with_capacity(self.roots.len());
        for &root in &self.roots {
            let mut vertices = vec![root];
            let mut edge_indices = Vec::new();
            let mut cur = root;
            while let Some(&nxt) = self.out_edges[cur].first() {
                edge_indices.push(self.out_edge_ids[cur][0]);
                vertices.push(nxt);
                cur = nxt;
            }
            chains.push(Chain { vertices, edge_indices });
        }
        Ok(chains)
    }

    /// Computes `(s_root, u_norm)` for every vertex: cumulative arc length from root and smooth `[0, 1]` parameter.
    ///
    /// At every root `u = 0.0`, at every leaf tip `u = 1.0`, and across junctions `u` is single-valued and strictly
    /// monotonic toward every descendant leaf.
    #[must_use]
    pub fn vertex_arc_parameters(&self) -> (Vec<f64>, Vec<f64>) {
        let n = self.positions.len();
        let order = self.topological_order();
        let mut s_root = vec![0.0_f64; n];
        for &u in &order {
            for &v in &self.out_edges[u] {
                s_root[v] = s_root[u] + self.positions[u].distance(self.positions[v]);
            }
        }
        let mut dist_to_tip = vec![0.0_f64; n];
        for &u in order.iter().rev() {
            let mut max_d = 0.0_f64;
            for &v in &self.out_edges[u] {
                let d = self.positions[u].distance(self.positions[v]) + dist_to_tip[v];
                if d > max_d {
                    max_d = d;
                }
            }
            dist_to_tip[u] = max_d;
        }
        let mut u_norm = vec![0.0_f64; n];
        for i in 0..n {
            let total = s_root[i] + dist_to_tip[i];
            u_norm[i] = if total > MIN_EDGE_LEN {
                (s_root[i] / total).clamp(0.0, 1.0)
            } else {
                0.0
            };
        }
        (s_root, u_norm)
    }

    /// Computes edge lengths along each directed edge `(u, v)`.
    #[must_use]
    pub fn edge_lengths(&self) -> Vec<f64> {
        self.edges
            .iter()
            .map(|&[u, v]| self.positions[u].distance(self.positions[v]))
            .collect()
    }

    /// Restores every directed edge length from root to tip while keeping roots fixed.
    pub fn restore_edge_lengths(&mut self, rest_lengths: &[f64]) {
        let order = self.topological_order();
        for &u in &order {
            let p_u = self.positions[u];
            for (&v, &eid) in self.out_edges[u].iter().zip(self.out_edge_ids[u].iter()) {
                let rest = rest_lengths[eid];
                if rest <= MIN_EDGE_LEN {
                    self.positions[v] = p_u;
                    continue;
                }
                let dir = self.positions[v] - p_u;
                if let Some(unit) = dir.try_normalize() {
                    self.positions[v] = p_u + unit * rest;
                }
            }
        }
    }

    /// Serializes this curve graph back into a validated directed-tree edge-curve `Mesh`.
    pub fn to_mesh(&self) -> Result<Mesh, String> {
        self.to_mesh_with_point_ids(None)
    }

    /// Serializes this curve graph back into a validated `Mesh`, optionally preserving existing stable point IDs.
    #[allow(clippy::too_many_lines)]
    pub fn to_mesh_with_point_ids(&self, preserved_point_ids: Option<&[u64]>) -> Result<Mesh, String> {
        let n = self.positions.len();
        let e = self.edges.len();
        if n == 0 || e == 0 {
            return Err("curve graph produced zero edges".into());
        }
        let point_ids: Vec<u64> = match preserved_point_ids {
            Some(ids) if ids.len() == n => ids.to_vec(),
            _ => (0..n as u64).collect(),
        };
        let positions: Vec<[f32; 3]> = self
            .positions
            .iter()
            .map(|p| {
                let v = p.as_vec3();
                if v.is_finite() { v.to_array() } else { [0.0; 3] }
            })
            .collect();
        let fallback_frames = (!self.has_normals || self.normals.iter().any(|nrm| nrm.length_squared() <= 1e-12))
            .then(|| rmf::compute_vertex_rmf(self));
        let mut normals_flat = Vec::with_capacity(n * 3);
        for (i, &nrm) in self.normals.iter().enumerate() {
            let resolved = nrm
                .try_normalize()
                .or_else(|| fallback_frames.as_ref().map(|frames| frames[i].normal))
                .unwrap_or(DVec3::Z);
            normals_flat.extend_from_slice(&resolved.as_vec3().to_array());
        }
        let mut edge_values = Vec::with_capacity(e * 2);
        let mut edge_ids = Vec::with_capacity(e);
        for &[u, v] in &self.edges {
            edge_values.push(i32::try_from(u).map_err(|err| err.to_string())?);
            edge_values.push(i32::try_from(v).map_err(|err| err.to_string())?);
            edge_ids.push([point_ids[u], point_ids[v]]);
        }

        let mut attributes = BTreeMap::new();
        attributes.insert(
            "point".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::Derive,
                width: 2,
                values: Values::I32(edge_values.into()),
                edges: Some(edge_ids.into()),
            },
        );
        attributes.insert(
            "curve_width".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 1,
                values: Values::F32(self.widths.clone().into()),
                edges: None,
            },
        );
        attributes.insert(
            "curve_thickness".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 1,
                values: Values::F32(self.thicknesses.clone().into()),
                edges: None,
            },
        );
        attributes.insert(
            "curve_twist".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 1,
                values: Values::F32(self.twists.clone().into()),
                edges: None,
            },
        );
        attributes.insert(
            "curve_normal".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(normals_flat.into()),
                edges: None,
            },
        );

        let sorted_edge_ids: Vec<[u64; 2]> = self
            .edges
            .iter()
            .map(|&[u, v]| {
                let (a, b) = (point_ids[u], point_ids[v]);
                if a <= b { [a, b] } else { [b, a] }
            })
            .collect();
        for (name, mask) in &self.edge_regions {
            if mask.len() == e && mask.iter().any(|&b| b) {
                let vals: Vec<i32> = mask.iter().map(|&b| i32::from(b)).collect();
                attributes.insert(
                    name.clone(),
                    Attribute {
                        level: Level::Edge,
                        carry: Carry::EdgeSplit,
                        width: 1,
                        values: Values::I32(vals.into()),
                        edges: Some(sorted_edge_ids.clone().into()),
                    },
                );
            }
        }

        let mesh = Mesh {
            positions: positions.into(),
            indices: Vec::new().into(),
            polygon_sizes: Some(Vec::new().into()),
            point_ids: Some(point_ids.into()),
            face_ids: Some(Vec::new().into()),
            attributes,
            ..Mesh::default()
        };
        mesh.validate()?;
        Ok(mesh)
    }
}

/// Computes an arbitrary unit vector orthogonal to `tangent` without relying on a single pole axis.
#[must_use]
pub fn stable_orthogonal(tangent: DVec3) -> DVec3 {
    let t = tangent.try_normalize().unwrap_or(DVec3::NEG_Y);
    let ref_axis = if t.z.abs() < 0.9 { DVec3::Z } else { DVec3::X };
    let proj = ref_axis - t * ref_axis.dot(t);
    proj.try_normalize().unwrap_or_else(|| {
        let alt = Vec3::new(to_f32(t.x), to_f32(t.y), to_f32(t.z)).any_orthonormal_vector();
        DVec3::new(f64::from(alt.x), f64::from(alt.y), f64::from(alt.z))
    })
}

/// Smoothstep in `[0, 1]`.
#[must_use]
pub fn smoothstep(edge0: f64, edge1: f64, x: f64) -> f64 {
    if (edge1 - edge0).abs() <= 1e-12 {
        return if x >= edge1 { 1.0 } else { 0.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * 2.0f64.mul_add(-t, 3.0)
}

/// Deterministic `SplitMix64` PRNG for repeatable procedural curve sampling.
pub(crate) struct SplitMix64(u64);

impl SplitMix64 {
    pub(crate) const fn new(seed: u64) -> Self {
        Self(seed.wrapping_add(0x9E37_79B9_7F4A_7C15))
    }

    pub(crate) const fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    #[allow(clippy::cast_precision_loss)]
    pub(crate) fn next_unit(&mut self) -> f64 {
        let bits = self.next_u64() >> 11;
        (bits as f64) * (1.0 / ((1_u64 << 53) as f64))
    }

    pub(crate) fn range(&mut self, lo: f64, hi: f64) -> f64 {
        (hi - lo).mul_add(self.next_unit(), lo)
    }
}
