//! Part-agnostic directed-tree edge-curve IR, Wang 2008 double-reflection RMF, and curve modifiers.

pub mod align;
pub mod braid;
pub mod bundle;
pub mod clump;
pub mod deform;
pub mod fair;
pub mod indent;
pub mod interpolate;
pub mod knot;
pub mod overlap;
pub mod rmf;
pub mod sub_strands;
pub mod wrap;

use std::collections::{BTreeMap, BTreeSet, HashMap, VecDeque};

use glam::{DQuat, DVec3, Vec3};
use kata_model::{Attribute, Carry, Level, Mesh, Morph, SkinRows, Values, bare_name, insert_column};

pub const DEFAULT_CURVE_WIDTH: f32 = 0.02;
pub const DEFAULT_CURVE_THICKNESS: f32 = 0.005;
/// Point column that is 1 where `curve_width` is the full width of a strand that is still to narrow towards its tip.
pub const UNTAPERED: &str = "curve_untapered";
/// Point column that is 1 where a strand's curve runs down its outside, so that its thickness goes inward from there.
pub const OUTSIDE: &str = "curve_outside";
/// Point columns with a strand's own say about its tip.
///
/// From which share of the length it narrows, and which share of its width is left at the tip. They hold 1 more than that, for 0 is what a strand has that says nothing, such as one that
/// comes from another part without the column.
pub const TAPER_FROM: &str = "curve_taper_from";
pub const TIP_WIDTH: &str = "curve_tip_width";
/// Point column with the outline of a strand's end: up to [`CUT_CORNERS`] pairs of a share of the width and one of the
/// length, which is 0 where there are no more.
pub const CUT: &str = "curve_cut";
pub const CUT_CORNERS: usize = 6;
pub const MAX_CURVATURE_AMP: f64 = 0.85;
const MIN_EDGE_LEN: f64 = 1e-9;

/// Thickness of a 1 m wide strand and the power with which it falls: thin strands are nearly round, wide ones flatter.
/// Measured on sculpted strands 2 mm to 80 mm wide.
const THICKNESS: [f64; 2] = [0.22, 0.8];
/// Share of its thickness that a strand has at its root, and the share of its length below which it has all of it: near
/// the root strands lie flat side by side, and the gaps between them open further down.
const ROOT: [f64; 2] = [0.25, 0.4];
/// Share left at the tip, which is blade-like, and the share of its length from which it thins.
const TIP: [f64; 2] = [0.4, 0.5];

/// Default thickness for a strand `width` metres wide when none is given.
#[must_use]
pub fn natural_thickness(width: f64) -> f64 {
    THICKNESS[0] * pxfm::f_pow(width, THICKNESS[1])
}

/// Share of its thickness that a strand has at `share` of its length from the root.
#[must_use]
pub fn fullness(share: f64) -> f64 {
    let risen = (1.0 - ROOT[0]).mul_add(crate::loft::step(0.0, ROOT[1], share), ROOT[0]);
    risen * (1.0 - TIP[0]).mul_add(-crate::loft::step(TIP[1], 1.0, share), 1.0)
}

#[allow(clippy::cast_possible_truncation)]
#[must_use]
pub const fn to_f32(value: f64) -> f32 {
    value as f32
}

#[must_use]
pub const fn to_f32_3(value: [f64; 3]) -> [f32; 3] {
    [to_f32(value[0]), to_f32(value[1]), to_f32(value[2])]
}

/// Non-region edge-level attribute stored in `CurveGraph` edge order.
#[derive(Clone, Debug)]
pub struct EdgeAttr {
    pub carry: Carry,
    pub width: usize,
    pub values: Values,
}

/// Directed-tree curve graph parsed from an edge-curve `Mesh` with flat CSR adjacency and full attribute carry.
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
    /// CSR vertex offsets (length `positions.len() + 1`).
    pub out_offsets: Vec<usize>,
    /// CSR outgoing target vertex indices (length `edges.len()`).
    pub out_targets: Vec<usize>,
    /// CSR outgoing edge indices aligned with `out_targets` (length `edges.len()`).
    pub out_edge_ids: Vec<usize>,
    pub roots: Vec<usize>,
    pub point_ids: Option<Vec<u64>>,
    pub extra_point_attrs: BTreeMap<String, Attribute>,
    pub extra_edge_attrs: BTreeMap<String, EdgeAttr>,
    pub morphs: Vec<(String, Morph)>,
    pub joints: Option<SkinRows<u16>>,
    pub weights: Option<SkinRows<f32>>,
    pub part_attrs: BTreeMap<String, Attribute>,
    pub material: Option<String>,
    pub layer: Option<i32>,
    pub smooth_grazing: Option<bool>,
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

enum PointAttrAccum {
    F32 { carry: Carry, width: usize, data: Vec<f32> },
    I32 { carry: Carry, width: usize, data: Vec<i32> },
}

struct MorphAccum {
    name: String,
    positions: Vec<[f32; 3]>,
    normals: Option<Vec<[f32; 3]>>,
}

/// Accumulates carried custom point attributes, morph deltas, and skin weights across topology-changing curve ops.
pub struct PointCarryBuilder {
    attrs: BTreeMap<String, PointAttrAccum>,
    morphs: Vec<MorphAccum>,
    skin_width: Option<usize>,
    joints: Vec<u16>,
    weights: Vec<f32>,
}

impl PointCarryBuilder {
    #[must_use]
    pub fn from_graph(graph: &CurveGraph) -> Self {
        let mut attrs = BTreeMap::new();
        for (name, attr) in &graph.extra_point_attrs {
            let accum = match &attr.values {
                Values::F32(_) => PointAttrAccum::F32 {
                    carry: attr.carry,
                    width: attr.width,
                    data: Vec::new(),
                },
                Values::I32(_) => PointAttrAccum::I32 {
                    carry: attr.carry,
                    width: attr.width,
                    data: Vec::new(),
                },
            };
            attrs.insert(name.clone(), accum);
        }
        let morphs = graph
            .morphs
            .iter()
            .map(|(name, m)| MorphAccum {
                name: name.clone(),
                positions: Vec::new(),
                normals: m.normals.as_ref().map(|_| Vec::new()),
            })
            .collect();
        let skin_width = match (&graph.joints, &graph.weights) {
            (Some(j), Some(w)) if j.width == w.width && j.width > 0 => Some(j.width),
            _ => None,
        };
        Self {
            attrs,
            morphs,
            skin_width,
            joints: Vec::new(),
            weights: Vec::new(),
        }
    }

    /// Appends an exact copy of vertex `v` from `graph`.
    pub fn push_copy(&mut self, graph: &CurveGraph, v: usize) {
        for (name, accum) in &mut self.attrs {
            let src = &graph.extra_point_attrs[name];
            match (accum, &src.values) {
                (PointAttrAccum::F32 { width, data, .. }, Values::F32(vals)) => {
                    let start = v * *width;
                    data.extend_from_slice(&vals[start..start + *width]);
                }
                (PointAttrAccum::I32 { width, data, .. }, Values::I32(vals)) => {
                    let start = v * *width;
                    data.extend_from_slice(&vals[start..start + *width]);
                }
                _ => {}
            }
        }
        for (dst, (_, src_m)) in self.morphs.iter_mut().zip(&graph.morphs) {
            dst.positions.push(src_m.positions[v]);
            if let (Some(dn), Some(sn)) = (&mut dst.normals, &src_m.normals) {
                dn.push(sn[v]);
            }
        }
        if let (Some(w), Some(j_rows), Some(w_rows)) = (self.skin_width, &graph.joints, &graph.weights) {
            let start = v * w;
            self.joints.extend_from_slice(&j_rows.values[start..start + w]);
            self.weights.extend_from_slice(&w_rows.values[start..start + w]);
        }
    }

    /// Appends a linearly interpolated sample `(1 - alpha) * va + alpha * vb` (nearest for discrete/integer attrs).
    pub fn push_linear(&mut self, graph: &CurveGraph, va: usize, vb: usize, alpha: f64) {
        self.push_weighted(graph, &[(va, 1.0 - alpha), (vb, alpha)]);
    }

    /// Appends a weighted combination of source vertices (linear for continuous floats, max-weight nearest for discrete).
    pub fn push_weighted(&mut self, graph: &CurveGraph, samples: &[(usize, f64)]) {
        if samples.is_empty() {
            return;
        }
        let dominant_v = samples
            .iter()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .map_or(samples[0].0, |&(v, _)| v);

        for (name, accum) in &mut self.attrs {
            let src = &graph.extra_point_attrs[name];
            match (accum, &src.values) {
                (PointAttrAccum::F32 { carry, width, data }, Values::F32(vals)) => {
                    let w = *width;
                    if *carry == Carry::KeepId {
                        data.resize(data.len() + w, 0.);
                    } else if matches!(carry, Carry::Linear | Carry::LinearInIsland) {
                        for c in 0..w {
                            let mut sum = 0.0_f64;
                            for &(v, wt) in samples {
                                sum = wt.mul_add(f64::from(vals[v * w + c]), sum);
                            }
                            data.push(to_f32(sum));
                        }
                    } else {
                        let start = dominant_v * w;
                        data.extend_from_slice(&vals[start..start + w]);
                    }
                }
                (PointAttrAccum::I32 { width, data, .. }, Values::I32(vals)) => {
                    if src.carry == Carry::KeepId {
                        data.resize(data.len() + *width, 0);
                    } else {
                        let start = dominant_v * *width;
                        data.extend_from_slice(&vals[start..start + *width]);
                    }
                }
                _ => {}
            }
        }

        for (dst, (_, src_m)) in self.morphs.iter_mut().zip(&graph.morphs) {
            let mut acc_p = DVec3::ZERO;
            for &(v, wt) in samples {
                acc_p += Vec3::from(src_m.positions[v]).as_dvec3() * wt;
            }
            dst.positions.push(acc_p.as_vec3().to_array());
            if let (Some(dn), Some(sn)) = (&mut dst.normals, &src_m.normals) {
                let mut acc_n = DVec3::ZERO;
                for &(v, wt) in samples {
                    acc_n += Vec3::from(sn[v]).as_dvec3() * wt;
                }
                dn.push(acc_n.as_vec3().to_array());
            }
        }

        if let (Some(w), Some(j_rows), Some(w_rows)) = (self.skin_width, &graph.joints, &graph.weights) {
            let mut merged: Vec<(u16, f64)> = Vec::new();
            for &(v, wt) in samples {
                if wt <= 0.0 {
                    continue;
                }
                let start = v * w;
                for c in 0..w {
                    let weight = f64::from(w_rows.values[start + c]) * wt;
                    if weight <= 0.0 {
                        continue;
                    }
                    let joint = j_rows.values[start + c];
                    if let Some((_, slot)) = merged.iter_mut().find(|(j, _)| *j == joint) {
                        *slot += weight;
                    } else {
                        merged.push((joint, weight));
                    }
                }
            }
            if merged.is_empty() {
                let start = dominant_v * w;
                self.joints.extend_from_slice(&j_rows.values[start..start + w]);
                self.weights.extend_from_slice(&w_rows.values[start..start + w]);
            } else {
                merged.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
                merged.truncate(w);
                let total: f64 = merged.iter().map(|(_, wt)| *wt).sum();
                let inv = if total > 1e-12 { 1.0 / total } else { 0.0 };
                for c in 0..w {
                    if let Some(&(j, wt)) = merged.get(c) {
                        self.joints.push(j);
                        self.weights.push(to_f32(wt * inv));
                    } else {
                        self.joints.push(0);
                        self.weights.push(0.0);
                    }
                }
            }
        }
    }

    /// Consumes the builder into ready-to-attach `CurveGraph` point attributes, morphs, and skin columns.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn finish(
        self,
    ) -> (
        BTreeMap<String, Attribute>,
        Vec<(String, Morph)>,
        Option<SkinRows<u16>>,
        Option<SkinRows<f32>>,
    ) {
        let mut attrs = BTreeMap::new();
        for (name, accum) in self.attrs {
            let attr = match accum {
                PointAttrAccum::F32 { carry, width, data } => Attribute {
                    level: Level::Point,
                    carry,
                    width,
                    values: Values::F32(data.into()),
                    edges: None,
                },
                PointAttrAccum::I32 { carry, width, data } => Attribute {
                    level: Level::Point,
                    carry,
                    width,
                    values: Values::I32(data.into()),
                    edges: None,
                },
            };
            attrs.insert(name, attr);
        }
        let morphs = self
            .morphs
            .into_iter()
            .map(|m| {
                (
                    m.name,
                    Morph {
                        positions: m.positions.into(),
                        normals: m.normals.map(Into::into),
                    },
                )
            })
            .collect();
        let (joints, weights) = match self.skin_width {
            Some(width) => (
                Some(SkinRows {
                    width,
                    values: self.joints.into(),
                }),
                Some(SkinRows {
                    width,
                    values: self.weights.into(),
                }),
            ),
            None => (None, None),
        };
        (attrs, morphs, joints, weights)
    }
}

enum EdgeAttrAccum {
    F32 { carry: Carry, width: usize, data: Vec<f32> },
    I32 { carry: Carry, width: usize, data: Vec<i32> },
}

/// Accumulates carried custom non-region edge attributes across topology-changing curve ops.
pub struct EdgeCarryBuilder {
    attrs: BTreeMap<String, EdgeAttrAccum>,
}

impl EdgeCarryBuilder {
    #[must_use]
    pub fn from_graph(graph: &CurveGraph) -> Self {
        let mut attrs = BTreeMap::new();
        for (name, attr) in &graph.extra_edge_attrs {
            let accum = match &attr.values {
                Values::F32(_) => EdgeAttrAccum::F32 {
                    carry: attr.carry,
                    width: attr.width,
                    data: Vec::new(),
                },
                Values::I32(_) => EdgeAttrAccum::I32 {
                    carry: attr.carry,
                    width: attr.width,
                    data: Vec::new(),
                },
            };
            attrs.insert(name.clone(), accum);
        }
        Self { attrs }
    }

    /// Appends an exact copy of source edge `src_eid` from `graph`.
    pub fn push_copy(&mut self, graph: &CurveGraph, src_eid: usize) {
        for (name, accum) in &mut self.attrs {
            let src = &graph.extra_edge_attrs[name];
            match (accum, &src.values) {
                (EdgeAttrAccum::F32 { width, data, .. }, Values::F32(vals)) => {
                    let start = src_eid * *width;
                    data.extend_from_slice(&vals[start..start + *width]);
                }
                (EdgeAttrAccum::I32 { width, data, .. }, Values::I32(vals)) => {
                    let start = src_eid * *width;
                    data.extend_from_slice(&vals[start..start + *width]);
                }
                _ => {}
            }
        }
    }

    #[must_use]
    pub fn finish(self) -> BTreeMap<String, EdgeAttr> {
        self.attrs
            .into_iter()
            .map(|(name, accum)| {
                let attr = match accum {
                    EdgeAttrAccum::F32 { carry, width, data } => EdgeAttr {
                        carry,
                        width,
                        values: Values::F32(data.into()),
                    },
                    EdgeAttrAccum::I32 { carry, width, data } => EdgeAttr {
                        carry,
                        width,
                        values: Values::I32(data.into()),
                    },
                };
                (name, attr)
            })
            .collect()
    }
}

fn resolve_point_id(pid: u64, id_to_row: Option<&HashMap<u64, usize>>, n: usize) -> Option<usize> {
    id_to_row.map_or_else(
        || usize::try_from(pid).ok().filter(|&row| row < n),
        |map| map.get(&pid).copied(),
    )
}

fn build_id_to_row(mesh: &Mesh) -> Option<HashMap<u64, usize>> {
    let ids = mesh.point_ids.as_deref()?;
    let mut map = HashMap::with_capacity(ids.len());
    for (row, &pid) in ids.iter().enumerate() {
        map.entry(pid).or_insert(row);
    }
    Some(map)
}

fn read_point_f32(mesh: &Mesh, name: &str, default: f32, nonnegative: bool) -> Result<Vec<f32>, String> {
    let n = mesh.positions.len();
    let Some(attr) = mesh.column(Level::Point, name) else {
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
    let Some(attr) = mesh.column(Level::Point, "curve_normal") else {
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

fn read_directed_edges(mesh: &Mesh, id_to_row: Option<&HashMap<u64, usize>>) -> Result<Vec<[usize; 2]>, String> {
    let n = mesh.positions.len();
    let Some(attr) = mesh.column(Level::Edge, "point") else {
        return Err("curve geometry must contain edge['point'] directed edges".into());
    };
    let mut edges = Vec::new();
    if let Some(edge_ids) = &attr.edges {
        edges.reserve(edge_ids.len());
        for (ei, &[u_id, v_id]) in edge_ids.iter().enumerate() {
            let Some(u) = resolve_point_id(u_id, id_to_row, n) else {
                return Err(format!("edge {ei} references unknown point ID {u_id}"));
            };
            let Some(v) = resolve_point_id(v_id, id_to_row, n) else {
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

fn scatter_edge_values<T: Copy + Default>(
    src: &[T],
    edge_ids: &[[u64; 2]],
    width: usize,
    n_edges: usize,
    n_pts: usize,
    id_to_row: Option<&HashMap<u64, usize>>,
    undirected_to_edges: &HashMap<[usize; 2], Vec<usize>>,
) -> Vec<T> {
    let mut dst = vec![T::default(); n_edges * width];
    for (row, &[a_id, b_id]) in edge_ids.iter().enumerate() {
        let (Some(va), Some(vb)) = (
            resolve_point_id(a_id, id_to_row, n_pts),
            resolve_point_id(b_id, id_to_row, n_pts),
        ) else {
            continue;
        };
        let key = if va <= vb { [va, vb] } else { [vb, va] };
        if let Some(indices) = undirected_to_edges.get(&key) {
            let slice = &src[row * width..(row + 1) * width];
            for &ei in indices {
                dst[ei * width..(ei + 1) * width].copy_from_slice(slice);
            }
        }
    }
    dst
}

#[allow(clippy::type_complexity)]
fn read_edge_attrs(
    mesh: &Mesh,
    edges: &[[usize; 2]],
    id_to_row: Option<&HashMap<u64, usize>>,
) -> (BTreeMap<String, Vec<bool>>, BTreeMap<String, EdgeAttr>) {
    let has_other_edge_attrs = mesh
        .attributes
        .iter()
        .any(|(name, attr)| attr.level == Level::Edge && name != "point");
    if !has_other_edge_attrs {
        return (BTreeMap::new(), BTreeMap::new());
    }

    let n_pts = mesh.positions.len();
    let n_edges = edges.len();
    let mut undirected_to_edges: HashMap<[usize; 2], Vec<usize>> = HashMap::with_capacity(n_edges);
    for (ei, &[u, v]) in edges.iter().enumerate() {
        let key = if u <= v { [u, v] } else { [v, u] };
        undirected_to_edges.entry(key).or_default().push(ei);
    }

    let mut regions = BTreeMap::new();
    let mut extra = BTreeMap::new();

    for (key, attr) in &mesh.attributes {
        let name = bare_name(key, attr.level);
        if attr.level != Level::Edge || name == "point" {
            continue;
        }
        let Some(edge_ids) = &attr.edges else {
            continue;
        };
        if name.starts_with("region/") {
            let mut mask = vec![false; n_edges];
            let flags: Vec<bool> = match &attr.values {
                Values::I32(v) => v.iter().map(|&x| x != 0).collect(),
                Values::F32(v) => v.iter().map(|&x| x != 0.0).collect(),
            };
            for (&[a_id, b_id], &flag) in edge_ids.iter().zip(&flags) {
                if !flag {
                    continue;
                }
                let (Some(va), Some(vb)) = (
                    resolve_point_id(a_id, id_to_row, n_pts),
                    resolve_point_id(b_id, id_to_row, n_pts),
                ) else {
                    continue;
                };
                let key = if va <= vb { [va, vb] } else { [vb, va] };
                if let Some(indices) = undirected_to_edges.get(&key) {
                    for &ei in indices {
                        mask[ei] = true;
                    }
                }
            }
            if mask.iter().any(|&b| b) {
                regions.insert(name.to_owned(), mask);
            }
        } else {
            let width = attr.width;
            let values = match &attr.values {
                Values::F32(src) => Values::F32(
                    scatter_edge_values(src, edge_ids, width, n_edges, n_pts, id_to_row, &undirected_to_edges).into(),
                ),
                Values::I32(src) => Values::I32(
                    scatter_edge_values(src, edge_ids, width, n_edges, n_pts, id_to_row, &undirected_to_edges).into(),
                ),
            };
            extra.insert(
                name.to_owned(),
                EdgeAttr {
                    carry: attr.carry,
                    width,
                    values,
                },
            );
        }
    }
    (regions, extra)
}

impl CurveGraph {
    /// The number a strand gives in a point column that holds 1 more than it, such as [`TAPER_FROM`].
    #[must_use]
    pub fn given(&self, name: &str, vertex: usize) -> Option<f64> {
        let held = self.scalar(name, vertex)?;
        (held > 0.5).then(|| (held - 1.0).max(0.0))
    }

    /// Whether the width is the full one of a strand that is still to narrow, as [`UNTAPERED`] says.
    #[must_use]
    pub fn is_untapered(&self, vertex: usize) -> bool {
        self.scalar(UNTAPERED, vertex).is_some_and(|mark| mark > 0.5)
    }

    /// Moves the points that lie on the outside of a strand, as [`OUTSIDE`] says, into its middle.
    pub fn sink_to_middle(&mut self) {
        for v in 0..self.positions.len() {
            if self.scalar(OUTSIDE, v).is_some_and(|mark| mark > 0.5) {
                let inward = self.normals[v].normalize_or_zero() * (0.5 * f64::from(self.thicknesses[v]));
                self.positions[v] -= inward;
            }
        }
        self.extra_point_attrs.remove(OUTSIDE);
    }

    fn scalar(&self, name: &str, vertex: usize) -> Option<f64> {
        let Values::F32(values) = &self.extra_point_attrs.get(name)?.values else {
            return None;
        };
        values.get(vertex).map(|&x| f64::from(x))
    }

    /// The outline of the end of the strand that `vertex` is on, if it gives one.
    #[must_use]
    pub fn cut(&self, vertex: usize) -> Option<Vec<[f64; 2]>> {
        let Values::F32(values) = &self.extra_point_attrs.get(CUT)?.values else {
            return None;
        };
        let own = values.get(vertex * 2 * CUT_CORNERS..(vertex + 1) * 2 * CUT_CORNERS)?;
        let corners: Vec<[f64; 2]> = own
            .as_chunks::<2>()
            .0
            .iter()
            .map(|pair| pair.map(f64::from))
            .take_while(|pair| pair[1] > 0.0)
            .collect();
        (corners.len() > 1).then_some(corners)
    }

    /// Parse and validate a directed-forest edge-curve `Mesh`, preserving all custom attributes and metadata.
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
        let id_to_row = build_id_to_row(mesh);
        let edges = read_directed_edges(mesh, id_to_row.as_ref())?;
        if edges.is_empty() {
            return Err("curve geometry must contain at least one edge".into());
        }
        let widths = read_point_f32(mesh, "curve_width", DEFAULT_CURVE_WIDTH, true)?;
        let thicknesses = read_point_f32(mesh, "curve_thickness", DEFAULT_CURVE_THICKNESS, true)?;
        let twists = read_point_f32(mesh, "curve_twist", 0.0, false)?;
        let (normals, has_normals) = read_point_normals(mesh)?;
        let (edge_regions, extra_edge_attrs) = read_edge_attrs(mesh, &edges, id_to_row.as_ref());

        let mut extra_point_attrs = BTreeMap::new();
        let mut part_attrs = BTreeMap::new();
        for (key, attr) in &mesh.attributes {
            let name = bare_name(key, attr.level);
            match attr.level {
                Level::Point if !matches!(name, "curve_width" | "curve_thickness" | "curve_twist" | "curve_normal") => {
                    extra_point_attrs.insert(name.to_owned(), attr.clone());
                }
                Level::Part => {
                    part_attrs.insert(name.to_owned(), attr.clone());
                }
                _ => {}
            }
        }

        let mut graph = Self::from_parts(
            positions,
            widths,
            thicknesses,
            twists,
            normals,
            has_normals,
            edges,
            edge_regions,
        )?;
        graph.point_ids = mesh.point_ids.as_deref().map(<[u64]>::to_vec);
        graph.extra_point_attrs = extra_point_attrs;
        graph.extra_edge_attrs = extra_edge_attrs;
        graph.morphs.clone_from(&mesh.morphs);
        graph.joints.clone_from(&mesh.joints);
        graph.weights.clone_from(&mesh.weights);
        graph.part_attrs = part_attrs;
        graph.material.clone_from(&mesh.material);
        graph.layer = mesh.layer;
        graph.smooth_grazing = mesh.smooth_grazing;
        Ok(graph)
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
        let mut out_deg = vec![0_usize; n];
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
            out_deg[u] += 1;
        }

        // Build flat CSR adjacency slices in two linear passes (zero per-vertex heap allocations).
        let mut out_offsets = Vec::with_capacity(n + 1);
        let mut acc = 0_usize;
        out_offsets.push(0);
        for &deg in &out_deg {
            acc += deg;
            out_offsets.push(acc);
        }
        let mut out_targets = vec![0_usize; edges.len()];
        let mut out_edge_ids = vec![0_usize; edges.len()];
        let mut cursor = out_offsets[..n].to_vec();
        for (ei, &[u, v]) in edges.iter().enumerate() {
            let slot = cursor[u];
            out_targets[slot] = v;
            out_edge_ids[slot] = ei;
            cursor[u] = slot + 1;
        }

        let roots: Vec<usize> = (0..n).filter(|&u| in_deg[u] == 0 && out_deg[u] > 0).collect();
        let active_verts = (0..n).filter(|&u| in_deg[u] > 0 || out_deg[u] > 0).count();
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
            for &v in &out_targets[out_offsets[u]..out_offsets[u + 1]] {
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
            out_offsets,
            out_targets,
            out_edge_ids,
            roots,
            point_ids: None,
            extra_point_attrs: BTreeMap::new(),
            extra_edge_attrs: BTreeMap::new(),
            morphs: Vec::new(),
            joints: None,
            weights: None,
            part_attrs: BTreeMap::new(),
            material: None,
            layer: None,
            smooth_grazing: None,
        })
    }

    /// Attaches carried attributes, morphs, skin columns, and part-level metadata copied from `src`.
    pub fn copy_metadata_from(&mut self, src: &Self) {
        self.part_attrs.clone_from(&src.part_attrs);
        self.material.clone_from(&src.material);
        self.layer = src.layer;
        self.smooth_grazing = src.smooth_grazing;
    }

    /// Outgoing child vertex indices of `u` as a zero-allocation CSR slice.
    #[must_use]
    pub fn out_children(&self, u: usize) -> &[usize] {
        &self.out_targets[self.out_offsets[u]..self.out_offsets[u + 1]]
    }

    /// Outgoing edge indices of `u` aligned with [`Self::out_children`].
    #[must_use]
    pub fn out_edges_of(&self, u: usize) -> &[usize] {
        &self.out_edge_ids[self.out_offsets[u]..self.out_offsets[u + 1]]
    }

    /// Out-degree of vertex `u`.
    #[must_use]
    pub fn out_degree(&self, u: usize) -> usize {
        self.out_offsets[u + 1] - self.out_offsets[u]
    }

    /// Returns `true` if any vertex has `out_degree >= 2`.
    #[must_use]
    pub fn has_branches(&self) -> bool {
        (0..self.positions.len()).any(|u| self.out_degree(u) >= 2)
    }

    /// Returns vertices sorted in root-to-tip topological order (each tree root before its descendants).
    #[must_use]
    pub fn topological_order(&self) -> Vec<usize> {
        let mut order = Vec::with_capacity(self.positions.len());
        let mut queue: VecDeque<usize> = self.roots.iter().copied().collect();
        while let Some(u) = queue.pop_front() {
            order.push(u);
            for &v in self.out_children(u) {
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
            let children = self.out_children(start);
            let child_eids = self.out_edges_of(start);
            let mut next_starts = Vec::new();
            for (&first_next, &first_eid) in children.iter().zip(child_eids.iter()) {
                let mut verts = vec![start, first_next];
                let mut eids = vec![first_eid];
                let mut cur = first_next;
                while self.in_deg[cur] == 1 && self.out_degree(cur) == 1 {
                    let nxt = self.out_children(cur)[0];
                    let eid = self.out_edges_of(cur)[0];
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
                if self.out_degree(cur) > 0 {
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
        for v in 0..self.positions.len() {
            let deg = self.out_degree(v);
            if deg >= 2 {
                return Err(format!(
                    "unbranched single chains required; vertex {v} has out-degree {deg}"
                ));
            }
        }
        let mut chains = Vec::with_capacity(self.roots.len());
        for &root in &self.roots {
            let mut vertices = vec![root];
            let mut edge_indices = Vec::new();
            let mut cur = root;
            while let Some(&nxt) = self.out_children(cur).first() {
                edge_indices.push(self.out_edges_of(cur)[0]);
                vertices.push(nxt);
                cur = nxt;
            }
            chains.push(Chain { vertices, edge_indices });
        }
        Ok(chains)
    }

    /// Traces all continuous root-to-leaf directed paths across the forest (spanning Y-junctions without cutting trunks).
    #[must_use]
    pub fn root_to_tip_paths(&self) -> Vec<Chain> {
        let mut paths = Vec::new();
        let mut stack: Vec<(usize, Vec<usize>, Vec<usize>)> =
            self.roots.iter().rev().map(|&r| (r, vec![r], Vec::new())).collect();
        while let Some((u, verts, eids)) = stack.pop() {
            let children = self.out_children(u);
            let child_eids = self.out_edges_of(u);
            if children.is_empty() {
                if !eids.is_empty() {
                    paths.push(Chain {
                        vertices: verts,
                        edge_indices: eids,
                    });
                }
                continue;
            }
            for (&v, &eid) in children.iter().zip(child_eids.iter()).rev() {
                let mut next_v = verts.clone();
                next_v.push(v);
                let mut next_e = eids.clone();
                next_e.push(eid);
                stack.push((v, next_v, next_e));
            }
        }
        paths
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
            for &v in self.out_children(u) {
                s_root[v] = s_root[u] + self.positions[u].distance(self.positions[v]);
            }
        }
        let mut dist_to_tip = vec![0.0_f64; n];
        for &u in order.iter().rev() {
            let mut max_d = 0.0_f64;
            for &v in self.out_children(u) {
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
        self.restore_lengths_with(rest_lengths, |_| true, |_, _, candidate, _| candidate);
    }

    fn restore_lengths_with(
        &mut self,
        rest_lengths: &[f64],
        free: impl Fn(usize) -> bool,
        project: impl Fn(usize, DVec3, DVec3, f64) -> DVec3,
    ) {
        let order = self.topological_order();
        for &u in &order {
            let p_u = self.positions[u];
            let start = self.out_offsets[u];
            let end = self.out_offsets[u + 1];
            for idx in start..end {
                let v = self.out_targets[idx];
                if !free(v) {
                    continue;
                }
                let eid = self.out_edge_ids[idx];
                let rest = rest_lengths[eid];
                if rest <= MIN_EDGE_LEN {
                    self.positions[v] = project(v, p_u, p_u, 0.0);
                    continue;
                }
                let dir = self.positions[v] - p_u;
                let candidate = dir.try_normalize().map_or(p_u, |unit| p_u + unit * rest);
                self.positions[v] = project(v, p_u, candidate, rest);
            }
        }
    }

    /// Serializes this curve graph back into a validated directed-tree edge-curve `Mesh`, preserving stable
    /// `point_ids`, custom point/edge/part attributes, morphs, skin columns, and mesh metadata.
    pub fn to_mesh(&self) -> Result<Mesh, String> {
        self.to_mesh_with_point_ids(None)
    }

    /// Serializes this curve graph back into a validated `Mesh`, optionally overriding stable point IDs.
    #[allow(clippy::too_many_lines)]
    pub fn to_mesh_with_point_ids(&self, preserved_point_ids: Option<&[u64]>) -> Result<Mesh, String> {
        let n = self.positions.len();
        let e = self.edges.len();
        if n == 0 || e == 0 {
            return Err("curve graph produced zero edges".into());
        }
        let point_ids: Vec<u64> = match preserved_point_ids.or(self.point_ids.as_deref()) {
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
        for (name, attr) in &self.extra_point_attrs {
            if attr.rows() == n {
                attributes.insert(name.clone(), attr.clone());
            }
        }
        for (name, attr) in &self.part_attrs {
            insert_column(&mut attributes, name, attr.clone());
        }

        insert_column(
            &mut attributes,
            "point",
            Attribute {
                level: Level::Edge,
                carry: Carry::Topology,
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

        let needs_sorted_edges = !self.edge_regions.is_empty() || !self.extra_edge_attrs.is_empty();
        let sorted_edge_ids: Option<kata_model::Column<[u64; 2]>> = needs_sorted_edges.then(|| {
            self.edges
                .iter()
                .map(|&[u, v]| {
                    let (a, b) = (point_ids[u], point_ids[v]);
                    if a <= b { [a, b] } else { [b, a] }
                })
                .collect()
        });
        if let Some(sorted_ids) = sorted_edge_ids {
            for (name, mask) in &self.edge_regions {
                if mask.len() == e && mask.iter().any(|&b| b) {
                    let vals: Vec<i32> = mask.iter().map(|&b| i32::from(b)).collect();
                    insert_column(
                        &mut attributes,
                        name,
                        Attribute {
                            level: Level::Edge,
                            carry: Carry::EdgeSplit,
                            width: 1,
                            values: Values::I32(vals.into()),
                            edges: Some(sorted_ids.clone()),
                        },
                    );
                }
            }
            for (name, attr) in &self.extra_edge_attrs {
                if attr.values.len() == e * attr.width {
                    insert_column(
                        &mut attributes,
                        name,
                        Attribute {
                            level: Level::Edge,
                            carry: attr.carry,
                            width: attr.width,
                            values: attr.values.clone(),
                            edges: Some(sorted_ids.clone()),
                        },
                    );
                }
            }
        }

        let morphs: Vec<(String, Morph)> = self
            .morphs
            .iter()
            .filter(|(_, m)| m.positions.len() == n)
            .cloned()
            .collect();
        let (joints, weights) = match (&self.joints, &self.weights) {
            (Some(j), Some(w)) if j.len() == n && w.len() == n => (Some(j.clone()), Some(w.clone())),
            _ => (None, None),
        };

        let mesh = Mesh {
            positions: positions.into(),
            indices: Vec::new().into(),
            polygon_sizes: Some(Vec::new().into()),
            point_ids: Some(point_ids.into()),
            face_ids: Some(Vec::new().into()),
            joints,
            weights,
            attributes,
            morphs,
            material: self.material.clone(),
            layer: self.layer,
            smooth_grazing: self.smooth_grazing,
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

/// Computes orthonormal rotated cross-section axes `(normal_rot, binormal_rot)` around unit `tangent`
/// by `twist_deg` degrees, matching the sweep cross-section convention (`binormal = normal x tangent`).
#[must_use]
pub fn rotated_section_axes(tangent: DVec3, normal: DVec3, twist_deg: f64) -> (DVec3, DVec3) {
    let t = tangent.try_normalize().unwrap_or(DVec3::NEG_Y);
    let n_ortho = (normal - t * normal.dot(t))
        .try_normalize()
        .unwrap_or_else(|| stable_orthogonal(t));
    let angle = twist_deg.to_radians();
    let r = if angle.abs() <= 1e-12 {
        n_ortho
    } else {
        (DQuat::from_axis_angle(t, angle) * n_ortho)
            .try_normalize()
            .unwrap_or(n_ortho)
    };
    let s = r.cross(t).try_normalize().unwrap_or_else(|| stable_orthogonal(t));
    (r, s)
}

/// Exact 3D support radius of a twisted elliptical cross-section along unit direction `dir`.
///
/// Uses semi-axes `(half_thickness, half_width)` along twisted `(normal, binormal)` and rounded endcap
/// radius `min(half_thickness, half_width)` along `tangent`.
#[must_use]
pub fn section_support_radius(
    half_width: f64,
    half_thickness: f64,
    tangent: DVec3,
    normal: DVec3,
    twist_deg: f64,
    dir: DVec3,
) -> f64 {
    let tang = tangent.try_normalize().unwrap_or(DVec3::NEG_Y);
    let (nrm, binrm) = rotated_section_axes(tang, normal, twist_deg);
    let semi_a = half_thickness.max(0.0);
    let semi_b = half_width.max(0.0);
    let semi_c = semi_a.min(semi_b);
    let Some(unit) = dir.try_normalize() else {
        return semi_a;
    };
    let ur = unit.dot(nrm);
    let us = unit.dot(binrm);
    let ut = unit.dot(tang);
    (semi_a * ur)
        .mul_add(
            semi_a * ur,
            (semi_b * us).mul_add(semi_b * us, (semi_c * ut) * (semi_c * ut)),
        )
        .sqrt()
}

/// Exact discrete turning curvature at an interior polyline vertex `(p_prev, p_cur, p_next)`.
///
/// Returns `(kappa, kink_deg, cos_theta, t0, t1)` where `kappa = 2 * sin(theta / 2) / s_bar`, or `None`
/// if either incident edge is degenerate.
#[must_use]
pub fn discrete_turn_curvature(p_prev: DVec3, p_cur: DVec3, p_next: DVec3) -> Option<(f64, f64, f64, DVec3, DVec3)> {
    let e0 = p_cur - p_prev;
    let e1 = p_next - p_cur;
    let l0 = e0.length();
    let l1 = e1.length();
    if l0 <= MIN_EDGE_LEN || l1 <= MIN_EDGE_LEN {
        return None;
    }
    let t0 = e0 / l0;
    let t1 = e1 / l1;
    let cos_theta = t0.dot(t1).clamp(-1.0, 1.0);
    let chord_turn = (t1 - t0).length(); // Exact 2 * sin(theta / 2).
    let kappa = chord_turn / f64::midpoint(l0, l1);
    let kink_deg = (2.0 * (0.5 * chord_turn).min(1.0).asin()).to_degrees();
    Some((kappa, kink_deg, cos_theta, t0, t1))
}

/// Shared discrete arc-length curvature `kappa_i = 2 * sin(theta_i / 2) / s_bar_i` along an ordered polyline.
///
/// Endpoint values copy their adjacent interior curvature so smooth amplitude clamping and curvature-adaptive
/// spacing stay well-defined at boundaries.
#[must_use]
pub fn polyline_curvatures(points: &[DVec3]) -> Vec<f64> {
    let n = points.len();
    if n < 3 {
        return vec![0.0; n];
    }
    let mut raw = vec![0.0_f64; n];
    for i in 1..(n - 1) {
        if let Some((kappa, _, _, _, _)) = discrete_turn_curvature(points[i - 1], points[i], points[i + 1]) {
            raw[i] = kappa;
        }
    }
    raw[0] = raw[1];
    raw[n - 1] = raw[n - 2];
    raw
}

/// Isotropic cusp-prevention scale factor guaranteeing `kappa * radial_amplitude <= MAX_CURVATURE_AMP`.
#[must_use]
pub fn cusp_scale(kappa: f64, radial_amplitude: f64) -> f64 {
    let prod = kappa * radial_amplitude;
    if prod > MAX_CURVATURE_AMP {
        MAX_CURVATURE_AMP / prod
    } else {
        1.0
    }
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_mesh_preserves_edge_regions_and_custom_attrs_when_point_ids_is_none() {
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "point".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::Topology,
                width: 2,
                values: Values::I32(vec![0, 1, 1, 2].into()),
                edges: Some(vec![[0, 1], [1, 2]].into()),
            },
        );
        attrs.insert(
            "region/crown".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::I32(vec![1, 0].into()),
                edges: Some(vec![[0, 1], [1, 2]].into()),
            },
        );
        attrs.insert(
            "edge_weight".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::EdgeSplit,
                width: 1,
                values: Values::F32(vec![0.25, 0.75].into()),
                edges: Some(vec![[0, 1], [1, 2]].into()),
            },
        );
        attrs.insert(
            "curve_structure".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(vec![7, 7, 7].into()),
                edges: None,
            },
        );
        let mesh = Mesh {
            positions: vec![[0.0, 1.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.0]].into(),
            point_ids: None,
            attributes: attrs,
            layer: Some(3),
            material: Some("mat_a".to_owned()),
            ..Mesh::default()
        };

        let graph = CurveGraph::from_mesh(&mesh).expect("parse with point_ids=None");
        assert_eq!(graph.edge_regions.get("region/crown"), Some(&vec![true, false]));
        assert!(graph.extra_edge_attrs.contains_key("edge_weight"));
        assert!(graph.extra_point_attrs.contains_key("curve_structure"));
        assert_eq!(graph.out_children(0), &[1]);
        assert_eq!(graph.out_children(1), &[2]);
        assert_eq!(graph.out_children(2), &[] as &[usize]);

        let roundtrip = graph.to_mesh().expect("roundtrip");
        assert!(roundtrip.attributes.contains_key("region/crown"));
        assert!(roundtrip.attributes.contains_key("edge_weight"));
        assert!(roundtrip.attributes.contains_key("curve_structure"));
        assert_eq!(roundtrip.layer, Some(3));
        assert_eq!(roundtrip.material.as_deref(), Some("mat_a"));
    }
}
