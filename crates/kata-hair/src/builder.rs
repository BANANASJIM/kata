//! Shared manifold card/loft mesh builder with crease-split normals, dual UV0/UV1, tangent, flow, and morph carry.

use std::collections::{BTreeMap, HashMap};

use glam::{DVec3, Vec3};
use kata_lib::curve::{CurveGraph, to_f32};
use kata_model::{Attribute, Carry, Level, Mesh, Morph, Values};

use crate::diag::{Event, FaceTag};
use crate::report::Zone;
use crate::section::{SectionProfile, TipMode, hair_config};

const MIN_VEC_SQ: f64 = 1e-20;

/// Source column of a discrete scalar `i32` curve attribute propagated onto swept card/sheet faces.
pub enum DiscreteIntSource<'a> {
    Point(&'a [i32]),
    Edge(&'a [i32]),
}

/// Collects all discrete scalar `i32` point/edge attributes from `graph` (such as `curve_group`,
/// `curve_structure`, `curve_bundle_role`, `curve_member`, or user integer tags) for majority carry to `face[...]`.
#[must_use]
pub fn collect_discrete_int_columns(graph: &CurveGraph) -> Vec<(String, DiscreteIntSource<'_>)> {
    let mut cols = Vec::new();
    for (name, attr) in &graph.extra_point_attrs {
        if name == "curve_index" || name.starts_with("region/") || attr.width != 1 {
            continue;
        }
        if let Values::I32(vals) = &attr.values {
            cols.push((name.clone(), DiscreteIntSource::Point(vals)));
        }
    }
    for (name, attr) in &graph.extra_edge_attrs {
        if name == "curve_index"
            || name.starts_with("region/")
            || attr.width != 1
            || graph.extra_point_attrs.contains_key(name)
        {
            continue;
        }
        if let Values::I32(vals) = &attr.values {
            cols.push((name.clone(), DiscreteIntSource::Edge(vals)));
        }
    }
    cols
}

/// Deterministic majority over a slice of integer values (tie-broken by smallest value).
#[must_use]
pub fn majority_i32(values: impl Iterator<Item = i32>) -> i32 {
    let mut counts: BTreeMap<i32, usize> = BTreeMap::new();
    for v in values {
        *counts.entry(v).or_insert(0) += 1;
    }
    counts
        .into_iter()
        .max_by(|(va, ca), (vb, cb)| ca.cmp(cb).then_with(|| vb.cmp(va)))
        .map_or(0, |(v, _)| v)
}

/// Computes majority integer attribute values for one subset of curve vertices and edges.
#[must_use]
pub fn subset_discrete_ints(
    sources: &[(String, DiscreteIntSource<'_>)],
    vertices: &[usize],
    edge_indices: &[usize],
) -> Vec<i32> {
    sources
        .iter()
        .map(|(_, src)| match src {
            DiscreteIntSource::Point(vals) => majority_i32(vertices.iter().map(|&v| vals[v])),
            DiscreteIntSource::Edge(vals) => majority_i32(edge_indices.iter().map(|&ei| vals[ei])),
        })
        .collect()
}

/// One corner of a polygon before normal accumulation and vertex deduplication.
#[derive(Clone, Copy, Debug)]
pub struct PolyCorner {
    pub point_id: u64,
    pub smooth_group: u32,
    pub uv0: [f32; 2],
    pub uv1: [f32; 2],
    pub tangent_u: DVec3,
    pub tangent_v: DVec3,
    pub flow: [f32; 2],
}

#[derive(Clone, Debug)]
pub(crate) struct PolyFace {
    pub(crate) corners: Vec<PolyCorner>,
    regions: Vec<usize>,
    int_attrs: Vec<i32>,
    pub(crate) is_outer: bool,
    pub(crate) strand_index: i32,
    pub(crate) tag: FaceTag,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
struct VertexKey {
    point_id: u64,
    smooth_group: u32,
    uv0: [u32; 2],
    uv1: [u32; 2],
}

/// Maps normalized root-to-tip coordinate `v_norm in [0, 1]` into a canonical top-left V-down UV V interval
/// (`v_norm = 0` root -> `v_range[0]` top, `v_norm = 1` tip -> `v_range[1]` bottom).
#[inline]
#[must_use]
pub fn map_v0(v0_range: [f64; 2], v_norm: f64) -> f32 {
    to_f32((v0_range[1] - v0_range[0]).mul_add(v_norm, v0_range[0]))
}

const CAP_V_FRAC: f64 = 0.04;
const CAP_V_GAP_FRAC: f64 = 0.025;

/// Partitions a top-left V-down UV V interval into `(inner_body_v, root_cap_v, tip_cap_v)`.
///
/// Leaves explicit padding so closed-section root (top) and tip (bottom) caps occupy positive-area, zero-overlap sub-bands.
#[must_use]
pub fn split_cap_v_ranges(v_range: [f64; 2], has_root_cap: bool, has_tip_cap: bool) -> ([f64; 2], [f64; 2], [f64; 2]) {
    let dv = (v_range[1] - v_range[0]).max(0.0);
    let cap_h = dv * CAP_V_FRAC;
    let gap = dv * CAP_V_GAP_FRAC;
    let root_cap_v = [v_range[0], v_range[0] + cap_h];
    let tip_cap_v = [v_range[1] - cap_h, v_range[1]];
    let body_lo = if has_root_cap {
        v_range[0] + cap_h + gap
    } else {
        v_range[0]
    };
    let body_hi = if has_tip_cap {
        v_range[1] - cap_h - gap
    } else {
        v_range[1]
    };
    ([body_lo, body_hi], root_cap_v, tip_cap_v)
}

/// Extracts per-point `curve_root_uv` (`[f32; 2]`) from `graph` when present and valid.
#[must_use]
pub fn read_curve_root_uv(graph: &CurveGraph) -> Option<Vec<[f32; 2]>> {
    let attr = graph.extra_point_attrs.get("curve_root_uv")?;
    if attr.width != 2 {
        return None;
    }
    let vals = attr.as_floats()?;
    if vals.len() != graph.positions.len() * 2 {
        return None;
    }
    Some(vals.as_chunks::<2>().0.to_vec())
}

/// Accumulates topological points and polygon faces into a validated hair-card `Mesh`.
///
/// Computes crease-split smooth normals, orthogonal glTF-compatible 4D tangents, 2D flow vectors,
/// `curve_u`, `curve_root_uv`, `curve_index`, `region/outer`, `region/inner`, and propagated `morph/*` targets.
pub struct CardBuilder {
    points: Vec<DVec3>,
    point_u: Vec<f32>,
    /// Ring index of each point within its strand, for diagnostics only.
    point_station: Vec<u32>,
    active_station: u32,
    active_tag: FaceTag,
    has_root_uv: bool,
    active_root_uv: [f32; 2],
    point_root_uv: Vec<[f32; 2]>,
    morph_names: Vec<String>,
    morph_deltas: Vec<Vec<[f32; 3]>>,
    faces: Vec<PolyFace>,
    region_names: Vec<String>,
    face_int_names: Vec<String>,
    active_int_attrs: Vec<i32>,
    part_attrs: BTreeMap<String, Attribute>,
    material: Option<String>,
    layer: Option<i32>,
    smooth_grazing: Option<bool>,
    next_group: u32,
    outer_faces: usize,
    inner_faces: usize,
}

impl CardBuilder {
    #[must_use]
    pub fn new(region_names: Vec<String>, morph_names: Vec<String>, face_int_names: Vec<String>) -> Self {
        let filtered_regions = region_names
            .into_iter()
            .filter(|name| name != "region/outer" && name != "region/inner")
            .collect();
        let morph_deltas = vec![Vec::new(); morph_names.len()];
        let active_int_attrs = vec![0; face_int_names.len()];
        Self {
            points: Vec::new(),
            point_u: Vec::new(),
            point_station: Vec::new(),
            active_station: 0,
            active_tag: FaceTag::default(),
            has_root_uv: false,
            active_root_uv: [0.0, 0.0],
            point_root_uv: Vec::new(),
            morph_names,
            morph_deltas,
            faces: Vec::new(),
            region_names: filtered_regions,
            face_int_names,
            active_int_attrs,
            part_attrs: BTreeMap::new(),
            material: None,
            layer: None,
            smooth_grazing: None,
            next_group: 1,
            outer_faces: 0,
            inner_faces: 0,
        }
    }

    /// Enables propagation of `point["curve_root_uv"]` onto emitted mesh vertices.
    pub const fn enable_root_uv(&mut self) {
        self.has_root_uv = true;
    }

    /// Sets the active `curve_root_uv` stamped onto subsequently allocated points.
    pub const fn set_active_root_uv(&mut self, uv: [f32; 2]) {
        self.active_root_uv = uv;
    }

    /// Sets the active per-face discrete integer attributes stamped onto subsequently emitted faces.
    pub fn set_active_int_attrs(&mut self, values: Vec<i32>) {
        self.active_int_attrs = values;
    }

    /// Copies part-level metadata (`material`, `layer`, `smooth_grazing`, `part_attrs`) from `graph`.
    pub fn copy_metadata_from(&mut self, graph: &CurveGraph) {
        self.part_attrs.clone_from(&graph.part_attrs);
        self.material.clone_from(&graph.material);
        self.layer = graph.layer;
        self.smooth_grazing = graph.smooth_grazing;
    }

    pub(crate) fn chisel_half_thickness(half_thickness: f64) -> f64 {
        (half_thickness * hair_config().taper.chisel_height).max(1e-4)
    }

    pub fn alloc_point(&mut self, pos: DVec3, curve_u: f64, morphs: &[[f32; 3]]) -> u64 {
        let id = self.points.len() as u64;
        self.points.push(pos);
        self.point_u.push(to_f32(curve_u.clamp(0.0, 1.0)));
        self.point_station.push(self.active_station);
        if self.has_root_uv {
            self.point_root_uv.push(self.active_root_uv);
        }
        for (m, dst) in self.morph_deltas.iter_mut().enumerate() {
            dst.push(morphs.get(m).copied().unwrap_or([0.0; 3]));
        }
        id
    }

    #[must_use]
    pub fn point(&self, id: u64) -> DVec3 {
        #[allow(clippy::cast_possible_truncation)]
        self.points[id as usize]
    }

    /// Moves a point to another place of its strand, `t` of the way from one ring to the next, each given by a point.
    ///
    /// It keeps the parameter of its own ring, by which the points of a ring are known later, as when bones are bound.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn reseat(&mut self, id: u64, place: DVec3, rings: [u64; 2], t: f64) {
        self.points[id as usize] = place;
        for deltas in &mut self.morph_deltas {
            let [a, b] = rings.map(|ring| Vec3::from(deltas[ring as usize]));
            deltas[id as usize] = a.lerp(b, t as f32).to_array();
        }
    }

    /// Moves a point to `place` and stamps explicit interpolated morph deltas.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn reseat_with_morphs(&mut self, id: u64, place: DVec3, morphs: &[[f32; 3]]) {
        self.points[id as usize] = place;
        for (m, deltas) in self.morph_deltas.iter_mut().enumerate() {
            if let Some(&delta) = morphs.get(m) {
                deltas[id as usize] = delta;
            }
        }
    }

    /// Stored morph deltas at topological point `id`.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn point_morphs(&self, id: u64) -> Vec<[f32; 3]> {
        self.morph_deltas.iter().map(|d| d[id as usize]).collect()
    }

    /// Stored `curve_root_uv` at topological point `id`, or `[0.0, 0.0]` when inactive.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn point_root_uv(&self, id: u64) -> [f32; 2] {
        if self.has_root_uv {
            self.point_root_uv[id as usize]
        } else {
            [0.0, 0.0]
        }
    }

    /// Marks subsequently allocated points as part of ring `station` of their strand.
    pub(crate) const fn begin_ring(&mut self, station: u32) {
        self.active_station = station;
    }

    /// Marks subsequently emitted faces as part of guide segment `segment`.
    pub(crate) const fn set_segment(&mut self, segment: u32) {
        self.active_tag.segment = segment;
    }

    /// Marks subsequently emitted faces as part of `zone` and of the seam or fork that `event` names.
    pub(crate) const fn set_zone(&mut self, zone: Zone, event: Option<Event>) {
        self.active_tag.zone = zone;
        self.active_tag.event = event;
    }

    /// Marks subsequently emitted faces as starting at section vertex `column`.
    #[allow(clippy::cast_possible_truncation)]
    pub(crate) const fn set_column(&mut self, column: usize) {
        self.active_tag.column = column as u32;
    }

    pub(crate) fn faces(&self) -> &[PolyFace] {
        &self.faces
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn point_u(&self, id: u64) -> f32 {
        self.point_u[id as usize]
    }

    #[allow(clippy::cast_possible_truncation)]
    pub(crate) fn point_station(&self, id: u64) -> u32 {
        self.point_station[id as usize]
    }

    pub const fn alloc_group(&mut self) -> u32 {
        let g = self.next_group;
        self.next_group += 1;
        g
    }

    #[must_use]
    pub const fn outer_face_count(&self) -> usize {
        self.outer_faces
    }

    #[must_use]
    pub const fn inner_face_count(&self) -> usize {
        self.inner_faces
    }

    pub fn push_tri(&mut self, corners: [PolyCorner; 3], regions: &[usize], is_outer: bool, strand_index: i32) {
        if is_outer {
            self.outer_faces += 1;
        } else {
            self.inner_faces += 1;
        }
        self.faces.push(PolyFace {
            corners: corners.to_vec(),
            regions: regions.to_vec(),
            int_attrs: self.active_int_attrs.clone(),
            is_outer,
            strand_index,
            tag: self.active_tag,
        });
    }

    pub fn push_quad(&mut self, corners: [PolyCorner; 4], regions: &[usize], is_outer: bool, strand_index: i32) {
        if is_outer {
            self.outer_faces += 1;
        } else {
            self.inner_faces += 1;
        }
        self.faces.push(PolyFace {
            corners: corners.to_vec(),
            regions: regions.to_vec(),
            int_attrs: self.active_int_attrs.clone(),
            is_outer,
            strand_index,
            tag: self.active_tag,
        });
    }

    /// Emits one closed/open ring of topological point IDs at a station frame with uniform morph delta.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_ring(
        &mut self,
        section: &SectionProfile,
        center: DVec3,
        binormal: DVec3,
        normal: DVec3,
        half_width: f64,
        half_thickness: f64,
        curve_u: f64,
        morphs: &[[f32; 3]],
    ) -> Vec<u64> {
        let mut ids = Vec::with_capacity(section.vertices.len());
        for pv in &section.vertices {
            let p = center + binormal * (pv.x * half_width) + normal * (pv.height(curve_u) * half_thickness);
            ids.push(self.alloc_point(p, curve_u, morphs));
        }
        ids
    }

    /// Emits one ring interpolating morph deltas and optional `curve_root_uv` across left/right rails.
    #[allow(clippy::too_many_arguments)]
    pub fn emit_ring_blended(
        &mut self,
        section: &SectionProfile,
        center: DVec3,
        binormal: DVec3,
        normal: DVec3,
        half_width: f64,
        half_thickness: f64,
        curve_u: f64,
        crest_offset: f64,
        left_morphs: &[[f32; 3]],
        right_morphs: &[[f32; 3]],
        root_uv_pair: Option<([f32; 2], [f32; 2])>,
    ) -> Vec<u64> {
        let mut ids = Vec::with_capacity(section.vertices.len());
        let mut blended = vec![[0.0_f32; 3]; self.morph_names.len()];
        for pv in &section.vertices {
            let across = crest_offset.mul_add(1.0 - pv.x.abs(), pv.x * half_width);
            let p = center + binormal * across + normal * (pv.y * half_thickness);
            let t = to_f32(pv.u_s);
            if let Some((l_uv, r_uv)) = root_uv_pair {
                self.active_root_uv = [
                    (r_uv[0] - l_uv[0]).mul_add(t, l_uv[0]),
                    (r_uv[1] - l_uv[1]).mul_add(t, l_uv[1]),
                ];
            }
            for (m, slot) in blended.iter_mut().enumerate() {
                let l = left_morphs.get(m).copied().unwrap_or([0.0; 3]);
                let r = right_morphs.get(m).copied().unwrap_or([0.0; 3]);
                *slot = [
                    (r[0] - l[0]).mul_add(t, l[0]),
                    (r[1] - l[1]).mul_add(t, l[1]),
                    (r[2] - l[2]).mul_add(t, l[2]),
                ];
            }
            ids.push(self.alloc_point(p, curve_u, &blended));
        }
        ids
    }

    /// Returns true when a concave-underside rim quad should rotate its corner order so both outer and inner
    /// diagonals anchor at the thinner station's rim vertex, preventing diagonal crossings under steep taper.
    #[allow(clippy::too_many_arguments)]
    fn rotate_concave_rim_quad(
        &self,
        section: &SectionProfile,
        j: usize,
        ring_a: &[u64],
        ring_b: &[u64],
        s_a: DVec3,
        s_b: DVec3,
        t_a: DVec3,
        t_b: DVec3,
    ) -> bool {
        if !section.closed {
            return false;
        }
        let m = section.vertices.len();
        let re = section.right_edge;
        let (rim, nb, is_left_outer_or_right_inner) =
            if (j == 0 || j == m - 1) && section.vertices[m - 1].y > section.vertices[0].y + 1e-9 {
                (0, 1, j == 0)
            } else if (j == re - 1 || j == re) && section.vertices[re + 1].y > section.vertices[re].y + 1e-9 {
                (re, re - 1, j == re)
            } else {
                return false;
            };
        let r_a = t_a.cross(s_a).normalize_or_zero();
        let r_b = t_b.cross(s_b).normalize_or_zero();
        let d_a = self.point(ring_a[nb]) - self.point(ring_a[rim]);
        let d_b = self.point(ring_b[nb]) - self.point(ring_b[rim]);
        let lift_a = d_a.dot(r_a);
        let lift_b = d_b.dot(r_b);
        let slope_a = lift_a / d_a.dot(s_a).abs().max(1e-9);
        let slope_b = lift_b / d_b.dot(s_b).abs().max(1e-9);
        let b_thinner = slope_b < slope_a - 1e-12 || ((slope_b - slope_a).abs() <= 1e-12 && lift_b < lift_a);
        if is_left_outer_or_right_inner {
            b_thinner
        } else {
            !b_thinner
        }
    }

    /// Emits longitudinal strip quads between two consecutive rings `ring_a` -> `ring_b`.
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn bridge_rings(
        &mut self,
        section: &SectionProfile,
        ring_a: &[u64],
        ring_b: &[u64],
        va: f64,
        vb: f64,
        u0_range: [f64; 2],
        v0_range: [f64; 2],
        uv1_outer_u: [f64; 2],
        uv1_inner_u: [f64; 2],
        uv1_v_ranges: ([f64; 2], [f64; 2]), // (outer_v, inner_v)
        tangents: ([DVec3; 2], [DVec3; 2]), // ([s_a, s_b], [t_a, t_b])
        strip_groups: &[u32],
        regions: &[usize],
        strand_index: i32,
    ) {
        let m = section.vertices.len();
        let face_count = section.face_count();
        let ([s_a, s_b], [t_a, t_b]) = tangents;
        let (uv1_outer_v, uv1_inner_v) = uv1_v_ranges;
        let du0 = u0_range[1] - u0_range[0];
        let du1_out = uv1_outer_u[1] - uv1_outer_u[0];
        let du1_in = uv1_inner_u[1] - uv1_inner_u[0];

        let v0_a = map_v0(v0_range, va);
        let v0_b = map_v0(v0_range, vb);
        let v1_out_a = map_v0(uv1_outer_v, va);
        let v1_out_b = map_v0(uv1_outer_v, vb);
        let v1_in_a = map_v0(uv1_inner_v, va);
        let v1_in_b = map_v0(uv1_inner_v, vb);

        for j in 0..face_count {
            self.set_column(j);
            let j1 = (j + 1) % m;
            let is_outer = section.strip_is_outer(j);
            let sg = strip_groups[j];
            let pv0 = section.vertices[j];
            let pv1 = section.vertices[j1];
            // Outer wall walks left-to-right (+s) with u_s in [0, 1]; inner wall walks right-to-left (-s)
            // with (1 - u_s) in [0, 1] so both walls have positive image-space UV area (det(u, v) < 0) under V-down.
            let (us0, us1, tu_a, tu_b) = if is_outer {
                (pv0.u_s, pv1.u_s, s_a, s_b)
            } else {
                (1.0 - pv0.u_s, 1.0 - pv1.u_s, -s_a, -s_b)
            };
            let u0_0 = to_f32(du0.mul_add(us0, u0_range[0]));
            let u0_1 = to_f32(du0.mul_add(us1, u0_range[0]));
            let (u1_0, u1_1, v1_a, v1_b) = if is_outer {
                (
                    to_f32(du1_out.mul_add(us0, uv1_outer_u[0])),
                    to_f32(du1_out.mul_add(us1, uv1_outer_u[0])),
                    v1_out_a,
                    v1_out_b,
                )
            } else {
                (
                    to_f32(du1_in.mul_add(us0, uv1_inner_u[0])),
                    to_f32(du1_in.mul_add(us1, uv1_inner_u[0])),
                    v1_in_a,
                    v1_in_b,
                )
            };

            let c00 = PolyCorner {
                point_id: ring_a[j],
                smooth_group: sg,
                uv0: [u0_0, v0_a],
                uv1: [u1_0, v1_a],
                tangent_u: tu_a,
                tangent_v: -t_a,
                flow: [0.0, -1.0],
            };
            let c10 = PolyCorner {
                point_id: ring_b[j],
                smooth_group: sg,
                uv0: [u0_0, v0_b],
                uv1: [u1_0, v1_b],
                tangent_u: tu_b,
                tangent_v: -t_b,
                flow: [0.0, -1.0],
            };
            let c11 = PolyCorner {
                point_id: ring_b[j1],
                smooth_group: sg,
                uv0: [u0_1, v0_b],
                uv1: [u1_1, v1_b],
                tangent_u: tu_b,
                tangent_v: -t_b,
                flow: [0.0, -1.0],
            };
            let c01 = PolyCorner {
                point_id: ring_a[j1],
                smooth_group: sg,
                uv0: [u0_1, v0_a],
                uv1: [u1_1, v1_a],
                tangent_u: tu_a,
                tangent_v: -t_a,
                flow: [0.0, -1.0],
            };
            // Quad winding [ring_a[j], ring_b[j], ring_b[j1], ring_a[j1]] -> normal = (+t) x (+s) = +r (outward).
            if self.rotate_concave_rim_quad(section, j, ring_a, ring_b, s_a, s_b, t_a, t_b) {
                self.push_quad([c10, c11, c01, c00], regions, is_outer, strand_index);
            } else {
                self.push_quad([c00, c10, c11, c01], regions, is_outer, strand_index);
            }
        }
    }

    /// Caps a closed ring with outward normal `-tangent` (root cap) or `+tangent` (tip cap) using the
    /// section's precomputed strictly convex cap decomposition and positive-area planar UVs.
    #[allow(clippy::too_many_arguments, clippy::similar_names)]
    pub fn cap_closed_ring(
        &mut self,
        section: &SectionProfile,
        ring: &[u64],
        u0_range: [f64; 2],
        v0_range: [f64; 2],
        uv1_inner_u: [f64; 2],
        uv1_cap_v: [f64; 2],
        binormal: DVec3,
        tangent: DVec3,
        is_root: bool,
        regions: &[usize],
        strand_index: i32,
    ) {
        if !section.closed || ring.len() < 3 {
            return;
        }
        self.set_column(0);
        let cap_group = self.alloc_group();
        let x_min = section.vertices.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
        let x_max = section.vertices.iter().map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
        let y_min = section.vertices.iter().map(|v| v.y).fold(f64::INFINITY, f64::min);
        let y_max = section.vertices.iter().map(|v| v.y).fold(f64::NEG_INFINITY, f64::max);
        let span_x = (x_max - x_min).max(1e-6);
        let span_y = (y_max - y_min).max(1e-6);

        let dv0 = (v0_range[1] - v0_range[0]).max(0.0);
        let cap_h0 = dv0 * CAP_V_FRAC;
        let v0_cap = if is_root {
            [v0_range[0], v0_range[0] + cap_h0]
        } else {
            [v0_range[1] - cap_h0, v0_range[1]]
        };
        let du0 = u0_range[1] - u0_range[0];
        let dv0_cap = v0_cap[1] - v0_cap[0];
        let du1 = uv1_inner_u[1] - uv1_inner_u[0];
        let dv1_cap = uv1_cap_v[1] - uv1_cap_v[0];

        let cap_tu = if is_root { -binormal } else { binormal };
        // OpenGL/glTF normal-map bitangent is B = -dP/dv (+G = up, toward v = 0).
        let cap_tv = tangent.cross(binormal);

        let mk_corner = |idx: usize| -> PolyCorner {
            let pv = section.vertices[idx];
            // Tip caps are CCW in (+x, +y); reflecting y -> (y_max - y) maps to canonical V-down (det(u, v) < 0).
            // Root caps reverse winding, so reflecting both x and y keeps image-space V-down area positive.
            let u_norm = if is_root {
                (x_max - pv.x) / span_x
            } else {
                (pv.x - x_min) / span_x
            };
            let v_norm = (y_max - pv.height(if is_root { 0.0 } else { 1.0 })) / span_y;
            PolyCorner {
                point_id: ring[idx],
                smooth_group: cap_group,
                uv0: [
                    to_f32(du0.mul_add(u_norm, u0_range[0])),
                    to_f32(dv0_cap.mul_add(v_norm, v0_cap[0])),
                ],
                uv1: [
                    to_f32(du1.mul_add(u_norm, uv1_inner_u[0])),
                    to_f32(dv1_cap.mul_add(v_norm, uv1_cap_v[0])),
                ],
                tangent_u: cap_tu,
                tangent_v: cap_tv,
                flow: [0.0, -1.0],
            }
        };

        let cap_faces = if is_root {
            &section.root_cap_faces
        } else {
            &section.cap_faces
        };
        for face in cap_faces {
            match *face.as_slice() {
                [a, b, c, d] => {
                    if is_root {
                        self.push_quad(
                            [mk_corner(d), mk_corner(c), mk_corner(b), mk_corner(a)],
                            regions,
                            false,
                            strand_index,
                        );
                    } else {
                        self.push_quad(
                            [mk_corner(a), mk_corner(b), mk_corner(c), mk_corner(d)],
                            regions,
                            false,
                            strand_index,
                        );
                    }
                }
                [a, b, c] => {
                    if is_root {
                        self.push_tri([mk_corner(c), mk_corner(b), mk_corner(a)], regions, false, strand_index);
                    } else {
                        self.push_tri([mk_corner(a), mk_corner(b), mk_corner(c)], regions, false, strand_index);
                    }
                }
                _ => {}
            }
        }
    }

    /// Closes the end of a strand according to `tip_mode` from `prev_ring` (at `v_prev`) to `tip_pos` (at `v_tip = 1.0`).
    #[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
    pub fn finish_tip(
        &mut self,
        section: &SectionProfile,
        tip_mode: TipMode,
        prev_ring: &[u64],
        v_prev: f64,
        tip_center: DVec3,
        tip_frame: (DVec3, DVec3, DVec3), // (tangent, normal, binormal)
        tip_dims: (f64, f64),             // (half_width, half_thickness)
        tip_morphs: &[[f32; 3]],
        u0_range: [f64; 2],
        v0_range: [f64; 2],
        uv1_outer_u: [f64; 2],
        uv1_inner_u: [f64; 2],
        uv1_v_ranges: ([f64; 2], [f64; 2]), // (outer_v, inner_v)
        uv1_tip_cap_v: [f64; 2],
        strip_groups: &[u32],
        regions: &[usize],
        strand_index: i32,
    ) {
        let (t_tip, r_tip, s_tip) = tip_frame;
        let (hw, hth) = tip_dims;
        let (uv1_outer_v, uv1_inner_v) = uv1_v_ranges;
        let v_tip = 1.0;

        match tip_mode {
            TipMode::WeldedPoint => {
                let apex_id = self.alloc_point(tip_center, v_tip, tip_morphs);
                let m = section.vertices.len();
                let face_count = section.face_count();
                let du0 = u0_range[1] - u0_range[0];
                let du1_out = uv1_outer_u[1] - uv1_outer_u[0];
                let du1_in = uv1_inner_u[1] - uv1_inner_u[0];
                let v0_p = map_v0(v0_range, v_prev);
                let v0_t = map_v0(v0_range, v_tip);
                let v1_out_p = map_v0(uv1_outer_v, v_prev);
                let v1_out_t = map_v0(uv1_outer_v, v_tip);
                let v1_in_p = map_v0(uv1_inner_v, v_prev);
                let v1_in_t = map_v0(uv1_inner_v, v_tip);
                let u0_mid = to_f32(f64::midpoint(u0_range[0], u0_range[1]));

                for j in 0..face_count {
                    self.set_column(j);
                    let j1 = (j + 1) % m;
                    let is_outer = section.strip_is_outer(j);
                    let sg = strip_groups[j];
                    let pv0 = section.vertices[j];
                    let pv1 = section.vertices[j1];
                    let (us0, us1, tu) = if is_outer {
                        (pv0.u_s, pv1.u_s, s_tip)
                    } else {
                        (1.0 - pv0.u_s, 1.0 - pv1.u_s, -s_tip)
                    };
                    let u0_0 = to_f32(du0.mul_add(us0, u0_range[0]));
                    let u0_1 = to_f32(du0.mul_add(us1, u0_range[0]));
                    let (u1_0, u1_1, u1_mid, v1_p, v1_t) = if is_outer {
                        (
                            to_f32(du1_out.mul_add(us0, uv1_outer_u[0])),
                            to_f32(du1_out.mul_add(us1, uv1_outer_u[0])),
                            to_f32(f64::midpoint(uv1_outer_u[0], uv1_outer_u[1])),
                            v1_out_p,
                            v1_out_t,
                        )
                    } else {
                        (
                            to_f32(du1_in.mul_add(us0, uv1_inner_u[0])),
                            to_f32(du1_in.mul_add(us1, uv1_inner_u[0])),
                            to_f32(f64::midpoint(uv1_inner_u[0], uv1_inner_u[1])),
                            v1_in_p,
                            v1_in_t,
                        )
                    };
                    let c0 = PolyCorner {
                        point_id: prev_ring[j],
                        smooth_group: sg,
                        uv0: [u0_0, v0_p],
                        uv1: [u1_0, v1_p],
                        tangent_u: tu,
                        tangent_v: -t_tip,
                        flow: [0.0, -1.0],
                    };
                    let c_apex = PolyCorner {
                        point_id: apex_id,
                        smooth_group: sg,
                        uv0: [u0_mid, v0_t],
                        uv1: [u1_mid, v1_t],
                        tangent_u: tu,
                        tangent_v: -t_tip,
                        flow: [0.0, -1.0],
                    };
                    let c1 = PolyCorner {
                        point_id: prev_ring[j1],
                        smooth_group: sg,
                        uv0: [u0_1, v0_p],
                        uv1: [u1_1, v1_p],
                        tangent_u: tu,
                        tangent_v: -t_tip,
                        flow: [0.0, -1.0],
                    };
                    // Winding [prev_ring[j], apex, prev_ring[j1]] matches previous ring's bottom edge opposite.
                    self.push_tri([c0, c_apex, c1], regions, is_outer, strand_index);
                }
            }
            TipMode::QuadChisel => {
                // Narrow sharp chisel blade at tip, capped with all-quad closure on closed sections.
                let taper_cfg = hair_config().taper;
                let chisel_hw = (hw * taper_cfg.chisel_width).max(1e-4);
                let chisel_hth = Self::chisel_half_thickness(hth);
                let tip_ring = self.emit_ring(
                    section, tip_center, s_tip, r_tip, chisel_hw, chisel_hth, v_tip, tip_morphs,
                );
                self.bridge_rings(
                    section,
                    prev_ring,
                    &tip_ring,
                    v_prev,
                    v_tip,
                    u0_range,
                    v0_range,
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_ranges,
                    ([s_tip, s_tip], [t_tip, t_tip]),
                    strip_groups,
                    regions,
                    strand_index,
                );
                if section.closed {
                    self.cap_closed_ring(
                        section,
                        &tip_ring,
                        u0_range,
                        v0_range,
                        uv1_inner_u,
                        uv1_tip_cap_v,
                        s_tip,
                        t_tip,
                        false,
                        regions,
                        strand_index,
                    );
                }
            }
            TipMode::BluntCap => {
                let tip_ring = self.emit_ring(
                    section,
                    tip_center,
                    s_tip,
                    r_tip,
                    hw.max(1e-4),
                    hth.max(1e-4),
                    v_tip,
                    tip_morphs,
                );
                self.bridge_rings(
                    section,
                    prev_ring,
                    &tip_ring,
                    v_prev,
                    v_tip,
                    u0_range,
                    v0_range,
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_ranges,
                    ([s_tip, s_tip], [t_tip, t_tip]),
                    strip_groups,
                    regions,
                    strand_index,
                );
                if section.closed {
                    self.cap_closed_ring(
                        section,
                        &tip_ring,
                        u0_range,
                        v0_range,
                        uv1_inner_u,
                        uv1_tip_cap_v,
                        s_tip,
                        t_tip,
                        false,
                        regions,
                        strand_index,
                    );
                }
            }
        }
    }

    /// Finalizes accumulated faces into a validated `kata_model::Mesh` with crease-split normals,
    /// UV0, UV1, 4D glTF tangents, 2D flow, `curve_u`, `curve_index`, outer/inner regions, and morphs.
    #[allow(clippy::too_many_lines, clippy::similar_names)]
    pub fn build(self) -> Result<Mesh, String> {
        if self.faces.is_empty() {
            return Err("hair card builder produced zero faces".into());
        }

        // 1. Accumulate corner-angle-weighted Newell normals and smooth tangents per `(point_id, smooth_group)`.
        let mut normal_accum: HashMap<(u64, u32), DVec3> = HashMap::new();
        let mut tangent_accum: HashMap<(u64, u32), DVec3> = HashMap::new();
        for face in &self.faces {
            let n = face.corners.len();
            if n < 3 {
                continue;
            }
            let p0 = self.point(face.corners[0].point_id);
            let mut fn_sum = DVec3::ZERO;
            for k in 1..(n - 1) {
                let p1 = self.point(face.corners[k].point_id);
                let p2 = self.point(face.corners[k + 1].point_id);
                fn_sum += (p1 - p0).cross(p2 - p0);
            }
            if fn_sum.length_squared() <= MIN_VEC_SQ {
                continue;
            }
            let face_n = fn_sum.normalize();
            for k in 0..n {
                let prev = self.point(face.corners[(k + n - 1) % n].point_id);
                let cur = self.point(face.corners[k].point_id);
                let next = self.point(face.corners[(k + 1) % n].point_id);
                let e_next = next - cur;
                let e_prev = prev - cur;
                let edge_scale = e_next.length() * e_prev.length();
                if edge_scale <= MIN_VEC_SQ {
                    continue;
                }
                let cross = e_next.cross(e_prev);
                let mut angle = pxfm::f_atan2(cross.length(), e_next.dot(e_prev));
                if cross.dot(face_n) < -1e-12 * edge_scale {
                    angle = std::f64::consts::TAU - angle;
                }
                if !angle.is_finite() || angle <= 0.0 {
                    continue;
                }
                let c = &face.corners[k];
                let key = (c.point_id, c.smooth_group);
                *normal_accum.entry(key).or_insert(DVec3::ZERO) += face_n * angle;
                if let Some(tu) = c.tangent_u.try_normalize() {
                    *tangent_accum.entry(key).or_insert(DVec3::ZERO) += tu * angle;
                }
            }
        }

        // 2. Deduplicate split vertices by `(point_id, smooth_group, uv0_bits, uv1_bits)`.
        let mut vert_map: HashMap<VertexKey, u32> = HashMap::new();
        let mut positions: Vec<[f32; 3]> = Vec::new();
        let mut point_ids: Vec<u64> = Vec::new();
        let mut curve_us: Vec<f32> = Vec::new();
        let mut out_root_uvs: Vec<f32> = Vec::new();
        let mut out_morphs: Vec<Vec<[f32; 3]>> = vec![Vec::new(); self.morph_names.len()];
        let mut normals: Vec<[f32; 3]> = Vec::new();
        let mut uvs: Vec<[f32; 2]> = Vec::new();
        let mut uv1s: Vec<f32> = Vec::new();
        let mut tangents: Vec<f32> = Vec::new();
        let mut flows: Vec<f32> = Vec::new();

        let mut indices: Vec<[u32; 3]> = Vec::new();
        let mut polygon_sizes: Vec<u32> = Vec::with_capacity(self.faces.len());
        let mut region_masks: Vec<Vec<i32>> = vec![vec![0; self.faces.len()]; self.region_names.len()];
        let mut face_int_cols: Vec<Vec<i32>> = vec![Vec::with_capacity(self.faces.len()); self.face_int_names.len()];
        let mut outer_mask: Vec<i32> = Vec::with_capacity(self.faces.len());
        let mut inner_mask: Vec<i32> = Vec::with_capacity(self.faces.len());
        let mut strand_indices: Vec<i32> = Vec::with_capacity(self.faces.len());

        for (fi, face) in self.faces.iter().enumerate() {
            let mut poly_verts = Vec::with_capacity(face.corners.len());
            for c in &face.corners {
                let key = VertexKey {
                    point_id: c.point_id,
                    smooth_group: c.smooth_group,
                    uv0: [c.uv0[0].to_bits(), c.uv0[1].to_bits()],
                    uv1: [c.uv1[0].to_bits(), c.uv1[1].to_bits()],
                };
                let vid = *vert_map.entry(key).or_insert_with(|| {
                    #[allow(clippy::cast_possible_truncation)]
                    let idx = positions.len() as u32;
                    #[allow(clippy::cast_possible_truncation)]
                    let pid_usize = c.point_id as usize;
                    let pos = self.points[pid_usize];
                    let n_raw = normal_accum
                        .get(&(c.point_id, c.smooth_group))
                        .copied()
                        .unwrap_or(DVec3::Z);
                    let n_unit = n_raw.try_normalize().unwrap_or(DVec3::Z);
                    // Orthogonalize averaged tangent_u against vertex normal; determine handedness against tangent_v.
                    let tu_avg = tangent_accum
                        .get(&(c.point_id, c.smooth_group))
                        .and_then(|v| v.try_normalize())
                        .unwrap_or(c.tangent_u);
                    let t_proj = tu_avg - n_unit * tu_avg.dot(n_unit);
                    let t_unit = t_proj
                        .try_normalize()
                        .unwrap_or_else(|| kata_lib::curve::stable_orthogonal(n_unit));
                    let handedness = if n_unit.cross(t_unit).dot(c.tangent_v) >= 0.0 {
                        1.0_f32
                    } else {
                        -1.0_f32
                    };
                    positions.push(pos.as_vec3().to_array());
                    point_ids.push(c.point_id);
                    curve_us.push(self.point_u[pid_usize]);
                    if self.has_root_uv {
                        out_root_uvs.extend_from_slice(&self.point_root_uv[pid_usize]);
                    }
                    for (m, dst) in out_morphs.iter_mut().enumerate() {
                        dst.push(self.morph_deltas[m][pid_usize]);
                    }
                    normals.push(n_unit.as_vec3().to_array());
                    uvs.push(c.uv0);
                    uv1s.extend_from_slice(&c.uv1);
                    let tv = t_unit.as_vec3();
                    tangents.extend_from_slice(&[tv.x, tv.y, tv.z, handedness]);
                    flows.extend_from_slice(&c.flow);
                    idx
                });
                poly_verts.push(vid);
            }
            #[allow(clippy::cast_possible_truncation)]
            polygon_sizes.push(poly_verts.len() as u32);
            for k in 1..(poly_verts.len() - 1) {
                indices.push([poly_verts[0], poly_verts[k], poly_verts[k + 1]]);
            }
            for &ri in &face.regions {
                region_masks[ri][fi] = 1;
            }
            for (ci, dst) in face_int_cols.iter_mut().enumerate() {
                dst.push(face.int_attrs.get(ci).copied().unwrap_or(0));
            }
            outer_mask.push(i32::from(face.is_outer));
            inner_mask.push(i32::from(!face.is_outer));
            strand_indices.push(face.strand_index);
        }

        let face_ids: Vec<u64> = (0..polygon_sizes.len() as u64).collect();
        let mut attributes = BTreeMap::new();
        for (name, attr) in self.part_attrs {
            attributes.insert(name, attr);
        }
        attributes.insert(
            "curve_u".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 1,
                values: Values::F32(curve_us.into()),
                edges: None,
            },
        );
        if self.has_root_uv {
            attributes.insert(
                "curve_root_uv".to_owned(),
                Attribute {
                    level: Level::Point,
                    carry: Carry::Linear,
                    width: 2,
                    values: Values::F32(out_root_uvs.into()),
                    edges: None,
                },
            );
        }
        attributes.insert(
            "uv1".to_owned(),
            Attribute {
                level: Level::Corner,
                carry: Carry::LinearInIsland,
                width: 2,
                values: Values::F32(uv1s.into()),
                edges: None,
            },
        );
        attributes.insert(
            "tangent".to_owned(),
            Attribute {
                level: Level::Corner,
                carry: Carry::Linear,
                width: 4,
                values: Values::F32(tangents.into()),
                edges: None,
            },
        );
        attributes.insert(
            "flow".to_owned(),
            Attribute {
                level: Level::Corner,
                carry: Carry::LinearInIsland,
                width: 2,
                values: Values::F32(flows.into()),
                edges: None,
            },
        );
        attributes.insert(
            "curve_index".to_owned(),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(strand_indices.into()),
                edges: None,
            },
        );
        attributes.insert(
            "region/outer".to_owned(),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(outer_mask.into()),
                edges: None,
            },
        );
        attributes.insert(
            "region/inner".to_owned(),
            Attribute {
                level: Level::Face,
                carry: Carry::Majority,
                width: 1,
                values: Values::I32(inner_mask.into()),
                edges: None,
            },
        );
        for (name, col) in self.face_int_names.into_iter().zip(face_int_cols) {
            attributes.insert(
                name,
                Attribute {
                    level: Level::Face,
                    carry: Carry::Majority,
                    width: 1,
                    values: Values::I32(col.into()),
                    edges: None,
                },
            );
        }
        for (name, mask) in self.region_names.into_iter().zip(region_masks) {
            if mask.iter().any(|&v| v != 0) {
                attributes.insert(
                    name,
                    Attribute {
                        level: Level::Face,
                        carry: Carry::Majority,
                        width: 1,
                        values: Values::I32(mask.into()),
                        edges: None,
                    },
                );
            }
        }

        let morphs: Vec<(String, Morph)> = self
            .morph_names
            .into_iter()
            .zip(out_morphs)
            .map(|(name, pos)| {
                (
                    name,
                    Morph {
                        positions: pos.into(),
                        normals: None,
                    },
                )
            })
            .collect();

        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(polygon_sizes.into()),
            point_ids: Some(point_ids.into()),
            face_ids: Some(face_ids.into()),
            normals: Some(normals.into()),
            uvs: Some(uvs.into()),
            attributes,
            morphs,
            material: self.material,
            layer: self.layer,
            smooth_grazing: self.smooth_grazing,
            ..Mesh::default()
        };
        mesh.validate()?;
        Ok(mesh)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zero_area_face_and_degenerate_corner_do_not_poison_angle_weighted_normals() {
        let mut builder = CardBuilder::new(Vec::new(), Vec::new(), Vec::new());
        let p0 = builder.alloc_point(DVec3::new(0.0, 0.0, 0.0), 0.0, &[]);
        let p1 = builder.alloc_point(DVec3::new(1.0, 0.0, 0.0), 0.0, &[]);
        let p2 = builder.alloc_point(DVec3::new(1.0, 1.0, 0.0), 1.0, &[]);
        let p3 = builder.alloc_point(DVec3::new(0.0, 1.0, 0.0), 1.0, &[]);
        // Nearly collinear triangle pointing perpendicular (+Y) with sub-epsilon area (< 1e-10).
        let p_deg = builder.alloc_point(DVec3::new(0.5, 0.0, 1e-13), 0.0, &[]);

        let mk = |pid: u64, uv: [f32; 2]| PolyCorner {
            point_id: pid,
            smooth_group: 0,
            uv0: uv,
            uv1: uv,
            tangent_u: DVec3::X,
            tangent_v: DVec3::Y,
            flow: [0.0, -1.0],
        };
        builder.push_quad(
            [
                mk(p0, [0.0, 0.0]),
                mk(p1, [1.0, 0.0]),
                mk(p2, [1.0, 1.0]),
                mk(p3, [0.0, 1.0]),
            ],
            &[],
            true,
            0,
        );
        // Zero-area sliver along p0-p1 with normal ~ -Y; must be ignored by MIN_VEC_SQ guard.
        builder.push_tri(
            [mk(p0, [0.0, 0.0]), mk(p1, [1.0, 0.0]), mk(p_deg, [0.5, 0.0])],
            &[],
            true,
            0,
        );
        // Quad with a duplicate corner edge (p0 -> p0 -> p1 -> p2) whose collapsed corner must get zero weight.
        builder.push_quad(
            [
                mk(p0, [0.0, 0.0]),
                mk(p0, [0.0, 0.0]),
                mk(p1, [1.0, 0.0]),
                mk(p2, [1.0, 1.0]),
            ],
            &[],
            true,
            0,
        );

        let mesh = builder.build().expect("build");
        let nrms = mesh.normals.as_ref().expect("normals");
        let pids = mesh.point_ids.as_ref().expect("point_ids");
        for (vi, &pid) in pids.iter().enumerate() {
            if pid == p0 || pid == p1 {
                let n = DVec3::from_array(nrms[vi].map(f64::from));
                assert!(n.z > 0.9999, "degenerate face poisoned normal at pid={pid}: {n:?}");
            }
        }
    }
}
