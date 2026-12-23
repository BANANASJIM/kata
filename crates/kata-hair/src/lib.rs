//! Anime hair card sweeping, continuous canopy detachment, and paired-rail lofting from unified edge-curve IR.

pub mod builder;
pub mod canopy;
pub mod loft;
pub mod section;

use std::collections::BTreeMap;

use glam::{DQuat, DVec3};
use kata_lib::curve::rmf::{RmfFrame, resolve_graph_frames};
use kata_lib::curve::{CurveGraph, Segment, to_f32};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use builder::{
    CardBuilder, DiscreteIntSource, PolyCorner, collect_discrete_int_columns, map_v0, read_curve_root_uv,
    split_cap_v_ranges, subset_discrete_ints,
};
use section::{SectionProfile, TipMode};

const MIN_LEN: f64 = 1e-9;

fn default_section() -> String {
    "crescent".to_owned()
}
fn default_tip() -> String {
    "welded_point".to_owned()
}
const fn default_true() -> bool {
    true
}
const fn default_uv_pad() -> f64 {
    0.005
}
const fn default_width_scale() -> f64 {
    1.0
}
const fn default_thickness_scale() -> f64 {
    1.0
}
const fn default_root_thickness_floor() -> f64 {
    0.01
}
fn default_uv_layout() -> String {
    "atlas_rows".to_owned()
}
fn default_uv_density() -> String {
    "area".to_owned()
}
const fn default_uv_slots() -> usize {
    8
}

/// Parameters for [`cards`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CardsSpec {
    #[serde(default = "default_section")]
    pub section: String,
    #[serde(default)]
    pub custom_section: Option<Vec<[f64; 2]>>,
    #[serde(default = "default_true")]
    pub custom_closed: bool,
    #[serde(default = "default_tip")]
    pub tip: String,
    #[serde(default = "default_width_scale")]
    pub width_scale: f64,
    #[serde(default = "default_thickness_scale")]
    pub thickness_scale: f64,
    #[serde(default = "default_root_thickness_floor")]
    pub root_thickness_floor: f64,
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
    #[serde(default = "default_uv_layout")]
    pub uv_layout: String,
    #[serde(default = "default_uv_density")]
    pub uv_density: String,
    #[serde(default = "default_uv_slots")]
    pub uv_slots: usize,
    #[serde(default = "default_true")]
    pub cap_roots: bool,
}

/// Report returned by [`cards`].
#[derive(Clone, Debug, Serialize)]
pub struct CardsReport {
    pub strands: usize,
    pub segments: usize,
    pub splits: usize,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
    pub max_aspect_distortion: f64,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum UvLayout {
    SingleRow,
    AtlasRows,
    SharedSlots,
}

pub(crate) fn parse_uv_layout(raw: &str) -> Result<UvLayout, String> {
    match raw {
        "single_row" => Ok(UvLayout::SingleRow),
        "atlas_rows" => Ok(UvLayout::AtlasRows),
        "shared_slots" => Ok(UvLayout::SharedSlots),
        other => Err(format!(
            "unknown uv_layout {other:?}; choose 'single_row', 'atlas_rows', or 'shared_slots'"
        )),
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(crate) enum UvDensity {
    Area,
    Equal,
}

pub(crate) fn parse_uv_density(raw: &str) -> Result<UvDensity, String> {
    match raw {
        "area" => Ok(UvDensity::Area),
        "equal" => Ok(UvDensity::Equal),
        other => Err(format!("unknown uv_density {other:?}; choose 'area' or 'equal'")),
    }
}

pub(crate) struct SweepContext<'a> {
    pub(crate) graph: &'a CurveGraph,
    pub(crate) root_uvs: Option<&'a [[f32; 2]]>,
    pub(crate) segments: &'a [Segment],
    pub(crate) seg_frames: &'a [Vec<RmfFrame>],
    pub(crate) u_norm: &'a [f64],
    pub(crate) children_of_seg: &'a [Vec<usize>],
    pub(crate) section: &'a SectionProfile,
    pub(crate) tip_mode: TipMode,
    pub(crate) spec: &'a CardsSpec,
    pub(crate) region_idx: &'a BTreeMap<String, usize>,
    pub(crate) discrete_ints: &'a [(String, DiscreteIntSource<'a>)],
}

pub(crate) struct BranchState {
    pub(crate) strand_index: i32,
    pub(crate) u0_range: [f64; 2],
    pub(crate) v0_range: [f64; 2],
    pub(crate) uv1_outer_u: [f64; 2],
    pub(crate) uv1_inner_u: [f64; 2],
    pub(crate) uv1_v_range: [f64; 2],
    pub(crate) uv1_inner_v_range: [f64; 2],
    pub(crate) uv1_root_cap_v: [f64; 2],
    pub(crate) uv1_tip_cap_v: [f64; 2],
    /// Pre-emitted start ring when this segment begins at a manifold Y-split or canopy detachment.
    pub(crate) start_ring: Option<Vec<u64>>,
    pub(crate) start_v: Option<f64>,
    pub(crate) start_s: Option<DVec3>,
    pub(crate) start_t: Option<DVec3>,
    /// Index of the first segment vertex to emit after `start_ring` (1 for full segments).
    pub(crate) start_vertex_idx: usize,
    pub(crate) strip_groups: Vec<u32>,
    /// Optional smooth width transition `(u_start, u_end, left_hw_start, right_hw_start)` after canopy detachment.
    pub(crate) detach_width_blend: Option<(f64, f64, f64, f64)>,
}

pub(crate) fn rotated_frame(frame: RmfFrame, twist_deg: f32) -> (DVec3, DVec3, DVec3) {
    let angle = f64::from(twist_deg).to_radians();
    if angle.abs() <= 1e-12 {
        return (frame.tangent, frame.normal, frame.binormal);
    }
    let q = DQuat::from_axis_angle(frame.tangent, angle);
    let r = (q * frame.normal).normalize();
    let s = r.cross(frame.tangent).normalize();
    (frame.tangent, r, s)
}

pub(crate) fn station_dims(
    graph: &CurveGraph,
    v: usize,
    u_val: f64,
    section: &SectionProfile,
    spec: &CardsSpec,
) -> (f64, f64) {
    let hw = (0.5 * f64::from(graph.widths[v]) * spec.width_scale).max(1e-4);
    let raw_hth = 0.5 * f64::from(graph.thicknesses[v]) * spec.thickness_scale;
    // Root thickness floor tapers linearly from full floor at root (u = 0) to 0 at tip (u = 1) so roots keep
    // solid volume while tips taper cleanly without a blunt thickness shelf.
    let root_floor = hw * spec.root_thickness_floor * (1.0 - u_val.clamp(0.0, 1.0));
    let hth = if section.closed {
        raw_hth.max(root_floor).max(1e-4)
    } else {
        raw_hth.max(0.0)
    };
    (hw, hth)
}

pub(crate) fn morph_at_vertex(graph: &CurveGraph, v: usize) -> Vec<[f32; 3]> {
    graph.morphs.iter().map(|(_, m)| m.positions[v]).collect()
}

pub(crate) fn morph_lerp(graph: &CurveGraph, va: usize, vb: usize, alpha: f64) -> Vec<[f32; 3]> {
    let t = to_f32(alpha);
    graph
        .morphs
        .iter()
        .map(|(_, m)| {
            let a = m.positions[va];
            let b = m.positions[vb];
            [
                (b[0] - a[0]).mul_add(t, a[0]),
                (b[1] - a[1]).mul_add(t, a[1]),
                (b[2] - a[2]).mul_add(t, a[2]),
            ]
        })
        .collect()
}

pub(crate) fn root_uv_lerp(root_uvs: Option<&[[f32; 2]]>, va: usize, vb: usize, alpha: f64) -> [f32; 2] {
    let Some(uvs) = root_uvs else {
        return [0.0, 0.0];
    };
    let a = uvs[va];
    let b = uvs[vb];
    let t = to_f32(alpha);
    [(b[0] - a[0]).mul_add(t, a[0]), (b[1] - a[1]).mul_add(t, a[1])]
}

pub(crate) fn edge_regions(graph: &CurveGraph, edge_idx: usize, region_idx: &BTreeMap<String, usize>) -> Vec<usize> {
    let mut active = Vec::new();
    for (name, mask) in &graph.edge_regions {
        if mask[edge_idx]
            && let Some(&idx) = region_idx.get(name)
        {
            active.push(idx);
        }
    }
    active
}

pub(crate) fn segment_edge_at_u(graph_u_norm: &[f64], seg: &Segment, u_mid: f64) -> usize {
    for (k, &ei) in seg.edge_indices.iter().enumerate() {
        let ub = graph_u_norm[seg.vertices[k + 1]];
        if u_mid <= ub + 1e-9 || k + 1 == seg.edge_indices.len() {
            return ei;
        }
    }
    seg.edge_indices[0]
}

pub(crate) fn alloc_strip_groups(builder: &mut CardBuilder, buckets: &[u32]) -> Vec<u32> {
    let max_b = buckets.iter().copied().max().unwrap_or(0) as usize;
    let ids: Vec<u32> = (0..=max_b).map(|_| builder.alloc_group()).collect();
    buckets.iter().map(|&b| ids[b as usize]).collect()
}

/// Estimates `(max_arc_length, mean_width, surface_area)` of the tree rooted at segment `root_seg`.
#[allow(clippy::cast_precision_loss)]
pub(crate) fn strand_physical_dims(
    graph: &CurveGraph,
    segments: &[Segment],
    children_of_seg: &[Vec<usize>],
    root_seg: usize,
    width_scale: f64,
) -> (f64, f64, f64) {
    let mut max_len = 0.0_f64;
    let mut area_sum = 0.0_f64;
    let mut w_sum = 0.0_f64;
    let mut w_cnt = 0_usize;
    let mut stack = vec![(root_seg, 0.0_f64)];
    while let Some((si, prefix_len)) = stack.pop() {
        let seg = &segments[si];
        let mut seg_len = prefix_len;
        for pair in seg.vertices.windows(2) {
            let ds = graph.positions[pair[0]].distance(graph.positions[pair[1]]);
            let avg_w = f64::midpoint(f64::from(graph.widths[pair[0]]), f64::from(graph.widths[pair[1]])) * width_scale;
            seg_len += ds;
            area_sum = ds.mul_add(avg_w.max(1e-4), area_sum);
        }
        for &v in &seg.vertices {
            w_sum = f64::from(graph.widths[v]).mul_add(width_scale, w_sum);
            w_cnt += 1;
        }
        if children_of_seg[si].is_empty() {
            max_len = max_len.max(seg_len);
        } else {
            for &cs in &children_of_seg[si] {
                stack.push((cs, seg_len));
            }
        }
    }
    let mean_w = if w_cnt > 0 {
        (w_sum / (w_cnt as f64)).max(1e-4)
    } else {
        1e-2
    };
    let len = max_len.max(1e-4);
    (len, mean_w, area_sum.max(len * mean_w * 0.1).max(1e-8))
}

/// Ordered child split metadata computed from parent RMF transverse projection and child width ratios.
struct ChildSplitInfo {
    seg_idx: usize,
    u0_range: [f64; 2],
    u0_inner_range: [f64; 2],
    uv1_outer_u: [f64; 2],
    uv1_inner_u: [f64; 2],
    frac_end: f64,
    ring: Vec<u64>,
    v_start: f64,
    s_start: DVec3,
    t_start: DVec3,
    strip_groups: Vec<u32>,
}

/// Emits a watertight 2-manifold K-way split (K >= 2) connecting `parent_ring` to `K` child start rings.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
fn emit_manifold_split(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    parent_seg_idx: usize,
    parent_ring: &[u64],
    parent_v: f64,
    parent_frame: RmfFrame,
    parent_state: &BranchState,
    child_seg_indices: &[usize],
    regions: &[usize],
) -> Vec<ChildSplitInfo> {
    let seg_p = &ctx.segments[parent_seg_idx];
    let junc_v = seg_p.vertices[seg_p.vertices.len() - 1];
    let junc_pos = ctx.graph.positions[junc_v];
    let junc_u = ctx.u_norm[junc_v];
    let (t_p, r_p, s_p) = rotated_frame(parent_frame, ctx.graph.twists[junc_v]);
    let (p_hw, p_hth) = station_dims(ctx.graph, junc_v, junc_u, ctx.section, ctx.spec);

    // 1. Order children left-to-right by projecting each child's initial tangent onto parent's transverse axis `s_p`.
    let mut ordered: Vec<(usize, f64)> = child_seg_indices
        .iter()
        .map(|&cs| {
            let c_seg = &ctx.segments[cs];
            let c_next = c_seg.vertices[1];
            let dir = (ctx.graph.positions[c_next] - junc_pos).try_normalize().unwrap_or(t_p);
            (cs, dir.dot(s_p))
        })
        .collect();
    ordered.sort_by(|a, b| a.1.total_cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    // 2. Partition parent width & continuous UV intervals by child width ratios.
    let child_widths: Vec<f64> = ordered
        .iter()
        .map(|&(cs, _)| {
            let v1 = ctx.segments[cs].vertices[1];
            (f64::from(ctx.graph.widths[v1]) * ctx.spec.width_scale).max(1e-4)
        })
        .collect();
    let total_w: f64 = child_widths.iter().sum::<f64>().max(1e-4);

    let k_count = ordered.len();
    let du0 = parent_state.u0_range[1] - parent_state.u0_range[0];
    let du1_out = parent_state.uv1_outer_u[1] - parent_state.uv1_outer_u[0];
    let du1_in = parent_state.uv1_inner_u[1] - parent_state.uv1_inner_u[0];
    // Per-seam UV1 crotch padding clamped to at most 20% of the narrower adjacent child's width share
    // so every child keeps >= 60% of its UV1 width (strictly u0 < u1, zero flips/overlap) even at 100:1 ratios.
    let child_fracs: Vec<f64> = child_widths.iter().map(|&cw| cw / total_w).collect();
    let seam_pad1_o: Vec<f64> = (0..(k_count - 1))
        .map(|c| {
            let min_f = child_fracs[c].min(child_fracs[c + 1]);
            (du1_out * 0.025).min(du1_out * min_f * 0.20)
        })
        .collect();
    let seam_pad1_i: Vec<f64> = (0..(k_count - 1))
        .map(|c| {
            let min_f = child_fracs[c].min(child_fracs[c + 1]);
            (du1_in * 0.025).min(du1_in * min_f * 0.20)
        })
        .collect();

    // Advance all children by a shared normalized-u step capped at 45% of the shortest child first edge
    // so every child start ring sits on one horizontal UV line (l_v0 == r_v0) with clean longitudinal
    // clearance downstream of the saddle vertices.
    let min_child_du = ordered
        .iter()
        .map(|&(cs, _)| (ctx.u_norm[ctx.segments[cs].vertices[1]] - junc_u).max(1e-6))
        .fold(f64::INFINITY, f64::min);
    let common_du = (0.45 * min_child_du).max(1e-6);
    let common_v_start = (junc_u + common_du).min(1.0 - 1e-5);

    let mut children = Vec::with_capacity(k_count);
    let mut acc = 0.0_f64;

    for (ci, (&(cs, _), &frac)) in ordered.iter().zip(&child_fracs).enumerate() {
        let a = acc;
        let b = if ci + 1 == k_count { 1.0 } else { acc + frac };
        acc = b;

        let c_seg = &ctx.segments[cs];
        let v1 = c_seg.vertices[1];
        let child_du = (ctx.u_norm[v1] - junc_u).max(1e-6);
        let advance_t = (common_du / child_du).clamp(0.10, 0.45);
        let v_start = common_v_start;
        // Start each child from its exact partitioned parent slot and advance smoothly toward `v1`
        // so the fork peels organically without a sideways elbow kink.
        let slot_mid = (a + b - 1.0) * p_hw;
        let slot_origin = junc_pos + s_p * slot_mid;
        let c_center = slot_origin.lerp(ctx.graph.positions[v1], advance_t);

        let c_frame = ctx.seg_frames[cs][0];
        let (t_c_raw, r_c_raw, s_c_raw) = rotated_frame(c_frame, ctx.graph.twists[junc_v]);
        let (t_c, r_init, s_init) = if t_p.dot(t_c_raw) >= 0.0 && r_p.dot(r_c_raw) >= 0.0 {
            let frame_blend = (advance_t * 2.0).clamp(0.15, 0.55);
            if let Some(t_b) = t_p.lerp(t_c_raw, frame_blend).try_normalize()
                && let Some(r_b) = {
                    let r_mix = r_p.lerp(r_c_raw, frame_blend);
                    (r_mix - t_b * r_mix.dot(t_b)).try_normalize()
                }
                && let Some(s_b) = r_b.cross(t_b).try_normalize()
            {
                (t_b, r_b, s_b)
            } else {
                (t_c_raw, r_c_raw, s_c_raw)
            }
        } else {
            (t_c_raw, r_c_raw, s_c_raw)
        };
        let slot_hw = (p_hw * (b - a) * 0.90).max(1e-4);
        let child_hw_v1 = (0.5 * f64::from(ctx.graph.widths[v1]) * ctx.spec.width_scale).max(1e-4);
        let c_hw = slot_hw
            .min((child_hw_v1 - slot_hw).mul_add(advance_t, slot_hw))
            .max(1e-4);
        let child_hth_v1 = (0.5 * f64::from(ctx.graph.thicknesses[v1]) * ctx.spec.thickness_scale).max(1e-4);
        let c_hth = (child_hth_v1 - p_hth).mul_add(advance_t, p_hth).max(1e-4);
        let c_morphs = morph_lerp(ctx.graph, junc_v, v1, advance_t);
        builder.set_active_root_uv(root_uv_lerp(ctx.root_uvs, junc_v, v1, advance_t));

        let ring = builder.emit_ring(ctx.section, c_center, s_init, r_init, c_hw, c_hth, v_start, &c_morphs);
        // Inherit parent smooth groups: distinct child point_ids prevent cross-sibling normal bleed
        // while keeping C1-smooth shading continuity across the bifurcation ring.
        let strip_groups = parent_state.strip_groups.clone();

        // Keep child UV0 partitions contiguous (zero seam gap) while UV1 reserves a per-seam clamped crotch gap
        // for zero-overlap baking; saddle triangles T2/T5 receive an isotropic local UV0 span matching 3D width.
        let left_pad1_o = if ci > 0 { seam_pad1_o[ci - 1] } else { 0.0 };
        let right_pad1_o = if ci + 1 < k_count { seam_pad1_o[ci] } else { 0.0 };
        let left_pad1_i = if ci + 1 < k_count { seam_pad1_i[ci] } else { 0.0 };
        let right_pad1_i = if ci > 0 { seam_pad1_i[ci - 1] } else { 0.0 };
        let in_a = 1.0 - b;
        let in_b = 1.0 - a;

        children.push(ChildSplitInfo {
            seg_idx: cs,
            u0_range: [
                du0.mul_add(a, parent_state.u0_range[0]),
                du0.mul_add(b, parent_state.u0_range[0]),
            ],
            u0_inner_range: [
                du0.mul_add(in_a, parent_state.u0_range[0]),
                du0.mul_add(in_b, parent_state.u0_range[0]),
            ],
            uv1_outer_u: [
                du1_out.mul_add(a, parent_state.uv1_outer_u[0]) + left_pad1_o,
                du1_out.mul_add(b, parent_state.uv1_outer_u[0]) - right_pad1_o,
            ],
            uv1_inner_u: [
                du1_in.mul_add(in_a, parent_state.uv1_inner_u[0]) + left_pad1_i,
                du1_in.mul_add(in_b, parent_state.uv1_inner_u[0]) - right_pad1_i,
            ],
            frac_end: b,
            ring,
            v_start,
            s_start: s_init,
            t_start: t_c,
            strip_groups,
        });
    }

    let junc_morphs = morph_at_vertex(ctx.graph, junc_v);
    if let Some(uvs) = ctx.root_uvs {
        builder.set_active_root_uv(uvs[junc_v]);
    }
    if ctx.section.closed {
        emit_closed_manifold_split(
            ctx,
            builder,
            parent_ring,
            parent_v,
            junc_pos,
            junc_u,
            &junc_morphs,
            (t_p, r_p, s_p),
            (p_hw, p_hth),
            parent_state,
            &children,
            regions,
        );
    } else {
        emit_open_split(
            ctx,
            builder,
            parent_ring,
            parent_v,
            junc_pos,
            junc_u,
            &junc_morphs,
            (t_p, s_p),
            p_hw,
            parent_state,
            &children,
            regions,
        );
    }

    children
}

struct LoopNode {
    pid: u64,
    u0: f32,
    u1_out: f32,
    u1_in: f32,
    v0: f32,
    v1: f32,
    is_saddle: bool,
}

/// Tightens `alpha_limit` so a fan triangle `[P(u_p, v_p), Q_a, Q_b]` with strictly increasing `u_a < u_b`
/// stays strictly positive in 2D UV area whenever exactly one of `Q_a, Q_b` sits at the saddle `v_s`.
fn tighten_saddle_alpha(alpha_limit: &mut f64, u_p: f64, u_a: f64, a_saddle: bool, u_b: f64, b_saddle: bool) {
    let du = u_b - u_a;
    if du <= 0.0 || a_saddle == b_saddle {
        return;
    }
    if a_saddle && u_b > u_p {
        *alpha_limit = (*alpha_limit).min(du / (u_b - u_p));
    } else if b_saddle && u_p > u_a {
        *alpha_limit = (*alpha_limit).min(du / (u_p - u_a));
    }
}

/// Computes a safe normalized UV parameter `u_s_uv in (parent_v, v_child)` for split saddle vertices.
fn resolve_saddle_uv_u(parent_v: f64, junc_u: f64, v_child: f64, alpha_limit: f64) -> f64 {
    let span = (v_child - parent_v).max(1e-9);
    let t_nat = ((v_child - junc_u) / span).clamp(1e-3, 0.99);
    let cap = (0.65 * alpha_limit).clamp(1e-6, 0.99);
    let alpha = t_nat.min(cap);
    alpha.mul_add(-span, v_child)
}

/// Watertight 2-manifold closed-tube K-way bifurcation/trifurcation using 6-triangle crotch saddles
/// and a K:1 parent-to-merged-loop transition stitch.
#[allow(clippy::too_many_lines, clippy::too_many_arguments, clippy::similar_names)]
fn emit_closed_manifold_split(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    parent_ring: &[u64],
    parent_v: f64,
    junc_pos: DVec3,
    junc_u: f64,
    junc_morphs: &[[f32; 3]],
    parent_axes: (DVec3, DVec3, DVec3),
    parent_dims: (f64, f64),
    parent_state: &BranchState,
    children: &[ChildSplitInfo],
    regions: &[usize],
) {
    let (t_p, r_p, s_p) = parent_axes;
    let (p_hw, p_hth) = parent_dims;
    let sec = ctx.section;
    let m = sec.vertices.len();
    let r_idx = sec.right_edge;
    let k_count = children.len();
    let du0 = parent_state.u0_range[1] - parent_state.u0_range[0];
    let du1_out = parent_state.uv1_outer_u[1] - parent_state.uv1_outer_u[0];
    let du1_in = parent_state.uv1_inner_u[1] - parent_state.uv1_inner_u[0];
    let v0_range = parent_state.v0_range;
    let v1_out_range = parent_state.uv1_v_range;
    let v1_in_range = parent_state.uv1_inner_v_range;
    let si = parent_state.strand_index;

    let sg_out_left = parent_state.strip_groups[0];
    let sg_out_right = parent_state.strip_groups[r_idx - 1];
    let sg_in_left = parent_state.strip_groups[m - 1];
    let sg_in_right = parent_state.strip_groups[r_idx];

    let mut s_out_ids = Vec::with_capacity(k_count - 1);
    let mut s_in_ids = Vec::with_capacity(k_count - 1);
    let mut split_u_fracs = Vec::with_capacity(k_count - 1);

    for child in &children[..(k_count - 1)] {
        let u_frac = child.frac_end;
        split_u_fracs.push(u_frac);
        let lat_x = 2.0f64.mul_add(u_frac, -1.0) * p_hw;
        let y_out_sec = sec.sample_wall_y(u_frac, true);
        let y_in_sec = sec.sample_wall_y(u_frac, false);
        let y_out = (y_out_sec * 0.92).max(y_in_sec + 0.15);
        let p_out = junc_pos + s_p * lat_x + r_p * (p_hth * y_out);
        let p_in = junc_pos + s_p * lat_x + r_p * (p_hth * y_in_sec);
        s_out_ids.push(builder.alloc_point(p_out, junc_u, junc_morphs));
        s_in_ids.push(builder.alloc_point(p_in, junc_u, junc_morphs));
    }

    // Build the single merged top loop of exact length K * M (K*R outer edges + K*(M-R) inner edges).
    // Saddle v coordinates are resolved first so every crotch triangle (T1..T6) AND every parent stitch
    // triangle is strictly positive in both uv0 and uv1 for arbitrary K >= 2 and unequal child widths/steps.
    let mut merged: Vec<LoopNode> = Vec::with_capacity(k_count * m);
    for (ci, child) in children.iter().enumerate() {
        let start_j = usize::from(ci > 0);
        let end_j = if ci + 1 == k_count { r_idx + 1 } else { r_idx };
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1_o = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let c_du1_i = child.uv1_inner_u[1] - child.uv1_inner_u[0];
        let cv0 = map_v0(v0_range, child.v_start);
        let cv1 = map_v0(v1_out_range, child.v_start);
        for j in start_j..end_j {
            let us = sec.vertices[j].u_s;
            let us_in = 1.0 - us;
            merged.push(LoopNode {
                pid: child.ring[j],
                u0: to_f32(c_du0.mul_add(us, child.u0_range[0])),
                u1_out: to_f32(c_du1_o.mul_add(us, child.uv1_outer_u[0])),
                u1_in: to_f32(c_du1_i.mul_add(us_in, child.uv1_inner_u[0])),
                v0: cv0,
                v1: cv1,
                is_saddle: false,
            });
        }
        if ci + 1 < k_count {
            let uf = split_u_fracs[ci];
            merged.push(LoopNode {
                pid: s_out_ids[ci],
                u0: to_f32(du0.mul_add(uf, parent_state.u0_range[0])),
                u1_out: to_f32(du1_out.mul_add(uf, parent_state.uv1_outer_u[0])),
                u1_in: to_f32(du1_in.mul_add(1.0 - uf, parent_state.uv1_inner_u[0])),
                v0: 0.0,
                v1: 0.0,
                is_saddle: true,
            });
        }
    }
    for ci in (0..k_count).rev() {
        let child = &children[ci];
        let c_du0_i = child.u0_inner_range[1] - child.u0_inner_range[0];
        let c_du1_o = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let c_du1_i = child.uv1_inner_u[1] - child.uv1_inner_u[0];
        let cv0 = map_v0(v0_range, child.v_start);
        let cv1 = map_v0(v1_in_range, child.v_start);
        for j in (r_idx + 1)..m {
            let us_in = 1.0 - sec.vertices[j].u_s;
            merged.push(LoopNode {
                pid: child.ring[j],
                u0: to_f32(c_du0_i.mul_add(us_in, child.u0_inner_range[0])),
                u1_out: to_f32(c_du1_o.mul_add(sec.vertices[j].u_s, child.uv1_outer_u[0])),
                u1_in: to_f32(c_du1_i.mul_add(us_in, child.uv1_inner_u[0])),
                v0: cv0,
                v1: cv1,
                is_saddle: false,
            });
        }
        if ci > 0 {
            let uf_in = 1.0 - split_u_fracs[ci - 1];
            merged.push(LoopNode {
                pid: s_in_ids[ci - 1],
                u0: to_f32(du0.mul_add(uf_in, parent_state.u0_range[0])),
                u1_out: to_f32(du1_out.mul_add(split_u_fracs[ci - 1], parent_state.uv1_outer_u[0])),
                u1_in: to_f32(du1_in.mul_add(uf_in, parent_state.uv1_inner_u[0])),
                v0: 0.0,
                v1: 0.0,
                is_saddle: true,
            });
        }
    }
    debug_assert_eq!(merged.len(), k_count * m);

    let total_merged = merged.len();
    let merged_uv_at = |idx: usize, is_outer: bool| -> (f64, f64, bool) {
        let node = &merged[idx % total_merged];
        if is_outer {
            (f64::from(node.u0), f64::from(node.u1_out), node.is_saddle)
        } else if idx.is_multiple_of(total_merged) {
            (parent_state.u0_range[1], parent_state.uv1_inner_u[1], false)
        } else if idx % total_merged == k_count * r_idx {
            (parent_state.u0_range[0], parent_state.uv1_inner_u[0], false)
        } else {
            (f64::from(node.u0), f64::from(node.u1_in), node.is_saddle)
        }
    };
    let mut alpha_limit = 1.0_f64;
    for j in 0..m {
        let j1 = (j + 1) % m;
        let is_outer = sec.strip_is_outer(j);
        let (us0, us1) = if is_outer {
            (sec.vertices[j].u_s, sec.vertices[j1].u_s)
        } else {
            (1.0 - sec.vertices[j].u_s, 1.0 - sec.vertices[j1].u_s)
        };
        let u0_pa = du0.mul_add(us0, parent_state.u0_range[0]);
        let u0_pb = du0.mul_add(us1, parent_state.u0_range[0]);
        let u1_pa = if is_outer {
            du1_out.mul_add(us0, parent_state.uv1_outer_u[0])
        } else {
            du1_in.mul_add(us0, parent_state.uv1_inner_u[0])
        };
        let u1_pb = if is_outer {
            du1_out.mul_add(us1, parent_state.uv1_outer_u[0])
        } else {
            du1_in.mul_add(us1, parent_state.uv1_inner_u[0])
        };
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            let (u0a, u1a, sa) = merged_uv_at(base + step, is_outer);
            let (u0b, u1b, sb) = merged_uv_at(base + step + 1, is_outer);
            tighten_saddle_alpha(&mut alpha_limit, u0_pa, u0a, sa, u0b, sb);
            tighten_saddle_alpha(&mut alpha_limit, u1_pa, u1a, sa, u1b, sb);
        }
        for step in mid..k_count {
            let (u0a, u1a, sa) = merged_uv_at(base + step, is_outer);
            let (u0b, u1b, sb) = merged_uv_at(base + step + 1, is_outer);
            tighten_saddle_alpha(&mut alpha_limit, u0_pb, u0a, sa, u0b, sb);
            tighten_saddle_alpha(&mut alpha_limit, u1_pb, u1a, sa, u1b, sb);
        }
    }

    let u_s_uv = resolve_saddle_uv_u(parent_v, junc_u, children[0].v_start, alpha_limit);
    let v0_j = map_v0(v0_range, u_s_uv);
    let v1_out_j = map_v0(v1_out_range, u_s_uv);
    let v1_in_j = map_v0(v1_in_range, u_s_uv);
    for (idx, node) in merged.iter_mut().enumerate() {
        if node.is_saddle {
            node.v0 = v0_j;
            node.v1 = if idx < k_count * r_idx { v1_out_j } else { v1_in_j };
        }
    }

    // Emit the 6 saddle triangles T1..T6 between each adjacent pair of children (c, c + 1).
    for c in 0..(k_count - 1) {
        let left = &children[c];
        let right = &children[c + 1];
        let u_frac = split_u_fracs[c];
        let u_in_frac = 1.0 - u_frac;
        let s_out = s_out_ids[c];
        let s_in = s_in_ids[c];

        let u0_so = to_f32(du0.mul_add(u_frac, parent_state.u0_range[0]));
        let u0_si = to_f32(du0.mul_add(u_in_frac, parent_state.u0_range[0]));
        let u1_so = to_f32(du1_out.mul_add(u_frac, parent_state.uv1_outer_u[0]));
        let u1_si = to_f32(du1_in.mul_add(u_in_frac, parent_state.uv1_inner_u[0]));

        let l_v0 = map_v0(v0_range, left.v_start);
        let l_v1_o = map_v0(v1_out_range, left.v_start);
        let l_v1_i = map_v0(v1_in_range, left.v_start);
        let r_v0 = map_v0(v0_range, right.v_start);
        let r_v1_o = map_v0(v1_out_range, right.v_start);
        let r_v1_i = map_v0(v1_in_range, right.v_start);
        let l_du0 = left.u0_range[1] - left.u0_range[0];
        let r_du0 = right.u0_range[1] - right.u0_range[0];
        let l_du0_i = left.u0_inner_range[1] - left.u0_inner_range[0];
        let r_du0_i = right.u0_inner_range[1] - right.u0_inner_range[0];
        let l_du1_o = left.uv1_outer_u[1] - left.uv1_outer_u[0];
        let r_du1_o = right.uv1_outer_u[1] - right.uv1_outer_u[0];
        let l_du1_i = left.uv1_inner_u[1] - left.uv1_inner_u[0];
        let r_du1_i = right.uv1_inner_u[1] - right.uv1_inner_u[0];

        let mk_c = |pid: u64, sg: u32, u0: f32, v0: f32, u1: f32, v1: f32, is_outer: bool| PolyCorner {
            point_id: pid,
            smooth_group: sg,
            uv0: [u0, v0],
            uv1: [u1, v1],
            tangent_u: if is_outer { s_p } else { -s_p },
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };

        let pv_rm1 = sec.vertices[r_idx - 1].u_s;
        let pv_r = sec.vertices[r_idx].u_s;
        let pv_rp1_in = 1.0 - sec.vertices[(r_idx + 1) % m].u_s;
        let pv_r_in = 1.0 - sec.vertices[r_idx].u_s;
        let pv_0 = sec.vertices[0].u_s;
        let pv_1 = sec.vertices[1].u_s;
        let pv_0_in = 1.0 - sec.vertices[0].u_s;
        let pv_mm1_in = 1.0 - sec.vertices[m - 1].u_s;

        let u0_lr_out = to_f32(l_du0.mul_add(pv_r, left.u0_range[0]));
        let u1_lr_out = to_f32(l_du1_o.mul_add(pv_r, left.uv1_outer_u[0]));
        let u0_r0_out = to_f32(r_du0.mul_add(pv_0, right.u0_range[0]));
        let u1_r0_out = to_f32(r_du1_o.mul_add(pv_0, right.uv1_outer_u[0]));

        let u0_r0_in = to_f32(r_du0_i.mul_add(pv_0_in, right.u0_inner_range[0]));
        let u1_r0_in = to_f32(r_du1_i.mul_add(pv_0_in, right.uv1_inner_u[0]));
        let u0_lr_in = to_f32(l_du0_i.mul_add(pv_r_in, left.u0_inner_range[0]));
        let u1_lr_in = to_f32(l_du1_i.mul_add(pv_r_in, left.uv1_inner_u[0]));

        // T1 = [S_out, L_{R-1}, L_R]
        builder.push_tri(
            [
                mk_c(s_out, sg_out_right, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(
                    left.ring[r_idx - 1],
                    sg_out_right,
                    to_f32(l_du0.mul_add(pv_rm1, left.u0_range[0])),
                    l_v0,
                    to_f32(l_du1_o.mul_add(pv_rm1, left.uv1_outer_u[0])),
                    l_v1_o,
                    true,
                ),
                mk_c(left.ring[r_idx], sg_out_right, u0_lr_out, l_v0, u1_lr_out, l_v1_o, true),
            ],
            regions,
            true,
            si,
        );
        // T2 = [S_out, L_R, R_0]: give the crotch triangle a local isotropic UV0 half-width matching
        // the 3D gap between L_R and R_0 so stretch_l2 stays bounded without creating a gap on child UV0 spans.
        let crotch_hw0_out = (du0 * 0.04).min(0.4 * l_du0).min(0.4 * r_du0);
        let u0_so_f64 = du0.mul_add(u_frac, parent_state.u0_range[0]);
        let u0_t2_l = to_f32((u0_so_f64 - crotch_hw0_out).max(parent_state.u0_range[0]));
        let u0_t2_r = to_f32((u0_so_f64 + crotch_hw0_out).min(parent_state.u0_range[1]));
        builder.push_tri(
            [
                mk_c(s_out, sg_out_left, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(left.ring[r_idx], sg_out_right, u0_t2_l, l_v0, u1_lr_out, l_v1_o, true),
                mk_c(right.ring[0], sg_out_left, u0_t2_r, r_v0, u1_r0_out, r_v1_o, true),
            ],
            regions,
            true,
            si,
        );
        // T3 = [S_out, R_0, R_1]
        builder.push_tri(
            [
                mk_c(s_out, sg_out_left, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(right.ring[0], sg_out_left, u0_r0_out, r_v0, u1_r0_out, r_v1_o, true),
                mk_c(
                    right.ring[1],
                    sg_out_left,
                    to_f32(r_du0.mul_add(pv_1, right.u0_range[0])),
                    r_v0,
                    to_f32(r_du1_o.mul_add(pv_1, right.uv1_outer_u[0])),
                    r_v1_o,
                    true,
                ),
            ],
            regions,
            true,
            si,
        );
        // T4 = [S_in, R_{M-1}, R_0]
        builder.push_tri(
            [
                mk_c(s_in, sg_in_left, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(
                    right.ring[m - 1],
                    sg_in_left,
                    to_f32(r_du0_i.mul_add(pv_mm1_in, right.u0_inner_range[0])),
                    r_v0,
                    to_f32(r_du1_i.mul_add(pv_mm1_in, right.uv1_inner_u[0])),
                    r_v1_i,
                    false,
                ),
                mk_c(right.ring[0], sg_in_left, u0_r0_in, r_v0, u1_r0_in, r_v1_i, false),
            ],
            regions,
            false,
            si,
        );
        // T5 = [S_in, R_0, L_R]
        let crotch_hw0_in = (du0 * 0.04).min(0.4 * l_du0_i).min(0.4 * r_du0_i);
        let u0_si_f64 = du0.mul_add(u_in_frac, parent_state.u0_range[0]);
        let u0_t5_l = to_f32((u0_si_f64 - crotch_hw0_in).max(parent_state.u0_range[0]));
        let u0_t5_r = to_f32((u0_si_f64 + crotch_hw0_in).min(parent_state.u0_range[1]));
        builder.push_tri(
            [
                mk_c(s_in, sg_in_right, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(right.ring[0], sg_in_left, u0_t5_l, r_v0, u1_r0_in, r_v1_i, false),
                mk_c(left.ring[r_idx], sg_in_right, u0_t5_r, l_v0, u1_lr_in, l_v1_i, false),
            ],
            regions,
            false,
            si,
        );
        // T6 = [S_in, L_R, L_{R+1}]
        builder.push_tri(
            [
                mk_c(s_in, sg_in_right, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(left.ring[r_idx], sg_in_right, u0_lr_in, l_v0, u1_lr_in, l_v1_i, false),
                mk_c(
                    left.ring[(r_idx + 1) % m],
                    sg_in_right,
                    to_f32(l_du0_i.mul_add(pv_rp1_in, left.u0_inner_range[0])),
                    l_v0,
                    to_f32(l_du1_i.mul_add(pv_rp1_in, left.uv1_inner_u[0])),
                    l_v1_i,
                    false,
                ),
            ],
            regions,
            false,
            si,
        );
    }

    let v0_p = map_v0(v0_range, parent_v);
    let v1_out_p = map_v0(v1_out_range, parent_v);
    let v1_in_p = map_v0(v1_in_range, parent_v);
    for j in 0..m {
        let j1 = (j + 1) % m;
        let is_outer = sec.strip_is_outer(j);
        let sg = parent_state.strip_groups[j];
        let v1_p = if is_outer { v1_out_p } else { v1_in_p };
        let tu_p = if is_outer { s_p } else { -s_p };

        let (us0, us1) = if is_outer {
            (sec.vertices[j].u_s, sec.vertices[j1].u_s)
        } else {
            (1.0 - sec.vertices[j].u_s, 1.0 - sec.vertices[j1].u_s)
        };
        let pa = PolyCorner {
            point_id: parent_ring[j],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us0, parent_state.u0_range[0])), v0_p],
            uv1: [
                to_f32(if is_outer {
                    du1_out.mul_add(us0, parent_state.uv1_outer_u[0])
                } else {
                    du1_in.mul_add(us0, parent_state.uv1_inner_u[0])
                }),
                v1_p,
            ],
            tangent_u: tu_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };
        let pb = PolyCorner {
            point_id: parent_ring[j1],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us1, parent_state.u0_range[0])), v0_p],
            uv1: [
                to_f32(if is_outer {
                    du1_out.mul_add(us1, parent_state.uv1_outer_u[0])
                } else {
                    du1_in.mul_add(us1, parent_state.uv1_inner_u[0])
                }),
                v1_p,
            ],
            tangent_u: tu_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };

        let q_corner = |idx: usize| -> PolyCorner {
            let node = &merged[idx % total_merged];
            // Seam nodes shared between outer and inner halves (child[K-1].ring[r_idx] and child[0].ring[0])
            // carry outer UVs in `node`; clamp them to the inner edge [0, 1] for inner-wall stitch faces.
            let (u0_val, u1_val, v1_val) = if is_outer {
                (node.u0, node.u1_out, node.v1)
            } else if idx.is_multiple_of(total_merged) {
                // `merged[0]` is child[0].ring[0], which is the right endpoint (`u_in = 1`) of the inner loop.
                (
                    to_f32(parent_state.u0_range[1]),
                    to_f32(parent_state.uv1_inner_u[1]),
                    map_v0(v1_in_range, children[0].v_start),
                )
            } else if idx % total_merged == k_count * r_idx {
                // `merged[k_count * r_idx]` is child[K-1].ring[r_idx], the left endpoint (`u_in = 0`) of the inner loop.
                (
                    to_f32(parent_state.u0_range[0]),
                    to_f32(parent_state.uv1_inner_u[0]),
                    map_v0(v1_in_range, children[k_count - 1].v_start),
                )
            } else {
                (node.u0, node.u1_in, node.v1)
            };
            PolyCorner {
                point_id: node.pid,
                smooth_group: sg,
                uv0: [u0_val, node.v0],
                uv1: [u1_val, v1_val],
                tangent_u: tu_p,
                tangent_v: -t_p,
                flow: [0.0, -1.0],
            }
        };

        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            builder.push_tri(
                [pa, q_corner(base + step), q_corner(base + step + 1)],
                regions,
                is_outer,
                si,
            );
        }
        builder.push_tri([pa, q_corner(base + mid), pb], regions, is_outer, si);
        for step in mid..k_count {
            builder.push_tri(
                [pb, q_corner(base + step), q_corner(base + step + 1)],
                regions,
                is_outer,
                si,
            );
        }
    }
}

/// Clean manifold open-ribbon K-way V-split for `flat` (`m == 2`) and general open (`m >= 3`) cross-sections.
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
fn emit_open_split(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    parent_ring: &[u64],
    parent_v: f64,
    junc_pos: DVec3,
    junc_u: f64,
    junc_morphs: &[[f32; 3]],
    parent_axes: (DVec3, DVec3),
    p_hw: f64,
    parent_state: &BranchState,
    children: &[ChildSplitInfo],
    regions: &[usize],
) {
    let (t_p, s_p) = parent_axes;
    let sec = ctx.section;
    let m = sec.vertices.len();
    let k_count = children.len();
    let du0 = parent_state.u0_range[1] - parent_state.u0_range[0];
    let du1 = parent_state.uv1_outer_u[1] - parent_state.uv1_outer_u[0];
    let v0_range = parent_state.v0_range;
    let v1_range = parent_state.uv1_v_range;
    let sg = parent_state.strip_groups[0];
    let si = parent_state.strand_index;
    let v0_p = map_v0(v0_range, parent_v);
    let v1_p = map_v0(v1_range, parent_v);

    let child_corner = |child: &ChildSplitInfo, j: usize| -> PolyCorner {
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1 = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let cv0 = map_v0(v0_range, child.v_start);
        let cv1 = map_v0(v1_range, child.v_start);
        let us = sec.vertices[j].u_s;
        PolyCorner {
            point_id: child.ring[j],
            smooth_group: sg,
            uv0: [to_f32(c_du0.mul_add(us, child.u0_range[0])), cv0],
            uv1: [to_f32(c_du1.mul_add(us, child.uv1_outer_u[0])), cv1],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        }
    };

    let mut crotches: Vec<PolyCorner> = Vec::with_capacity(k_count - 1);
    for child in &children[..(k_count - 1)] {
        let uf = child.frac_end;
        let s_id = builder.alloc_point(junc_pos + s_p * (2.0_f64.mul_add(uf, -1.0) * p_hw), junc_u, junc_morphs);
        crotches.push(PolyCorner {
            point_id: s_id,
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(uf, parent_state.u0_range[0])), 0.0],
            uv1: [to_f32(du1.mul_add(uf, parent_state.uv1_outer_u[0])), 0.0],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        });
    }

    let mut top_chain: Vec<(PolyCorner, bool)> = Vec::with_capacity(k_count * (m - 1) + 1);
    if m == 2 {
        top_chain.push((child_corner(&children[0], 0), false));
        for &c in &crotches {
            top_chain.push((c, true));
        }
        top_chain.push((child_corner(&children[k_count - 1], 1), false));
    } else {
        for (ci, child) in children.iter().enumerate() {
            let start_j = usize::from(ci > 0);
            let end_j = if ci + 1 == k_count { m } else { m - 1 };
            for j in start_j..end_j {
                top_chain.push((child_corner(child, j), false));
            }
            if ci + 1 < k_count {
                top_chain.push((crotches[ci], true));
            }
        }
    }
    debug_assert_eq!(top_chain.len(), k_count * (m - 1) + 1);

    let mut alpha_limit = 1.0_f64;
    for j in 0..(m - 1) {
        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j + 1].u_s;
        let u0_pa = du0.mul_add(us0, parent_state.u0_range[0]);
        let u0_pb = du0.mul_add(us1, parent_state.u0_range[0]);
        let u1_pa = du1.mul_add(us0, parent_state.uv1_outer_u[0]);
        let u1_pb = du1.mul_add(us1, parent_state.uv1_outer_u[0]);
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            let (ca, sa) = top_chain[base + step];
            let (cb, sb) = top_chain[base + step + 1];
            tighten_saddle_alpha(
                &mut alpha_limit,
                u0_pa,
                f64::from(ca.uv0[0]),
                sa,
                f64::from(cb.uv0[0]),
                sb,
            );
            tighten_saddle_alpha(
                &mut alpha_limit,
                u1_pa,
                f64::from(ca.uv1[0]),
                sa,
                f64::from(cb.uv1[0]),
                sb,
            );
        }
        for step in mid..k_count {
            let (ca, sa) = top_chain[base + step];
            let (cb, sb) = top_chain[base + step + 1];
            tighten_saddle_alpha(
                &mut alpha_limit,
                u0_pb,
                f64::from(ca.uv0[0]),
                sa,
                f64::from(cb.uv0[0]),
                sb,
            );
            tighten_saddle_alpha(
                &mut alpha_limit,
                u1_pb,
                f64::from(ca.uv1[0]),
                sa,
                f64::from(cb.uv1[0]),
                sb,
            );
        }
    }
    let u_s_uv = resolve_saddle_uv_u(parent_v, junc_u, children[0].v_start, alpha_limit);
    let v0_j = map_v0(v0_range, u_s_uv);
    let v1_j = map_v0(v1_range, u_s_uv);
    for c in &mut crotches {
        c.uv0[1] = v0_j;
        c.uv1[1] = v1_j;
    }
    for (c, is_s) in &mut top_chain {
        if *is_s {
            c.uv0[1] = v0_j;
            c.uv1[1] = v1_j;
        }
    }

    for ci in 0..(k_count - 1) {
        let s_c = crotches[ci];
        let left = &children[ci];
        let right = &children[ci + 1];
        let l_du0 = left.u0_range[1] - left.u0_range[0];
        let r_du0 = right.u0_range[1] - right.u0_range[0];
        let crotch_hw0 = (du0 * 0.04).min(0.4 * l_du0).min(0.4 * r_du0);
        let u0_mid = f64::from(s_c.uv0[0]);
        let mut lc = child_corner(left, m - 1);
        let mut rc = child_corner(right, 0);
        lc.uv0[0] = to_f32((u0_mid - crotch_hw0).max(parent_state.u0_range[0]));
        rc.uv0[0] = to_f32((u0_mid + crotch_hw0).min(parent_state.u0_range[1]));
        builder.push_tri([s_c, lc, rc], regions, true, si);
        if m >= 3 {
            builder.push_tri(
                [s_c, child_corner(left, m - 2), child_corner(left, m - 1)],
                regions,
                true,
                si,
            );
            builder.push_tri([s_c, child_corner(right, 0), child_corner(right, 1)], regions, true, si);
        }
    }
    if m == 2 {
        builder.push_tri(
            [
                crotches[0],
                child_corner(&children[0], 0),
                child_corner(&children[0], 1),
            ],
            regions,
            true,
            si,
        );
        for ci in 1..(k_count - 1) {
            let s_l = crotches[ci - 1];
            let s_r = crotches[ci];
            let c0 = child_corner(&children[ci], 0);
            let c1 = child_corner(&children[ci], 1);
            builder.push_tri([s_l, c0, c1], regions, true, si);
            builder.push_tri([s_l, c1, s_r], regions, true, si);
        }
        builder.push_tri(
            [
                crotches[k_count - 2],
                child_corner(&children[k_count - 1], 0),
                child_corner(&children[k_count - 1], 1),
            ],
            regions,
            true,
            si,
        );
    }

    for j in 0..(m - 1) {
        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j + 1].u_s;
        let pa = PolyCorner {
            point_id: parent_ring[j],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us0, parent_state.u0_range[0])), v0_p],
            uv1: [to_f32(du1.mul_add(us0, parent_state.uv1_outer_u[0])), v1_p],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };
        let pb = PolyCorner {
            point_id: parent_ring[j + 1],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us1, parent_state.u0_range[0])), v0_p],
            uv1: [to_f32(du1.mul_add(us1, parent_state.uv1_outer_u[0])), v1_p],
            tangent_u: s_p,
            tangent_v: -t_p,
            flow: [0.0, -1.0],
        };
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            builder.push_tri(
                [pa, top_chain[base + step].0, top_chain[base + step + 1].0],
                regions,
                true,
                si,
            );
        }
        builder.push_tri([pa, top_chain[base + mid].0, pb], regions, true, si);
        for step in mid..k_count {
            builder.push_tri(
                [pb, top_chain[base + step].0, top_chain[base + step + 1].0],
                regions,
                true,
                si,
            );
        }
    }
}

/// Sweeps one segment and recursively sweeps any child branches at `out_degree >= 2` junctions.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(crate) fn sweep_segment(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    seg_idx: usize,
    state: &BranchState,
    splits: &mut usize,
    min_uv_width_u: &mut f64,
    min_uv1_width_u: &mut f64,
) {
    let seg = &ctx.segments[seg_idx];
    let frames = &ctx.seg_frames[seg_idx];
    let children = &ctx.children_of_seg[seg_idx];
    let has_children = !children.is_empty();
    let n = seg.vertices.len();
    let root_edge_regions = edge_regions(ctx.graph, seg.edge_indices[0], ctx.region_idx);
    let end_edge_regions = edge_regions(ctx.graph, seg.edge_indices[seg.edge_indices.len() - 1], ctx.region_idx);
    builder.set_active_int_attrs(subset_discrete_ints(
        ctx.discrete_ints,
        &seg.vertices,
        &seg.edge_indices,
    ));

    if !has_children {
        *min_uv_width_u = (*min_uv_width_u).min((state.u0_range[1] - state.u0_range[0]).max(0.0));
        let uv1_w = (state.uv1_outer_u[1] - state.uv1_outer_u[0])
            .min(state.uv1_inner_u[1] - state.uv1_inner_u[0])
            .max(0.0);
        *min_uv1_width_u = (*min_uv1_width_u).min(uv1_w);
    }

    let mut rings: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut ring_v: Vec<f64> = Vec::with_capacity(n);
    let mut ring_s: Vec<DVec3> = Vec::with_capacity(n);
    let mut ring_t: Vec<DVec3> = Vec::with_capacity(n);
    let mut span_edge_idx: Vec<usize> = Vec::with_capacity(n.saturating_sub(1));

    if let Some(pre) = state.start_ring.clone() {
        rings.push(pre);
        ring_v.push(state.start_v.unwrap_or(ctx.u_norm[seg.vertices[0]]));
        ring_s.push(state.start_s.unwrap_or(frames[0].binormal));
        ring_t.push(state.start_t.unwrap_or(frames[0].tangent));
    } else {
        let v0 = seg.vertices[0];
        let (t0, r0, s0) = rotated_frame(frames[0], ctx.graph.twists[v0]);
        let (hw0, hth0) = station_dims(ctx.graph, v0, ctx.u_norm[v0], ctx.section, ctx.spec);
        let m0 = morph_at_vertex(ctx.graph, v0);
        if let Some(uvs) = ctx.root_uvs {
            builder.set_active_root_uv(uvs[v0]);
        }
        let r_ids = builder.emit_ring(
            ctx.section,
            ctx.graph.positions[v0],
            s0,
            r0,
            hw0,
            hth0,
            ctx.u_norm[v0],
            &m0,
        );
        if ctx.section.closed && ctx.spec.cap_roots {
            builder.cap_closed_ring(
                ctx.section,
                &r_ids,
                state.u0_range,
                state.v0_range,
                state.uv1_inner_u,
                state.uv1_root_cap_v,
                s0,
                t0,
                true,
                &root_edge_regions,
                state.strand_index,
            );
        }
        rings.push(r_ids);
        ring_v.push(ctx.u_norm[v0]);
        ring_s.push(s0);
        ring_t.push(t0);
    }

    let stop_before_end = has_children || ctx.tip_mode != TipMode::BluntCap;
    let body_end = if stop_before_end { n - 1 } else { n };
    let first_idx = state.start_vertex_idx.max(1);

    for i in first_idx..body_end {
        let vi = seg.vertices[i];
        let u_i = ctx.u_norm[vi];
        let (ti, ri, si) = rotated_frame(frames[i], ctx.graph.twists[vi]);
        let (hwi, hthi) = station_dims(ctx.graph, vi, u_i, ctx.section, ctx.spec);
        let (hw_l, hw_r) = if let Some((u0, u1, l0, r0)) = state.detach_width_blend
            && u_i < u1
            && u1 > u0 + 1e-9
        {
            let t = ((u_i - u0) / (u1 - u0)).clamp(0.0, 1.0);
            let s = t * t * 2.0f64.mul_add(-t, 3.0);
            ((hwi - l0).mul_add(s, l0).max(1e-4), (hwi - r0).mul_add(s, r0).max(1e-4))
        } else {
            (hwi, hwi)
        };
        let mi = morph_at_vertex(ctx.graph, vi);
        if let Some(uvs) = ctx.root_uvs {
            builder.set_active_root_uv(uvs[vi]);
        }
        rings.push(builder.emit_ring_asymmetric(
            ctx.section,
            ctx.graph.positions[vi],
            si,
            ri,
            hw_l,
            hw_r,
            hthi,
            u_i,
            &mi,
        ));
        ring_v.push(u_i);
        ring_s.push(si);
        ring_t.push(ti);
        span_edge_idx.push(seg.edge_indices[i - 1]);
    }

    if has_children && rings.len() == 1 && n == 2 && state.start_ring.is_none() {
        let va = seg.vertices[0];
        let vb = seg.vertices[1];
        let alpha = 0.65_f64;
        let pos = ctx.graph.positions[va].lerp(ctx.graph.positions[vb], alpha);
        let (ta, ra, sa) = rotated_frame(frames[0], ctx.graph.twists[va]);
        let (hwa, htha) = station_dims(ctx.graph, va, ctx.u_norm[va], ctx.section, ctx.spec);
        let (hwb, hthb) = station_dims(ctx.graph, vb, ctx.u_norm[vb], ctx.section, ctx.spec);
        let hw = f64::mul_add(hwb - hwa, alpha, hwa);
        let hth = f64::mul_add(hthb - htha, alpha, htha);
        let u_mid = (ctx.u_norm[vb] - ctx.u_norm[va]).mul_add(alpha, ctx.u_norm[va]);
        let m_mid = morph_lerp(ctx.graph, va, vb, alpha);
        builder.set_active_root_uv(root_uv_lerp(ctx.root_uvs, va, vb, alpha));
        rings.push(builder.emit_ring(ctx.section, pos, sa, ra, hw, hth, u_mid, &m_mid));
        ring_v.push(u_mid);
        ring_s.push(sa);
        ring_t.push(ta);
        span_edge_idx.push(seg.edge_indices[0]);
    }

    for i in 0..(rings.len() - 1) {
        let span_regions = edge_regions(ctx.graph, span_edge_idx[i], ctx.region_idx);
        builder.bridge_rings(
            ctx.section,
            &rings[i],
            &rings[i + 1],
            ring_v[i],
            ring_v[i + 1],
            state.u0_range,
            state.v0_range,
            state.uv1_outer_u,
            state.uv1_inner_u,
            (state.uv1_v_range, state.uv1_inner_v_range),
            ([ring_s[i], ring_s[i + 1]], [ring_t[i], ring_t[i + 1]]),
            &state.strip_groups,
            &span_regions,
            state.strand_index,
        );
    }

    let last_ring_idx = rings.len() - 1;
    if has_children {
        *splits += 1;
        let child_infos = emit_manifold_split(
            ctx,
            builder,
            seg_idx,
            &rings[last_ring_idx],
            ring_v[last_ring_idx],
            frames[n - 1],
            state,
            children,
            &end_edge_regions,
        );
        for info in child_infos {
            let child_state = BranchState {
                strand_index: state.strand_index,
                u0_range: info.u0_range,
                v0_range: state.v0_range,
                uv1_outer_u: info.uv1_outer_u,
                uv1_inner_u: info.uv1_inner_u,
                uv1_v_range: state.uv1_v_range,
                uv1_inner_v_range: state.uv1_inner_v_range,
                uv1_root_cap_v: state.uv1_root_cap_v,
                uv1_tip_cap_v: state.uv1_tip_cap_v,
                start_ring: Some(info.ring),
                start_v: Some(info.v_start),
                start_s: Some(info.s_start),
                start_t: Some(info.t_start),
                start_vertex_idx: 1,
                strip_groups: info.strip_groups,
                detach_width_blend: None,
            };
            sweep_segment(
                ctx,
                builder,
                info.seg_idx,
                &child_state,
                splits,
                min_uv_width_u,
                min_uv1_width_u,
            );
        }
    } else {
        let vl = seg.vertices[n - 1];
        let (tl, rl, sl) = rotated_frame(frames[n - 1], ctx.graph.twists[vl]);
        if ctx.tip_mode == TipMode::BluntCap {
            if ctx.section.closed {
                builder.cap_closed_ring(
                    ctx.section,
                    &rings[last_ring_idx],
                    state.u0_range,
                    state.v0_range,
                    state.uv1_inner_u,
                    state.uv1_tip_cap_v,
                    sl,
                    tl,
                    false,
                    &end_edge_regions,
                    state.strand_index,
                );
            }
        } else {
            let (hwl, hthl) = station_dims(ctx.graph, vl, ctx.u_norm[vl], ctx.section, ctx.spec);
            let ml = morph_at_vertex(ctx.graph, vl);
            if let Some(uvs) = ctx.root_uvs {
                builder.set_active_root_uv(uvs[vl]);
            }
            builder.finish_tip(
                ctx.section,
                ctx.tip_mode,
                &rings[last_ring_idx],
                ring_v[last_ring_idx],
                ctx.graph.positions[vl],
                (tl, rl, sl),
                (hwl, hthl),
                &ml,
                state.u0_range,
                state.v0_range,
                state.uv1_outer_u,
                state.uv1_inner_u,
                (state.uv1_v_range, state.uv1_inner_v_range),
                state.uv1_tip_cap_v,
                &state.strip_groups,
                &end_edge_regions,
                state.strand_index,
            );
        }
    }
}

pub(crate) struct StrandUvSlot {
    pub(crate) u0_range: [f64; 2],
    pub(crate) v0_range: [f64; 2],
    pub(crate) uv1_outer_u: [f64; 2],
    pub(crate) uv1_inner_u: [f64; 2],
    pub(crate) uv1_v_range: [f64; 2],
}

const MIN_AREA_SLOT_RATIO: f64 = 0.08;

/// Clamps raw 3D area weights so ultra-thin flyaways retain a readable minimum slot width while
/// broad/long locks receive proportionally wider UV allocations.
#[allow(clippy::cast_precision_loss)]
fn clamped_area_weights(area_weights: &[f64]) -> Vec<f64> {
    let n = area_weights.len();
    if n == 0 {
        return Vec::new();
    }
    let mean_a = (area_weights.iter().sum::<f64>() / (n as f64)).max(MIN_LEN);
    let floor = mean_a * MIN_AREA_SLOT_RATIO;
    area_weights.iter().map(|&a| a.max(floor)).collect()
}

/// Packs strands into area-proportional atlas rows using greedy LPT row balancing and proportional row heights.
///
/// For any strand `i` in row `r`: `raw_u_span * raw_v_height = u_span * (w_i / row_sum_r) * (row_sum_r / total_w)`
/// `= u_span * (w_i / total_w)`, yielding uniform texel density across every row regardless of row imbalance.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::similar_names
)]
fn pack_atlas_rows_area(
    area_weights: &[f64],
    phys_aspects: &[f64],
    u_span: f64,
    uv_pad: f64,
    is_uv1: bool,
) -> Vec<([f64; 2], [f64; 2])> {
    let n = area_weights.len();
    if n == 0 {
        return Vec::new();
    }
    let clamped = clamped_area_weights(area_weights);
    let total_w: f64 = clamped.iter().sum::<f64>().max(MIN_LEN);

    // Choose row count balancing both area-weighted geometric aspect ratio and per-strand pixel budget.
    let log_wa_mean: f64 = clamped
        .iter()
        .zip(phys_aspects)
        .map(|(&w, &ar)| (w / total_w) * (w * ar.max(0.5)).ln())
        .sum();
    let rows_area = ((total_w / u_span) / log_wa_mean.exp()).max(1.0).sqrt();
    let mean_ar = (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5);
    let rows_count = ((n as f64) / (u_span * mean_ar)).max(1.0).sqrt();
    let rows = (rows_area.max(rows_count).round() as usize).clamp(1, n);

    // Greedy LPT (Longest Processing Time): assign largest-area strands first to the lightest row.
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&a, &b| clamped[b].total_cmp(&clamped[a]).then_with(|| a.cmp(&b)));
    let mut row_bins: Vec<Vec<usize>> = vec![Vec::new(); rows];
    let mut row_sums: Vec<f64> = vec![0.0; rows];
    for idx in order {
        let target = row_sums
            .iter()
            .enumerate()
            .min_by(|&(ra, sa), &(rb, sb)| sa.total_cmp(sb).then_with(|| ra.cmp(&rb)))
            .map_or(0, |(r, _)| r);
        row_bins[target].push(idx);
        row_sums[target] += clamped[idx];
    }
    for bin in &mut row_bins {
        bin.sort_unstable();
    }

    let mut out = vec![([0.0, 0.0], [0.0, 0.0]); n];
    let mut v_cursor = 0.0_f64;
    for (r, bin) in row_bins.iter().enumerate() {
        let row_sum = row_sums[r].max(MIN_LEN);
        let row_h = if r + 1 == rows {
            (1.0 - v_cursor).max(MIN_LEN)
        } else {
            row_sum / total_w
        };
        let raw_v0 = v_cursor;
        let raw_v1 = if r + 1 == rows { 1.0 } else { v_cursor + row_h };
        v_cursor = raw_v1;
        let row_margin = if is_uv1 {
            (0.5 * uv_pad).min(row_h * 0.15)
        } else if rows > 1 {
            (uv_pad * row_h).min(row_h * 0.1)
        } else {
            0.0
        };
        let v_range = [raw_v0 + row_margin, raw_v1 - row_margin];

        let mut u_cursor = 0.0_f64;
        for (pos, &si) in bin.iter().enumerate() {
            let span = u_span * (clamped[si] / row_sum);
            let raw_u0 = u_cursor;
            let raw_u1 = if pos + 1 == bin.len() { u_span } else { u_cursor + span };
            u_cursor = raw_u1;
            let margin = if is_uv1 {
                (0.5 * uv_pad).min(span * 0.2)
            } else {
                (uv_pad * span).min(span * 0.25)
            };
            out[si] = ([raw_u0 + margin, raw_u1 - margin], v_range);
        }
    }
    out
}

/// Computes unique, padded `atlas_rows` UV1 slots separating outer `[0, 0.5]` and inner `[0.5, 1.0]` walls.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn compute_uv1_atlas_rows(
    root_weights: &[f64],
    area_weights: &[f64],
    phys_aspects: &[f64],
    density: UvDensity,
    uv_pad: f64,
) -> Vec<([f64; 2], [f64; 2], [f64; 2])> {
    let n = root_weights.len();
    if n == 0 {
        return Vec::new();
    }
    if density == UvDensity::Area {
        let packed = pack_atlas_rows_area(area_weights, phys_aspects, 0.5, uv_pad, true);
        return packed
            .into_iter()
            .map(|(outer_u, v1_range)| (outer_u, [outer_u[0] + 0.5, outer_u[1] + 0.5], v1_range))
            .collect();
    }
    let mean_ar = (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5);
    // Each wall (outer/inner) occupies width 0.5, so effective width-to-height ratio doubles the row target.
    let rows = (((2.0 * (n as f64)) / mean_ar).sqrt().round() as usize).clamp(1, n);
    let base_per_row = n / rows;
    let extra = n % rows;
    let row_h = 1.0 / (rows as f64);
    let row_margin = (0.5 * uv_pad).min(row_h * 0.15);

    let mut out = Vec::with_capacity(n);
    let mut idx = 0_usize;
    for r in 0..rows {
        let count = base_per_row + usize::from(r < extra);
        let row_end = idx + count;
        let row_w_sum: f64 = root_weights[idx..row_end].iter().sum::<f64>().max(MIN_LEN);
        let v1_range = [
            (r as f64).mul_add(row_h, row_margin),
            ((r + 1) as f64).mul_add(row_h, -row_margin),
        ];
        let mut cursor = 0.0_f64;
        for (ri, &rw) in root_weights.iter().enumerate().take(row_end).skip(idx) {
            let half_span = 0.5 * (rw / row_w_sum);
            let raw_u0 = cursor;
            let raw_u1 = if ri + 1 == row_end { 0.5 } else { cursor + half_span };
            cursor = raw_u1;
            let col_margin = (0.5 * uv_pad).min(half_span * 0.2);
            let outer_u = [raw_u0 + col_margin, raw_u1 - col_margin];
            let inner_u = [0.5 + raw_u0 + col_margin, 0.5 + raw_u1 - col_margin];
            out.push((outer_u, inner_u, v1_range));
        }
        idx = row_end;
    }
    out
}

/// Computes per-strand UV0/UV1 slots according to `layout` and `density`.
///
/// UV1 always uses padded `atlas_rows` with outer `[0, 0.5]` and inner `[0.5, 1.0]` strictly separated
/// for zero-overlap baking regardless of UV0 layout.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss,
    clippy::too_many_lines
)]
pub(crate) fn compute_uv_slots(
    root_weights: &[f64],
    area_weights: &[f64],
    phys_aspects: &[f64],
    layout: UvLayout,
    density: UvDensity,
    uv_pad: f64,
    uv_slots: usize,
) -> Vec<StrandUvSlot> {
    let n = root_weights.len();
    let uv1_ranges = compute_uv1_atlas_rows(root_weights, area_weights, phys_aspects, density, uv_pad);

    let mut out = Vec::with_capacity(n);
    match layout {
        UvLayout::SingleRow => {
            let single_w = match density {
                UvDensity::Area => clamped_area_weights(area_weights),
                UvDensity::Equal => root_weights.to_vec(),
            };
            let total_w: f64 = single_w.iter().sum::<f64>().max(MIN_LEN);
            let mut row_u = 0.0_f64;
            for (ri, &w) in single_w.iter().enumerate() {
                let span = w / total_w;
                let raw_u0 = row_u;
                let raw_u1 = if ri + 1 == n { 1.0 } else { row_u + span };
                row_u = raw_u1;
                let pad = (uv_pad * span).min(span * 0.25);
                let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                out.push(StrandUvSlot {
                    u0_range: [raw_u0 + pad, raw_u1 - pad],
                    v0_range: [0.0, 1.0],
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_range,
                });
            }
        }
        UvLayout::AtlasRows => match density {
            UvDensity::Area => {
                let packed = pack_atlas_rows_area(area_weights, phys_aspects, 1.0, uv_pad, false);
                for (ri, (u0_range, v0_range)) in packed.into_iter().enumerate() {
                    let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                    out.push(StrandUvSlot {
                        u0_range,
                        v0_range,
                        uv1_outer_u,
                        uv1_inner_u,
                        uv1_v_range,
                    });
                }
            }
            UvDensity::Equal => {
                let mean_ar = if n > 0 {
                    (phys_aspects.iter().sum::<f64>() / (n as f64)).max(0.5)
                } else {
                    4.0
                };
                let rows = (((n as f64) / mean_ar).sqrt().round() as usize).clamp(1, n.max(1));
                let base_per_row = n / rows;
                let extra = n % rows;
                let row_h = 1.0 / (rows as f64);
                let row_margin = if rows > 1 {
                    (uv_pad * row_h).min(row_h * 0.1)
                } else {
                    0.0
                };
                let mut idx = 0_usize;
                for r in 0..rows {
                    let count = base_per_row + usize::from(r < extra);
                    let row_end = idx + count;
                    let row_w_sum: f64 = root_weights[idx..row_end].iter().sum::<f64>().max(MIN_LEN);
                    let v0_range = [
                        (r as f64).mul_add(row_h, row_margin),
                        ((r + 1) as f64).mul_add(row_h, -row_margin),
                    ];
                    let mut row_u = 0.0_f64;
                    for ri in idx..row_end {
                        let span = root_weights[ri] / row_w_sum;
                        let raw_u0 = row_u;
                        let raw_u1 = if ri + 1 == row_end { 1.0 } else { row_u + span };
                        row_u = raw_u1;
                        let pad = (uv_pad * span).min(span * 0.25);
                        let (uv1_outer_u, uv1_inner_u, uv1_v_range) = uv1_ranges[ri];
                        out.push(StrandUvSlot {
                            u0_range: [raw_u0 + pad, raw_u1 - pad],
                            v0_range,
                            uv1_outer_u,
                            uv1_inner_u,
                            uv1_v_range,
                        });
                    }
                    idx = row_end;
                }
            }
        },
        UvLayout::SharedSlots => {
            let n_slots = uv_slots.min(n).max(1);
            let slot_w = 1.0 / (n_slots as f64);
            let pad = (uv_pad * slot_w).min(slot_w * 0.25);
            for (ri, &(uv1_outer_u, uv1_inner_u, uv1_v_range)) in uv1_ranges.iter().enumerate() {
                let slot = ri % n_slots;
                let u0_range = [
                    (slot as f64).mul_add(slot_w, pad),
                    ((slot + 1) as f64).mul_add(slot_w, -pad),
                ];
                out.push(StrandUvSlot {
                    u0_range,
                    v0_range: [0.0, 1.0],
                    uv1_outer_u,
                    uv1_inner_u,
                    uv1_v_range,
                });
            }
        }
    }
    out
}

/// Sweeps directed-tree edge-curve `Geometry` IR into anime hair cards.
///
/// Supports closed 6-8-vert cross-sections, crease-split ridge normals, manifold `out_degree >= 2`
/// Y-splits, clean anime tips, dual UV0/UV1 (`single_row`, `atlas_rows`, `shared_slots`), `tangent`,
/// `flow`, `curve_u`, `strand_index`, `region/outer`, `region/inner`, and `morph/*` propagation.
#[allow(clippy::cast_precision_loss, clippy::too_many_lines, clippy::similar_names)]
pub fn cards(curves: &Mesh, spec: &CardsSpec) -> Result<(Mesh, CardsReport), String> {
    let section = SectionProfile::resolve(&spec.section, spec.custom_section.as_deref(), spec.custom_closed)?;
    let tip_mode = TipMode::parse(&spec.tip)?;
    let uv_layout = parse_uv_layout(&spec.uv_layout)?;
    let uv_density = parse_uv_density(&spec.uv_density)?;
    if !spec.width_scale.is_finite() || spec.width_scale <= 0.0 {
        return Err("width_scale must be finite and positive".into());
    }
    if !spec.thickness_scale.is_finite() || spec.thickness_scale < 0.0 {
        return Err("thickness_scale must be finite and nonnegative".into());
    }
    if !spec.root_thickness_floor.is_finite() || !(0.0..=1.0).contains(&spec.root_thickness_floor) {
        return Err("root_thickness_floor must be finite and in [0, 1]".into());
    }
    if !spec.uv_pad.is_finite() || !(0.0..0.45).contains(&spec.uv_pad) {
        return Err("uv_pad must be in [0, 0.45)".into());
    }
    if spec.uv_slots == 0 {
        return Err("uv_slots must be at least 1".into());
    }

    let graph = CurveGraph::from_mesh(curves)?;
    let segments = graph.segments();
    let seg_frames = resolve_graph_frames(&graph);
    let (_, u_norm) = graph.vertex_arc_parameters();

    let mut children_of_seg: Vec<Vec<usize>> = vec![Vec::new(); segments.len()];
    let mut root_segs: Vec<usize> = Vec::new();
    for (si, seg) in segments.iter().enumerate() {
        if let Some(p_idx) = seg.parent_segment {
            children_of_seg[p_idx].push(si);
        } else {
            root_segs.push(si);
        }
    }

    let root_weights: Vec<f64> = root_segs
        .iter()
        .map(|&si| f64::from(graph.widths[segments[si].vertices[0]]).max(1e-4))
        .collect();
    let mut area_weights = Vec::with_capacity(root_segs.len());
    let mut phys_aspects = Vec::with_capacity(root_segs.len());
    for &si in &root_segs {
        let (len, mean_w, area) = strand_physical_dims(&graph, &segments, &children_of_seg, si, spec.width_scale);
        area_weights.push(area);
        phys_aspects.push((len / mean_w).max(0.5));
    }
    let uv_slots = compute_uv_slots(
        &root_weights,
        &area_weights,
        &phys_aspects,
        uv_layout,
        uv_density,
        spec.uv_pad,
        spec.uv_slots,
    );

    let region_names: Vec<String> = graph
        .edge_regions
        .keys()
        .filter(|k| k.as_str() != "region/outer" && k.as_str() != "region/inner")
        .cloned()
        .collect();
    let region_idx: BTreeMap<String, usize> = region_names.iter().enumerate().map(|(i, k)| (k.clone(), i)).collect();
    let morph_names: Vec<String> = graph.morphs.iter().map(|(name, _)| name.clone()).collect();
    let discrete_ints = collect_discrete_int_columns(&graph);
    let face_int_names: Vec<String> = discrete_ints.iter().map(|(name, _)| name.clone()).collect();
    let root_uvs = read_curve_root_uv(&graph);
    let buckets = section.strip_smooth_buckets();

    let ctx = SweepContext {
        graph: &graph,
        root_uvs: root_uvs.as_deref(),
        segments: &segments,
        seg_frames: &seg_frames,
        u_norm: &u_norm,
        children_of_seg: &children_of_seg,
        section: &section,
        tip_mode,
        spec,
        region_idx: &region_idx,
        discrete_ints: &discrete_ints,
    };

    let mut builder = CardBuilder::new(region_names, morph_names, face_int_names);
    if root_uvs.is_some() {
        builder.enable_root_uv();
    }
    builder.copy_metadata_from(&graph);
    let mut splits = 0_usize;
    let mut min_uv_width_u = f64::INFINITY;
    let mut min_uv1_width_u = f64::INFINITY;
    let mut max_aspect_distortion = 1.0_f64;

    for (ri, (&si, slot)) in root_segs.iter().zip(&uv_slots).enumerate() {
        let du = (slot.u0_range[1] - slot.u0_range[0]).max(1e-9);
        let dv = (slot.v0_range[1] - slot.v0_range[0]).max(1e-9);
        let uv_ar = dv / du;
        let phys_ar = phys_aspects[ri];
        let dist = (phys_ar / uv_ar).max(uv_ar / phys_ar);
        if dist > max_aspect_distortion {
            max_aspect_distortion = dist;
        }

        let (uv1_inner_v_range, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(
            slot.uv1_v_range,
            section.closed && spec.cap_roots,
            section.closed && tip_mode != TipMode::WeldedPoint,
        );
        let state = BranchState {
            strand_index: i32::try_from(ri).unwrap_or(i32::MAX),
            u0_range: slot.u0_range,
            v0_range: slot.v0_range,
            uv1_outer_u: slot.uv1_outer_u,
            uv1_inner_u: slot.uv1_inner_u,
            uv1_v_range: slot.uv1_v_range,
            uv1_inner_v_range,
            uv1_root_cap_v,
            uv1_tip_cap_v,
            start_ring: None,
            start_v: None,
            start_s: None,
            start_t: None,
            start_vertex_idx: 1,
            strip_groups: alloc_strip_groups(&mut builder, &buckets),
            detach_width_blend: None,
        };
        sweep_segment(
            &ctx,
            &mut builder,
            si,
            &state,
            &mut splits,
            &mut min_uv_width_u,
            &mut min_uv1_width_u,
        );
    }

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let mesh = builder.build()?;
    let polygons = mesh.polygon_count();

    let report = CardsReport {
        strands: root_segs.len(),
        segments: segments.len(),
        splits,
        section: section.name,
        tip: spec.tip.clone(),
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k: if min_uv_width_u.is_finite() {
            min_uv_width_u * 1024.0
        } else {
            0.0
        },
        min_uv1_width_px_at_1k: if min_uv1_width_u.is_finite() {
            min_uv1_width_u * 1024.0
        } else {
            0.0
        },
        max_aspect_distortion,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use std::collections::{BTreeMap, HashMap};

    use glam::DVec3;
    use kata_lib::curve::CurveGraph;

    use super::*;

    fn manifold_edge_audit(mesh: &Mesh) -> (usize, usize, usize) {
        let pids = mesh.point_ids.as_ref().expect("point_ids");
        let mut dir_counts: HashMap<(u64, u64), usize> = HashMap::new();
        let mut undir_counts: HashMap<(u64, u64), usize> = HashMap::new();

        for poly in mesh.polygons() {
            let m = poly.corners.len();
            for i in 0..m {
                let a = pids[poly.corners[i] as usize];
                let b = pids[poly.corners[(i + 1) % m] as usize];
                assert_ne!(a, b, "degenerate polygon edge on point_id {a}");
                *dir_counts.entry((a, b)).or_insert(0) += 1;
                let key = if a < b { (a, b) } else { (b, a) };
                *undir_counts.entry(key).or_insert(0) += 1;
            }
        }
        let boundary = undir_counts.values().filter(|&&c| c == 1).count();
        let non_manifold = undir_counts.values().filter(|&&c| c > 2).count();
        let consistent = dir_counts
            .iter()
            .filter(|&(&(a, b), &c)| c != 1 || dir_counts.get(&(b, a)).copied().unwrap_or(0) != 1)
            .count();
        (boundary, non_manifold, consistent)
    }

    fn simple_strand_mesh() -> Mesh {
        let pts = vec![
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.7, 0.02),
            DVec3::new(0.0, 0.4, 0.03),
            DVec3::new(0.0, 0.1, 0.01),
        ];
        let n = pts.len();
        CurveGraph::from_parts(
            pts,
            vec![0.04, 0.038, 0.03, 0.015],
            vec![0.012, 0.012, 0.01, 0.005],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            vec![[0, 1], [1, 2], [2, 3]],
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh")
    }

    fn y_split_mesh(branches: usize) -> Mesh {
        let mut pts = vec![
            DVec3::new(0.0, 1.0, 0.0),
            DVec3::new(0.0, 0.7, 0.0),
            DVec3::new(0.0, 0.5, 0.0),
        ];
        let mut widths = vec![0.06_f32, 0.06, 0.06];
        let mut thicks = vec![0.016_f32, 0.016, 0.016];
        let mut edges = vec![[0, 1], [1, 2]];
        for b in 0..branches {
            #[allow(clippy::cast_precision_loss)]
            let frac = if branches == 1 {
                0.0
            } else {
                2.0 * (b as f64) / ((branches - 1) as f64) - 1.0
            };
            let base = pts.len();
            pts.push(DVec3::new(frac * 0.04, 0.3, 0.01));
            pts.push(DVec3::new(frac * 0.08, 0.1, 0.02));
            widths.extend_from_slice(&[0.025, 0.012]);
            thicks.extend_from_slice(&[0.01, 0.005]);
            edges.push([2, base]);
            edges.push([base, base + 1]);
        }
        let n = pts.len();
        CurveGraph::from_parts(
            pts,
            widths,
            thicks,
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            BTreeMap::new(),
        )
        .expect("graph")
        .to_mesh()
        .expect("mesh")
    }

    #[test]
    fn closed_sections_and_all_tips_are_watertight_manifold() {
        let curves = simple_strand_mesh();
        for sec in ["crescent", "diamond", "m_ridge", "fluted_canopy"] {
            for tip in ["welded_point", "quad_chisel", "blunt_cap"] {
                let spec = CardsSpec {
                    section: sec.into(),
                    custom_section: None,
                    custom_closed: true,
                    tip: tip.into(),
                    width_scale: 1.0,
                    thickness_scale: 1.0,
                    root_thickness_floor: 0.01,
                    uv_pad: 0.005,
                    uv_layout: "atlas_rows".into(),
                    uv_density: "area".into(),
                    uv_slots: 8,
                    cap_roots: true,
                };
                let (mesh, rep) = cards(&curves, &spec).expect("cards");
                assert!(rep.polygons > 0);
                let (boundary, non_manifold, bad_orient) = manifold_edge_audit(&mesh);
                assert_eq!(boundary, 0, "{sec}/{tip} had {boundary} open boundary edges");
                assert_eq!(non_manifold, 0, "{sec}/{tip} had {non_manifold} non-manifold edges");
                assert_eq!(
                    bad_orient, 0,
                    "{sec}/{tip} had {bad_orient} inconsistently oriented edges"
                );
                if tip == "quad_chisel" || tip == "blunt_cap" {
                    let sizes = mesh.polygon_sizes.as_ref().expect("sizes");
                    assert!(sizes.iter().all(|&s| s == 4), "{sec}/{tip} must be all-quad");
                }
            }
        }
    }

    #[test]
    fn bifurcation_and_trifurcation_are_watertight_manifold() {
        for branches in [2_usize, 3_usize] {
            let curves = y_split_mesh(branches);
            for sec in ["crescent", "diamond", "m_ridge", "fluted_canopy"] {
                let spec = CardsSpec {
                    section: sec.into(),
                    custom_section: None,
                    custom_closed: true,
                    tip: "welded_point".into(),
                    width_scale: 1.0,
                    thickness_scale: 1.0,
                    root_thickness_floor: 0.01,
                    uv_pad: 0.005,
                    uv_layout: "atlas_rows".into(),
                    uv_density: "area".into(),
                    uv_slots: 8,
                    cap_roots: true,
                };
                let (mesh, rep) = cards(&curves, &spec).expect("split cards");
                assert_eq!(rep.splits, 1);
                let (boundary, non_manifold, bad_orient) = manifold_edge_audit(&mesh);
                assert_eq!(boundary, 0, "K={branches} {sec} had {boundary} open boundary edges");
                assert_eq!(
                    non_manifold, 0,
                    "K={branches} {sec} had {non_manifold} non-manifold edges"
                );
                assert_eq!(
                    bad_orient, 0,
                    "K={branches} {sec} had {bad_orient} inconsistently oriented edges"
                );
            }
        }
    }

    fn outer_normal_split_count(mesh: &Mesh) -> usize {
        let pids = mesh.point_ids.as_ref().expect("point_ids");
        let nrms = mesh.normals.as_ref().expect("normals");
        let kata_model::Values::I32(outer_vals) = &mesh.attributes.get("region/outer").expect("region/outer").values
        else {
            panic!("region/outer must be i32");
        };
        let mut by_pid: HashMap<u64, Vec<DVec3>> = HashMap::new();
        for (fi, poly) in mesh.polygons().into_iter().enumerate() {
            if outer_vals[fi] == 0 {
                continue;
            }
            for &vid in &poly.corners {
                let n = glam::Vec3::from_array(nrms[vid as usize]).as_dvec3();
                by_pid.entry(pids[vid as usize]).or_default().push(n);
            }
        }
        by_pid
            .values()
            .filter(|ns| {
                ns.len() >= 2 && {
                    let ref_n = ns[0];
                    ns.iter().any(|n| n.dot(ref_n) < 0.999)
                }
            })
            .count()
    }

    #[test]
    fn y_split_and_canopy_preserve_smooth_outer_normals() {
        for sec in ["crescent", "diamond", "fluted_canopy"] {
            let curves = y_split_mesh(2);
            let spec = CardsSpec {
                section: sec.into(),
                custom_section: None,
                custom_closed: true,
                tip: "welded_point".into(),
                width_scale: 1.0,
                thickness_scale: 1.0,
                root_thickness_floor: 0.01,
                uv_pad: 0.005,
                uv_layout: "atlas_rows".into(),
                uv_density: "area".into(),
                uv_slots: 8,
                cap_roots: true,
            };
            let (mesh, _) = cards(&curves, &spec).expect("y_split cards");
            assert_eq!(manifold_edge_audit(&mesh), (0, 0, 0));
            assert_eq!(
                outer_normal_split_count(&mesh),
                0,
                "{sec} Y-split introduced hard outer normal splits"
            );
        }
    }
}
