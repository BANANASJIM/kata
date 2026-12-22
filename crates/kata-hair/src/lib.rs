//! Anime hair card sweeping and paired-rail lofting from unified directed-tree edge-curve IR.

pub mod builder;
pub mod loft;
pub mod section;

use std::collections::{BTreeMap, HashMap};

use glam::{DQuat, DVec3};
use kata_lib::curve::rmf::{RmfFrame, compute_graph_rmf};
use kata_lib::curve::{CurveGraph, Segment, to_f32};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use builder::{CardBuilder, PolyCorner};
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
    #[serde(default = "default_uv_pad")]
    pub uv_pad: f64,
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
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
}

struct SweepContext<'a> {
    graph: &'a CurveGraph,
    segments: &'a [Segment],
    seg_frames: &'a [Vec<RmfFrame>],
    u_norm: &'a [f64],
    children_of_seg: &'a [Vec<usize>],
    section: &'a SectionProfile,
    tip_mode: TipMode,
    spec: &'a CardsSpec,
    buckets: &'a [u32],
    region_idx: &'a BTreeMap<String, usize>,
}

struct BranchState {
    u0_range: [f64; 2],
    uv1_outer_u: [f64; 2],
    uv1_inner_u: [f64; 2],
    /// Pre-emitted start ring when this segment begins at a manifold Y-split junction.
    start_ring: Option<Vec<u64>>,
    start_v: Option<f64>,
    start_s: Option<DVec3>,
    start_t: Option<DVec3>,
    strip_groups: Vec<u32>,
}

fn rotated_frame(frame: RmfFrame, twist_deg: f32) -> (DVec3, DVec3, DVec3) {
    let angle = f64::from(twist_deg).to_radians();
    if angle.abs() <= 1e-12 {
        return (frame.tangent, frame.normal, frame.binormal);
    }
    let q = DQuat::from_axis_angle(frame.tangent, angle);
    let r = (q * frame.normal).normalize();
    let s = r.cross(frame.tangent).normalize();
    (frame.tangent, r, s)
}

fn station_dims(graph: &CurveGraph, v: usize, section: &SectionProfile, spec: &CardsSpec) -> (f64, f64) {
    let hw = (0.5 * f64::from(graph.widths[v]) * spec.width_scale).max(1e-4);
    let raw_hth = 0.5 * f64::from(graph.thicknesses[v]) * spec.thickness_scale;
    let hth = if section.closed {
        raw_hth.max(hw * 0.08).max(1e-4)
    } else {
        raw_hth.max(0.0)
    };
    (hw, hth)
}

fn segment_regions(graph: &CurveGraph, seg: &Segment, region_idx: &BTreeMap<String, usize>) -> Vec<usize> {
    let mut active = Vec::new();
    for (name, mask) in &graph.edge_regions {
        if seg.edge_indices.iter().any(|&ei| mask[ei])
            && let Some(&idx) = region_idx.get(name)
        {
            active.push(idx);
        }
    }
    active
}

fn alloc_strip_groups(builder: &mut CardBuilder, buckets: &[u32]) -> Vec<u32> {
    let max_b = buckets.iter().copied().max().unwrap_or(0) as usize;
    let ids: Vec<u32> = (0..=max_b).map(|_| builder.alloc_group()).collect();
    buckets.iter().map(|&b| ids[b as usize]).collect()
}

/// Ordered child split metadata computed from parent RMF transverse projection and child width ratios.
struct ChildSplitInfo {
    seg_idx: usize,
    u0_range: [f64; 2],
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
    let (p_hw, p_hth) = station_dims(ctx.graph, junc_v, ctx.section, ctx.spec);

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

    let mut children = Vec::with_capacity(k_count);
    let mut acc = 0.0_f64;

    for (ci, (&(cs, _), &cw)) in ordered.iter().zip(&child_widths).enumerate() {
        let frac = cw / total_w;
        let a = acc;
        let b = if ci + 1 == k_count { 1.0 } else { acc + frac };
        acc = b;

        let c_seg = &ctx.segments[cs];
        let v1 = c_seg.vertices[1];
        let edge_len = junc_pos.distance(ctx.graph.positions[v1]);
        // Advance child start ring slightly past the junction along the child's first edge (25% of edge, capped).
        let advance_t = 0.25_f64;
        let c_center_base = junc_pos.lerp(ctx.graph.positions[v1], advance_t);
        let v_start = (ctx.u_norm[v1] - junc_u).mul_add(advance_t, junc_u);
        // Blend lateral placement from partitioned parent sub-slot toward child's actual edge position.
        let slot_mid = (a + b - 1.0) * p_hw;
        let c_center = c_center_base + s_p * (slot_mid * 0.65);

        let c_frame = ctx.seg_frames[cs][0];
        let (t_c, r_c, s_c) = rotated_frame(c_frame, ctx.graph.twists[junc_v]);
        // Keep child's initial orientation coherent with parent so saddle normals never invert.
        let (r_init, s_init) = if r_c.dot(r_p) < 0.0 { (-r_c, -s_c) } else { (r_c, s_c) };
        let c_hw = (p_hw * (b - a) * 0.92).max(1e-4);
        let c_hth = p_hth.max(1e-4);
        let _ = edge_len;

        let ring = builder.emit_ring(ctx.section, c_center, s_init, r_init, c_hw, c_hth);
        let strip_groups = alloc_strip_groups(builder, ctx.buckets);

        children.push(ChildSplitInfo {
            seg_idx: cs,
            u0_range: [
                du0.mul_add(a, parent_state.u0_range[0]),
                du0.mul_add(b, parent_state.u0_range[0]),
            ],
            uv1_outer_u: [
                du1_out.mul_add(a, parent_state.uv1_outer_u[0]),
                du1_out.mul_add(b, parent_state.uv1_outer_u[0]),
            ],
            uv1_inner_u: [
                du1_in.mul_add(a, parent_state.uv1_inner_u[0]),
                du1_in.mul_add(b, parent_state.uv1_inner_u[0]),
            ],
            frac_end: b,
            ring,
            v_start,
            s_start: s_init,
            t_start: t_c,
            strip_groups,
        });
    }

    if ctx.section.closed {
        emit_closed_manifold_split(
            ctx,
            builder,
            parent_ring,
            parent_v,
            junc_pos,
            junc_u,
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
    v: f32,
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

    let outer_group = builder.alloc_group();
    let inner_group = builder.alloc_group();
    let crotch_group = builder.alloc_group();

    let mut s_out_ids = Vec::with_capacity(k_count - 1);
    let mut s_in_ids = Vec::with_capacity(k_count - 1);
    let mut split_u_fracs = Vec::with_capacity(k_count - 1);

    // Emit the 6 saddle triangles T1..T6 between each adjacent pair of children (c, c + 1).
    for c in 0..(k_count - 1) {
        let left = &children[c];
        let right = &children[c + 1];
        let u_frac = left.frac_end;
        split_u_fracs.push(u_frac);
        let lat_x = 2.0f64.mul_add(u_frac, -1.0) * p_hw;

        // Place outer and inner saddle points cleanly on the parent's junction cross-section.
        let p_out = junc_pos + s_p * lat_x + r_p * (p_hth * 0.65);
        let p_in = junc_pos + s_p * lat_x - r_p * (p_hth * 0.40);
        let s_out = builder.alloc_point(p_out);
        let s_in = builder.alloc_point(p_in);
        s_out_ids.push(s_out);
        s_in_ids.push(s_in);

        let u0_s = to_f32(du0.mul_add(u_frac, parent_state.u0_range[0]));
        let u1_so = to_f32(du1_out.mul_add(u_frac, parent_state.uv1_outer_u[0]));
        let u1_si = to_f32(du1_in.mul_add(u_frac, parent_state.uv1_inner_u[0]));
        let v_j = to_f32(junc_u);

        let l_v = to_f32(left.v_start);
        let r_v = to_f32(right.v_start);
        let l_du0 = left.u0_range[1] - left.u0_range[0];
        let r_du0 = right.u0_range[1] - right.u0_range[0];
        let l_du1_o = left.uv1_outer_u[1] - left.uv1_outer_u[0];
        let r_du1_o = right.uv1_outer_u[1] - right.uv1_outer_u[0];
        let l_du1_i = left.uv1_inner_u[1] - left.uv1_inner_u[0];
        let r_du1_i = right.uv1_inner_u[1] - right.uv1_inner_u[0];

        let mk_c = |pid: u64, sg: u32, u0: f32, u1: f32, v: f32, sign: f64| PolyCorner {
            point_id: pid,
            smooth_group: sg,
            uv0: [u0, v],
            uv1: [u1, v],
            tangent_u: s_p * sign,
            tangent_v: t_p,
            flow: [0.0, 1.0],
        };

        let pv_rm1 = sec.vertices[r_idx - 1].u_s;
        let pv_r = sec.vertices[r_idx].u_s;
        let pv_rp1 = sec.vertices[(r_idx + 1) % m].u_s;
        let pv_0 = sec.vertices[0].u_s;
        let pv_1 = sec.vertices[1].u_s;
        let pv_mm1 = sec.vertices[m - 1].u_s;

        // T1 = [S_out, L_{R-1}, L_R]
        builder.push_tri(
            [
                mk_c(s_out, outer_group, u0_s, u1_so, v_j, 1.0),
                mk_c(
                    left.ring[r_idx - 1],
                    outer_group,
                    to_f32(l_du0.mul_add(pv_rm1, left.u0_range[0])),
                    to_f32(l_du1_o.mul_add(pv_rm1, left.uv1_outer_u[0])),
                    l_v,
                    1.0,
                ),
                mk_c(
                    left.ring[r_idx],
                    outer_group,
                    to_f32(l_du0.mul_add(pv_r, left.u0_range[0])),
                    to_f32(l_du1_o.mul_add(pv_r, left.uv1_outer_u[0])),
                    l_v,
                    1.0,
                ),
            ],
            regions,
            true,
        );
        // T2 = [S_out, L_R, R_0]
        builder.push_tri(
            [
                mk_c(s_out, crotch_group, u0_s, u1_so, v_j, 1.0),
                mk_c(left.ring[r_idx], crotch_group, u0_s, u1_so, l_v, 1.0),
                mk_c(right.ring[0], crotch_group, u0_s, u1_so, r_v, 1.0),
            ],
            regions,
            true,
        );
        // T3 = [S_out, R_0, R_1]
        builder.push_tri(
            [
                mk_c(s_out, outer_group, u0_s, u1_so, v_j, 1.0),
                mk_c(
                    right.ring[0],
                    outer_group,
                    to_f32(r_du0.mul_add(pv_0, right.u0_range[0])),
                    to_f32(r_du1_o.mul_add(pv_0, right.uv1_outer_u[0])),
                    r_v,
                    1.0,
                ),
                mk_c(
                    right.ring[1],
                    outer_group,
                    to_f32(r_du0.mul_add(pv_1, right.u0_range[0])),
                    to_f32(r_du1_o.mul_add(pv_1, right.uv1_outer_u[0])),
                    r_v,
                    1.0,
                ),
            ],
            regions,
            true,
        );
        // T4 = [S_in, R_{M-1}, R_0]
        builder.push_tri(
            [
                mk_c(s_in, inner_group, u0_s, u1_si, v_j, -1.0),
                mk_c(
                    right.ring[m - 1],
                    inner_group,
                    to_f32(r_du0.mul_add(pv_mm1, right.u0_range[0])),
                    to_f32(r_du1_i.mul_add(pv_mm1, right.uv1_inner_u[0])),
                    r_v,
                    -1.0,
                ),
                mk_c(
                    right.ring[0],
                    inner_group,
                    to_f32(r_du0.mul_add(pv_0, right.u0_range[0])),
                    to_f32(r_du1_i.mul_add(pv_0, right.uv1_inner_u[0])),
                    r_v,
                    -1.0,
                ),
            ],
            regions,
            false,
        );
        // T5 = [S_in, R_0, L_R]
        builder.push_tri(
            [
                mk_c(s_in, crotch_group, u0_s, u1_si, v_j, -1.0),
                mk_c(right.ring[0], crotch_group, u0_s, u1_si, r_v, -1.0),
                mk_c(left.ring[r_idx], crotch_group, u0_s, u1_si, l_v, -1.0),
            ],
            regions,
            false,
        );
        // T6 = [S_in, L_R, L_{R+1}]
        builder.push_tri(
            [
                mk_c(s_in, inner_group, u0_s, u1_si, v_j, -1.0),
                mk_c(
                    left.ring[r_idx],
                    inner_group,
                    to_f32(l_du0.mul_add(pv_r, left.u0_range[0])),
                    to_f32(l_du1_i.mul_add(pv_r, left.uv1_inner_u[0])),
                    l_v,
                    -1.0,
                ),
                mk_c(
                    left.ring[(r_idx + 1) % m],
                    inner_group,
                    to_f32(l_du0.mul_add(pv_rp1, left.u0_range[0])),
                    to_f32(l_du1_i.mul_add(pv_rp1, left.uv1_inner_u[0])),
                    l_v,
                    -1.0,
                ),
            ],
            regions,
            false,
        );
    }

    // Build the single merged top loop of exact length K * M (K*R outer edges + K*(M-R) inner edges).
    let mut merged: Vec<LoopNode> = Vec::with_capacity(k_count * m);

    // Outer chain: C0[0..R-1], S_out[0], C1[1..R-1], S_out[1], ..., C_{K-1}[1..=R] (total K*R + 1 nodes, K*R edges).
    for (ci, child) in children.iter().enumerate() {
        let start_j = usize::from(ci > 0);
        let end_j = if ci + 1 == k_count { r_idx + 1 } else { r_idx };
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1_o = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let c_du1_i = child.uv1_inner_u[1] - child.uv1_inner_u[0];
        let cv = to_f32(child.v_start);
        for j in start_j..end_j {
            let us = sec.vertices[j].u_s;
            merged.push(LoopNode {
                pid: child.ring[j],
                u0: to_f32(c_du0.mul_add(us, child.u0_range[0])),
                u1_out: to_f32(c_du1_o.mul_add(us, child.uv1_outer_u[0])),
                u1_in: to_f32(c_du1_i.mul_add(us, child.uv1_inner_u[0])),
                v: cv,
            });
        }
        if ci + 1 < k_count {
            let uf = split_u_fracs[ci];
            merged.push(LoopNode {
                pid: s_out_ids[ci],
                u0: to_f32(du0.mul_add(uf, parent_state.u0_range[0])),
                u1_out: to_f32(du1_out.mul_add(uf, parent_state.uv1_outer_u[0])),
                u1_in: to_f32(du1_in.mul_add(uf, parent_state.uv1_inner_u[0])),
                v: to_f32(junc_u),
            });
        }
    }

    // Inner chain: C_{K-1}[R+1..M-1], S_in[K-2], ..., C1[R+1..M-1], S_in[0], C0[R+1..M-1] (wraps back to C0[0]).
    for ci in (0..k_count).rev() {
        let child = &children[ci];
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1_o = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let c_du1_i = child.uv1_inner_u[1] - child.uv1_inner_u[0];
        let cv = to_f32(child.v_start);
        for j in (r_idx + 1)..m {
            let us = sec.vertices[j].u_s;
            merged.push(LoopNode {
                pid: child.ring[j],
                u0: to_f32(c_du0.mul_add(us, child.u0_range[0])),
                u1_out: to_f32(c_du1_o.mul_add(us, child.uv1_outer_u[0])),
                u1_in: to_f32(c_du1_i.mul_add(us, child.uv1_inner_u[0])),
                v: cv,
            });
        }
        if ci > 0 {
            let uf = split_u_fracs[ci - 1];
            merged.push(LoopNode {
                pid: s_in_ids[ci - 1],
                u0: to_f32(du0.mul_add(uf, parent_state.u0_range[0])),
                u1_out: to_f32(du1_out.mul_add(uf, parent_state.uv1_outer_u[0])),
                u1_in: to_f32(du1_in.mul_add(uf, parent_state.uv1_inner_u[0])),
                v: to_f32(junc_u),
            });
        }
    }

    debug_assert_eq!(merged.len(), k_count * m);

    // Stitch parent_ring (M verts) to merged (K*M verts): each parent edge (j -> j+1) maps to K merged edges.
    let v_p = to_f32(parent_v);
    let total_merged = merged.len();
    for j in 0..m {
        let j1 = (j + 1) % m;
        let is_outer = sec.strip_is_outer(j);
        let sg = parent_state.strip_groups[j];
        let sign = if is_outer { 1.0 } else { -1.0 };

        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j1].u_s;
        let pa = PolyCorner {
            point_id: parent_ring[j],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us0, parent_state.u0_range[0])), v_p],
            uv1: [
                to_f32(if is_outer {
                    du1_out.mul_add(us0, parent_state.uv1_outer_u[0])
                } else {
                    du1_in.mul_add(us0, parent_state.uv1_inner_u[0])
                }),
                v_p,
            ],
            tangent_u: s_p * sign,
            tangent_v: t_p,
            flow: [0.0, 1.0],
        };
        let pb = PolyCorner {
            point_id: parent_ring[j1],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us1, parent_state.u0_range[0])), v_p],
            uv1: [
                to_f32(if is_outer {
                    du1_out.mul_add(us1, parent_state.uv1_outer_u[0])
                } else {
                    du1_in.mul_add(us1, parent_state.uv1_inner_u[0])
                }),
                v_p,
            ],
            tangent_u: s_p * sign,
            tangent_v: t_p,
            flow: [0.0, 1.0],
        };

        let q_corner = |idx: usize| -> PolyCorner {
            let node = &merged[idx % total_merged];
            PolyCorner {
                point_id: node.pid,
                smooth_group: sg,
                uv0: [node.u0, node.v],
                uv1: [if is_outer { node.u1_out } else { node.u1_in }, node.v],
                tangent_u: s_p * sign,
                tangent_v: t_p,
                flow: [0.0, 1.0],
            }
        };

        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            builder.push_tri(
                [pa, q_corner(base + step), q_corner(base + step + 1)],
                regions,
                is_outer,
            );
        }
        builder.push_tri([pa, q_corner(base + mid), pb], regions, is_outer);
        for step in mid..k_count {
            builder.push_tri(
                [pb, q_corner(base + step), q_corner(base + step + 1)],
                regions,
                is_outer,
            );
        }
    }
}

/// Clean open-ribbon V-split for `flat` (or custom open) cross-sections.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn emit_open_split(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    parent_ring: &[u64],
    parent_v: f64,
    junc_pos: DVec3,
    junc_u: f64,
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
    let sg = parent_state.strip_groups[0];
    let v_p = to_f32(parent_v);
    let v_j = to_f32(junc_u);

    // Build merged open chain from far-left of child 0 to far-right of child K-1 via crotch vertices S_c.
    let mut merged: Vec<PolyCorner> = Vec::new();
    for (ci, child) in children.iter().enumerate() {
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1 = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let cv = to_f32(child.v_start);
        for j in 0..m {
            let us = sec.vertices[j].u_s;
            merged.push(PolyCorner {
                point_id: child.ring[j],
                smooth_group: sg,
                uv0: [to_f32(c_du0.mul_add(us, child.u0_range[0])), cv],
                uv1: [to_f32(c_du1.mul_add(us, child.uv1_outer_u[0])), cv],
                tangent_u: s_p,
                tangent_v: t_p,
                flow: [0.0, 1.0],
            });
        }
        if ci + 1 < k_count {
            let uf = child.frac_end;
            let s_id = builder.alloc_point(junc_pos + s_p * (2.0f64.mul_add(uf, -1.0) * p_hw));
            let s_c = PolyCorner {
                point_id: s_id,
                smooth_group: sg,
                uv0: [to_f32(du0.mul_add(uf, parent_state.u0_range[0])), v_j],
                uv1: [to_f32(du1.mul_add(uf, parent_state.uv1_outer_u[0])), v_j],
                tangent_u: s_p,
                tangent_v: t_p,
                flow: [0.0, 1.0],
            };
            // Connect crotch vertex to left child's right edge and right child's left edge.
            let left_edge = *merged.last().expect("child vertices added");
            let right = &children[ci + 1];
            let r_du0 = right.u0_range[1] - right.u0_range[0];
            let r_du1 = right.uv1_outer_u[1] - right.uv1_outer_u[0];
            let rv = to_f32(right.v_start);
            let right_edge = PolyCorner {
                point_id: right.ring[0],
                smooth_group: sg,
                uv0: [to_f32(r_du0.mul_add(sec.vertices[0].u_s, right.u0_range[0])), rv],
                uv1: [to_f32(r_du1.mul_add(sec.vertices[0].u_s, right.uv1_outer_u[0])), rv],
                tangent_u: s_p,
                tangent_v: t_p,
                flow: [0.0, 1.0],
            };
            builder.push_tri([s_c, left_edge, right_edge], regions, true);
            merged.push(s_c);
        }
    }

    // Build reduced open boundary for parent stitch: child0[0..m-1], S_0, ..., child_{K-1}[0..m-1].
    let mut top_chain: Vec<PolyCorner> = Vec::with_capacity(k_count * (m - 1) + 1);
    for (ci, child) in children.iter().enumerate() {
        let c_du0 = child.u0_range[1] - child.u0_range[0];
        let c_du1 = child.uv1_outer_u[1] - child.uv1_outer_u[0];
        let cv = to_f32(child.v_start);
        let start_j = usize::from(ci > 0);
        let end_j = if ci + 1 == k_count { m } else { m - 1 };
        for j in start_j..end_j {
            let us = sec.vertices[j].u_s;
            top_chain.push(PolyCorner {
                point_id: child.ring[j],
                smooth_group: sg,
                uv0: [to_f32(c_du0.mul_add(us, child.u0_range[0])), cv],
                uv1: [to_f32(c_du1.mul_add(us, child.uv1_outer_u[0])), cv],
                tangent_u: s_p,
                tangent_v: t_p,
                flow: [0.0, 1.0],
            });
        }
        if ci + 1 < k_count {
            let s_idx = (ci + 1) * m + ci;
            top_chain.push(merged[s_idx]);
        }
    }

    // Stitch parent's (m - 1) open edges to top_chain's K * (m - 1) edges.
    for j in 0..(m - 1) {
        let us0 = sec.vertices[j].u_s;
        let us1 = sec.vertices[j + 1].u_s;
        let pa = PolyCorner {
            point_id: parent_ring[j],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us0, parent_state.u0_range[0])), v_p],
            uv1: [to_f32(du1.mul_add(us0, parent_state.uv1_outer_u[0])), v_p],
            tangent_u: s_p,
            tangent_v: t_p,
            flow: [0.0, 1.0],
        };
        let pb = PolyCorner {
            point_id: parent_ring[j + 1],
            smooth_group: sg,
            uv0: [to_f32(du0.mul_add(us1, parent_state.u0_range[0])), v_p],
            uv1: [to_f32(du1.mul_add(us1, parent_state.uv1_outer_u[0])), v_p],
            tangent_u: s_p,
            tangent_v: t_p,
            flow: [0.0, 1.0],
        };
        let base = j * k_count;
        let mid = k_count / 2;
        for step in 0..mid {
            builder.push_tri([pa, top_chain[base + step], top_chain[base + step + 1]], regions, true);
        }
        builder.push_tri([pa, top_chain[base + mid], pb], regions, true);
        for step in mid..k_count {
            builder.push_tri([pb, top_chain[base + step], top_chain[base + step + 1]], regions, true);
        }
    }
}

/// Sweeps one segment and recursively sweeps any child branches at `out_degree >= 2` junctions.
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn sweep_segment(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    seg_idx: usize,
    state: &BranchState,
    splits: &mut usize,
) {
    let seg = &ctx.segments[seg_idx];
    let frames = &ctx.seg_frames[seg_idx];
    let children = &ctx.children_of_seg[seg_idx];
    let has_children = !children.is_empty();
    let n = seg.vertices.len();
    let regions = segment_regions(ctx.graph, seg, ctx.region_idx);

    let mut rings: Vec<Vec<u64>> = Vec::with_capacity(n);
    let mut ring_v: Vec<f64> = Vec::with_capacity(n);
    let mut ring_s: Vec<DVec3> = Vec::with_capacity(n);
    let mut ring_t: Vec<DVec3> = Vec::with_capacity(n);

    // Start ring: either pre-emitted by parent Y-split or emitted at root.
    if let Some(pre) = state.start_ring.clone() {
        rings.push(pre);
        ring_v.push(state.start_v.unwrap_or(ctx.u_norm[seg.vertices[0]]));
        ring_s.push(state.start_s.unwrap_or(frames[0].binormal));
        ring_t.push(state.start_t.unwrap_or(frames[0].tangent));
    } else {
        let v0 = seg.vertices[0];
        let (t0, r0, s0) = rotated_frame(frames[0], ctx.graph.twists[v0]);
        let (hw0, hth0) = station_dims(ctx.graph, v0, ctx.section, ctx.spec);
        let r_ids = builder.emit_ring(ctx.section, ctx.graph.positions[v0], s0, r0, hw0, hth0);
        if ctx.section.closed && ctx.spec.cap_roots {
            builder.cap_closed_ring(
                ctx.section,
                &r_ids,
                ctx.u_norm[v0],
                state.u0_range,
                state.uv1_inner_u,
                s0,
                t0,
                true,
                &regions,
            );
        }
        rings.push(r_ids);
        ring_v.push(ctx.u_norm[v0]);
        ring_s.push(s0);
        ring_t.push(t0);
    }

    // Interior stations (stop before junction when branching, or before tip when welded_point/quad_chisel).
    let stop_before_end = has_children || ctx.tip_mode != TipMode::BluntCap;
    let body_end = if stop_before_end { n - 1 } else { n };

    for i in 1..body_end {
        let vi = seg.vertices[i];
        let (ti, ri, si) = rotated_frame(frames[i], ctx.graph.twists[vi]);
        let (hwi, hthi) = station_dims(ctx.graph, vi, ctx.section, ctx.spec);
        rings.push(builder.emit_ring(ctx.section, ctx.graph.positions[vi], si, ri, hwi, hthi));
        ring_v.push(ctx.u_norm[vi]);
        ring_s.push(si);
        ring_t.push(ti);
    }

    // If this segment has only 2 vertices and branches immediately, synthesize an intermediate parent ring at 65%
    // so the manifold split has a clean non-degenerate parent collar distinct from the root.
    if has_children && rings.len() == 1 && n == 2 {
        let va = seg.vertices[0];
        let vb = seg.vertices[1];
        let alpha = 0.65_f64;
        let pos = ctx.graph.positions[va].lerp(ctx.graph.positions[vb], alpha);
        let (ta, ra, sa) = rotated_frame(frames[0], ctx.graph.twists[va]);
        let (hwa, htha) = station_dims(ctx.graph, va, ctx.section, ctx.spec);
        let (hwb, hthb) = station_dims(ctx.graph, vb, ctx.section, ctx.spec);
        let hw = f64::mul_add(hwb - hwa, alpha, hwa);
        let hth = f64::mul_add(hthb - htha, alpha, htha);
        rings.push(builder.emit_ring(ctx.section, pos, sa, ra, hw, hth));
        ring_v.push((ctx.u_norm[vb] - ctx.u_norm[va]).mul_add(alpha, ctx.u_norm[va]));
        ring_s.push(sa);
        ring_t.push(ta);
    }

    for i in 0..(rings.len() - 1) {
        builder.bridge_rings(
            ctx.section,
            &rings[i],
            &rings[i + 1],
            ring_v[i],
            ring_v[i + 1],
            state.u0_range,
            state.uv1_outer_u,
            state.uv1_inner_u,
            ([ring_s[i], ring_s[i + 1]], [ring_t[i], ring_t[i + 1]]),
            &state.strip_groups,
            &regions,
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
            &regions,
        );
        for info in child_infos {
            let child_state = BranchState {
                u0_range: info.u0_range,
                uv1_outer_u: info.uv1_outer_u,
                uv1_inner_u: info.uv1_inner_u,
                start_ring: Some(info.ring),
                start_v: Some(info.v_start),
                start_s: Some(info.s_start),
                start_t: Some(info.t_start),
                strip_groups: info.strip_groups,
            };
            sweep_segment(ctx, builder, info.seg_idx, &child_state, splits);
        }
    } else {
        let vl = seg.vertices[n - 1];
        let (tl, rl, sl) = rotated_frame(frames[n - 1], ctx.graph.twists[vl]);
        if ctx.tip_mode == TipMode::BluntCap {
            if ctx.section.closed {
                builder.cap_closed_ring(
                    ctx.section,
                    &rings[last_ring_idx],
                    ctx.u_norm[vl],
                    state.u0_range,
                    state.uv1_inner_u,
                    sl,
                    tl,
                    false,
                    &regions,
                );
            }
        } else {
            let (hwl, hthl) = station_dims(ctx.graph, vl, ctx.section, ctx.spec);
            builder.finish_tip(
                ctx.section,
                ctx.tip_mode,
                &rings[last_ring_idx],
                ring_v[last_ring_idx],
                ctx.graph.positions[vl],
                (tl, rl, sl),
                (hwl, hthl),
                state.u0_range,
                state.uv1_outer_u,
                state.uv1_inner_u,
                &state.strip_groups,
                &regions,
            );
        }
    }
}

/// Sweeps directed-tree edge-curve `Geometry` IR into anime hair cards.
///
/// Supports closed 6-8-vert cross-sections, crease-split ridge normals, manifold `out_degree >= 2`
/// Y-splits, clean anime tips, dual UV0/UV1, tangent, and flow.
#[allow(clippy::cast_precision_loss)]
pub fn cards(curves: &Mesh, spec: &CardsSpec) -> Result<(Mesh, CardsReport), String> {
    let section = SectionProfile::resolve(&spec.section, spec.custom_section.as_deref(), spec.custom_closed)?;
    let tip_mode = TipMode::parse(&spec.tip)?;
    if !spec.width_scale.is_finite() || spec.width_scale <= 0.0 {
        return Err("width_scale must be finite and positive".into());
    }
    if !spec.thickness_scale.is_finite() || spec.thickness_scale < 0.0 {
        return Err("thickness_scale must be finite and nonnegative".into());
    }
    if !spec.uv_pad.is_finite() || !(0.0..0.45).contains(&spec.uv_pad) {
        return Err("uv_pad must be in [0, 0.45)".into());
    }

    let graph = CurveGraph::from_mesh(curves)?;
    let segments = graph.segments();
    let seg_frames = compute_graph_rmf(&graph);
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

    // Group root segments by root vertex; if a root vertex itself has out_degree >= 2, sweep each outgoing
    // branch as its own strand sharing the root width partition.
    let n_strands = root_segs.len().max(1);
    let root_weights: Vec<f64> = root_segs
        .iter()
        .map(|&si| f64::from(graph.widths[segments[si].vertices[0]]).max(1e-4))
        .collect();
    let total_rw: f64 = root_weights.iter().sum::<f64>().max(MIN_LEN);

    let region_names: Vec<String> = graph.edge_regions.keys().cloned().collect();
    let region_idx: BTreeMap<String, usize> = region_names.iter().enumerate().map(|(i, k)| (k.clone(), i)).collect();
    let buckets = section.strip_smooth_buckets();

    let ctx = SweepContext {
        graph: &graph,
        segments: &segments,
        seg_frames: &seg_frames,
        u_norm: &u_norm,
        children_of_seg: &children_of_seg,
        section: &section,
        tip_mode,
        spec,
        buckets: &buckets,
        region_idx: &region_idx,
    };

    let mut builder = CardBuilder::new(region_names);
    let mut splits = 0_usize;
    let mut u_cursor = 0.0_f64;

    for (ri, (&si, &rw)) in root_segs.iter().zip(&root_weights).enumerate() {
        let span = rw / total_rw;
        let raw_u0 = u_cursor;
        let raw_u1 = if ri + 1 == n_strands { 1.0 } else { u_cursor + span };
        u_cursor = raw_u1;
        let pad = (spec.uv_pad * span).min(span * 0.25);
        let u0_range = [raw_u0 + pad, raw_u1 - pad];
        let uv1_outer_u = [0.5 * raw_u0, 0.5 * raw_u1];
        let uv1_inner_u = [0.5f64.mul_add(raw_u0, 0.5), 0.5f64.mul_add(raw_u1, 0.5)];

        let state = BranchState {
            u0_range,
            uv1_outer_u,
            uv1_inner_u,
            start_ring: None,
            start_v: None,
            start_s: None,
            start_t: None,
            strip_groups: alloc_strip_groups(&mut builder, &buckets),
        };
        sweep_segment(&ctx, &mut builder, si, &state, &mut splits);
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
        polygons,
        outer_faces,
        inner_faces,
    };
    let _ = HashMap::<u64, u64>::new;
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
                    uv_pad: 0.005,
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
                    uv_pad: 0.005,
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
}
