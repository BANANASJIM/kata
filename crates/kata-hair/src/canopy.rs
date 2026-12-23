//! Continuous sculpted upper-crown canopy shell with manifold `split_u` detachment into individual locks.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::rmf::{RmfFrame, resolve_graph_frames};
use kata_lib::curve::{CurveGraph, Segment, to_f32};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::builder::{
    CardBuilder, PolyCorner, collect_discrete_int_columns, map_v0, read_curve_root_uv, split_cap_v_ranges,
    subset_discrete_ints,
};
use crate::section::{SectionProfile, TipMode};
use crate::{
    BranchState, CardsSpec, SweepContext, alloc_strip_groups, compute_uv_slots, morph_lerp, parse_uv_density,
    parse_uv_layout, root_uv_lerp, rotated_frame, segment_regions, strand_physical_dims, sweep_segment,
};

const MIN_LEN: f64 = 1e-9;
const CROTCH_V_FRAC: f64 = 0.05;
const CROTCH_V_GAP_FRAC: f64 = 0.025;
const CROWN_CAP_V_FRAC: f64 = 0.04;

const fn default_split_u() -> f64 {
    0.30
}
const fn default_flute_depth() -> f64 {
    0.25
}
fn default_section() -> String {
    "crescent".to_owned()
}
fn default_tip() -> String {
    "welded_point".to_owned()
}
const fn default_true() -> bool {
    true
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
const fn default_uv_pad() -> f64 {
    0.005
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

/// Parameters for [`canopy`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct CanopySpec {
    #[serde(default = "default_split_u")]
    pub split_u: f64,
    #[serde(default)]
    pub split_u_per_strand: Option<Vec<f64>>,
    #[serde(default)]
    pub wrap: bool,
    #[serde(default = "default_flute_depth")]
    pub flute_depth: f64,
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

/// Report returned by [`canopy`].
#[derive(Clone, Debug, Serialize)]
pub struct CanopyReport {
    pub strands: usize,
    pub seams_welded: usize,
    pub splits: usize,
    pub wrap: bool,
    pub section: String,
    pub tip: String,
    pub uv_layout: String,
    pub uv_density: String,
    pub polygons: usize,
    pub outer_faces: usize,
    pub inner_faces: usize,
    pub min_uv_width_px_at_1k: f64,
    pub min_uv1_width_px_at_1k: f64,
}

struct SampledStation {
    pos: DVec3,
    t: DVec3,
    r: DVec3,
    s: DVec3,
    hw: f64,
    hth: f64,
    morphs: Vec<[f32; 3]>,
    root_uv: [f32; 2],
}

#[derive(Clone)]
struct StrandStationRing {
    /// Length `R + 1`: `outer[0]` is left boundary, `outer[R]` is right boundary.
    outer: Vec<u64>,
    /// Length `M - R + 1` for closed sections (empty for open): `inner[0]` is right boundary, `inner[M - R]` is left.
    inner: Vec<u64>,
    s: DVec3,
    t: DVec3,
}

struct StrandCanopyUv {
    u0_range: [f64; 2],
    v0_body_range: [f64; 2],
    v0_crown_top: f64,
    uv1_outer_u: [f64; 2],
    uv1_inner_u: [f64; 2],
    uv1_outer_body_v: [f64; 2],
    uv1_outer_crown_top: f64,
    uv1_outer_crotch_v: [f64; 2],
    uv1_inner_body_v: [f64; 2],
    uv1_inner_crotch_v: [f64; 2],
    uv1_root_cap_v: [f64; 2],
    uv1_tip_cap_v: [f64; 2],
}

#[allow(clippy::too_many_arguments)]
fn sample_root_segment(
    graph: &CurveGraph,
    seg: &Segment,
    frames: &[RmfFrame],
    u_norm: &[f64],
    root_uvs: Option<&[[f32; 2]]>,
    section: &SectionProfile,
    spec: &CardsSpec,
    u_target: f64,
) -> SampledStation {
    let n = seg.vertices.len();
    let mut lo = 0_usize;
    for i in 0..(n - 1) {
        if u_norm[seg.vertices[i + 1]] >= u_target || i + 1 == n - 1 {
            lo = i;
            break;
        }
    }
    let hi = (lo + 1).min(n - 1);
    let va = seg.vertices[lo];
    let vb = seg.vertices[hi];
    let ua = u_norm[va];
    let ub = u_norm[vb];
    let alpha = if (ub - ua).abs() > MIN_LEN {
        ((u_target - ua) / (ub - ua)).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let pos = graph.positions[va].lerp(graph.positions[vb], alpha);
    let fa = frames[lo];
    let fb = frames[hi];
    let t = fa.tangent.lerp(fb.tangent, alpha).try_normalize().unwrap_or(fa.tangent);
    let r_raw = fa.normal.lerp(fb.normal, alpha);
    let r_proj = r_raw - t * r_raw.dot(t);
    let r_base = r_proj.try_normalize().unwrap_or(fa.normal);
    let s_base = r_base.cross(t).try_normalize().unwrap_or(fa.binormal);
    let twist = f64::from(graph.twists[vb] - graph.twists[va]).mul_add(alpha, f64::from(graph.twists[va]));
    let (t_rot, r_rot, s_rot) = rotated_frame(
        RmfFrame {
            tangent: t,
            normal: r_base,
            binormal: s_base,
        },
        to_f32(twist),
    );

    let w_val = f64::from(graph.widths[vb] - graph.widths[va]).mul_add(alpha, f64::from(graph.widths[va]));
    let th_val =
        f64::from(graph.thicknesses[vb] - graph.thicknesses[va]).mul_add(alpha, f64::from(graph.thicknesses[va]));
    let hw = (0.5 * w_val * spec.width_scale).max(1e-4);
    let raw_hth = 0.5 * th_val * spec.thickness_scale;
    let root_floor = hw * spec.root_thickness_floor * (1.0 - u_target.clamp(0.0, 1.0));
    let hth = if section.closed {
        raw_hth.max(root_floor).max(1e-4)
    } else {
        raw_hth.max(0.0)
    };
    let morphs = morph_lerp(graph, va, vb, alpha);
    let root_uv = root_uv_lerp(root_uvs, va, vb, alpha);

    SampledStation {
        pos,
        t: t_rot,
        r: r_rot,
        s: s_rot,
        hw,
        hth,
        morphs,
        root_uv,
    }
}

fn avg_morphs(a: &[[f32; 3]], b: &[[f32; 3]]) -> Vec<[f32; 3]> {
    a.iter()
        .zip(b)
        .map(|(x, y)| {
            [
                f32::midpoint(x[0], y[0]),
                f32::midpoint(x[1], y[1]),
                f32::midpoint(x[2], y[2]),
            ]
        })
        .collect()
}

#[allow(clippy::fn_params_excessive_bools)]
fn build_canopy_uv_bands(
    slot: &crate::StrandUvSlot,
    has_seam_crotch: bool,
    has_root_cap: bool,
    has_tip_cap: bool,
    has_crown_dome_cap: bool,
) -> StrandCanopyUv {
    let dv0 = (slot.v0_range[1] - slot.v0_range[0]).max(0.0);
    let v0_crown_top = slot.v0_range[1];
    let v0_body_hi = if has_crown_dome_cap {
        dv0.mul_add(-CROWN_CAP_V_FRAC, slot.v0_range[1])
    } else {
        slot.v0_range[1]
    };

    let dv1 = (slot.uv1_v_range[1] - slot.uv1_v_range[0]).max(0.0);
    let outer_crotch_h = dv1 * CROTCH_V_FRAC;
    let outer_crotch_gap = dv1 * CROTCH_V_GAP_FRAC;
    let uv1_outer_crotch_v = [slot.uv1_v_range[0], slot.uv1_v_range[0] + outer_crotch_h];
    let outer_body_lo = if has_seam_crotch {
        slot.uv1_v_range[0] + outer_crotch_h + outer_crotch_gap
    } else {
        slot.uv1_v_range[0]
    };
    let uv1_outer_crown_top = slot.uv1_v_range[1];
    let outer_body_hi = if has_crown_dome_cap {
        dv1.mul_add(-CROWN_CAP_V_FRAC, slot.uv1_v_range[1])
    } else {
        slot.uv1_v_range[1]
    };

    let (inner_body_0, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(slot.uv1_v_range, has_root_cap, has_tip_cap);
    let inner_dv = (inner_body_0[1] - inner_body_0[0]).max(0.0);
    let inner_crotch_h = inner_dv * CROTCH_V_FRAC;
    let inner_crotch_gap = inner_dv * CROTCH_V_GAP_FRAC;
    let uv1_inner_crotch_v = [inner_body_0[0], inner_body_0[0] + inner_crotch_h];
    let inner_body_lo = if has_seam_crotch {
        inner_body_0[0] + inner_crotch_h + inner_crotch_gap
    } else {
        inner_body_0[0]
    };

    StrandCanopyUv {
        u0_range: slot.u0_range,
        v0_body_range: [slot.v0_range[0], v0_body_hi],
        v0_crown_top,
        uv1_outer_u: slot.uv1_outer_u,
        uv1_inner_u: slot.uv1_inner_u,
        uv1_outer_body_v: [outer_body_lo, outer_body_hi],
        uv1_outer_crown_top,
        uv1_outer_crotch_v,
        uv1_inner_body_v: [inner_body_lo, inner_body_0[1]],
        uv1_inner_crotch_v,
        uv1_root_cap_v,
        uv1_tip_cap_v,
    }
}

/// Emits the watertight root cap at `u = 0` for an open-fan canopy (`wrap = false`, `section.closed`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines, clippy::similar_names)]
fn cap_open_canopy_roots(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings_0: &[StrandStationRing],
    uv_bands: &[StrandCanopyUv],
    strand_regions: &[Vec<usize>],
    strand_int_attrs: &[Vec<i32>],
    orig_strand_indices: &[i32],
) {
    let n_strands = rings_0.len();
    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = m - r_idx;
    let cap_group = builder.alloc_group();

    // Outer u_s left-to-right (0..=R) and inner u_s left-to-right (reversed from ring.inner).
    let u_o: Vec<f64> = (0..=r_idx).map(|j| section.vertices[j].u_s).collect();
    let u_i: Vec<f64> = (0..=inner_edges)
        .map(|k| {
            let sec_j = (r_idx + inner_edges - k) % m;
            section.vertices[sec_j].u_s
        })
        .collect();

    for si in 0..n_strands {
        builder.set_active_int_attrs(strand_int_attrs[si].clone());
        let uv = &uv_bands[si];
        let ring = &rings_0[si];
        let regions = &strand_regions[si];
        let strand_id = orig_strand_indices[si];

        let dv0 = (uv.v0_body_range[1] - uv.v0_body_range[0]).max(0.0);
        let v0_cap = [dv0.mul_add(-CROWN_CAP_V_FRAC, uv.v0_body_range[1]), uv.v0_body_range[1]];
        let du0 = uv.u0_range[1] - uv.u0_range[0];
        let du1 = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];
        let cap_tu = -ring.s;
        let cap_tv = ring.t.cross(ring.s);

        let outer_pts = &ring.outer;
        let inner_lr: Vec<u64> = ring.inner.iter().copied().rev().collect();

        let mk_c = |pid: u64, u_s_val: f64, is_top_row: bool| -> PolyCorner {
            let u_cap = 1.0 - u_s_val;
            let v0 = to_f32(if is_top_row { v0_cap[1] } else { v0_cap[0] });
            let v1 = to_f32(if is_top_row {
                uv.uv1_root_cap_v[1]
            } else {
                uv.uv1_root_cap_v[0]
            });
            PolyCorner {
                point_id: pid,
                smooth_group: cap_group,
                uv0: [to_f32(du0.mul_add(u_cap, uv.u0_range[0])), v0],
                uv1: [to_f32(du1.mul_add(u_cap, uv.uv1_inner_u[0])), v1],
                tangent_u: cap_tu,
                tangent_v: cap_tv,
                flow: [0.0, -1.0],
            }
        };

        let left_pinched = si == 0;
        let right_pinched = si + 1 == n_strands;
        let (mut a, mut b) = if left_pinched {
            // Left free edge: outer[0] == inner_lr[0]. Place shared apex at (u_cap=1, v_lo) for positive area.
            builder.push_tri(
                [
                    mk_c(outer_pts[0], 0.0, false),
                    mk_c(outer_pts[1], u_o[1], true),
                    mk_c(inner_lr[1], u_i[1], false),
                ],
                regions,
                false,
                strand_id,
            );
            (1_usize, 1_usize)
        } else {
            (0_usize, 0_usize)
        };

        let end_a = if right_pinched { r_idx - 1 } else { r_idx };
        let end_b = if right_pinched { inner_edges - 1 } else { inner_edges };

        while a < end_a || b < end_b {
            let next_a_u = u_o.get(a + 1).copied().unwrap_or(f64::INFINITY);
            let next_b_u = u_i.get(b + 1).copied().unwrap_or(f64::INFINITY);
            let take_a = a < end_a && (b == end_b || next_a_u <= next_b_u);
            if take_a {
                builder.push_tri(
                    [
                        mk_c(outer_pts[a], u_o[a], true),
                        mk_c(outer_pts[a + 1], u_o[a + 1], true),
                        mk_c(inner_lr[b], u_i[b], false),
                    ],
                    regions,
                    false,
                    strand_id,
                );
                a += 1;
            } else {
                builder.push_tri(
                    [
                        mk_c(inner_lr[b + 1], u_i[b + 1], false),
                        mk_c(inner_lr[b], u_i[b], false),
                        mk_c(outer_pts[a], u_o[a], true),
                    ],
                    regions,
                    false,
                    strand_id,
                );
                b += 1;
            }
        }

        if right_pinched {
            // Right free edge: outer[R] == inner_lr[inner_edges]. Place shared apex at (u_cap=0, v_lo).
            builder.push_tri(
                [
                    mk_c(outer_pts[end_a], u_o[end_a], true),
                    mk_c(outer_pts[r_idx], 1.0, false),
                    mk_c(inner_lr[end_b], u_i[end_b], false),
                ],
                regions,
                false,
                strand_id,
            );
        }
    }
}

/// Emits the closed 360-degree dome crown apex cap (`wrap = true`, `section.closed`) on outer and inner shells.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cast_precision_loss,
    clippy::similar_names
)]
fn cap_wrapped_crown_dome(
    builder: &mut CardBuilder,
    section: &SectionProfile,
    rings_0: &[StrandStationRing],
    stations_0: &[SampledStation],
    uv_bands: &[StrandCanopyUv],
    strand_regions: &[Vec<usize>],
    strand_int_attrs: &[Vec<i32>],
    orig_strand_indices: &[i32],
    canopy_outer_group: u32,
    canopy_inner_group: u32,
) {
    let n_strands = rings_0.len();
    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = m - r_idx;

    let mut out_sum = DVec3::ZERO;
    let mut out_cnt = 0_usize;
    let mut in_sum = DVec3::ZERO;
    let mut in_cnt = 0_usize;
    let mut r_sum = DVec3::ZERO;
    let mut hth_sum = 0.0_f64;
    let mut uv_sum = [0.0_f64; 2];
    let morph_len = stations_0[0].morphs.len();
    let mut morph_sum = vec![[0.0_f64; 3]; morph_len];

    for (ring, st) in rings_0.iter().zip(stations_0) {
        for &pid in &ring.outer[..r_idx] {
            out_sum += builder.point(pid);
            out_cnt += 1;
        }
        for &pid in &ring.inner[..inner_edges] {
            in_sum += builder.point(pid);
            in_cnt += 1;
        }
        r_sum += st.r;
        hth_sum += st.hth;
        uv_sum[0] += f64::from(st.root_uv[0]);
        uv_sum[1] += f64::from(st.root_uv[1]);
        for (dst, src) in morph_sum.iter_mut().zip(&st.morphs) {
            dst[0] += f64::from(src[0]);
            dst[1] += f64::from(src[1]);
            dst[2] += f64::from(src[2]);
        }
    }

    let out_centroid = out_sum / (out_cnt.max(1) as f64);
    let in_centroid = in_sum / (in_cnt.max(1) as f64);
    let mean_radius: f64 = rings_0
        .iter()
        .map(|ring| builder.point(ring.outer[0]).distance(out_centroid))
        .sum::<f64>()
        / (n_strands as f64);
    let mean_hth = hth_sum / (n_strands as f64);
    let r_avg = r_sum
        .try_normalize()
        .or_else(|| (out_centroid - in_centroid).try_normalize())
        .unwrap_or(DVec3::Y);
    let dome_lift = (0.08 * mean_radius).max(0.5 * mean_hth);
    let crown_out_pos = out_centroid + r_avg * dome_lift;
    let crown_in_pos = in_centroid;

    let inv_n = 1.0 / (n_strands as f64);
    let avg_root_uv = [to_f32(uv_sum[0] * inv_n), to_f32(uv_sum[1] * inv_n)];
    let avg_morph: Vec<[f32; 3]> = morph_sum
        .iter()
        .map(|m_acc| {
            [
                to_f32(m_acc[0] * inv_n),
                to_f32(m_acc[1] * inv_n),
                to_f32(m_acc[2] * inv_n),
            ]
        })
        .collect();
    builder.set_active_root_uv(avg_root_uv);
    let p_crown_out = builder.alloc_point(crown_out_pos, 0.0, &avg_morph);
    let p_crown_in = builder.alloc_point(crown_in_pos, 0.0, &avg_morph);

    for si in 0..n_strands {
        builder.set_active_int_attrs(strand_int_attrs[si].clone());
        let uv = &uv_bands[si];
        let ring = &rings_0[si];
        let regions = &strand_regions[si];
        let strand_id = orig_strand_indices[si];
        let du0 = uv.u0_range[1] - uv.u0_range[0];
        let du1_o = uv.uv1_outer_u[1] - uv.uv1_outer_u[0];
        let du1_i = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];

        let v0_top = to_f32(uv.v0_crown_top);
        let v0_bot = map_v0(uv.v0_body_range, 0.0);
        let v1_o_top = to_f32(uv.uv1_outer_crown_top);
        let v1_o_bot = map_v0(uv.uv1_outer_body_v, 0.0);
        let v1_i_top = to_f32(uv.uv1_root_cap_v[1]);
        let v1_i_bot = to_f32(uv.uv1_root_cap_v[0]);
        let u0_mid = to_f32(f64::midpoint(uv.u0_range[0], uv.u0_range[1]));
        let u1_o_mid = to_f32(f64::midpoint(uv.uv1_outer_u[0], uv.uv1_outer_u[1]));
        let u1_i_mid = to_f32(f64::midpoint(uv.uv1_inner_u[0], uv.uv1_inner_u[1]));

        for j in 0..r_idx {
            let us0 = section.vertices[j].u_s;
            let us1 = section.vertices[j + 1].u_s;
            let c_apex = PolyCorner {
                point_id: p_crown_out,
                smooth_group: canopy_outer_group,
                uv0: [u0_mid, v0_top],
                uv1: [u1_o_mid, v1_o_top],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let c0 = PolyCorner {
                point_id: ring.outer[j],
                smooth_group: canopy_outer_group,
                uv0: [to_f32(du0.mul_add(us0, uv.u0_range[0])), v0_bot],
                uv1: [to_f32(du1_o.mul_add(us0, uv.uv1_outer_u[0])), v1_o_bot],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let c1 = PolyCorner {
                point_id: ring.outer[j + 1],
                smooth_group: canopy_outer_group,
                uv0: [to_f32(du0.mul_add(us1, uv.u0_range[0])), v0_bot],
                uv1: [to_f32(du1_o.mul_add(us1, uv.uv1_outer_u[0])), v1_o_bot],
                tangent_u: ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            builder.push_tri([c_apex, c0, c1], regions, true, strand_id);
        }

        for j in 0..inner_edges {
            let sec_j = r_idx + j;
            let sec_j1 = (sec_j + 1) % m;
            let us0 = 1.0 - section.vertices[sec_j].u_s;
            let us1 = 1.0 - section.vertices[sec_j1].u_s;
            let c_apex = PolyCorner {
                point_id: p_crown_in,
                smooth_group: canopy_inner_group,
                uv0: [u0_mid, v0_top],
                uv1: [u1_i_mid, v1_i_top],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let c0 = PolyCorner {
                point_id: ring.inner[j],
                smooth_group: canopy_inner_group,
                uv0: [to_f32(du0.mul_add(us0, uv.u0_range[0])), v0_bot],
                uv1: [to_f32(du1_i.mul_add(us0, uv.uv1_inner_u[0])), v1_i_bot],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            let c1 = PolyCorner {
                point_id: ring.inner[j + 1],
                smooth_group: canopy_inner_group,
                uv0: [to_f32(du0.mul_add(us1, uv.u0_range[0])), v0_bot],
                uv1: [to_f32(du1_i.mul_add(us1, uv.uv1_inner_u[0])), v1_i_bot],
                tangent_u: -ring.s,
                tangent_v: -ring.t,
                flow: [0.0, -1.0],
            };
            builder.push_tri([c_apex, c0, c1], regions, false, strand_id);
        }
    }
}

/// Builds the strictly increasing canopy station grid covering `0.0`, curve stations, seam detach levels,
/// and lock-start stations right after each detach level.
fn build_canopy_u_grid(
    graph_u_norm: &[f64],
    segments: &[Segment],
    ordered_root_segs: &[usize],
    seam_split_u: &[f64],
    wrap: bool,
) -> (Vec<f64>, Vec<f64>) {
    let n_strands = ordered_root_segs.len();
    // Snap near-identical seam split levels within 1e-3 so tiny sliver steps are never created.
    let mut distinct_seams: Vec<f64> = Vec::new();
    let mut snapped_seams = seam_split_u.to_vec();
    let mut sorted_raw = seam_split_u.to_vec();
    sorted_raw.sort_by(f64::total_cmp);
    for u in sorted_raw {
        if distinct_seams.last().is_none_or(|&prev| (u - prev).abs() > 1e-3) {
            distinct_seams.push(u);
        }
    }
    for s in &mut snapped_seams {
        if let Some(&nearest) = distinct_seams
            .iter()
            .min_by(|a, b| (*a - *s).abs().total_cmp(&(*b - *s).abs()))
        {
            *s = nearest;
        }
    }
    let max_seam_u = distinct_seams.last().copied().unwrap_or(0.3);

    // Collect mandatory stations: 0.0, each distinct seam level u_s, and an immediate lock-start u_after > u_s.
    let mut mandatory: Vec<f64> = vec![0.0];
    for (li, &u_s) in distinct_seams.iter().enumerate() {
        mandatory.push(u_s);
        let next_seam = distinct_seams.get(li + 1).copied().unwrap_or(1.0);
        let mut min_next_vert = next_seam;
        for (seam_idx, &su) in snapped_seams.iter().enumerate() {
            if (su - u_s).abs() > 1e-9 {
                continue;
            }
            let s_a = seam_idx;
            let s_b = if wrap { (seam_idx + 1) % n_strands } else { seam_idx + 1 };
            for si in [s_a, s_b] {
                let seg = &segments[ordered_root_segs[si]];
                let u_end = graph_u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
                min_next_vert = min_next_vert.min(u_end);
                // Skip intermediate curve vertices within 2e-3 of u_s so detachment never creates a micro-sliver.
                if let Some(&v_next) = seg.vertices.iter().find(|&&v| graph_u_norm[v] > u_s + 2e-3) {
                    min_next_vert = min_next_vert.min(graph_u_norm[v_next]);
                }
            }
        }
        let u_after = (min_next_vert - u_s).mul_add(0.25, u_s);
        mandatory.push(u_after);
    }
    mandatory.sort_by(f64::total_cmp);

    // Include intermediate curve vertex stations strictly inside (0, max_seam_u) far from mandatory levels.
    let mut grid = mandatory;
    for &seg_idx in ordered_root_segs {
        for &v in &segments[seg_idx].vertices {
            let u = graph_u_norm[v];
            if u > 2e-3 && u < max_seam_u - 2e-3 && grid.iter().all(|&g| (g - u).abs() > 2e-3) {
                grid.push(u);
            }
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup_by(|a, b| (*a - *b).abs() <= 1e-7);
    (grid, snapped_seams)
}

/// Sweeps ordered adjacent guide curves as a continuous canopy shell (`u in [0, split_u]`) that
/// detaches into individual locks (`u in [split_u, 1.0]`).
///
/// Supports open fans, closed 360-degree rings (`wrap = true`), all `hair_cards` sections/tips,
/// and downstream `out_degree >= 2` Y-splits below `split_u`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn canopy(curves: &Mesh, spec: &CanopySpec) -> Result<(Mesh, CanopyReport), String> {
    let section = SectionProfile::resolve(&spec.section, spec.custom_section.as_deref(), spec.custom_closed)?;
    let tip_mode = TipMode::parse(&spec.tip)?;
    let uv_layout = parse_uv_layout(&spec.uv_layout)?;
    let uv_density = parse_uv_density(&spec.uv_density)?;

    if !spec.flute_depth.is_finite() || !(0.0..=1.0).contains(&spec.flute_depth) {
        return Err("flute_depth must be finite and in [0, 1]".into());
    }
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

    let n_strands = root_segs.len();
    let min_strands = if spec.wrap { 3 } else { 2 };
    if n_strands < min_strands {
        return Err(format!(
            "hair_canopy(wrap={}) requires at least {min_strands} root guide strands, got {n_strands}",
            spec.wrap
        ));
    }

    let mut split_us: Vec<f64> = if let Some(per) = &spec.split_u_per_strand {
        if per.len() != n_strands {
            return Err(format!(
                "split_u sequence length {} must match root strand count {n_strands}",
                per.len()
            ));
        }
        per.clone()
    } else {
        vec![spec.split_u; n_strands]
    };

    for (i, (&seg_idx, &su)) in root_segs.iter().zip(&split_us).enumerate() {
        let seg = &segments[seg_idx];
        let u_end = u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
        if !su.is_finite() || su <= 0.0 || su >= u_end - 1e-4 {
            return Err(format!(
                "strand {i}: split_u ({su}) must be strictly inside (0, {u_end:.4}) (before any branch junction or tip)"
            ));
        }
    }

    let cards_spec = CardsSpec {
        section: spec.section.clone(),
        custom_section: spec.custom_section.clone(),
        custom_closed: spec.custom_closed,
        tip: spec.tip.clone(),
        width_scale: spec.width_scale,
        thickness_scale: spec.thickness_scale,
        root_thickness_floor: spec.root_thickness_floor,
        uv_pad: spec.uv_pad,
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        uv_slots: spec.uv_slots,
        cap_roots: spec.cap_roots,
    };

    let root_uvs = read_curve_root_uv(&graph);

    // Ensure left-to-right strand ordering along local `+s` so canopy outward normals and signed volume stay positive.
    let min_split = split_us.iter().copied().fold(f64::INFINITY, f64::min);
    let probe_u = 0.5 * min_split;
    let probe_stations: Vec<SampledStation> = root_segs
        .iter()
        .map(|&si| {
            sample_root_segment(
                &graph,
                &segments[si],
                &seg_frames[si],
                &u_norm,
                root_uvs.as_deref(),
                &section,
                &cards_spec,
                probe_u,
            )
        })
        .collect();
    let n_seams = if spec.wrap { n_strands } else { n_strands - 1 };
    let mut orient_dot = 0.0_f64;
    for s in 0..n_seams {
        let nxt = (s + 1) % n_strands;
        let diff = probe_stations[nxt].pos - probe_stations[s].pos;
        orient_dot += diff.dot(probe_stations[s].s);
    }
    let mut orig_indices: Vec<usize> = (0..n_strands).collect();
    if orient_dot < 0.0 {
        root_segs.reverse();
        split_us.reverse();
        orig_indices.reverse();
    }
    let orig_strand_i32: Vec<i32> = orig_indices
        .iter()
        .map(|&idx| i32::try_from(idx).unwrap_or(i32::MAX))
        .collect();

    // Compute per-strand UV slots using the shared area-proportional / equal allocator.
    let root_weights: Vec<f64> = root_segs
        .iter()
        .map(|&si| f64::from(graph.widths[segments[si].vertices[0]]).max(1e-4))
        .collect();
    let mut area_weights = Vec::with_capacity(n_strands);
    let mut phys_aspects = Vec::with_capacity(n_strands);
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

    let has_crown_dome_cap = spec.wrap && spec.cap_roots && section.closed;
    let has_root_cap = spec.cap_roots && section.closed;
    let has_tip_cap = section.closed && tip_mode != TipMode::WeldedPoint;
    let uv_bands: Vec<StrandCanopyUv> = uv_slots
        .iter()
        .enumerate()
        .map(|(i, slot)| build_canopy_uv_bands(slot, i < n_seams, has_root_cap, has_tip_cap, has_crown_dome_cap))
        .collect();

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
    let buckets = section.strip_smooth_buckets();

    let mut builder = CardBuilder::new(region_names, morph_names, face_int_names);
    if root_uvs.is_some() {
        builder.enable_root_uv();
    }
    builder.copy_metadata_from(&graph);

    let strand_regions: Vec<Vec<usize>> = root_segs
        .iter()
        .map(|&si| segment_regions(&graph, &segments[si], &region_idx))
        .collect();
    let strand_int_attrs: Vec<Vec<i32>> = root_segs
        .iter()
        .map(|&si| subset_discrete_ints(&discrete_ints, &segments[si].vertices, &segments[si].edge_indices))
        .collect();
    let lock_strip_groups: Vec<Vec<u32>> = (0..n_strands)
        .map(|_| alloc_strip_groups(&mut builder, &buckets))
        .collect();

    let canopy_outer_group = builder.alloc_group();
    let canopy_inner_group = builder.alloc_group();
    let crotch_group = builder.alloc_group();

    let raw_seam_split_u: Vec<f64> = (0..n_seams)
        .map(|s| split_us[s].min(split_us[(s + 1) % n_strands]))
        .collect();
    let (u_grid, seam_split_u) = build_canopy_u_grid(&u_norm, &segments, &root_segs, &raw_seam_split_u, spec.wrap);

    let m = section.vertices.len();
    let r_idx = section.right_edge;
    let inner_edges = if section.closed { m - r_idx } else { 0 };
    let max_outer_y = section.vertices[..=r_idx]
        .iter()
        .map(|v| v.y)
        .fold(f64::NEG_INFINITY, f64::max)
        .max(0.1);
    let min_inner_y = if section.closed {
        section.vertices[r_idx..]
            .iter()
            .map(|v| v.y)
            .fold(f64::INFINITY, f64::min)
            .min(-0.1)
    } else {
        0.0
    };
    let y_seam_out = max_outer_y * (1.0 - spec.flute_depth);
    let sec_x_min = section.vertices.iter().map(|v| v.x).fold(f64::INFINITY, f64::min);
    let sec_x_max = section.vertices.iter().map(|v| v.x).fold(f64::NEG_INFINITY, f64::max);
    let sec_x_mid = f64::midpoint(sec_x_min, sec_x_max);
    let sec_x_half = (0.5 * (sec_x_max - sec_x_min)).max(1e-6);

    // Emit stations along `u_grid`, bridging welded canopy steps and manifoldly detaching seams.
    let mut prev_rings: Vec<Option<StrandStationRing>> = vec![None; n_strands];
    let mut prev_welded: Vec<bool> = vec![true; n_seams];
    let mut handed_off: Vec<bool> = vec![false; n_strands];
    let mut detached_handoffs: Vec<(usize, Vec<u64>, f64, DVec3, DVec3)> = Vec::with_capacity(n_strands);
    let mut splits = 0_usize;

    for (ki, &u_k) in u_grid.iter().enumerate() {
        let cur_welded: Vec<bool> = seam_split_u.iter().map(|&su| u_k <= su + 1e-9).collect();
        let left_seam_of = |i: usize| -> Option<usize> {
            if i > 0 {
                Some(i - 1)
            } else if spec.wrap {
                Some(n_strands - 1)
            } else {
                None
            }
        };
        let right_seam_of = |i: usize| -> Option<usize> { if i < n_seams { Some(i) } else { None } };

        let stations: Vec<SampledStation> = root_segs
            .iter()
            .map(|&si| {
                sample_root_segment(
                    &graph,
                    &segments[si],
                    &seg_frames[si],
                    &u_norm,
                    root_uvs.as_deref(),
                    &section,
                    &cards_spec,
                    u_k,
                )
            })
            .collect();

        // Allocate shared seam points (B_out[s], B_in[s]) for every seam welded at `u_k`.
        let mut seam_mid_pos: Vec<DVec3> = vec![DVec3::ZERO; n_seams];
        let mut seam_b_out: Vec<Option<u64>> = vec![None; n_seams];
        let mut seam_b_in: Vec<Option<u64>> = vec![None; n_seams];
        for s in 0..n_seams {
            if !cur_welded[s] {
                continue;
            }
            let l = s;
            let r = (s + 1) % n_strands;
            let mid = (stations[l].pos + stations[r].pos) * 0.5;
            seam_mid_pos[s] = mid;
            let r_mid = (stations[l].r + stations[r].r).try_normalize().unwrap_or(stations[l].r);
            let hth_mid = f64::midpoint(stations[l].hth, stations[r].hth);
            let m_mid = avg_morphs(&stations[l].morphs, &stations[r].morphs);
            builder.set_active_root_uv([
                f32::midpoint(stations[l].root_uv[0], stations[r].root_uv[0]),
                f32::midpoint(stations[l].root_uv[1], stations[r].root_uv[1]),
            ]);
            seam_b_out[s] = Some(builder.alloc_point(mid + r_mid * (y_seam_out * hth_mid), u_k, &m_mid));
            if section.closed {
                seam_b_in[s] = Some(builder.alloc_point(mid + r_mid * (min_inner_y * hth_mid), u_k, &m_mid));
            }
        }

        // Build per-strand station rings for all strands not yet handed off.
        let mut cur_rings: Vec<Option<StrandStationRing>> = vec![None; n_strands];
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let l_welded = left_seam_of(i).is_some_and(|s| cur_welded[s]);
            let r_welded = right_seam_of(i).is_some_and(|s| cur_welded[s]);
            let any_welded = l_welded || r_welded;
            let st = &stations[i];
            builder.set_active_root_uv(st.root_uv);

            let (outer, inner) = if any_welded {
                let l_base = left_seam_of(i)
                    .filter(|&s| cur_welded[s])
                    .map_or(st.pos + st.s * (section.vertices[0].x * st.hw), |s| seam_mid_pos[s]);
                let r_base = right_seam_of(i)
                    .filter(|&s| cur_welded[s])
                    .map_or(st.pos + st.s * (section.vertices[r_idx].x * st.hw), |s| seam_mid_pos[s]);

                let mut out_vec = Vec::with_capacity(r_idx + 1);
                let left_free_pid = if l_welded {
                    None
                } else {
                    let pv0 = section.vertices[0];
                    let p0 = l_base + st.r * (pv0.y * st.hth);
                    Some(builder.alloc_point(p0, u_k, &st.morphs))
                };
                let right_free_pid = if r_welded {
                    None
                } else {
                    let pvr = section.vertices[r_idx];
                    let pr = r_base + st.r * (pvr.y * st.hth);
                    Some(builder.alloc_point(pr, u_k, &st.morphs))
                };

                out_vec.push(if l_welded {
                    seam_b_out[left_seam_of(i).expect("left seam")].expect("b_out")
                } else {
                    left_free_pid.expect("left free")
                });
                for pv in &section.vertices[1..r_idx] {
                    let x_norm = ((pv.x - sec_x_mid) / sec_x_half).clamp(-1.0, 1.0);
                    let base = if x_norm < 0.0 {
                        st.pos.lerp(l_base, -x_norm)
                    } else {
                        st.pos.lerp(r_base, x_norm)
                    };
                    let y_eff = (1.0 - spec.flute_depth).mul_add(max_outer_y - pv.y, pv.y);
                    out_vec.push(builder.alloc_point(base + st.r * (y_eff * st.hth), u_k, &st.morphs));
                }
                out_vec.push(if r_welded {
                    seam_b_out[right_seam_of(i).expect("right seam")].expect("b_out")
                } else {
                    right_free_pid.expect("right free")
                });

                let in_vec = if section.closed {
                    let mut v = Vec::with_capacity(inner_edges + 1);
                    v.push(if r_welded {
                        seam_b_in[right_seam_of(i).expect("right seam")].expect("b_in")
                    } else {
                        right_free_pid.expect("right free")
                    });
                    for pv in &section.vertices[(r_idx + 1)..m] {
                        let x_norm = ((pv.x - sec_x_mid) / sec_x_half).clamp(-1.0, 1.0);
                        let base = if x_norm < 0.0 {
                            st.pos.lerp(l_base, -x_norm)
                        } else {
                            st.pos.lerp(r_base, x_norm)
                        };
                        let y_eff = (1.0 - spec.flute_depth).mul_add(min_inner_y - pv.y, pv.y);
                        v.push(builder.alloc_point(base + st.r * (y_eff * st.hth), u_k, &st.morphs));
                    }
                    v.push(if l_welded {
                        seam_b_in[left_seam_of(i).expect("left seam")].expect("b_in")
                    } else {
                        left_free_pid.expect("left free")
                    });
                    v
                } else {
                    Vec::new()
                };
                (out_vec, in_vec)
            } else {
                // Fully detached lock-start ring: emit exact standard section profile ready for `sweep_segment`.
                let full_ring = builder.emit_ring(&section, st.pos, st.s, st.r, st.hw, st.hth, u_k, &st.morphs);
                let out_vec = full_ring[..=r_idx].to_vec();
                let in_vec = if section.closed {
                    let mut v = full_ring[r_idx..].to_vec();
                    v.push(full_ring[0]);
                    v
                } else {
                    Vec::new()
                };
                (out_vec, in_vec)
            };

            cur_rings[i] = Some(StrandStationRing {
                outer,
                inner,
                s: st.s,
                t: st.t,
            });
        }

        if ki == 0 {
            if spec.cap_roots && section.closed {
                let rings_0: Vec<StrandStationRing> = cur_rings
                    .iter()
                    .map(|r| r.as_ref().expect("root ring").clone())
                    .collect();
                if spec.wrap {
                    cap_wrapped_crown_dome(
                        &mut builder,
                        &section,
                        &rings_0,
                        &stations,
                        &uv_bands,
                        &strand_regions,
                        &strand_int_attrs,
                        &orig_strand_i32,
                        canopy_outer_group,
                        canopy_inner_group,
                    );
                } else {
                    cap_open_canopy_roots(
                        &mut builder,
                        &section,
                        &rings_0,
                        &uv_bands,
                        &strand_regions,
                        &strand_int_attrs,
                        &orig_strand_i32,
                    );
                }
            }
            prev_rings = cur_rings;
            prev_welded = cur_welded;
            continue;
        }

        let u_prev = u_grid[ki - 1];
        // Bridge each active strand from `u_prev` to `u_k`.
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let ra = prev_rings[i].as_ref().expect("prev ring");
            let rb = cur_rings[i].as_ref().expect("cur ring");
            let uv = &uv_bands[i];
            let regions = &strand_regions[i];
            let strand_id = orig_strand_i32[i];
            builder.set_active_int_attrs(strand_int_attrs[i].clone());

            let cur_detached =
                !left_seam_of(i).is_some_and(|s| cur_welded[s]) && !right_seam_of(i).is_some_and(|s| cur_welded[s]);

            let du0 = uv.u0_range[1] - uv.u0_range[0];
            let du1_o = uv.uv1_outer_u[1] - uv.uv1_outer_u[0];
            let du1_i = uv.uv1_inner_u[1] - uv.uv1_inner_u[0];
            let v0_a = map_v0(uv.v0_body_range, u_prev);
            let v0_b = map_v0(uv.v0_body_range, u_k);
            let v1_oa = map_v0(uv.uv1_outer_body_v, u_prev);
            let v1_ob = map_v0(uv.uv1_outer_body_v, u_k);
            let v1_ia = map_v0(uv.uv1_inner_body_v, u_prev);
            let v1_ib = map_v0(uv.uv1_inner_body_v, u_k);

            for j in 0..r_idx {
                let us0 = section.vertices[j].u_s;
                let us1 = section.vertices[j + 1].u_s;
                let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                let u1_0 = to_f32(du1_o.mul_add(us0, uv.uv1_outer_u[0]));
                let u1_1 = to_f32(du1_o.mul_add(us1, uv.uv1_outer_u[0]));
                let sg_top = canopy_outer_group;
                let sg_bot = if cur_detached {
                    lock_strip_groups[i][j]
                } else {
                    canopy_outer_group
                };
                builder.push_quad(
                    [
                        PolyCorner {
                            point_id: ra.outer[j],
                            smooth_group: sg_top,
                            uv0: [u0_0, v0_a],
                            uv1: [u1_0, v1_oa],
                            tangent_u: ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.outer[j],
                            smooth_group: sg_bot,
                            uv0: [u0_0, v0_b],
                            uv1: [u1_0, v1_ob],
                            tangent_u: rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.outer[j + 1],
                            smooth_group: sg_bot,
                            uv0: [u0_1, v0_b],
                            uv1: [u1_1, v1_ob],
                            tangent_u: rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: ra.outer[j + 1],
                            smooth_group: sg_top,
                            uv0: [u0_1, v0_a],
                            uv1: [u1_1, v1_oa],
                            tangent_u: ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                    ],
                    regions,
                    true,
                    strand_id,
                );
            }

            for j in 0..inner_edges {
                let sec_j = r_idx + j;
                let sec_j1 = (sec_j + 1) % m;
                let us0 = 1.0 - section.vertices[sec_j].u_s;
                let us1 = 1.0 - section.vertices[sec_j1].u_s;
                let u0_0 = to_f32(du0.mul_add(us0, uv.u0_range[0]));
                let u0_1 = to_f32(du0.mul_add(us1, uv.u0_range[0]));
                let u1_0 = to_f32(du1_i.mul_add(us0, uv.uv1_inner_u[0]));
                let u1_1 = to_f32(du1_i.mul_add(us1, uv.uv1_inner_u[0]));
                let sg_top = canopy_inner_group;
                let sg_bot = if cur_detached {
                    lock_strip_groups[i][sec_j]
                } else {
                    canopy_inner_group
                };
                builder.push_quad(
                    [
                        PolyCorner {
                            point_id: ra.inner[j],
                            smooth_group: sg_top,
                            uv0: [u0_0, v0_a],
                            uv1: [u1_0, v1_ia],
                            tangent_u: -ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.inner[j],
                            smooth_group: sg_bot,
                            uv0: [u0_0, v0_b],
                            uv1: [u1_0, v1_ib],
                            tangent_u: -rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: rb.inner[j + 1],
                            smooth_group: sg_bot,
                            uv0: [u0_1, v0_b],
                            uv1: [u1_1, v1_ib],
                            tangent_u: -rb.s,
                            tangent_v: -rb.t,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: ra.inner[j + 1],
                            smooth_group: sg_top,
                            uv0: [u0_1, v0_a],
                            uv1: [u1_1, v1_ia],
                            tangent_u: -ra.s,
                            tangent_v: -ra.t,
                            flow: [0.0, -1.0],
                        },
                    ],
                    regions,
                    false,
                    strand_id,
                );
            }
        }

        // Emit manifold 2-triangle crotch saddles for every seam detaching across `u_prev -> u_k`.
        for s in 0..n_seams {
            if !prev_welded[s] || cur_welded[s] {
                continue;
            }
            let l = s;
            let r = (s + 1) % n_strands;
            let l_prev = prev_rings[l].as_ref().expect("left prev");
            let l_cur = cur_rings[l].as_ref().expect("left cur");
            let r_cur = cur_rings[r].as_ref().expect("right cur");

            let b_out = l_prev.outer[r_idx];
            let l_r_pid = l_cur.outer[r_idx];
            let r_0_pid = r_cur.outer[0];
            let uv = &uv_bands[l];
            let regions = &strand_regions[l];
            let strand_id = orig_strand_i32[l];
            builder.set_active_int_attrs(strand_int_attrs[l].clone());

            let du0 = uv.u0_range[1] - uv.u0_range[0];
            let v0_top = map_v0(uv.v0_body_range, u_prev);
            let v0_bot = map_v0(uv.v0_body_range, u_k);
            let u0_o_lo = to_f32(du0.mul_add(0.92, uv.u0_range[0]));
            let u0_o_mid = to_f32(du0.mul_add(0.96, uv.u0_range[0]));
            let u0_o_hi = to_f32(uv.u0_range[1]);

            let u1_o_lo = to_f32(uv.uv1_outer_u[0]);
            let u1_o_mid = to_f32(f64::midpoint(uv.uv1_outer_u[0], uv.uv1_outer_u[1]));
            let u1_o_hi = to_f32(uv.uv1_outer_u[1]);
            let v1_o_top = to_f32(uv.uv1_outer_crotch_v[1]);
            let v1_o_bot = to_f32(uv.uv1_outer_crotch_v[0]);
            let s_avg = (l_cur.s + r_cur.s).try_normalize().unwrap_or(l_cur.s);
            let t_avg = (l_cur.t + r_cur.t).try_normalize().unwrap_or(l_cur.t);

            // Outer crotch triangle: [B_out, L_R, R_0] (B_out shares canopy_outer_group for continuous crown shading).
            builder.push_tri(
                [
                    PolyCorner {
                        point_id: b_out,
                        smooth_group: canopy_outer_group,
                        uv0: [u0_o_mid, v0_top],
                        uv1: [u1_o_mid, v1_o_top],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: l_r_pid,
                        smooth_group: crotch_group,
                        uv0: [u0_o_lo, v0_bot],
                        uv1: [u1_o_lo, v1_o_bot],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                    PolyCorner {
                        point_id: r_0_pid,
                        smooth_group: crotch_group,
                        uv0: [u0_o_hi, v0_bot],
                        uv1: [u1_o_hi, v1_o_bot],
                        tangent_u: s_avg,
                        tangent_v: -t_avg,
                        flow: [0.0, -1.0],
                    },
                ],
                regions,
                true,
                strand_id,
            );

            if section.closed {
                let b_in = l_prev.inner[0];
                let u0_i_lo = to_f32(uv.u0_range[0]);
                let u0_i_mid = to_f32(du0.mul_add(0.04, uv.u0_range[0]));
                let u0_i_hi = to_f32(du0.mul_add(0.08, uv.u0_range[0]));

                let u1_i_lo = to_f32(uv.uv1_inner_u[0]);
                let u1_i_mid = to_f32(f64::midpoint(uv.uv1_inner_u[0], uv.uv1_inner_u[1]));
                let u1_i_hi = to_f32(uv.uv1_inner_u[1]);
                let v1_i_top = to_f32(uv.uv1_inner_crotch_v[1]);
                let v1_i_bot = to_f32(uv.uv1_inner_crotch_v[0]);

                // Inner crotch triangle: [B_in, R_0, L_R]
                builder.push_tri(
                    [
                        PolyCorner {
                            point_id: b_in,
                            smooth_group: crotch_group,
                            uv0: [u0_i_mid, v0_top],
                            uv1: [u1_i_mid, v1_i_top],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: r_0_pid,
                            smooth_group: crotch_group,
                            uv0: [u0_i_lo, v0_bot],
                            uv1: [u1_i_lo, v1_i_bot],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                        PolyCorner {
                            point_id: l_r_pid,
                            smooth_group: crotch_group,
                            uv0: [u0_i_hi, v0_bot],
                            uv1: [u1_i_hi, v1_i_bot],
                            tangent_u: -s_avg,
                            tangent_v: -t_avg,
                            flow: [0.0, -1.0],
                        },
                    ],
                    regions,
                    false,
                    strand_id,
                );
            }
        }

        // Hand off every strand whose left and right seams are now both detached.
        for i in 0..n_strands {
            if handed_off[i] {
                continue;
            }
            let l_welded = left_seam_of(i).is_some_and(|s| cur_welded[s]);
            let r_welded = right_seam_of(i).is_some_and(|s| cur_welded[s]);
            if !l_welded && !r_welded {
                let ring = cur_rings[i].as_ref().expect("handoff ring");
                let mut closed_ring = ring.outer.clone();
                if section.closed {
                    closed_ring.extend_from_slice(&ring.inner[1..inner_edges]);
                }
                debug_assert_eq!(closed_ring.len(), m);
                detached_handoffs.push((i, closed_ring, u_k, ring.s, ring.t));
                handed_off[i] = true;
            }
        }

        prev_rings = cur_rings;
        prev_welded = cur_welded;
    }

    // Sweep every detached lock from its lock-start ring down to its tip (including any late-u Y-splits).
    let ctx = SweepContext {
        graph: &graph,
        root_uvs: root_uvs.as_deref(),
        segments: &segments,
        seg_frames: &seg_frames,
        u_norm: &u_norm,
        children_of_seg: &children_of_seg,
        section: &section,
        tip_mode,
        spec: &cards_spec,
        buckets: &buckets,
        region_idx: &region_idx,
        discrete_ints: &discrete_ints,
    };

    let mut min_uv_width_u = f64::INFINITY;
    let mut min_uv1_width_u = f64::INFINITY;
    for (i, start_ring, start_v, start_s, start_t) in detached_handoffs {
        let seg_idx = root_segs[i];
        let seg = &segments[seg_idx];
        let uv = &uv_bands[i];
        let first_after = seg
            .vertices
            .iter()
            .position(|&v| u_norm[v] > start_v + 2e-3)
            .unwrap_or_else(|| seg.vertices.len().saturating_sub(1))
            .max(1);
        let state = BranchState {
            strand_index: orig_strand_i32[i],
            u0_range: uv.u0_range,
            v0_range: uv.v0_body_range,
            uv1_outer_u: uv.uv1_outer_u,
            uv1_inner_u: uv.uv1_inner_u,
            uv1_v_range: uv.uv1_outer_body_v,
            uv1_inner_v_range: uv.uv1_inner_body_v,
            uv1_root_cap_v: uv.uv1_root_cap_v,
            uv1_tip_cap_v: uv.uv1_tip_cap_v,
            start_ring: Some(start_ring),
            start_v: Some(start_v),
            start_s: Some(start_s),
            start_t: Some(start_t),
            start_vertex_idx: first_after,
            strip_groups: lock_strip_groups[i].clone(),
        };
        sweep_segment(
            &ctx,
            &mut builder,
            seg_idx,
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

    let report = CanopyReport {
        strands: n_strands,
        seams_welded: n_seams,
        splits,
        wrap: spec.wrap,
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
    };
    Ok((mesh, report))
}
