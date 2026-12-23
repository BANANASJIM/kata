//! Manifold Y-splits: one parent ring becomes several child start rings.

mod closed;
mod open;

use glam::DVec3;
use kata_lib::curve::rmf::RmfFrame;

use crate::builder::CardBuilder;
use crate::diag::Event;
use crate::report::{Extreme, ForkRecord};
use crate::section::SectionProfile;
use crate::station::{morph_at_vertex, morph_lerp, root_uv_lerp, rotated_frame, station_dims};
use crate::sweep::{BranchState, SweepContext, SweepRing};

/// Ordered child split metadata computed from parent RMF transverse projection and child width ratios.
pub struct ChildSplitInfo {
    pub seg_idx: usize,
    pub u0_range: [f64; 2],
    pub u0_inner_range: [f64; 2],
    pub uv1_outer_u: [f64; 2],
    pub uv1_inner_u: [f64; 2],
    pub frac_end: f64,
    pub ring: SweepRing,
    pub strip_groups: Vec<u32>,
}

/// The parent side of one split: its last ring, the junction station and the state it passes on.
struct ForkSite<'a> {
    parent_ring: &'a [u64],
    parent_v: f64,
    junc_pos: DVec3,
    junc_u: f64,
    junc_morphs: Vec<[f32; 3]>,
    t: DVec3,
    r: DVec3,
    s: DVec3,
    half_width: f64,
    half_thickness: f64,
    parent: &'a BranchState,
    regions: &'a [usize],
    fork: Event,
}

/// Emits a watertight 2-manifold K-way split (K >= 2) connecting `parent_ring` to `K` child start rings.
#[allow(clippy::too_many_lines, clippy::too_many_arguments)]
pub fn emit_manifold_split(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    parent_seg_idx: usize,
    parent_ring: &SweepRing,
    parent_frame: RmfFrame,
    parent_state: &BranchState,
    child_seg_indices: &[usize],
    regions: &[usize],
    fork: Event,
) -> (Vec<ChildSplitInfo>, ForkRecord) {
    let seg_p = &ctx.segments[parent_seg_idx];
    let junc_v = seg_p.vertices[seg_p.vertices.len() - 1];
    let junc_pos = ctx.graph.positions[junc_v];
    let junc_u = ctx.u_norm[junc_v];
    let (t_p, r_p, s_p) = rotated_frame(parent_frame, ctx.graph.twists[junc_v]);
    let (p_hw, p_hth) = station_dims(ctx, junc_v);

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
    let mut release_len_m = 0.0_f64;
    let mut release_clamped = false;
    // The saddles sit on their own ring between the parent's last ring and the children's first.
    let child_station = parent_ring.station + 2;
    builder.begin_ring(child_station);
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
        release_len_m = release_len_m.max(advance_t * junc_pos.distance(ctx.graph.positions[v1]));
        release_clamped |= common_du / child_du < 0.10;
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
        builder.set_active_root_uv(root_uv_lerp(ctx.root_uvs.as_deref(), junc_v, v1, advance_t));

        let points = builder.emit_ring(&ctx.section, c_center, s_init, r_init, c_hw, c_hth, v_start, &c_morphs);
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
            ring: SweepRing {
                points,
                station: child_station,
                v: v_start,
                s: s_init,
                t: t_c,
            },
            strip_groups,
        });
    }

    if let Some(uvs) = &ctx.root_uvs {
        builder.set_active_root_uv(uvs[junc_v]);
    }
    let site = ForkSite {
        parent_ring: &parent_ring.points,
        parent_v: parent_ring.v,
        junc_pos,
        junc_u,
        junc_morphs: morph_at_vertex(ctx.graph, junc_v),
        t: t_p,
        r: r_p,
        s: s_p,
        half_width: p_hw,
        half_thickness: p_hth,
        parent: parent_state,
        regions,
        fork,
    };
    builder.begin_ring(parent_ring.station + 1);
    let saddles = if ctx.section.closed {
        closed::emit(&ctx.section, builder, &site, &children)
    } else {
        open::emit(&ctx.section, builder, &site, &children)
    };

    let record = ForkRecord {
        strand: parent_state.strand_index,
        parent_segment: u32::try_from(parent_seg_idx).unwrap_or(u32::MAX),
        children: u32::try_from(k_count).unwrap_or(u32::MAX),
        junction_u: junc_u,
        release_end_u: common_v_start,
        release_len_m,
        release_clamped,
        stitch_span_m: 0.0,
        max_fold_deg: Extreme::none(0.0),
        max_normal_step_m: cleft_step(&ctx.section, builder, &site, parent_seg_idx, &saddles, &children),
    };
    (children, record)
}

/// Largest depth change from a saddle point to the rims of the two children it separates.
fn cleft_step(
    section: &SectionProfile,
    builder: &CardBuilder,
    site: &ForkSite<'_>,
    parent_seg_idx: usize,
    saddles: &[u64],
    children: &[ChildSplitInfo],
) -> Extreme {
    let mut largest = Extreme::none(0.0);
    for (&saddle, pair) in saddles.iter().zip(children.windows(2)) {
        for (child, column) in [(&pair[0], section.right_edge), (&pair[1], 0)] {
            let step = builder.point(child.ring.points[column]) - builder.point(saddle);
            largest.raise(Extreme {
                value: step.dot(site.r).abs(),
                strand: site.parent.strand_index,
                segment: u32::try_from(parent_seg_idx).unwrap_or(u32::MAX),
                station: builder.point_station(saddle),
                curve_u: site.junc_u,
                column: u32::try_from(column).unwrap_or(u32::MAX),
            });
        }
    }
    largest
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
