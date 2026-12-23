//! Split of a closed tube with crotch saddles between neighboring children.

use kata_lib::curve::to_f32;

use super::{ChildSplitInfo, ForkSite, resolve_saddle_uv_u, tighten_saddle_alpha};
use crate::builder::{CardBuilder, PolyCorner, map_v0};
use crate::report::Zone;
use crate::section::SectionProfile;

struct LoopNode {
    pid: u64,
    u0: f32,
    u1_out: f32,
    u1_in: f32,
    v0: f32,
    v1: f32,
    is_saddle: bool,
}

/// Watertight 2-manifold closed-tube K-way bifurcation/trifurcation using 6-triangle crotch saddles
/// and a K:1 parent-to-merged-loop transition stitch. Returns the outer saddle points.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn emit(
    sec: &SectionProfile,
    builder: &mut CardBuilder,
    site: &ForkSite<'_>,
    children: &[ChildSplitInfo],
) -> Vec<u64> {
    let (t_p, r_p, s_p) = (site.t, site.r, site.s);
    let (p_hw, p_hth) = (site.half_width, site.half_thickness);
    let (junc_pos, junc_u, parent_v) = (site.junc_pos, site.junc_u, site.parent_v);
    let (parent_ring, parent_state, regions) = (site.parent_ring, site.parent, site.regions);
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
        s_out_ids.push(builder.alloc_point(p_out, junc_u, &site.junc_morphs));
        s_in_ids.push(builder.alloc_point(p_in, junc_u, &site.junc_morphs));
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
        let cv0 = map_v0(v0_range, child.ring.v);
        let cv1 = map_v0(v1_out_range, child.ring.v);
        for j in start_j..end_j {
            let us = sec.vertices[j].u_s;
            let us_in = 1.0 - us;
            merged.push(LoopNode {
                pid: child.ring.points[j],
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
        let cv0 = map_v0(v0_range, child.ring.v);
        let cv1 = map_v0(v1_in_range, child.ring.v);
        for j in (r_idx + 1)..m {
            let us_in = 1.0 - sec.vertices[j].u_s;
            merged.push(LoopNode {
                pid: child.ring.points[j],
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

    let u_s_uv = resolve_saddle_uv_u(parent_v, junc_u, children[0].ring.v, alpha_limit);
    let v0_j = map_v0(v0_range, u_s_uv);
    let v1_out_j = map_v0(v1_out_range, u_s_uv);
    let v1_in_j = map_v0(v1_in_range, u_s_uv);
    for (idx, node) in merged.iter_mut().enumerate() {
        if node.is_saddle {
            node.v0 = v0_j;
            node.v1 = if idx < k_count * r_idx { v1_out_j } else { v1_in_j };
        }
    }

    builder.set_zone(Zone::Release, Some(site.fork));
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

        let l_v0 = map_v0(v0_range, left.ring.v);
        let l_v1_o = map_v0(v1_out_range, left.ring.v);
        let l_v1_i = map_v0(v1_in_range, left.ring.v);
        let r_v0 = map_v0(v0_range, right.ring.v);
        let r_v1_o = map_v0(v1_out_range, right.ring.v);
        let r_v1_i = map_v0(v1_in_range, right.ring.v);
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
        builder.set_column(r_idx - 1);
        builder.push_tri(
            [
                mk_c(s_out, sg_out_right, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(
                    left.ring.points[r_idx - 1],
                    sg_out_right,
                    to_f32(l_du0.mul_add(pv_rm1, left.u0_range[0])),
                    l_v0,
                    to_f32(l_du1_o.mul_add(pv_rm1, left.uv1_outer_u[0])),
                    l_v1_o,
                    true,
                ),
                mk_c(
                    left.ring.points[r_idx],
                    sg_out_right,
                    u0_lr_out,
                    l_v0,
                    u1_lr_out,
                    l_v1_o,
                    true,
                ),
            ],
            regions,
            true,
            si,
        );
        // T2 = [S_out, L_R, R_0]: give the crotch triangle a local isotropic UV0 half-width matching
        // the 3D gap between L_R and R_0 so stretch_l2 stays bounded without creating a gap on child UV0 spans.
        builder.set_column(r_idx);
        let crotch_hw0_out = (du0 * 0.04).min(0.4 * l_du0).min(0.4 * r_du0);
        let u0_so_f64 = du0.mul_add(u_frac, parent_state.u0_range[0]);
        let u0_t2_l = to_f32((u0_so_f64 - crotch_hw0_out).max(parent_state.u0_range[0]));
        let u0_t2_r = to_f32((u0_so_f64 + crotch_hw0_out).min(parent_state.u0_range[1]));
        builder.push_tri(
            [
                mk_c(s_out, sg_out_left, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(
                    left.ring.points[r_idx],
                    sg_out_right,
                    u0_t2_l,
                    l_v0,
                    u1_lr_out,
                    l_v1_o,
                    true,
                ),
                mk_c(
                    right.ring.points[0],
                    sg_out_left,
                    u0_t2_r,
                    r_v0,
                    u1_r0_out,
                    r_v1_o,
                    true,
                ),
            ],
            regions,
            true,
            si,
        );
        // T3 = [S_out, R_0, R_1]
        builder.set_column(0);
        builder.push_tri(
            [
                mk_c(s_out, sg_out_left, u0_so, v0_j, u1_so, v1_out_j, true),
                mk_c(
                    right.ring.points[0],
                    sg_out_left,
                    u0_r0_out,
                    r_v0,
                    u1_r0_out,
                    r_v1_o,
                    true,
                ),
                mk_c(
                    right.ring.points[1],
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
        builder.set_column(m - 1);
        builder.push_tri(
            [
                mk_c(s_in, sg_in_left, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(
                    right.ring.points[m - 1],
                    sg_in_left,
                    to_f32(r_du0_i.mul_add(pv_mm1_in, right.u0_inner_range[0])),
                    r_v0,
                    to_f32(r_du1_i.mul_add(pv_mm1_in, right.uv1_inner_u[0])),
                    r_v1_i,
                    false,
                ),
                mk_c(
                    right.ring.points[0],
                    sg_in_left,
                    u0_r0_in,
                    r_v0,
                    u1_r0_in,
                    r_v1_i,
                    false,
                ),
            ],
            regions,
            false,
            si,
        );
        // T5 = [S_in, R_0, L_R]
        builder.set_column(r_idx);
        let crotch_hw0_in = (du0 * 0.04).min(0.4 * l_du0_i).min(0.4 * r_du0_i);
        let u0_si_f64 = du0.mul_add(u_in_frac, parent_state.u0_range[0]);
        let u0_t5_l = to_f32((u0_si_f64 - crotch_hw0_in).max(parent_state.u0_range[0]));
        let u0_t5_r = to_f32((u0_si_f64 + crotch_hw0_in).min(parent_state.u0_range[1]));
        builder.push_tri(
            [
                mk_c(s_in, sg_in_right, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(right.ring.points[0], sg_in_left, u0_t5_l, r_v0, u1_r0_in, r_v1_i, false),
                mk_c(
                    left.ring.points[r_idx],
                    sg_in_right,
                    u0_t5_r,
                    l_v0,
                    u1_lr_in,
                    l_v1_i,
                    false,
                ),
            ],
            regions,
            false,
            si,
        );
        // T6 = [S_in, L_R, L_{R+1}]
        builder.push_tri(
            [
                mk_c(s_in, sg_in_right, u0_si, v0_j, u1_si, v1_in_j, false),
                mk_c(
                    left.ring.points[r_idx],
                    sg_in_right,
                    u0_lr_in,
                    l_v0,
                    u1_lr_in,
                    l_v1_i,
                    false,
                ),
                mk_c(
                    left.ring.points[(r_idx + 1) % m],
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

    builder.set_zone(Zone::ForkStitch, Some(site.fork));
    let v0_p = map_v0(v0_range, parent_v);
    let v1_out_p = map_v0(v1_out_range, parent_v);
    let v1_in_p = map_v0(v1_in_range, parent_v);
    for j in 0..m {
        builder.set_column(j);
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
                    map_v0(v1_in_range, children[0].ring.v),
                )
            } else if idx % total_merged == k_count * r_idx {
                // `merged[k_count * r_idx]` is child[K-1].ring[r_idx], the left endpoint (`u_in = 0`) of the inner loop.
                (
                    to_f32(parent_state.u0_range[0]),
                    to_f32(parent_state.uv1_inner_u[0]),
                    map_v0(v1_in_range, children[k_count - 1].ring.v),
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
    s_out_ids
}
