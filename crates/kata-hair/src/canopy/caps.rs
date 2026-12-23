//! Root closures of a shell without a parting line.

use glam::DVec3;
use kata_lib::curve::to_f32;

use super::bridge::{RowGroups, WallRow, strip_u};
use super::{Shell, ShellRing, Strand};
use crate::builder::{CardBuilder, PolyCorner, map_v0};
use crate::report::Zone;
use crate::station::{SampledStation, avg_morphs, avg_root_uv};
use crate::uv::bands::CROWN_CAP_V_FRAC;
use crate::uv::map_u;

/// Emits the watertight root cap at `u = 0` for an open-fan canopy (`wrap = false`, `section.closed`).
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn cap_open_canopy_roots(shell: &Shell<'_>, builder: &mut CardBuilder, rings_0: &[ShellRing]) {
    let section = &shell.ctx.section;
    let n_strands = rings_0.len();
    let m = section.vertices.len();
    let (r_idx, inner_edges) = (shell.right_edge, shell.inner_edges);
    let cap_group = builder.alloc_group();
    builder.set_zone(Zone::RootCap, None);
    builder.set_column(0);

    let u_o = &shell.outer_u;
    let u_i: Vec<f64> = (0..=inner_edges)
        .map(|k| {
            let sec_j = (r_idx + inner_edges - k) % m;
            section.vertices[sec_j].u_s
        })
        .collect();

    for (si, (strand, ring)) in shell.strands.iter().zip(rings_0).enumerate() {
        builder.set_active_int_attrs(strand.ints.clone());
        let uv = &strand.uv;
        let regions = &strand.root_regions;
        let strand_id = strand.id;

        let dv0 = (uv.v0_body_range[1] - uv.v0_body_range[0]).max(0.0);
        let v0_cap = [uv.v0_body_range[0], dv0.mul_add(CROWN_CAP_V_FRAC, uv.v0_body_range[0])];
        let cap_tu = -ring.s;
        let cap_tv = ring.t.cross(ring.s);

        let outer_pts = &ring.outer;
        let inner_lr: Vec<u64> = ring.inner.iter().copied().rev().collect();

        // Top-left V-down: `is_top_row = true` sits at smaller V (`v_cap[0]`), `false` at larger V (`v_cap[1]`).
        let mk_c = |pid: u64, u_s_val: f64, is_top_row: bool| -> PolyCorner {
            let u_cap = 1.0 - u_s_val;
            let v0 = to_f32(if is_top_row { v0_cap[0] } else { v0_cap[1] });
            let v1 = to_f32(if is_top_row {
                uv.uv1_root_cap_v[0]
            } else {
                uv.uv1_root_cap_v[1]
            });
            PolyCorner {
                point_id: pid,
                smooth_group: cap_group,
                uv0: [map_u(uv.u0_range, u_cap), v0],
                uv1: [map_u(uv.uv1_inner_u, u_cap), v1],
                tangent_u: cap_tu,
                tangent_v: cap_tv,
                flow: [0.0, -1.0],
            }
        };

        let left_pinched = si == 0;
        let right_pinched = si + 1 == n_strands;
        let (mut a, mut b) = if left_pinched {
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
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn cap_wrapped_crown_dome(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    rings_0: &[ShellRing],
    stations_0: &[SampledStation],
) {
    let n_strands = rings_0.len();
    let (r_idx, inner_edges) = (shell.right_edge, shell.inner_edges);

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
    let mean_root_uv = [to_f32(uv_sum[0] * inv_n), to_f32(uv_sum[1] * inv_n)];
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
    builder.set_active_root_uv(mean_root_uv);
    builder.set_zone(Zone::Crown, None);
    builder.begin_ring(0);
    let p_crown_out = builder.alloc_point(crown_out_pos, 0.0, &avg_morph);
    let p_crown_in = builder.alloc_point(crown_in_pos, 0.0, &avg_morph);

    // Insert a smooth concentric mid-ring halfway from the crown apex to `rings_0` with parabolic dome lift
    // (0.75 * dome_lift = 0.5 * dome_lift + 0.25 * dome_lift) so the zenith cap is a smooth hemisphere rather than a cone.
    builder.begin_ring(1);
    let mut mid_seam_out = Vec::with_capacity(n_strands);
    let mut mid_seam_in = Vec::with_capacity(n_strands);
    for si in 0..n_strands {
        let st = &stations_0[si];
        let p0_o = builder.point(rings_0[si].outer[0]);
        let p0_i = builder.point(rings_0[si].inner[inner_edges]);
        let pm_o = crown_out_pos.lerp(p0_o, 0.5) + r_avg * (0.25 * dome_lift);
        let pm_i = crown_in_pos.lerp(p0_i, 0.5);
        builder.set_active_root_uv(avg_root_uv(mean_root_uv, st.root_uv));
        let m_mid = avg_morphs(&avg_morph, &st.morphs);
        mid_seam_out.push(builder.alloc_point(pm_o, 0.0, &m_mid));
        mid_seam_in.push(builder.alloc_point(pm_i, 0.0, &m_mid));
    }

    for si in 0..n_strands {
        let strand = &shell.strands[si];
        builder.set_active_int_attrs(strand.ints.clone());
        let uv = &strand.uv;
        let ring = &rings_0[si];
        let st = &stations_0[si];
        let v0_top = to_f32(uv.v0_crown_top);
        let v0_bot = map_v0(uv.v0_body_range, 0.0);
        let v0_mid = f32::midpoint(v0_top, v0_bot);
        let v1_o_top = to_f32(uv.uv1_outer_crown_top);
        let v1_o_bot = map_v0(uv.uv1_outer_body_v, 0.0);
        let v1_o_mid = f32::midpoint(v1_o_top, v1_o_bot);
        let v1_i_top = to_f32(uv.uv1_root_cap_v[0]);
        let v1_i_bot = to_f32(uv.uv1_root_cap_v[1]);
        let v1_i_mid = f32::midpoint(v1_i_top, v1_i_bot);

        builder.set_active_root_uv(avg_root_uv(mean_root_uv, st.root_uv));
        let m_mid = avg_morphs(&avg_morph, &st.morphs);
        let nxt = (si + 1) % n_strands;

        let mut mid_out = Vec::with_capacity(r_idx + 1);
        mid_out.push(mid_seam_out[si]);
        for &pid in ring.outer.iter().take(r_idx).skip(1) {
            let p_j = builder.point(pid);
            let pm = crown_out_pos.lerp(p_j, 0.5) + r_avg * (0.25 * dome_lift);
            mid_out.push(builder.alloc_point(pm, 0.0, &m_mid));
        }
        mid_out.push(mid_seam_out[nxt]);

        let mut mid_in = Vec::with_capacity(inner_edges + 1);
        mid_in.push(mid_seam_in[nxt]);
        for &pid in ring.inner.iter().take(inner_edges).skip(1) {
            let p_j = builder.point(pid);
            let pm = crown_in_pos.lerp(p_j, 0.5);
            mid_in.push(builder.alloc_point(pm, 0.0, &m_mid));
        }
        mid_in.push(mid_seam_in[si]);

        let row = |points, v0, v1, group| WallRow {
            points,
            groups: RowGroups::Shared(group),
            v0,
            v1,
            s: ring.s,
            t: ring.t,
        };
        emit_dome_wall(
            shell,
            builder,
            strand,
            p_crown_out,
            &[
                row(&mid_out, v0_mid, v1_o_mid, shell.outer_group),
                row(&ring.outer, v0_bot, v1_o_bot, shell.outer_group),
            ],
            [v0_top, v1_o_top],
            true,
        );
        emit_dome_wall(
            shell,
            builder,
            strand,
            p_crown_in,
            &[
                row(&mid_in, v0_mid, v1_i_mid, shell.inner_group),
                row(&ring.inner, v0_bot, v1_i_bot, shell.inner_group),
            ],
            [v0_top, v1_i_top],
            false,
        );
    }
}

/// One strand's wedge of the dome: a triangle at the apex and a quad below it for every wall strip.
fn emit_dome_wall(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    strand: &Strand,
    apex: u64,
    rows: &[WallRow<'_>; 2],
    [apex_v0, apex_v1]: [f32; 2],
    is_outer: bool,
) {
    let uv = &strand.uv;
    let (u_s, u1_range, first) = if is_outer {
        (&shell.outer_u, uv.uv1_outer_u, 0)
    } else {
        (&shell.inner_u, uv.uv1_inner_u, shell.right_edge)
    };
    let u_mid = |range: [f64; 2]| to_f32(f64::midpoint(range[0], range[1]));
    for j in 0..(u_s.len() - 1) {
        builder.set_column(first + j);
        let u0 = strip_u(uv.u0_range, u_s, j);
        let u1 = strip_u(u1_range, u_s, j);
        let edge = rows[0].edge(j);
        let corner = |point_id: u64, uv0: [f32; 2], uv1: [f32; 2]| PolyCorner {
            point_id,
            smooth_group: edge.smooth_group,
            uv0,
            uv1,
            tangent_u: if is_outer { edge.s } else { -edge.s },
            tangent_v: -edge.t,
            flow: [0.0, -1.0],
        };
        builder.push_tri(
            [
                corner(apex, [u_mid(uv.u0_range), apex_v0], [u_mid(u1_range), apex_v1]),
                corner(edge.points[0], [u0[0], edge.v0], [u1[0], edge.v1]),
                corner(edge.points[1], [u0[1], edge.v0], [u1[1], edge.v1]),
            ],
            &strand.root_regions,
            is_outer,
            strand.id,
        );
        builder.push_strip_quad(
            &edge,
            &rows[1].edge(j),
            u0,
            u1,
            &strand.root_regions,
            is_outer,
            strand.id,
        );
    }
}
