//! Faces of the parted crown: ridge strips, shoulder rows and open end caps.

use glam::DVec3;
use kata_lib::curve::to_f32;

use super::crown::{Crown, MIN_SHOULDER_GAP, SHOULDER_ROWS, SHOULDER_STATIONS, Shoulder};
use super::seam::PartingLayout;
use crate::blend::hermite_dome_point;
use crate::builder::{CardBuilder, PolyCorner, map_v0};
use crate::canopy::bridge::{RowGroups, WallRow, WallSpan, bridge_wall};
use crate::canopy::{Shell, ShellRing, Strand};
use crate::report::Zone;
use crate::station::SampledStation;
use crate::uv::map_u;

const END_CAP_V_FRAC: f64 = 0.22;
const END_CAP_V_GAP_FRAC: f64 = 0.06;

/// Emits a zero-flip, zero-overlap monotone 2-pointer triangle strip between `top` (`v_top`) and `bot` (`v_bot > v_top`).
///
/// When `wrap_start` / `wrap_end` is set (shared wrapped corner between opposing parted banks), prevents emitting
/// interior diagonals `(bot[0], top[1])` or `(bot[end_b], top[end_a - 1])` that would collide across banks.
fn emit_monotone_strip(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    strand: &Strand,
    (top, top_u): (&WallRow<'_>, &[f64]),
    bot: &WallRow<'_>,
    is_outer: bool,
    [wrap_start, wrap_end]: [bool; 2],
) {
    let (bot_u, u1_range, smooth_group, first) = if is_outer {
        (&shell.outer_u, strand.uv.uv1_outer_u, shell.outer_group, 0)
    } else {
        (
            &shell.inner_u,
            strand.uv.uv1_inner_u,
            shell.inner_group,
            shell.right_edge,
        )
    };
    builder.set_zone(Zone::Crown, None);
    let corner = |row: &WallRow<'_>, u_s: &[f64], idx: usize| PolyCorner {
        point_id: row.points[idx],
        smooth_group,
        uv0: [map_u(strand.uv.u0_range, u_s[idx]), row.v0],
        uv1: [map_u(u1_range, u_s[idx]), row.v1],
        tangent_u: if is_outer { row.s } else { -row.s },
        tangent_v: -row.t,
        flow: [0.0, -1.0],
    };
    let mk_top = |idx: usize| corner(top, top_u, idx);
    let mk_bot = |idx: usize| corner(bot, bot_u, idx);
    let regions = &strand.root_regions;
    let strand_id = strand.id;

    let end_a = top.points.len() - 1;
    let end_b = bot.points.len() - 1;
    let mut a = 0_usize;
    let mut b = 0_usize;
    while a < end_a || b < end_b {
        let next_a = top_u.get(a + 1).copied().unwrap_or(f64::INFINITY);
        let next_b = bot_u.get(b + 1).copied().unwrap_or(f64::INFINITY);
        let take_b = if b == end_b {
            false
        } else if wrap_start && a == 0 && b == 0 {
            true
        } else if wrap_end && b + 1 == end_b && a < end_a {
            false
        } else {
            a == end_a || next_b <= next_a
        };
        builder.set_column(first + b.min(end_b - 1));
        if take_b {
            builder.push_tri([mk_top(a), mk_bot(b), mk_bot(b + 1)], regions, is_outer, strand_id);
            b += 1;
        } else {
            builder.push_tri([mk_top(a), mk_bot(b), mk_top(a + 1)], regions, is_outer, strand_id);
            a += 1;
        }
    }
}

/// The ridge points one strand owns, per wall in that wall's walking direction with their strip coordinates.
struct RidgeSpan {
    outer: Vec<u64>,
    outer_u: Vec<f64>,
    inner: Vec<u64>,
    inner_u: Vec<f64>,
    /// Seam parameter at the strand's left and right side.
    tau: [f64; 2],
}

fn ridge_span(crown: &Crown, parting: &PartingLayout, i: usize) -> RidgeSpan {
    let inner_points = |lo: usize, hi: usize| crown.inner.get(lo..=hi).unwrap_or_default().to_vec();
    if i < parting.n_right {
        let (lo, hi) = (crown.right_bounds[i], crown.right_bounds[i + 1]);
        let (t_lo, t_hi) = (crown.tau[lo], crown.tau[hi]);
        let span = (t_hi - t_lo).max(1e-9);
        let outer_u: Vec<f64> = (lo..=hi)
            .map(|p| ((crown.tau[p] - t_lo) / span).clamp(0.0, 1.0))
            .collect();
        let mut inner = inner_points(lo, hi);
        inner.reverse();
        return RidgeSpan {
            outer: crown.outer[lo..=hi].to_vec(),
            inner_u: outer_u.iter().rev().map(|&u| 1.0 - u).collect(),
            outer_u,
            inner,
            tau: [t_lo, t_hi],
        };
    }
    let li = i - parting.n_right;
    let (lo, hi) = (crown.left_bounds[li + 1], crown.left_bounds[li]);
    let (t_lo, t_hi) = (crown.tau[lo], crown.tau[hi]);
    let span = (t_hi - t_lo).max(1e-9);
    RidgeSpan {
        outer: crown.outer[lo..=hi].iter().copied().rev().collect(),
        outer_u: (lo..=hi)
            .rev()
            .map(|p| ((t_hi - crown.tau[p]) / span).clamp(0.0, 1.0))
            .collect(),
        inner: inner_points(lo, hi),
        inner_u: (lo..=hi)
            .map(|p| ((crown.tau[p] - t_lo) / span).clamp(0.0, 1.0))
            .collect(),
        tau: [t_hi, t_lo],
    }
}

/// Shoulder rows `[valley fillet, crown shoulder]` of one strand on the outer and inner wall.
struct ShoulderRows {
    outer: [Vec<u64>; 2],
    inner: [Vec<u64>; 2],
}

fn shoulder_rows(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    crown: &Crown,
    [left, right]: [Shoulder; 2],
    tau: [f64; 2],
    ring: &ShellRing,
    st: &SampledStation,
) -> ShoulderRows {
    let r_idx = shell.right_edge;
    let mut outer = left.outer.map(|pid| vec![pid]);
    for (j, &u_bot) in shell.outer_u.iter().enumerate().take(r_idx).skip(1) {
        let seam = crown.sample((tau[1] - tau[0]).mul_add(u_bot, tau[0]));
        let p_ro = builder.point(ring.outer[j]);
        for ((row, t_ring), station) in outer.iter_mut().zip(SHOULDER_ROWS).zip(SHOULDER_STATIONS) {
            builder.begin_ring(station);
            let pos = hermite_dome_point(seam.outer, seam.normal, p_ro, st.r, t_ring);
            row.push(builder.alloc_point(pos, 0.0, &st.morphs));
        }
    }
    let mut inner = [Vec::new(), Vec::new()];
    if shell.ctx.section.closed {
        inner = right.inner.map(|pid| vec![pid]);
        for (j, &u_bot) in shell.inner_u.iter().enumerate().take(shell.inner_edges).skip(1) {
            let u_o_equiv = 1.0 - u_bot;
            let seam = crown.sample((tau[1] - tau[0]).mul_add(u_o_equiv, tau[0]));
            let p_ri = builder.point(ring.inner[j]);
            let p_ro_ref = builder.point(ring.outer[r_idx / 2]);
            let n_mid = (seam.normal + st.r).try_normalize().unwrap_or(st.r);
            let min_gap = MIN_SHOULDER_GAP * seam.hth;
            for ((row, t_ring), station) in inner.iter_mut().zip(SHOULDER_ROWS).zip(SHOULDER_STATIONS) {
                builder.begin_ring(station);
                let mut pos = hermite_dome_point(seam.inner, seam.normal, p_ri, st.r, t_ring);
                let ref_o = hermite_dome_point(seam.outer, seam.normal, p_ro_ref, st.r, t_ring);
                let gap = (ref_o - pos).dot(n_mid);
                if gap < min_gap {
                    pos -= n_mid * (min_gap - gap);
                }
                row.push(builder.alloc_point(pos, 0.0, &st.morphs));
            }
        }
        for (row, pid) in inner.iter_mut().zip(left.inner) {
            row.push(pid);
        }
    }
    for (row, pid) in outer.iter_mut().zip(right.outer) {
        row.push(pid);
    }
    ShoulderRows { outer, inner }
}

/// Emits both walls of one strand's crown from the ridge down to its first ring.
#[allow(clippy::too_many_arguments)]
pub fn emit_strand_crown(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    crown: &Crown,
    parting: &PartingLayout,
    i: usize,
    ring: &ShellRing,
    st: &SampledStation,
    wrap: bool,
    open_end_caps: bool,
) {
    let strand = &shell.strands[i];
    let uv = &strand.uv;
    let (n_r, n_strands) = (parting.n_right, shell.strands.len());
    builder.set_active_int_attrs(strand.ints.clone());
    let ridge = ridge_span(crown, parting, i);
    builder.set_active_root_uv(st.root_uv);
    let shoulders = shoulder_rows(shell, builder, crown, crown.shoulders[i], ridge.tau, ring, st);

    let row_v = |top: f64, bottom: f64| {
        let at = |share: f64| to_f32((bottom - top).mul_add(share, top));
        [to_f32(top), at(0.30), at(0.68)]
    };
    let [v0_top, v0_m0, v0_m1] = row_v(uv.v0_crown_top, uv.v0_body_range[0]);
    let v0_bot = map_v0(uv.v0_body_range, 0.0);
    let bank_start = i == 0 || i == n_r;
    let bank_end = i == n_r - 1 || i == n_strands - 1;
    // Reserve top sub-strip of `uv1_root_cap_v` on strands `0` and `n_r - 1` when open end-caps are emitted.
    let inner_v1_lo = if open_end_caps && (i == 0 || i == n_r - 1) {
        cap_height(strand).mul_add(END_CAP_V_FRAC + END_CAP_V_GAP_FRAC, uv.uv1_root_cap_v[0])
    } else {
        uv.uv1_root_cap_v[0]
    };
    // The inner strip reverses left/right relative to outer, swapping wrapped start/end ends.
    let walls = [
        (
            true,
            (&ridge.outer, &ridge.outer_u),
            [&shoulders.outer[0], &shoulders.outer[1], &ring.outer],
            row_v(uv.uv1_outer_crown_top, uv.uv1_outer_body_v[0]),
            map_v0(uv.uv1_outer_body_v, 0.0),
            [wrap && bank_start, wrap && bank_end],
        ),
        (
            false,
            (&ridge.inner, &ridge.inner_u),
            [&shoulders.inner[0], &shoulders.inner[1], &ring.inner],
            row_v(inner_v1_lo, uv.uv1_root_cap_v[1]),
            to_f32(uv.uv1_root_cap_v[1]),
            [wrap && bank_end, wrap && bank_start],
        ),
    ];
    for (is_outer, (top, top_u), rows, [v1_top, v1_m0, v1_m1], v1_bot, wrap_ends) in walls {
        if !is_outer && !shell.ctx.section.closed {
            break;
        }
        let row = |points, v0, v1| WallRow {
            points,
            groups: RowGroups::Shared(if is_outer { shell.outer_group } else { shell.inner_group }),
            v0,
            v1,
            s: ring.s,
            t: ring.t,
        };
        let valley = row(rows[0], v0_m0, v1_m0);
        let shoulder = row(rows[1], v0_m1, v1_m1);
        let base = row(rows[2], v0_bot, v1_bot);
        let ridge_row = (&row(top, v0_top, v1_top), top_u.as_slice());
        emit_monotone_strip(shell, builder, strand, ridge_row, &valley, is_outer, wrap_ends);
        let span = WallSpan {
            strand,
            regions: &strand.root_regions,
            is_outer,
            zone: Zone::Crown,
            events: [None; 2],
        };
        bridge_wall(shell, builder, &span, &valley, &shoulder);
        bridge_wall(shell, builder, &span, &shoulder, &base);
    }
}

fn cap_height(strand: &Strand) -> f64 {
    (strand.uv.uv1_root_cap_v[1] - strand.uv.uv1_root_cap_v[0]).max(0.0)
}

/// Closes the free front and back edges of an open parted crown with one quad each.
pub fn emit_open_end_caps(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    crown: &Crown,
    parting: &PartingLayout,
    stations_0: &[SampledStation],
) {
    let (n_r, last) = (parting.n_right, crown.tau.len() - 1);
    let group = builder.alloc_group();
    builder.set_zone(Zone::RootCap, None);
    builder.set_column(0);
    let (front, back) = (&shell.strands[0], &shell.strands[n_r - 1]);
    let (u1_front, u1_back) = if n_r == 1 {
        let [u_lo, u_hi] = front.uv.uv1_inner_u;
        let mid = f64::midpoint(u_lo, u_hi);
        let gap = (u_hi - u_lo) * 0.04;
        ([u_lo, mid - gap], [mid + gap, u_hi])
    } else {
        (front.uv.uv1_inner_u, back.uv.uv1_inner_u)
    };
    // Valley fillet point where each bank's free edge leaves the ridge.
    let free = |i: usize, side: usize| crown.shoulders[i][side].outer[0];
    let (st_f, st_b) = (&stations_0[0], &stations_0[n_r - 1]);
    // tau = 0: cancels cycle ridge_out -> right shoulder -> ridge_in -> left shoulder.
    emit_end_quad(
        builder,
        front,
        group,
        [
            crown.outer[0],
            free(shell.strands.len() - 1, 1),
            crown.inner[0],
            free(0, 0),
        ],
        u1_front,
        [st_f.t, st_f.r],
    );
    // tau = 1: the same cycle the other way round.
    emit_end_quad(
        builder,
        back,
        group,
        [crown.outer[last], free(n_r - 1, 1), crown.inner[last], free(n_r, 0)],
        u1_back,
        [-st_b.t, st_b.r],
    );
}

fn emit_end_quad(
    builder: &mut CardBuilder,
    strand: &Strand,
    smooth_group: u32,
    pids: [u64; 4],
    u1_range: [f64; 2],
    fallback: [DVec3; 2],
) {
    let uv = &strand.uv;
    builder.set_active_int_attrs(strand.ints.clone());
    // Quad [c0, c1, c2, c3] mapped to [(u_lo, v_lo), (u_lo, v_hi), (u_hi, v_hi), (u_hi, v_lo)] -> det < 0.
    // OpenGL/glTF TBN: T = +dP/du (c0 -> c3), B = -dP/dv (c1 -> c0).
    let tangent_u = (builder.point(pids[3]) - builder.point(pids[0]))
        .try_normalize()
        .unwrap_or(fallback[0]);
    let tangent_v = (builder.point(pids[0]) - builder.point(pids[1]))
        .try_normalize()
        .unwrap_or(fallback[1]);
    let u0 = uv.u0_range.map(to_f32);
    let v0 = [to_f32(uv.v0_crown_top), map_v0(uv.v0_body_range, 0.0)];
    let u1 = u1_range.map(to_f32);
    let v1 = [
        to_f32(uv.uv1_root_cap_v[0]),
        to_f32(cap_height(strand).mul_add(END_CAP_V_FRAC, uv.uv1_root_cap_v[0])),
    ];
    let corner = |index: usize, u: usize, v: usize| PolyCorner {
        point_id: pids[index],
        smooth_group,
        uv0: [u0[u], v0[v]],
        uv1: [u1[u], v1[v]],
        tangent_u,
        tangent_v,
        flow: [0.0, -1.0],
    };
    builder.push_quad(
        [corner(0, 0, 0), corner(1, 0, 1), corner(2, 1, 1), corner(3, 1, 0)],
        &strand.root_regions,
        false,
        strand.id,
    );
}
