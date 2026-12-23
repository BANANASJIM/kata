//! Faces between consecutive shell rings and the crotch where a seam opens.

use glam::DVec3;
use kata_lib::curve::to_f32;

use super::rings::Station;
use super::{Shell, Strand};
use crate::builder::{CardBuilder, PolyCorner, StripEdge, map_v0};
use crate::diag::Event;
use crate::report::{Extreme, SeamRecord, Zone};
use crate::station::{edge_regions, segment_edge_at_u};
use crate::uv::map_u;

/// Smooth groups along one wall row.
#[derive(Clone, Copy)]
pub enum RowGroups<'a> {
    Shared(u32),
    PerStrip(&'a [u32]),
}

/// One ring's worth of wall points with the V coordinates, frame and smooth groups they share.
#[derive(Clone, Copy)]
pub struct WallRow<'a> {
    pub points: &'a [u64],
    pub groups: RowGroups<'a>,
    pub v0: f32,
    pub v1: f32,
    pub s: DVec3,
    pub t: DVec3,
}

impl WallRow<'_> {
    pub const fn edge(&self, j: usize) -> StripEdge {
        StripEdge {
            points: [self.points[j], self.points[j + 1]],
            smooth_group: match self.groups {
                RowGroups::Shared(group) => group,
                RowGroups::PerStrip(groups) => groups[j],
            },
            v0: self.v0,
            v1: self.v1,
            s: self.s,
            t: self.t,
        }
    }
}

/// Horizontal UV coordinates of the two sides of wall strip `j`.
pub fn strip_u(range: [f64; 2], u_s: &[f64], j: usize) -> [f32; 2] {
    [map_u(range, u_s[j]), map_u(range, u_s[j + 1])]
}

/// The wall strips of one strand between two rows.
pub struct WallSpan<'a> {
    pub strand: &'a Strand,
    pub regions: &'a [usize],
    pub is_outer: bool,
    pub zone: Zone,
    /// The seam that opens beside the left and right half of the strand.
    pub events: [Option<Event>; 2],
}

/// Emits every strip quad of the outer or inner wall between two rows of one strand.
pub fn bridge_wall(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    span: &WallSpan<'_>,
    top: &WallRow<'_>,
    bottom: &WallRow<'_>,
) {
    let strand = span.strand;
    let vertices = &shell.ctx.section.vertices;
    let (u_s, u1_range, first) = if span.is_outer {
        (&shell.outer_u, strand.uv.uv1_outer_u, 0)
    } else {
        (&shell.inner_u, strand.uv.uv1_inner_u, shell.right_edge)
    };
    for j in 0..(u_s.len() - 1) {
        let column = first + j;
        let x_sum = vertices[column].x + vertices[(column + 1) % vertices.len()].x;
        builder.set_zone(span.zone, span.events[usize::from(x_sum >= 0.0)]);
        builder.set_column(column);
        builder.push_strip_quad(
            &top.edge(j),
            &bottom.edge(j),
            strip_u(strand.uv.u0_range, u_s, j),
            strip_u(u1_range, u_s, j),
            span.regions,
            span.is_outer,
            strand.id,
        );
    }
}

/// Bridges each active strand between two stations.
pub fn bridge_strands(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    previous: &Station,
    current: &Station,
    handed_off: &[bool],
) {
    let u_mid = f64::midpoint(previous.u, current.u);
    for (i, strand) in shell.strands.iter().enumerate() {
        if handed_off[i] {
            continue;
        }
        let ra = previous.rings[i].as_ref().expect("prev ring");
        let rb = current.rings[i].as_ref().expect("cur ring");
        let uv = &strand.uv;
        let regions = edge_regions(shell.ctx, segment_edge_at_u(shell.ctx, strand.segment, u_mid));
        builder.set_active_int_attrs(strand.ints.clone());

        let detached = strand.welded_sides(&current.welded) == [false, false];
        let opening = strand.seams.map(|seam| {
            seam.filter(|&s| previous.welded[s] && !current.welded[s])
                .map(|s| Event::Seam(shell.seams[s].id))
        });
        let events = [opening[0].or(opening[1]), opening[1].or(opening[0])];
        let zone = if events[0].is_some() { Zone::Release } else { Zone::Body };
        let (outer_locks, inner_locks) = strand.lock_groups.split_at(shell.right_edge);
        for (is_outer, body_v1, shell_group, lock_groups) in [
            (true, uv.uv1_outer_body_v, shell.outer_group, outer_locks),
            (false, uv.uv1_inner_body_v, shell.inner_group, inner_locks),
        ] {
            let top = WallRow {
                points: if is_outer { &ra.outer } else { &ra.inner },
                groups: RowGroups::Shared(shell_group),
                v0: map_v0(uv.v0_body_range, previous.u),
                v1: map_v0(body_v1, previous.u),
                s: ra.s,
                t: ra.t,
            };
            let bottom = WallRow {
                points: if is_outer { &rb.outer } else { &rb.inner },
                groups: if detached {
                    RowGroups::PerStrip(lock_groups)
                } else {
                    RowGroups::Shared(shell_group)
                },
                v0: map_v0(uv.v0_body_range, current.u),
                v1: map_v0(body_v1, current.u),
                s: rb.s,
                t: rb.t,
            };
            let span = WallSpan {
                strand,
                regions: &regions,
                is_outer,
                zone,
                events,
            };
            bridge_wall(shell, builder, &span, &top, &bottom);
        }
    }
}

/// Emits manifold 2-triangle crotch saddles for every seam detaching between two stations and records each release.
#[allow(clippy::similar_names, clippy::too_many_lines)]
pub fn detach_seams(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    previous: &Station,
    current: &Station,
    records: &mut Vec<SeamRecord>,
) {
    let u_mid = f64::midpoint(previous.u, current.u);
    let r_idx = shell.right_edge;
    for (s, seam) in shell.seams.iter().enumerate() {
        if !previous.welded[s] || current.welded[s] {
            continue;
        }
        let l_prev = previous.rings[seam.left].as_ref().expect("left prev");
        let l_cur = current.rings[seam.left].as_ref().expect("left cur");
        let r_cur = current.rings[seam.right].as_ref().expect("right cur");
        let (left, right) = (&shell.strands[seam.left], &shell.strands[seam.right]);
        let (l_r_pid, r_0_pid) = (l_cur.outer[r_idx], r_cur.outer[0]);

        let uv = &left.uv;
        let regions = edge_regions(shell.ctx, segment_edge_at_u(shell.ctx, left.segment, u_mid));
        builder.set_active_int_attrs(left.ints.clone());
        let v0_top = map_v0(uv.v0_body_range, previous.u);
        let v0_bot = map_v0(uv.v0_body_range, current.u);
        let s_avg = (l_cur.s + r_cur.s).try_normalize().unwrap_or(l_cur.s);
        let t_avg = (l_cur.t + r_cur.t).try_normalize().unwrap_or(l_cur.t);
        let corner = |point_id: u64, smooth_group: u32, uv0: [f32; 2], uv1: [f32; 2], tangent_u: DVec3| PolyCorner {
            point_id,
            smooth_group,
            uv0,
            uv1,
            tangent_u,
            tangent_v: -t_avg,
            flow: [0.0, -1.0],
        };
        // Low, middle and high horizontal UV1 coordinate of a crotch band.
        let thirds = |range: [f64; 2]| [range[0], f64::midpoint(range[0], range[1]), range[1]].map(to_f32);

        builder.set_zone(Zone::Release, Some(Event::Seam(seam.id)));
        builder.set_column(r_idx);
        let travel = [seam.left, seam.right].map(|i| previous.samples[i].pos.distance(current.samples[i].pos));
        records.push(SeamRecord {
            seam: seam.id,
            strands: [left.id, right.id],
            split_u: previous.u,
            release_end_u: current.u,
            release_len_m: f64::midpoint(travel[0], travel[1]),
            release_clamped: false,
            rings_in_release: current.index - previous.index,
            gap_at_release_end_m: (builder.point(r_0_pid) - builder.point(l_r_pid)).dot(s_avg),
            max_fold_deg: Extreme::none(0.0),
            max_normal_step_m: Extreme::none(0.0),
            max_lateral_step_m: Extreme::none(0.0),
        });

        // Outer crotch triangle: [B_out, L_R, R_0] shares outer lock smooth groups for continuous shading.
        let [u1_lo, u1_mid, u1_hi] = thirds(uv.uv1_outer_u);
        let [v1_top, v1_bot] = uv.uv1_outer_crotch_v.map(to_f32);
        builder.push_tri(
            [
                corner(
                    l_prev.outer[r_idx],
                    shell.outer_group,
                    [map_u(uv.u0_range, 0.96), v0_top],
                    [u1_mid, v1_top],
                    s_avg,
                ),
                corner(
                    l_r_pid,
                    left.lock_groups[r_idx - 1],
                    [map_u(uv.u0_range, 0.92), v0_bot],
                    [u1_lo, v1_bot],
                    s_avg,
                ),
                corner(
                    r_0_pid,
                    right.lock_groups[0],
                    [to_f32(uv.u0_range[1]), v0_bot],
                    [u1_hi, v1_bot],
                    s_avg,
                ),
            ],
            &regions,
            true,
            left.id,
        );

        if shell.ctx.section.closed {
            // Inner crotch triangle: [B_in, R_0, L_R]
            let [u1_lo, u1_mid, u1_hi] = thirds(uv.uv1_inner_u);
            let [v1_top, v1_bot] = uv.uv1_inner_crotch_v.map(to_f32);
            builder.push_tri(
                [
                    corner(
                        l_prev.inner[0],
                        shell.inner_group,
                        [map_u(uv.u0_range, 0.04), v0_top],
                        [u1_mid, v1_top],
                        -s_avg,
                    ),
                    corner(
                        r_0_pid,
                        right.lock_groups[right.lock_groups.len() - 1],
                        [to_f32(uv.u0_range[0]), v0_bot],
                        [u1_lo, v1_bot],
                        -s_avg,
                    ),
                    corner(
                        l_r_pid,
                        left.lock_groups[r_idx],
                        [map_u(uv.u0_range, 0.08), v0_bot],
                        [u1_hi, v1_bot],
                        -s_avg,
                    ),
                ],
                &regions,
                false,
                left.id,
            );
        }
    }
}
