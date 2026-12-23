//! Points and faces of the parted crown: the ridge, two rows and the walls beside the notch of an open crown.

use kata_lib::curve::to_f32;

use super::crown::{CROWN_ROW_V, CrownSurface};
use crate::builder::CardBuilder;
use crate::canopy::Shell;
use crate::canopy::rings::Station;
use crate::report::Zone;
use crate::section::Wall;
use crate::sheet::cleft::{RimRow, side_wall};
use crate::sheet::ring::{Carry, LobeRing};
use crate::sheet::row::WallSpan;
use crate::station::SampledStation;

/// UV V share of each crown row between the ridge and the first ring.
const ROW_UV_V: [f64; 2] = [0.30, 0.68];

/// Emitted ridge points at even seam parameters, front to back.
struct Ridge {
    outer: Vec<u64>,
    /// Empty for open sections.
    inner: Vec<u64>,
}

/// Outer and inner point of both rows on the line between two strands.
type Edge = [[u64; 2]; 2];

fn emit_ridge(shell: &Shell<'_>, builder: &mut CardBuilder, surface: &CrownSurface<'_>) -> Ridge {
    builder.begin_ring(0);
    let spans = surface.parting.curve.ridge_spans;
    let mut ridge = Ridge {
        outer: Vec::new(),
        inner: Vec::new(),
    };
    for p in 0..=spans {
        let tau = ridge_tau(p, spans);
        let (point, carry) = (surface.ridge(tau), surface.parting.carry(tau));
        builder.set_active_root_uv(carry.root_uv);
        ridge.outer.push(builder.alloc_point(point.outer, 0.0, &carry.morphs));
        if shell.ctx.section.closed {
            ridge.inner.push(builder.alloc_point(point.inner, 0.0, &carry.morphs));
        }
    }
    ridge
}

#[allow(clippy::cast_precision_loss)]
pub fn ridge_tau(p: usize, spans: usize) -> f64 {
    p as f64 / spans as f64
}

/// Emits one wall point per row.
fn emit_column(
    builder: &mut CardBuilder,
    surface: &CrownSurface<'_>,
    (strand, u): (usize, f64),
    root: &Carry,
    wall: Wall,
) -> [u64; 2] {
    let column = surface.column(strand, u);
    let mut row = 0;
    CROWN_ROW_V.map(|v| {
        row += 1;
        builder.begin_ring(row);
        let carry = surface.carry(&column, root, v);
        builder.set_active_root_uv(carry.root_uv);
        builder.alloc_point(column.point(v, wall), 0.0, &carry.morphs)
    })
}

/// Emits the edges of every strand's part of the crown; welded neighbors share theirs.
fn emit_edges(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    surface: &CrownSurface<'_>,
    roots: &[Carry],
) -> Vec<[Edge; 2]> {
    let mut edge = |place: (usize, f64), root: &Carry| -> Edge {
        let outer = emit_column(builder, surface, place, root, Wall::Outer);
        if shell.ctx.section.closed {
            [outer, emit_column(builder, surface, place, root, Wall::Inner)]
        } else {
            [outer; 2]
        }
    };
    let shared: Vec<Edge> = shell
        .seams
        .iter()
        .map(|seam| edge((seam.left, 1.0), &roots[seam.left].lerp(&roots[seam.right], 0.5)))
        .collect();
    let mut edges = Vec::with_capacity(roots.len());
    for (i, strand) in shell.strands.iter().enumerate() {
        edges.push(
            [(0, 0.0), (1, 1.0)].map(|(side, u): (usize, f64)| {
                strand.seams[side].map_or_else(|| edge((i, u), &roots[i]), |s| shared[s])
            }),
        );
    }
    edges
}

/// The ridge points one strand's crown starts from, in the walking direction of the outer wall.
#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
fn ridge_span(surface: &CrownSurface<'_>, i: usize) -> (Vec<usize>, Vec<f64>) {
    let (parting, spans) = (surface.parting, surface.parting.curve.ridge_spans);
    let [low, high] = parting.bounds[i];
    let [first, last] = [low, high].map(|chi| (parting.tau_at(i, chi) * spans as f64).round() as usize);
    let points: Vec<usize> = if first <= last {
        (first..=last).collect()
    } else {
        (last..=first).rev().collect()
    };
    if points.len() == 1 {
        return (points, vec![0.5]);
    }
    let u_s = points
        .iter()
        .map(|&p| ((parting.chi_at(i, ridge_tau(p, spans)) - low) / (high - low)).clamp(0.0, 1.0))
        .collect();
    (points, u_s)
}

/// Emits the crown between the seam and the first ring of the shell.
pub fn emit_crown(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    surface: &CrownSurface<'_>,
    first: &Station,
    wrap: bool,
) {
    let ridge = emit_ridge(shell, builder, surface);
    let roots: Vec<Carry> = first.samples.iter().map(SampledStation::carry).collect();
    let edges = emit_edges(shell, builder, surface, &roots);
    let n_right = surface.parting.n_right;
    for (i, ring) in first.rings.iter().enumerate() {
        let ring = ring.as_ref().expect("first ring of a strand");
        let bank_ends = [i == 0 || i == n_right, i + 1 == n_right || i + 1 == shell.strands.len()];
        let pinned = bank_ends.map(|end| end && wrap);
        emit_strand(shell, builder, surface, (i, ring, &roots[i]), &ridge, &edges[i], pinned);
    }
}

/// Both walls of one strand's crown, and a side wall on each edge without a neighbor.
fn emit_strand(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    surface: &CrownSurface<'_>,
    (i, ring, root): (usize, &LobeRing, &Carry),
    ridge: &Ridge,
    edges: &[Edge; 2],
    pinned: [bool; 2],
) {
    let strand = &shell.strands[i];
    let uv = &strand.uv;
    builder.set_active_int_attrs(strand.ints.clone());
    let (ridge_points, ridge_u) = ridge_span(surface, i);
    let v0 = crown_v([uv.v0_crown_top, uv.v0_body_range[0]]);
    for &wall in shell.ctx.section.walls() {
        let wall_u = &shell.ctx.wall_u[wall as usize];
        let columns = &wall_u[1..wall_u.len() - 1];
        let (ends, ridge_ids, base, v1, pinned) = match wall {
            Wall::Outer => (
                [edges[0][0], edges[1][0]],
                &ridge.outer,
                &ring.outer,
                [uv.uv1_outer_crown_top, uv.uv1_outer_body_v[0]],
                pinned,
            ),
            // The inner wall runs from the right rim to the left one.
            Wall::Inner => (
                [edges[1][1], edges[0][1]],
                &ridge.inner,
                &ring.inner,
                uv.uv1_root_cap_v,
                [pinned[1], pinned[0]],
            ),
        };
        let mut rows = ends[0].map(|id| vec![id]);
        for &u in columns {
            let u = if wall == Wall::Outer { u } else { 1.0 - u };
            let ids = emit_column(builder, surface, (i, u), root, wall);
            rows[0].push(ids[0]);
            rows[1].push(ids[1]);
        }
        rows[0].push(ends[1][0]);
        rows[1].push(ends[1][1]);
        let mut top: Vec<u64> = ridge_points.iter().map(|&p| ridge_ids[p]).collect();
        let mut top_u = ridge_u.clone();
        if wall == Wall::Inner {
            top.reverse();
            top_u = top_u.iter().rev().map(|&u| 1.0 - u).collect();
        }

        let v1 = crown_v(v1);
        let row = |points, u_s, k: usize| shell.crown_row(strand, wall, ring, points, u_s, [v0[k], v1[k]]);
        let span = shell.crown_span(strand, wall);
        let [valley, shoulder] = [row(&rows[0], wall_u, 1), row(&rows[1], wall_u, 2)];
        span.zip(builder, &row(&top, &top_u, 0), &valley, pinned);
        span.bridge(builder, &valley, &shoulder);
        span.bridge(builder, &shoulder, &row(base, wall_u, 3));
    }

    let ends = [ridge_points[0], ridge_points[ridge_points.len() - 1]];
    for side in 0..2 {
        let (None, Some(slot)) = (strand.seams[side], &strand.clefts[side]) else {
            continue;
        };
        let [outer, inner] = edges[side];
        let rims = [
            [ridge.outer[ends[side]], ridge.inner[ends[side]]],
            [outer[0], inner[0]],
            [outer[1], inner[1]],
            ring.rim(side),
        ];
        let heights = [0.0, CROWN_ROW_V[0], CROWN_ROW_V[1], 1.0];
        let rows: Vec<RimRow> = (0..rims.len())
            .map(|k| RimRow {
                rim: rims[k],
                width: ring.width(builder),
                u0_range: uv.u0_range,
                v0: v0[k],
                at: heights[k],
                s: ring.s,
                t: ring.t,
            })
            .collect();
        let span = WallSpan {
            zone: Zone::RootCap,
            ..shell.crown_span(strand, Wall::Inner)
        };
        for pair in rows.windows(2) {
            side_wall(builder, &span, [&pair[0], &pair[1]], side, slot);
        }
    }
}

/// UV V of the ridge, both rows and the first ring.
fn crown_v([top, bottom]: [f64; 2]) -> [f32; 4] {
    [0.0, ROW_UV_V[0], ROW_UV_V[1], 1.0].map(|share| to_f32((bottom - top).mul_add(share, top)))
}
