//! Curve parameters at which the shell emits its rings, and when its seams open.

use crate::sheet::opening::SeamSchedule;
use crate::station::sample_segment;
use crate::sweep::SweepContext;

/// `split_u` levels closer than this open together.
const LEVEL_TOLERANCE: f64 = 1e-3;
/// Largest share of the guide below a seam that its release may take.
const MAX_RELEASE_SHARE: f64 = 0.9;
/// Largest share it may take to end on another ring. More than [`MAX_RELEASE_SHARE`], so that a ring out of reach
/// never lies almost at the release's own end.
const MAX_SNAP_SHARE: f64 = 0.95;

/// Snaps every seam to the first of the levels it nearly shares.
fn snap_levels(seam_split_u: &[f64]) -> Vec<f64> {
    let mut sorted = seam_split_u.to_vec();
    sorted.sort_by(f64::total_cmp);
    let mut levels: Vec<f64> = Vec::new();
    for u in sorted {
        if levels.last().is_none_or(|&level| u - level > LEVEL_TOLERANCE) {
            levels.push(u);
        }
    }
    let level_of = |u: f64| levels.iter().rev().copied().find(|&level| level <= u).unwrap_or(u);
    seam_split_u.iter().map(|&u| level_of(u)).collect()
}

/// Opening of the seam between two root segments: as long as their centers are apart, times `release_aspect`. Also
/// returns the latest parameter it may be moved to, which lies before both segments end.
///
/// Centers that coincide give no distance; the rims still have to part by half a strand's width.
fn seam_schedule(ctx: &SweepContext<'_>, segments: [usize; 2], u_start: f64, flute: Vec<f64>) -> (SeamSchedule, f64) {
    let [left, right] = segments.map(|segment| sample_segment(ctx, segment, u_start));
    let mut distance = left.pos.distance(right.pos);
    if distance == 0.0 {
        distance = f64::midpoint(left.hw, right.hw);
    }
    let u_limit = segments
        .map(|segment| ctx.segment_end_u(segment))
        .into_iter()
        .fold(f64::INFINITY, f64::min);
    let [m_left, m_right] = segments.map(|segment| ctx.metres_per_u(segment));
    let schedule = SeamSchedule::new(
        u_start,
        ctx.spec.release_aspect * distance,
        f64::midpoint(m_left, m_right),
        MAX_RELEASE_SHARE * (u_limit - u_start),
        flute,
    );
    (schedule, MAX_SNAP_SHARE.mul_add(u_limit - u_start, u_start))
}

/// The ring parameters of the shell in increasing order, with the schedule of every seam.
///
/// `seams` lists the two root segments, the authored `split_u` and the flute profile of each one. A release that
/// ends almost on another ring ends exactly there, so that no row of slivers appears, unless its guides end first.
pub fn plan_shell(
    ctx: &SweepContext<'_>,
    root_segs: &[usize],
    seams: Vec<([usize; 2], f64, Vec<f64>)>,
) -> (Vec<f64>, Vec<SeamSchedule>) {
    let rings = ctx.spec.release_rings;
    let levels = snap_levels(&seams.iter().map(|&(_, split_u, _)| split_u).collect::<Vec<f64>>());
    let (mut schedules, u_max): (Vec<SeamSchedule>, Vec<f64>) = seams
        .into_iter()
        .zip(&levels)
        .map(|((segments, _, flute), &level)| seam_schedule(ctx, segments, level, flute))
        .unzip();
    if schedules.is_empty() {
        // Two unwelded strands: a second ring gives the crown the direction of the locks.
        let first_vertex = root_segs.iter().map(|&s| ctx.u_norm[ctx.segments[s].vertices[1]]);
        return (vec![0.0, 0.5 * first_vertex.fold(f64::INFINITY, f64::min)], schedules);
    }

    let min_gap = schedules
        .iter()
        .map(|s| s.min_ring_gap(rings))
        .fold(f64::INFINITY, f64::min);
    let mut grid = vec![0.0];
    grid.extend(&levels);
    let mut by_end: Vec<usize> = (0..schedules.len()).collect();
    by_end.sort_by(|&a, &b| schedules[b].u_end.total_cmp(&schedules[a].u_end));
    for i in by_end {
        let end = schedules[i].u_end;
        let nearest = grid
            .iter()
            .copied()
            .filter(|&u| u > schedules[i].u_start && u <= u_max[i])
            .min_by(|a, b| (a - end).abs().total_cmp(&(b - end).abs()));
        match nearest.filter(|&u| (u - end).abs() < min_gap) {
            Some(u) => schedules[i].u_end = u,
            None => grid.push(end),
        }
    }
    let last = grid.iter().copied().fold(0.0, f64::max);
    let steps: Vec<f64> = schedules.iter().flat_map(|s| s.stations(rings)).collect();
    let vertices = root_segs
        .iter()
        .flat_map(|&s| &ctx.segments[s].vertices)
        .map(|&v| ctx.u_norm[v]);
    for u in steps.into_iter().chain(vertices) {
        if u < last && grid.iter().all(|&ring| (ring - u).abs() >= min_gap) {
            grid.push(u);
        }
    }
    grid.sort_by(f64::total_cmp);
    grid.dedup();
    (grid, schedules)
}
