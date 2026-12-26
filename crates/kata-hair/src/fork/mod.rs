//! Forks: the trunk's last ring is cut into one slice per child, and the slices part into the children's sections.

mod slots;

use glam::DVec3;
use kata_lib::curve::rmf::RmfFrame;

use self::slots::{ChildSlot, child_slots};
use crate::builder::{CardBuilder, map_v0};
use crate::diag::Event;
use crate::report::{Extreme, ForkRecord, Zone};
use crate::section::{SectionProfile, Wall};
use crate::sheet::opening::SeamSchedule;
use crate::sheet::ring::{LobeEnd, LobeRing, RimState, WeldedShape, bridge_lobe, lobe_points, lobe_ring};
use crate::sheet::row::{RowGroups, WallRow, WallSpan};
use crate::station::{SampledStation, edge_regions, rotated_frame, sample_segment, segment_edge_at_u, station_dims};
use crate::sweep::{BranchState, SweepContext, SweepRing};
use crate::uv::bands::{CleftBand, CleftSlot};

/// Largest share of the shortest child that the release may take.
const MAX_RELEASE_SHARE: f64 = 0.8;

/// The trunk where it ends in a fork.
pub struct Trunk<'a> {
    pub segment: usize,
    pub state: &'a BranchState,
    /// Last ring above the junction.
    pub ring: &'a SweepRing,
    /// Frame at the junction.
    pub frame: RmfFrame,
    pub regions: &'a [usize],
    pub event: Event,
}

/// The trunk's section at the junction.
struct Junction {
    pos: DVec3,
    u: f64,
    t: DVec3,
    r: DVec3,
    s: DVec3,
    hw: f64,
    hth: f64,
}

/// `W` of a child: its slice of the trunk's section, carried straight on along the trunk.
struct TrunkSlice<'a> {
    section: &'a SectionProfile,
    junction: &'a Junction,
    share: [f64; 2],
    advance: f64,
}

impl WeldedShape for TrunkSlice<'_> {
    fn point(&self, j: usize, wall: Wall) -> DVec3 {
        let [left, right] = self.share;
        let at = self.junction;
        let share = (right - left).mul_add(self.section.vertices[j].u_s, left);
        let [x, y] = self.section.sample_wall(share, wall, at.u);
        at.pos + at.t * self.advance + at.s * (x * at.hw) + at.r * (y * at.hth)
    }
}

impl Junction {
    /// The child's own section at `u`. Its guide starts at the trunk's center line; up to its first vertex the child
    /// comes from its slot instead, with the slot's width.
    fn child_station(&self, ctx: &SweepContext<'_>, child: &ChildSlot, u: f64) -> SampledStation {
        let mut station = sample_segment(ctx, child.segment, u);
        let first = ctx.segments[child.segment].vertices[1];
        let alpha = (u - self.u) / (ctx.u_norm[first] - self.u);
        if alpha < 1.0 {
            let section = &ctx.section;
            let [left, right] = child
                .share
                .map(|share| section.sample_wall(share, Wall::Outer, self.u)[0] * self.hw);
            let rim_x = [0, section.right_edge].map(|j| section.vertices[j].x);
            let slot_hw = (right - left) / (rim_x[1] - rim_x[0]);
            let slot_pos = self.pos + self.s * rim_x[0].mul_add(-slot_hw, left);
            station.pos = slot_pos.lerp(ctx.graph.positions[first], alpha);
            station.hw = (station_dims(ctx, first).0 - slot_hw).mul_add(alpha, slot_hw);
        }
        station
    }
}

/// Emits a fork from the trunk's last ring to every child's first free ring, and returns the children to sweep on.
pub fn emit_fork(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    trunk: &Trunk<'_>,
    children: &[usize],
    clefts: &mut CleftBand,
) -> (Vec<(usize, BranchState)>, ForkRecord) {
    let vertices = &ctx.segments[trunk.segment].vertices;
    let vertex = vertices[vertices.len() - 1];
    let (t, r, s) = rotated_frame(trunk.frame, ctx.graph.twists[vertex]);
    let (hw, hth) = station_dims(ctx, vertex);
    let junction = Junction {
        pos: ctx.graph.positions[vertex],
        u: ctx.u_norm[vertex],
        t,
        r,
        s,
        hw,
        hth,
    };
    let slots = child_slots(ctx, children, junction.pos, s);
    let (schedule, m_per_u) = fork_schedule(ctx, &junction, &slots);
    let stations: Vec<f64> = std::iter::once(junction.u)
        .chain(schedule.stations(ctx.spec.release_rings))
        .collect();
    let rings = child_rings(
        ctx,
        builder,
        trunk.ring.station + 1,
        &junction,
        &slots,
        &schedule,
        &stations,
    );
    stitch(ctx, builder, trunk, &junction, &slots, &rings);

    let record = ForkRecord {
        strand: trunk.state.strand_index,
        parent_segment: u32::try_from(trunk.segment).unwrap_or(u32::MAX),
        children: u32::try_from(slots.len()).unwrap_or(u32::MAX),
        junction_u: junction.u,
        release_end_u: schedule.u_end,
        release_len_m: (schedule.u_end - schedule.u_start) * m_per_u,
        release_clamped: schedule.clamped,
        stitch_span_m: 0.0,
        max_fold_deg: Extreme::none(0.0),
        max_normal_step_m: Extreme::none(0.0),
    };
    let last = slots.len() - 1;
    let min_gap = schedule.min_ring_gap(ctx.spec.release_rings);
    let states = slots
        .iter()
        .enumerate()
        .map(|(k, slot)| {
            let beside_sibling = [k > 0, k < last];
            let walls = beside_sibling.map(|sibling| {
                (sibling && ctx.section.closed)
                    .then(|| clefts.take([schedule.u_start, schedule.u_end], builder.alloc_group()))
            });
            let own_rings: Vec<&LobeRing> = rings.iter().map(|row| &row[k]).collect();
            part_child(ctx, builder, trunk, slot, &schedule, &own_rings, &walls);
            (
                slot.segment,
                child_state(
                    ctx,
                    trunk,
                    slot,
                    own_rings[own_rings.len() - 1],
                    stations.len(),
                    min_gap,
                ),
            )
        })
        .collect();
    (states, record)
}

/// The common opening of all siblings, as long as the widest distance between two neighbors, times `release_aspect`.
fn fork_schedule(ctx: &SweepContext<'_>, junction: &Junction, slots: &[ChildSlot]) -> (SeamSchedule, f64) {
    let distance = slots
        .windows(2)
        .map(|pair| (pair[0].width() + pair[1].width()) * junction.hw)
        .fold(0.0, f64::max);
    #[allow(clippy::cast_precision_loss)]
    let m_per_u = slots.iter().map(|slot| ctx.metres_per_u(slot.segment)).sum::<f64>() / slots.len() as f64;
    let shortest = slots
        .iter()
        .map(|slot| ctx.segment_end_u(slot.segment) - junction.u)
        .fold(f64::INFINITY, f64::min);
    let schedule = SeamSchedule::new(
        junction.u,
        ctx.spec.release_aspect * distance,
        m_per_u,
        MAX_RELEASE_SHARE * shortest,
        Vec::new(),
    );
    (schedule, m_per_u)
}

/// The rings of every child, one row per station from the junction to the end of the release.
fn child_rings(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    first_station: u32,
    junction: &Junction,
    slots: &[ChildSlot],
    schedule: &SeamSchedule,
    stations: &[f64],
) -> Vec<Vec<LobeRing>> {
    let last = slots.len() - 1;
    (first_station..)
        .zip(stations)
        .map(|(index, &u)| {
            builder.begin_ring(index);
            let opening = schedule.opening(u);
            let mut left_rim = RimState::Merged;
            slots
                .iter()
                .enumerate()
                .map(|(k, slot)| {
                    let native = junction.child_station(ctx, slot, u);
                    let slice = TrunkSlice {
                        section: &ctx.section,
                        junction,
                        share: slot.share,
                        advance: ctx.arc_length_to(slot.segment, u),
                    };
                    let points = lobe_points(&ctx.section, &slice, &native, [opening; 2]);
                    let carry = native.carry();
                    // The trunk's own side edges stay closed; only the cuts between siblings have two rim points.
                    let right_rim = if k == last || opening >= 1.0 {
                        RimState::Merged
                    } else if opening > 0.0 {
                        RimState::Pair
                    } else {
                        builder.set_active_root_uv(carry.root_uv);
                        let [out, inn] = points.rim(1);
                        let out = builder.alloc_point(out, u, &carry.morphs);
                        let closed = ctx.section.closed;
                        RimState::Shared([
                            out,
                            if closed {
                                builder.alloc_point(inn, u, &carry.morphs)
                            } else {
                                out
                            },
                        ])
                    };
                    let ring = lobe_ring(builder, &points, &native, u, [left_rim, right_rim], [&carry; 2]);
                    left_rim = right_rim;
                    ring
                })
                .collect()
        })
        .collect()
}

/// Fans the trunk's last ring out to the finer junction ring, whose points all lie on the trunk's section.
fn stitch(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    trunk: &Trunk<'_>,
    junction: &Junction,
    slots: &[ChildSlot],
    rings: &[Vec<LobeRing>],
) {
    let state = trunk.state;
    let section = &ctx.section;
    let (outer_groups, inner_groups) = state.strip_groups.split_at(section.right_edge);
    let last_ring = &trunk.ring.points;
    for &wall in section.walls() {
        let wall_u = &ctx.wall_u[wall as usize];
        let top: Vec<u64> = (0..wall_u.len())
            .map(|k| last_ring[section.wall_vertex(wall, k)])
            .collect();
        let mut points: Vec<u64> = Vec::new();
        let mut u_s: Vec<f64> = Vec::new();
        let mut append = |slot: &ChildSlot, ring: &[u64], start: f64| {
            // Neighboring slices share the point on their cut.
            let skip = usize::from(!points.is_empty());
            points.extend(&ring[skip..]);
            u_s.extend(wall_u[skip..].iter().map(|&u| slot.width().mul_add(u, start)));
        };
        let children = slots.iter().zip(&rings[0]);
        match wall {
            Wall::Outer => children.for_each(|(slot, ring)| append(slot, &ring.outer, slot.share[0])),
            Wall::Inner => children
                .rev()
                .for_each(|(slot, ring)| append(slot, &ring.inner, 1.0 - slot.share[1])),
        }
        let (groups, u1_range, body_v, side) = match wall {
            Wall::Outer => (outer_groups, state.uv1_outer_u, state.uv1_v_range, 1.0),
            Wall::Inner => (inner_groups, state.uv1_inner_u, state.uv1_inner_v_range, -1.0),
        };
        let row = |points, u_s, u: f64, s: DVec3, t: DVec3| WallRow {
            points,
            u_s,
            groups: RowGroups::PerStrip(groups),
            u0_range: state.u0_range,
            u1_range,
            v0: map_v0(state.v0_range, u),
            v1: map_v0(body_v, u),
            across: s * side,
            t,
        };
        let span = WallSpan {
            section,
            wall,
            strand: state.strand_index,
            regions: trunk.regions,
            zone: Zone::ForkStitch,
            events: [Some(trunk.event); 2],
        };
        let above = row(&top, wall_u, trunk.ring.v, trunk.ring.s, trunk.ring.t);
        let below = row(&points, &u_s, junction.u, junction.s, junction.t);
        span.zip(builder, &above, &below, [false; 2]);
    }
}

/// Emits one child's walls from the junction to its first free ring.
fn part_child(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    trunk: &Trunk<'_>,
    slot: &ChildSlot,
    schedule: &SeamSchedule,
    rings: &[&LobeRing],
    walls: &[Option<CleftSlot>; 2],
) {
    let groups: [&[u32]; 2] = trunk.state.strip_groups.split_at(ctx.section.right_edge).into();
    builder.set_active_int_attrs(ctx.segment_ints(slot.segment));
    builder.set_segment(u32::try_from(slot.segment).unwrap_or(u32::MAX));
    let ends: Vec<LobeEnd<'_>> = rings
        .iter()
        .map(|ring| LobeEnd {
            ring,
            uv: slot.uv(trunk.state, schedule.opening(ring.u)),
            groups: groups.map(RowGroups::PerStrip),
        })
        .collect();
    for pair in ends.windows(2) {
        let u_mid = f64::midpoint(pair[0].ring.u, pair[1].ring.u);
        let span = WallSpan {
            section: &ctx.section,
            wall: Wall::Outer,
            strand: trunk.state.strand_index,
            regions: &edge_regions(ctx, segment_edge_at_u(ctx, slot.segment, u_mid)),
            zone: Zone::Release,
            events: [Some(trunk.event); 2],
        };
        let walls = walls.each_ref().map(Option::as_ref);
        bridge_lobe(builder, &span, [&pair[0], &pair[1]], &ctx.wall_u, walls);
    }
}

/// What the sweep needs to carry one child on from its first free ring.
fn child_state(
    ctx: &SweepContext<'_>,
    trunk: &Trunk<'_>,
    slot: &ChildSlot,
    ring: &LobeRing,
    ring_count: usize,
    min_gap: f64,
) -> BranchState {
    let uv = slot.uv(trunk.state, 1.0);
    BranchState {
        u0_range: uv.u0,
        uv1_outer_u: uv.u1[0],
        uv1_inner_u: uv.u1[1],
        start: Some(SweepRing {
            points: ring.closed_loop(),
            station: trunk.ring.station + u32::try_from(ring_count).unwrap_or(u32::MAX),
            v: ring.u,
            s: ring.s,
            t: ring.t,
        }),
        start_vertex_idx: ctx.first_vertex_below(slot.segment, ring.u + min_gap),
        strip_groups: trunk.state.strip_groups.clone(),
        ..*trunk.state
    }
}
