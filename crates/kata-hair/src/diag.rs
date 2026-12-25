//! Raw geometric facts about a finished sweep, read from the builder's face table.
//!
//! Only values and where they occur: thresholds and judgments belong to the caller.

use std::collections::BTreeMap;

use glam::DVec3;

use crate::builder::{CardBuilder, PolyFace};
use crate::report::{Extreme, SweepDiagnostics, Zone, ZoneFold};
use crate::sweep::SweepContext;

const MIN_VEC_SQ: f64 = 1e-20;
/// Inverted share of a strand's surface below which nobody sees it, such as a sliver where locks fan out from one point.
const VISIBLE_SHARE: f64 = 0.002;

fn angle_deg(a: DVec3, b: DVec3) -> f64 {
    a.cross(b).length().atan2(a.dot(b)).to_degrees()
}

/// The seam or fork that a transition face opens, by index into the report's records.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Seam(u32),
    Fork(u32),
}

/// Where a face comes from in the sweep.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaceTag {
    pub zone: Zone,
    pub event: Option<Event>,
    pub segment: u32,
    pub column: u32,
}

impl Extreme {
    pub(crate) const fn none(value: f64) -> Self {
        Self {
            value,
            strand: -1,
            segment: 0,
            station: 0,
            curve_u: 0.0,
            column: 0,
        }
    }

    pub(crate) fn raise(&mut self, candidate: Self) {
        if self.strand < 0 || candidate.value > self.value {
            *self = candidate;
        }
    }

    pub(crate) fn lower(&mut self, candidate: Self) {
        if self.strand < 0 || candidate.value < self.value {
            *self = candidate;
        }
    }
}

/// Extremes over the faces of one seam or fork.
pub struct EventExtremes {
    pub fold_deg: Extreme,
    pub normal_step_m: Extreme,
    pub lateral_step_m: Extreme,
    /// Longest edge of the event's [`Zone::ForkStitch`] faces.
    pub stitch_span_m: f64,
}

pub struct Measurement {
    pub sweep: SweepDiagnostics,
    /// The first inverted body or tip face of every strand that shows any, by area.
    pub folded: BTreeMap<i32, Extreme>,
    /// The sharpest turn of every strand from one ring to the next, leaving out the corners of its forks.
    pub turns: Vec<Extreme>,
    pub seams: Vec<EventExtremes>,
    pub forks: Vec<EventExtremes>,
}

fn event_slot(measurement: &mut Measurement, event: Event) -> &mut EventExtremes {
    match event {
        Event::Seam(i) => &mut measurement.seams[i as usize],
        Event::Fork(i) => &mut measurement.forks[i as usize],
    }
}

/// One side of an edge: the face, and the smooth groups its corners give the edge's lower and higher point.
struct EdgeSide {
    points: [u64; 2],
    face: usize,
    groups: [u32; 2],
}

struct Survey<'a> {
    builder: &'a CardBuilder,
    /// Unit face normals, `None` for faces without area.
    normals: Vec<Option<DVec3>>,
}

impl Survey<'_> {
    /// Measured on the stored single-precision positions, so the numbers describe the mesh that leaves the kernel.
    fn position(&self, point: u64) -> DVec3 {
        self.builder.point(point).as_vec3().as_dvec3()
    }

    fn at(&self, value: f64, face: &PolyFace, points: &[u64]) -> Extreme {
        let stations = points.iter().map(|&p| self.builder.point_station(p));
        let u_sum: f64 = points.iter().map(|&p| f64::from(self.builder.point_u(p))).sum();
        #[allow(clippy::cast_precision_loss)]
        let curve_u = u_sum / points.len() as f64;
        Extreme {
            value,
            strand: face.strand_index,
            segment: face.tag.segment,
            station: stations.min().unwrap_or_default(),
            curve_u,
            column: face.tag.column,
        }
    }

    /// Twice the face's area along its normal.
    fn area_vector(&self, face: &PolyFace) -> DVec3 {
        let origin = self.position(face.corners[0].point_id);
        face.corners[1..]
            .windows(2)
            .map(|pair| (self.position(pair[0].point_id) - origin).cross(self.position(pair[1].point_id) - origin))
            .sum()
    }

    fn area(&self, face: &PolyFace) -> f64 {
        0.5 * self.area_vector(face).length()
    }

    fn face_normal(&self, face: &PolyFace) -> Option<DVec3> {
        let area = self.area_vector(face);
        (area.length_squared() > MIN_VEC_SQ).then(|| area.normalize())
    }

    /// Edge sides sorted so that every edge is one run.
    fn edges(&self) -> Vec<EdgeSide> {
        let mut sides = Vec::new();
        for (face, data) in self.builder.faces().iter().enumerate() {
            for (i, a) in data.corners.iter().enumerate() {
                let b = &data.corners[(i + 1) % data.corners.len()];
                let (lo, hi) = if a.point_id < b.point_id { (a, b) } else { (b, a) };
                sides.push(EdgeSide {
                    points: [lo.point_id, hi.point_id],
                    face,
                    groups: [lo.smooth_group, hi.smooth_group],
                });
            }
        }
        sides.sort_unstable_by_key(|side| (side.points, side.face));
        sides
    }
}

/// Counts connected runs of open edges.
fn count_loops(edges: &[[u64; 2]]) -> usize {
    let mut parent: BTreeMap<u64, u64> = edges.iter().flatten().map(|&p| (p, p)).collect();
    let mut loops = parent.len();
    for edge in edges {
        let [a, b] = edge.map(|mut point| {
            while parent[&point] != point {
                point = parent[&point];
            }
            point
        });
        if a != b {
            parent.insert(a, b);
            loops -= 1;
        }
    }
    loops
}

/// Measures every face, edge and strip the builder holds.
pub fn measure(ctx: &SweepContext<'_>, builder: &CardBuilder, n_seams: usize, n_forks: usize) -> Measurement {
    let faces = builder.faces();
    let mut survey = Survey {
        builder,
        normals: Vec::new(),
    };
    survey.normals = faces.iter().map(|face| survey.face_normal(face)).collect();

    let no_event = || EventExtremes {
        fold_deg: Extreme::none(0.0),
        normal_step_m: Extreme::none(0.0),
        lateral_step_m: Extreme::none(0.0),
        stitch_span_m: 0.0,
    };
    let (largest_turn, turns) = guide_turns(ctx);
    let mut out = Measurement {
        sweep: SweepDiagnostics {
            max_segment_turn_deg: largest_turn,
            max_normal_step_m: Extreme::none(0.0),
            max_lateral_step_m: Extreme::none(0.0),
            zones: Vec::new(),
            open_boundary_loops: 0,
            open_boundary_edges: 0,
            nonmanifold_edges: 0,
        },
        folded: BTreeMap::new(),
        turns,
        seams: (0..n_seams).map(|_| no_event()).collect(),
        forks: (0..n_forks).map(|_| no_event()).collect(),
    };
    let mut zones: BTreeMap<Zone, ZoneFold> = faces
        .iter()
        .map(|face| (face.tag.zone, ZoneFold::empty(face.tag.zone)))
        .collect();

    measure_faces(&survey, ctx.section.vertices.len(), &mut out, &mut zones);
    measure_edges(&survey, &mut out, &mut zones);
    out.sweep.zones = zones.into_values().collect();
    out
}

fn measure_faces(survey: &Survey<'_>, columns: usize, out: &mut Measurement, zones: &mut BTreeMap<Zone, ZoneFold>) {
    let station = |point: u64| survey.builder.point_station(point);
    let mut areas: BTreeMap<i32, f64> = BTreeMap::new();
    let mut folded: BTreeMap<i32, (f64, Extreme)> = BTreeMap::new();
    for (face, normal) in survey.builder.faces().iter().zip(&survey.normals) {
        let area = survey.area(face);
        *areas.entry(face.strand_index).or_default() += area;
        // Corner frames store `tangent_u = +-s` and `tangent_v = -t`, so `s x -t = r` on the outer wall.
        let outward: DVec3 = face.corners.iter().map(|c| c.tangent_u.cross(c.tangent_v)).sum();
        if face.is_outer
            && let Some(normal) = normal
            && normal.dot(outward) < 0.0
        {
            let points: Vec<u64> = face.corners.iter().map(|c| c.point_id).collect();
            let zone = zones.get_mut(&face.tag.zone).expect("zone of a face");
            zone.inverted_faces += 1;
            let place = survey.at(angle_deg(*normal, outward), face, &points);
            zone.first_inverted.get_or_insert(place);
            if matches!(face.tag.zone, Zone::Body | Zone::Tip) {
                let fold = folded.entry(face.strand_index).or_insert((0.0, place));
                fold.0 += area;
            }
        }

        // Strip quads run [a_j, b_j, b_j+1, a_j+1] from one ring to the next.
        let [a0, b0, b1, a1] = face.corners.as_slice() else {
            continue;
        };
        let spans_rings = station(a0.point_id) == station(a1.point_id)
            && station(b0.point_id) == station(b1.point_id)
            && survey.builder.point_u(b0.point_id) > survey.builder.point_u(a0.point_id);
        if !spans_rings {
            continue;
        }
        for (side, (a, b)) in [(a0, b0), (a1, b1)].into_iter().enumerate() {
            let step = survey.position(b.point_id) - survey.position(a.point_id);
            let mut normal_step = survey.at(step.dot(a.tangent_u.cross(a.tangent_v)).abs(), face, &[a.point_id]);
            #[allow(clippy::cast_possible_truncation)]
            {
                normal_step.column = (face.tag.column + side as u32) % columns as u32;
            }
            let lateral_step = Extreme {
                value: step.dot(a.tangent_u).abs(),
                ..normal_step
            };
            out.sweep.max_normal_step_m.raise(normal_step);
            out.sweep.max_lateral_step_m.raise(lateral_step);
            if let Some(event) = face.tag.event {
                let slot = event_slot(out, event);
                slot.normal_step_m.raise(normal_step);
                slot.lateral_step_m.raise(lateral_step);
            }
        }
    }
    out.folded = folded
        .into_iter()
        .filter(|(strand, (area, _))| *area > VISIBLE_SHARE * areas[strand])
        .map(|(strand, (_, first))| (strand, first))
        .collect();
}

fn measure_edges(survey: &Survey<'_>, out: &mut Measurement, zones: &mut BTreeMap<Zone, ZoneFold>) {
    let faces = survey.builder.faces();
    let mut open = Vec::new();
    for sides in survey.edges().chunk_by(|a, b| a.points == b.points) {
        let points = sides[0].points;
        for side in sides {
            if faces[side.face].tag.zone == Zone::ForkStitch
                && let Some(event) = faces[side.face].tag.event
            {
                let slot = event_slot(out, event);
                let length = survey.position(points[0]).distance(survey.position(points[1]));
                slot.stitch_span_m = slot.stitch_span_m.max(length);
            }
        }
        let [first, second] = sides else {
            match sides.len() {
                1 => open.push(points),
                _ => out.sweep.nonmanifold_edges += 1,
            }
            continue;
        };
        let (Some(normal_a), Some(normal_b)) = (survey.normals[first.face], survey.normals[second.face]) else {
            continue;
        };
        if first.groups != second.groups {
            continue;
        }
        let owner = if faces[second.face].tag.zone > faces[first.face].tag.zone {
            &faces[second.face]
        } else {
            &faces[first.face]
        };
        let fold = survey.at(angle_deg(normal_a, normal_b), owner, &points);
        let zone = zones.get_mut(&owner.tag.zone).expect("zone of a face");
        zone.max_fold_deg.raise(fold);
        if survey.builder.point_station(points[0]) == survey.builder.point_station(points[1]) {
            zone.min_ring_dihedral_deg.lower(Extreme {
                value: 180.0 - fold.value,
                ..fold
            });
        }
        let events = [first, second].map(|side| faces[side.face].tag.event);
        for (i, event) in events.into_iter().enumerate() {
            if let Some(event) = event
                && (i == 0 || events[0] != Some(event))
            {
                event_slot(out, event).fold_deg.raise(fold);
            }
        }
    }
    out.sweep.open_boundary_edges = open.len();
    out.sweep.open_boundary_loops = count_loops(&open);
}

/// Largest angle between consecutive guide segments: over every strand and into every child, and by strand within its
/// segments.
#[allow(clippy::cast_possible_truncation)]
fn guide_turns(ctx: &SweepContext<'_>) -> (Extreme, Vec<Extreme>) {
    let mut largest = Extreme::none(0.0);
    let mut by_strand = Vec::new();
    for (strand, root) in ctx.root_segments().into_iter().enumerate() {
        let mut own = Extreme::none(0.0);
        let mut stack = vec![root];
        while let Some(index) = stack.pop() {
            stack.extend(&ctx.children_of_seg[index]);
            let segment = &ctx.segments[index];
            let parent = segment.parent_segment.map(|p| &ctx.segments[p].vertices);
            let before = parent.and_then(|vertices| vertices.iter().rev().nth(1));
            let chain: Vec<usize> = before.into_iter().chain(&segment.vertices).copied().collect();
            for (i, corner) in chain.windows(3).enumerate() {
                let [a, b, c] = [corner[0], corner[1], corner[2]].map(|v| ctx.graph.positions[v]);
                let turn = angle_deg(b - a, c - b);
                let found = Extreme {
                    value: turn,
                    strand: i32::try_from(strand).unwrap_or(i32::MAX),
                    segment: index as u32,
                    station: (i + usize::from(before.is_none())) as u32,
                    curve_u: ctx.u_norm[corner[1]],
                    column: 0,
                };
                largest.raise(found);
                if i > 0 || before.is_none() {
                    own.raise(found);
                }
            }
        }
        by_strand.push(own);
    }
    (largest, by_strand)
}
