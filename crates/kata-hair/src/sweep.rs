//! Tube sweep of one guide segment and, through [`crate::fork`], of its children.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::rmf::{RmfFrame, resolve_graph_frames};
use kata_lib::curve::{CurveGraph, Segment};

use crate::builder::{
    CardBuilder, DiscreteIntSource, collect_discrete_int_columns, majority_i32, read_curve_root_uv,
    subset_discrete_ints,
};
use crate::cut::{Outline, columns, draw_back, draw_back_feathered, finish_feathered_cut};
use crate::diag::{Event, Measurement};
use crate::fork::{Trunk, emit_fork};
use crate::report::{ForkRecord, Zone};
use crate::section::{CutTip, SectionProfile, TipMode, Wall};
use crate::spec::{CardsSpec, ResolvedSpec, UvDensity, UvLayout};
use crate::station::{edge_regions, morph_at_vertex, rotated_frame, station_dims};
use crate::taper::Guides;
use crate::uv::bands::CleftBand;
use crate::uv::slots::{StrandUvSlot, compute_uv_slots, resolve_shared_slot_keys};

/// The guide curves and parameters every part of a sweep reads.
pub struct SweepContext<'a> {
    pub graph: &'a CurveGraph,
    pub spec: &'a CardsSpec,
    pub section: SectionProfile,
    /// Strip coordinates of the outer and inner wall's vertices.
    pub wall_u: [Vec<f64>; 2],
    tips: BTreeMap<usize, TipMode>,
    pub cut_tip: CutTip,
    pub root_uvs: Option<Vec<[f32; 2]>>,
    pub segments: Vec<Segment>,
    pub seg_frames: Vec<Vec<RmfFrame>>,
    pub u_norm: Vec<f64>,
    pub children_of_seg: Vec<Vec<usize>>,
    pub region_idx: BTreeMap<String, usize>,
    pub discrete_ints: Vec<(String, DiscreteIntSource<'a>)>,
    uv_layout: UvLayout,
    uv_density: UvDensity,
}

impl<'a> SweepContext<'a> {
    pub fn new(guides: &'a Guides, spec: &'a CardsSpec, resolved: ResolvedSpec) -> Self {
        let graph = &guides.graph;
        let segments = graph.segments();
        let mut children_of_seg: Vec<Vec<usize>> = vec![Vec::new(); segments.len()];
        for (si, seg) in segments.iter().enumerate() {
            if let Some(parent) = seg.parent_segment {
                children_of_seg[parent].push(si);
            }
        }
        let region_idx = graph
            .edge_regions
            .keys()
            .filter(|k| k.as_str() != "region/outer" && k.as_str() != "region/inner")
            .enumerate()
            .map(|(i, k)| (k.clone(), i))
            .collect();
        Self {
            graph,
            spec,
            wall_u: [Wall::Outer, Wall::Inner].map(|wall| resolved.section.wall_u(wall)),
            section: resolved.section,
            tips: guides.tips.clone(),
            cut_tip: resolved.cut_tip,
            root_uvs: read_curve_root_uv(graph),
            seg_frames: resolve_graph_frames(graph),
            u_norm: graph.vertex_arc_parameters().1,
            segments,
            children_of_seg,
            region_idx,
            discrete_ints: collect_discrete_int_columns(graph),
            uv_layout: resolved.uv_layout,
            uv_density: resolved.uv_density,
        }
    }

    /// Segments that start a strand, in guide order.
    pub fn root_segments(&self) -> Vec<usize> {
        (0..self.segments.len())
            .filter(|&si| self.segments[si].parent_segment.is_none())
            .collect()
    }

    /// A builder that carries this graph's regions, morphs, integer columns and metadata.
    pub fn builder(&self) -> CardBuilder {
        let mut regions = vec![String::new(); self.region_idx.len()];
        for (name, &i) in &self.region_idx {
            regions[i].clone_from(name);
        }
        let morphs = self.graph.morphs.iter().map(|(name, _)| name.clone()).collect();
        let ints = self.discrete_ints.iter().map(|(name, _)| name.clone()).collect();
        let mut builder = CardBuilder::new(regions, morphs, ints);
        if self.root_uvs.is_some() {
            builder.enable_root_uv();
        }
        builder.copy_metadata_from(self.graph);
        builder
    }

    /// UV slots of the strands rooted at `root_segs`, with each strand's length-to-width ratio.
    pub fn uv_slots(&self, root_segs: &[usize]) -> Result<(Vec<StrandUvSlot>, Vec<f64>), String> {
        let root_weights: Vec<f64> = root_segs
            .iter()
            .map(|&si| f64::from(self.graph.widths[self.segments[si].vertices[0]]).max(1e-4))
            .collect();
        let mut area_weights = Vec::with_capacity(root_segs.len());
        let mut phys_aspects = Vec::with_capacity(root_segs.len());
        for &si in root_segs {
            let (len, mean_w, area) = self.strand_physical_dims(si);
            area_weights.push(area);
            phys_aspects.push((len / mean_w).max(0.5));
        }
        let shared_keys = if self.uv_layout == UvLayout::SharedSlots {
            let attr_vals: Option<Vec<i32>> = if let Some(attr_name) = self.spec.uv_slot_attr.as_deref() {
                let Some((_, src)) = self.discrete_ints.iter().find(|(name, _)| name == attr_name) else {
                    return Err(format!(
                        "uv_slot_attr {attr_name:?} not found as an integer point/edge column on guides"
                    ));
                };
                Some(
                    root_segs
                        .iter()
                        .map(|&si| {
                            let seg = &self.segments[si];
                            match src {
                                DiscreteIntSource::Point(vals) => majority_i32(seg.vertices.iter().map(|&v| vals[v])),
                                DiscreteIntSource::Edge(vals) => {
                                    majority_i32(seg.edge_indices.iter().map(|&ei| vals[ei]))
                                }
                            }
                        })
                        .collect(),
                )
            } else {
                None
            };
            let region_names: Vec<Option<String>> = root_segs
                .iter()
                .map(|&si| {
                    let edge = self.segments[si].edge_indices[0];
                    self.graph
                        .edge_regions
                        .iter()
                        .filter(|(name, held)| {
                            name.as_str() != "region/outer" && name.as_str() != "region/inner" && held[edge]
                        })
                        .min_by_key(|(_, held)| held.iter().filter(|&&h| h).count())
                        .map(|(name, _)| name.clone())
                })
                .collect();
            Some(resolve_shared_slot_keys(
                root_segs.len(),
                attr_vals.as_deref(),
                &region_names,
            ))
        } else {
            None
        };
        let slots = compute_uv_slots(
            &root_weights,
            &area_weights,
            &phys_aspects,
            self.uv_layout,
            self.uv_density,
            self.spec.uv_pad,
            self.spec.uv_slots,
            shared_keys.as_deref(),
        );
        Ok((slots, phys_aspects))
    }

    /// Estimates `(max_arc_length, mean_width, surface_area)` of the tree rooted at segment `root_seg`.
    #[allow(clippy::cast_precision_loss)]
    fn strand_physical_dims(&self, root_seg: usize) -> (f64, f64, f64) {
        let graph = self.graph;
        let mut max_len = 0.0_f64;
        let mut area_sum = 0.0_f64;
        let mut w_sum = 0.0_f64;
        let mut w_cnt = 0_usize;
        let mut stack = vec![(root_seg, 0.0_f64)];
        while let Some((si, prefix_len)) = stack.pop() {
            let seg = &self.segments[si];
            let mut seg_len = prefix_len;
            for pair in seg.vertices.windows(2) {
                let ds = graph.positions[pair[0]].distance(graph.positions[pair[1]]);
                let avg_w = f64::midpoint(f64::from(graph.widths[pair[0]]), f64::from(graph.widths[pair[1]]));
                seg_len += ds;
                area_sum = ds.mul_add(avg_w.max(1e-4), area_sum);
            }
            for &v in &seg.vertices {
                w_sum += f64::from(graph.widths[v]);
                w_cnt += 1;
            }
            if self.children_of_seg[si].is_empty() {
                max_len = max_len.max(seg_len);
            } else {
                for &cs in &self.children_of_seg[si] {
                    stack.push((cs, seg_len));
                }
            }
        }
        let mean_w = if w_cnt > 0 {
            (w_sum / (w_cnt as f64)).max(1e-4)
        } else {
            1e-2
        };
        let len = max_len.max(1e-4);
        (len, mean_w, area_sum.max(len * mean_w * 0.1).max(1e-8))
    }

    /// How a segment ends if no other goes on from it.
    fn tip_of(&self, seg_idx: usize) -> Option<TipMode> {
        self.tips.get(self.segments[seg_idx].vertices.last()?).copied()
    }

    /// The outline of a strand's end where the strand gives one.
    pub fn cut_of(&self, seg_idx: usize) -> Option<Outline> {
        let last = *self.segments[seg_idx].vertices.last()?;
        self.tips.contains_key(&last).then(|| self.graph.cut(last)).flatten()
    }

    /// Whether a segment ends in a feathered knife-edge `cut` (welded closure, no tip cap).
    pub fn is_feathered_cut(&self, seg_idx: usize) -> bool {
        self.section.closed && self.cut_tip == CutTip::Feathered && self.cut_of(seg_idx).is_some()
    }

    /// Whether any end below a segment is closed by a cap.
    pub fn has_capped_end(&self, seg_idx: usize) -> bool {
        let own =
            self.tip_of(seg_idx).is_some_and(|tip| tip != TipMode::WeldedPoint) && !self.is_feathered_cut(seg_idx);
        let mut children = self.children_of_seg[seg_idx].iter();
        self.section.closed && (own || children.any(|&child| self.has_capped_end(child)))
    }

    /// Curve parameter where a segment ends in a junction or tip.
    pub fn segment_end_u(&self, seg_idx: usize) -> f64 {
        self.segments[seg_idx].vertices.last().map_or(1.0, |&v| self.u_norm[v])
    }

    /// Arc length of a segment per unit of its curve parameter.
    pub fn metres_per_u(&self, seg_idx: usize) -> f64 {
        let vertices = &self.segments[seg_idx].vertices;
        let length: f64 = vertices
            .windows(2)
            .map(|pair| self.graph.positions[pair[0]].distance(self.graph.positions[pair[1]]))
            .sum();
        length / (self.segment_end_u(seg_idx) - self.u_norm[vertices[0]])
    }

    /// Arc length from a segment's start to `u`.
    pub fn arc_length_to(&self, seg_idx: usize, u: f64) -> f64 {
        self.segments[seg_idx]
            .vertices
            .windows(2)
            .map(|pair| {
                let [from, to] = [self.u_norm[pair[0]], self.u_norm[pair[1]]];
                let length = self.graph.positions[pair[0]].distance(self.graph.positions[pair[1]]);
                length * ((u - from) / (to - from)).clamp(0.0, 1.0)
            })
            .sum()
    }

    /// Side walls that the forks below a segment need: two for every pair of siblings of a closed section.
    pub fn fork_walls(&self, seg_idx: usize) -> usize {
        let children = &self.children_of_seg[seg_idx];
        let own = if self.section.closed {
            2 * children.len().saturating_sub(1)
        } else {
            0
        };
        own + children.iter().map(|&child| self.fork_walls(child)).sum::<usize>()
    }

    /// Index of the first segment vertex after the root whose parameter exceeds `u`, or of the last one.
    pub fn first_vertex_below(&self, seg_idx: usize, u: f64) -> usize {
        let vertices = &self.segments[seg_idx].vertices;
        let last = vertices.len() - 1;
        (1..last).find(|&i| self.u_norm[vertices[i]] > u).unwrap_or(last)
    }

    /// Majority integer attributes of one segment, in column order.
    pub fn segment_ints(&self, seg_idx: usize) -> Vec<i32> {
        let seg = &self.segments[seg_idx];
        subset_discrete_ints(&self.discrete_ints, &seg.vertices, &seg.edge_indices)
    }
}

/// Counts gathered while the segments are swept.
pub struct SweepTotals {
    pub forks: Vec<ForkRecord>,
    min_uv_width: f64,
    min_uv1_width: f64,
}

impl SweepTotals {
    pub const fn new() -> Self {
        Self {
            forks: Vec::new(),
            min_uv_width: f64::INFINITY,
            min_uv1_width: f64::INFINITY,
        }
    }

    /// Fork records completed with the extremes measured on their faces.
    pub fn measured_forks(&self, measured: &Measurement) -> Vec<ForkRecord> {
        self.forks
            .iter()
            .zip(&measured.forks)
            .map(|(record, extremes)| ForkRecord {
                stitch_span_m: extremes.stitch_span_m,
                max_fold_deg: extremes.fold_deg,
                max_normal_step_m: extremes.normal_step_m,
                ..*record
            })
            .collect()
    }

    /// Narrowest UV0 and UV1 slot in pixels of a 1024 atlas.
    pub fn min_widths_px_at_1k(&self) -> [f64; 2] {
        [self.min_uv_width, self.min_uv1_width].map(|width| if width.is_finite() { width * 1024.0 } else { 0.0 })
    }
}

/// One emitted section ring with its curve parameter and transverse and tangent axes.
#[derive(Clone)]
pub struct SweepRing {
    pub points: Vec<u64>,
    /// Ring index within the strand.
    pub station: u32,
    pub v: f64,
    pub s: DVec3,
    pub t: DVec3,
}

pub struct BranchState {
    pub strand_index: i32,
    pub u0_range: [f64; 2],
    pub v0_range: [f64; 2],
    pub uv1_outer_u: [f64; 2],
    pub uv1_inner_u: [f64; 2],
    pub uv1_v_range: [f64; 2],
    pub uv1_inner_v_range: [f64; 2],
    pub uv1_root_cap_v: [f64; 2],
    pub uv1_tip_cap_v: [f64; 2],
    /// Pre-emitted first ring when this segment begins at a manifold Y-split or canopy detachment.
    pub start: Option<SweepRing>,
    /// Index of the first segment vertex to emit after `start` (1 for full segments).
    pub start_vertex_idx: usize,
    pub strip_groups: Vec<u32>,
}

pub fn alloc_strip_groups(builder: &mut CardBuilder, buckets: &[u32]) -> Vec<u32> {
    let max_b = buckets.iter().copied().max().unwrap_or(0) as usize;
    let ids: Vec<u32> = (0..=max_b).map(|_| builder.alloc_group()).collect();
    buckets.iter().map(|&b| ids[b as usize]).collect()
}

fn next_station(rings: &[SweepRing]) -> u32 {
    rings.last().map_or(0, |ring| ring.station + 1)
}

/// Sweeps one segment and recursively sweeps any child branches at `out_degree >= 2` junctions.
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub fn sweep_segment(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    seg_idx: usize,
    state: &BranchState,
    clefts: &mut CleftBand,
    totals: &mut SweepTotals,
) -> Result<(), String> {
    let seg = &ctx.segments[seg_idx];
    let cut = ctx.cut_of(seg_idx);
    let frames = &ctx.seg_frames[seg_idx];
    let children = &ctx.children_of_seg[seg_idx];
    let has_children = !children.is_empty();
    let tip = ctx.tip_of(seg_idx).unwrap_or(TipMode::WeldedPoint);
    let n = seg.vertices.len();
    let root_edge_regions = edge_regions(ctx, seg.edge_indices[0]);
    let end_edge_regions = edge_regions(ctx, seg.edge_indices[seg.edge_indices.len() - 1]);
    builder.set_active_int_attrs(ctx.segment_ints(seg_idx));
    builder.set_segment(u32::try_from(seg_idx).unwrap_or(u32::MAX));

    if !has_children {
        totals.min_uv_width = totals
            .min_uv_width
            .min((state.u0_range[1] - state.u0_range[0]).max(0.0));
        let uv1_w = (state.uv1_outer_u[1] - state.uv1_outer_u[0])
            .min(state.uv1_inner_u[1] - state.uv1_inner_u[0])
            .max(0.0);
        totals.min_uv1_width = totals.min_uv1_width.min(uv1_w);
    }

    let mut rings: Vec<SweepRing> = Vec::with_capacity(n);
    let mut span_edge_idx: Vec<usize> = Vec::with_capacity(n.saturating_sub(1));

    if let Some(start) = &state.start {
        rings.push(start.clone());
    } else {
        let v0 = seg.vertices[0];
        let (t0, r0, s0) = rotated_frame(frames[0], ctx.graph.twists[v0]);
        let (hw0, hth0) = station_dims(ctx, v0);
        let m0 = morph_at_vertex(ctx.graph, v0);
        builder.begin_ring(0);
        if let Some(uvs) = &ctx.root_uvs {
            builder.set_active_root_uv(uvs[v0]);
        }
        let r_ids = builder.emit_ring(
            &ctx.section,
            ctx.graph.positions[v0],
            s0,
            r0,
            hw0,
            hth0,
            ctx.u_norm[v0],
            &m0,
        );
        if ctx.section.closed && ctx.spec.cap_roots {
            builder.set_zone(Zone::RootCap, None);
            builder.cap_closed_ring(
                &ctx.section,
                &r_ids,
                state.u0_range,
                state.v0_range,
                state.uv1_inner_u,
                state.uv1_root_cap_v,
                s0,
                t0,
                true,
                &root_edge_regions,
                state.strand_index,
            );
        }
        rings.push(SweepRing {
            points: r_ids,
            station: 0,
            v: ctx.u_norm[v0],
            s: s0,
            t: t0,
        });
    }

    let feathered_cut = !has_children && ctx.is_feathered_cut(seg_idx);
    let stop_before_end = has_children || tip != TipMode::BluntCap || feathered_cut;
    let body_end = if stop_before_end { n - 1 } else { n };
    let first_idx = state.start_vertex_idx.max(1);

    for i in first_idx..body_end {
        let vi = seg.vertices[i];
        let u_i = ctx.u_norm[vi];
        let (ti, ri, si) = rotated_frame(frames[i], ctx.graph.twists[vi]);
        let (hwi, hthi) = station_dims(ctx, vi);
        let mi = morph_at_vertex(ctx.graph, vi);
        if let Some(uvs) = &ctx.root_uvs {
            builder.set_active_root_uv(uvs[vi]);
        }
        let station = next_station(&rings);
        builder.begin_ring(station);
        let points = builder.emit_ring(&ctx.section, ctx.graph.positions[vi], si, ri, hwi, hthi, u_i, &mi);
        rings.push(SweepRing {
            points,
            station,
            v: u_i,
            s: si,
            t: ti,
        });
        span_edge_idx.push(seg.edge_indices[i - 1]);
    }

    let ends = cut.as_ref().map(|cut| columns(&ctx.section, cut)).transpose()?;
    let feathered_edge = if feathered_cut {
        let (Some(cut_outline), Some(ends_ref)) = (&cut, &ends) else {
            unreachable!("feathered_cut requires a cut outline");
        };
        let vl = seg.vertices[n - 1];
        let (_, rl, sl) = rotated_frame(frames[n - 1], ctx.graph.twists[vl]);
        let (hwl, hthl) = station_dims(ctx, vl);
        let center = ctx.graph.positions[vl];
        let final_pos: Vec<DVec3> = ctx
            .section
            .vertices
            .iter()
            .map(|pv| center + sl * (pv.x * hwl) + rl * (pv.height(1.0) * hthl))
            .collect();
        let final_ungrooved_pos: Vec<DVec3> = ctx
            .section
            .vertices
            .iter()
            .map(|pv| center + sl * (pv.x * hwl) + rl * (pv.y * hthl))
            .collect();
        let final_morphs = morph_at_vertex(ctx.graph, vl);
        let final_root_uv = ctx.root_uvs.as_ref().map_or([0.0, 0.0], |uvs| uvs[vl]);
        Some(draw_back_feathered(
            builder,
            &ctx.section,
            &rings,
            &final_pos,
            &final_ungrooved_pos,
            &final_morphs,
            final_root_uv,
            cut_outline,
            ends_ref,
        ))
    } else {
        if let (Some(cut_outline), Some(ends_ref)) = (&cut, &ends) {
            draw_back(builder, &ctx.section, &rings, cut_outline, ends_ref);
        }
        None
    };

    builder.set_zone(Zone::Body, None);
    for (pair, &span_edge) in rings.windows(2).zip(&span_edge_idx) {
        let (a, b) = (&pair[0], &pair[1]);
        let span_regions = edge_regions(ctx, span_edge);
        builder.bridge_rings(
            &ctx.section,
            &a.points,
            &b.points,
            a.v,
            b.v,
            state.u0_range,
            state.v0_range,
            state.uv1_outer_u,
            state.uv1_inner_u,
            (state.uv1_v_range, state.uv1_inner_v_range),
            ([a.s, b.s], [a.t, b.t]),
            &state.strip_groups,
            &span_regions,
            state.strand_index,
        );
    }

    let last_ring = &rings[rings.len() - 1];
    if has_children {
        let trunk = Trunk {
            segment: seg_idx,
            state,
            ring: last_ring,
            frame: frames[n - 1],
            regions: &end_edge_regions,
            event: Event::Fork(u32::try_from(totals.forks.len()).unwrap_or(u32::MAX)),
        };
        let (branches, record) = emit_fork(ctx, builder, &trunk, children, clefts);
        totals.forks.push(record);
        for (child, child_state) in branches {
            sweep_segment(ctx, builder, child, &child_state, clefts, totals)?;
        }
    } else {
        let vl = seg.vertices[n - 1];
        builder.set_zone(Zone::Tip, None);
        let (tl, rl, sl) = rotated_frame(frames[n - 1], ctx.graph.twists[vl]);
        if let Some(edge) = &feathered_edge {
            finish_feathered_cut(ctx, builder, last_ring, edge, (tl, sl), state, &end_edge_regions);
        } else if tip == TipMode::BluntCap {
            builder.begin_ring(next_station(&rings));
            if ctx.section.closed {
                let section = ends.as_ref().map(|ends| ctx.section.clone().capped_by_columns(ends));
                builder.cap_closed_ring(
                    section.as_ref().unwrap_or(&ctx.section),
                    &last_ring.points,
                    state.u0_range,
                    state.v0_range,
                    state.uv1_inner_u,
                    state.uv1_tip_cap_v,
                    sl,
                    tl,
                    false,
                    &end_edge_regions,
                    state.strand_index,
                );
            }
        } else {
            builder.begin_ring(next_station(&rings));
            let (hwl, hthl) = station_dims(ctx, vl);
            let ml = morph_at_vertex(ctx.graph, vl);
            if let Some(uvs) = &ctx.root_uvs {
                builder.set_active_root_uv(uvs[vl]);
            }
            builder.finish_tip(
                &ctx.section,
                tip,
                &last_ring.points,
                last_ring.v,
                ctx.graph.positions[vl],
                (tl, rl, sl),
                (hwl, hthl),
                &ml,
                state.u0_range,
                state.v0_range,
                state.uv1_outer_u,
                state.uv1_inner_u,
                (state.uv1_v_range, state.uv1_inner_v_range),
                state.uv1_tip_cap_v,
                &state.strip_groups,
                &end_edge_regions,
                state.strand_index,
            );
        }
    }
    Ok(())
}
