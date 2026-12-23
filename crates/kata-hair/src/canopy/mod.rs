//! Continuous sculpted upper-crown canopy shell with manifold `split_u` detachment into individual locks,
//! curved parting-seam (`root_seam`) crowns, and per-seam / longitudinal `flute_depth` sculpting.

mod bridge;
mod caps;
mod flute;
mod grid;
mod order;
mod parting;
mod rings;

use glam::DVec3;
use kata_lib::curve::CurveGraph;
use kata_model::Mesh;

use self::flute::resolve_seam_flute_profiles;
use self::grid::build_canopy_u_grid;
use self::order::{order_strands, seam_pairs};
use self::rings::{RingSweep, Station};
use crate::blend::sample_profile;
use crate::builder::CardBuilder;
use crate::diag::{Measurement, measure};
use crate::report::{CanopyReport, PartingRecord, SeamRecord};
use crate::section::TipMode;
use crate::spec::CanopySpec;
use crate::station::edge_regions;
use crate::sweep::{BranchState, SweepContext, SweepRing, SweepTotals, sweep_segment};
use crate::uv::bands::{StrandCanopyUv, build_canopy_uv_bands};

/// One strand's share of a shell ring.
#[derive(Clone)]
struct ShellRing {
    /// Length `R + 1`: `outer[0]` is left boundary, `outer[R]` is right boundary.
    outer: Vec<u64>,
    /// Length `M - R + 1` for closed sections (empty for open): `inner[0]` is right boundary, `inner[M - R]` is left.
    inner: Vec<u64>,
    s: DVec3,
    t: DVec3,
}

/// One root strand of the shell.
struct Strand {
    /// Index of the strand in guide order, as written to `face["strand_index"]`.
    id: i32,
    segment: usize,
    split_u: f64,
    uv: StrandCanopyUv,
    root_regions: Vec<usize>,
    ints: Vec<i32>,
    /// Smooth group of each section strip once the strand is a separate lock.
    lock_groups: Vec<u32>,
    /// Seams on the left and right side.
    seams: [Option<usize>; 2],
}

impl Strand {
    /// Whether the left and right side are still welded.
    fn welded_sides(&self, welded: &[bool]) -> [bool; 2] {
        self.seams.map(|seam| seam.is_some_and(|s| welded[s]))
    }
}

/// The weld between two neighboring strands.
struct Seam {
    /// Index of the seam in the authored per-seam order.
    id: u32,
    left: usize,
    right: usize,
    split_u: f64,
    flute: Vec<f64>,
}

/// Everything about the canopy shell that stays fixed while its rings are emitted.
struct Shell<'a> {
    ctx: &'a SweepContext<'a>,
    strands: Vec<Strand>,
    seams: Vec<Seam>,
    outer_group: u32,
    inner_group: u32,
    /// Section index of the right rim; the outer wall has as many strips.
    right_edge: usize,
    /// Ring rows between the crown's ridge or apex and the first ring.
    crown_rows: u32,
    /// Strips of the inner wall, zero for open sections.
    inner_edges: usize,
    /// Horizontal section coordinate of each outer wall point, left to right.
    outer_u: Vec<f64>,
    /// Mirrored horizontal section coordinate of each inner wall point, right to left.
    inner_u: Vec<f64>,
    max_outer_y: f64,
    min_inner_y: f64,
}

fn authored_split_us(ctx: &SweepContext<'_>, spec: &CanopySpec, root_segs: &[usize]) -> Result<Vec<f64>, String> {
    let n_strands = root_segs.len();
    let split_us = if let Some(per) = &spec.split_u_per_strand {
        if per.len() != n_strands {
            return Err(format!(
                "split_u sequence length {} must match root strand count {n_strands}",
                per.len()
            ));
        }
        per.clone()
    } else {
        vec![spec.split_u; n_strands]
    };
    for (i, (&seg_idx, &su)) in root_segs.iter().zip(&split_us).enumerate() {
        let seg = &ctx.segments[seg_idx];
        let u_end = ctx.u_norm[*seg.vertices.last().unwrap_or(&seg.vertices[0])];
        if !su.is_finite() || su <= 0.0 || su >= u_end - 1e-4 {
            return Err(format!(
                "strand {i}: split_u ({su}) must be strictly inside (0, {u_end:.4}) (before any branch junction or tip)"
            ));
        }
    }
    Ok(split_us)
}

fn check_strand_count(ctx: &SweepContext<'_>, spec: &CanopySpec, parted: bool, n_strands: usize) -> Result<(), String> {
    let section = &ctx.section;
    let outer_edges = section.right_edge;
    let inner_edges = if section.closed {
        section.vertices.len() - section.right_edge
    } else {
        outer_edges
    };
    let min_strands = if spec.wrap && (!parted || outer_edges.min(inner_edges) < 2) {
        3
    } else {
        2
    };
    if n_strands < min_strands {
        return Err(format!(
            "hair_canopy(wrap={}, section={:?}) requires at least {min_strands} root guide strands, got {n_strands}",
            spec.wrap, section.name
        ));
    }
    Ok(())
}

/// Smooth groups of every strand's strips after it detaches.
///
/// Uncreased walls keep the shell's groups so the `split_u` detachment ring stays C1-smooth (distinct per-lock
/// point ids already isolate normals between neighboring detached locks).
fn lock_strip_groups(
    ctx: &SweepContext<'_>,
    builder: &mut CardBuilder,
    n_strands: usize,
    outer_group: u32,
    inner_group: u32,
) -> Vec<Vec<u32>> {
    let buckets = ctx.section.strip_smooth_buckets();
    let r_idx = ctx.section.right_edge;
    let outer_uniform = buckets[..r_idx].iter().all(|&b| b == buckets[0]);
    let inner_uniform = ctx.section.closed && buckets[r_idx..].iter().all(|&b| b == buckets[r_idx]);
    let max_bucket = buckets.iter().copied().max().unwrap_or(0);
    (0..n_strands)
        .map(|_| {
            let ids: Vec<u32> = (0..=max_bucket)
                .map(|bucket| {
                    if outer_uniform && bucket == buckets[0] {
                        outer_group
                    } else if inner_uniform && bucket == buckets[r_idx] {
                        inner_group
                    } else {
                        builder.alloc_group()
                    }
                })
                .collect();
            buckets.iter().map(|&b| ids[b as usize]).collect()
        })
        .collect()
}

/// A strand that left the shell, ready to be swept as a lock.
struct DetachedHandoff {
    strand: usize,
    start: SweepRing,
    detach_width_blend: Option<(f64, f64, f64, f64)>,
}

/// Collects every strand whose left and right seams are now both detached.
fn hand_off_locks(shell: &Shell<'_>, station: &Station, handed_off: &mut [bool], handoffs: &mut Vec<DetachedHandoff>) {
    for (i, strand) in shell.strands.iter().enumerate() {
        if handed_off[i] || strand.welded_sides(&station.welded) != [false, false] {
            continue;
        }
        let ring = station.rings[i].as_ref().expect("handoff ring");
        let mut points = ring.outer.clone();
        if shell.ctx.section.closed {
            points.extend_from_slice(&ring.inner[1..shell.inner_edges]);
        }
        debug_assert_eq!(points.len(), shell.ctx.section.vertices.len());
        handoffs.push(DetachedHandoff {
            strand: i,
            start: SweepRing {
                points,
                station: station.index,
                v: station.u,
                s: ring.s,
                t: ring.t,
            },
            detach_width_blend: station.detach_width[i].map(|(u_end, hl, hr)| (station.u, u_end, hl, hr)),
        });
        handed_off[i] = true;
    }
}

/// Sweeps every detached lock from its lock-start ring down to its tip (including any late-u Y-splits).
fn sweep_locks(shell: &Shell<'_>, builder: &mut CardBuilder, handoffs: Vec<DetachedHandoff>, totals: &mut SweepTotals) {
    let ctx = shell.ctx;
    for handoff in handoffs {
        let strand = &shell.strands[handoff.strand];
        let seg = &ctx.segments[strand.segment];
        let uv = &strand.uv;
        let start_vertex_idx = seg
            .vertices
            .iter()
            .position(|&v| ctx.u_norm[v] > handoff.start.v + 2e-3)
            .unwrap_or_else(|| seg.vertices.len().saturating_sub(1))
            .max(1);
        let state = BranchState {
            strand_index: strand.id,
            u0_range: uv.u0_range,
            v0_range: uv.v0_body_range,
            uv1_outer_u: uv.uv1_outer_u,
            uv1_inner_u: uv.uv1_inner_u,
            uv1_v_range: uv.uv1_outer_body_v,
            uv1_inner_v_range: uv.uv1_inner_body_v,
            uv1_root_cap_v: uv.uv1_root_cap_v,
            uv1_tip_cap_v: uv.uv1_tip_cap_v,
            start: Some(handoff.start),
            start_vertex_idx,
            strip_groups: strand.lock_groups.clone(),
            detach_width_blend: handoff.detach_width_blend,
        };
        sweep_segment(ctx, builder, strand.segment, &state, totals);
    }
}

/// Seam records in authored order, completed with the extremes measured on their faces.
fn measured_seams(mut records: Vec<SeamRecord>, measured: &Measurement) -> Vec<SeamRecord> {
    records.sort_by_key(|record| record.seam);
    for (record, extremes) in records.iter_mut().zip(&measured.seams) {
        record.max_fold_deg = extremes.fold_deg;
        record.max_normal_step_m = extremes.normal_step_m;
        record.max_lateral_step_m = extremes.lateral_step_m;
    }
    records
}

/// Sweeps ordered adjacent guide curves as a continuous canopy shell (`u in [0, split_u]`) that
/// detaches into individual locks (`u in [split_u, 1.0]`).
///
/// Supports open fans, closed 360-degree rings (`wrap = true`), curved parting-seam (`root_seam`) crowns,
/// per-seam and longitudinal `flute_depth`, all `hair_cards` sections/tips, and downstream `out_degree >= 2`
/// Y-splits below `split_u`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn canopy(curves: &Mesh, spec: &CanopySpec, root_seam: Option<&Mesh>) -> Result<(Mesh, CanopyReport), String> {
    let cards_spec = spec.cards();
    let resolved = cards_spec.resolve()?;
    if let Some(d) = spec.seam_depth_m
        && (!d.is_finite() || d < 0.0)
    {
        return Err("seam_depth_m must be finite and nonnegative".into());
    }

    let graph = CurveGraph::from_mesh(curves)?;
    let ctx = SweepContext::new(&graph, &cards_spec, resolved);
    let section = &ctx.section;
    let guide_segs = ctx.root_segments();
    let n_strands = guide_segs.len();
    check_strand_count(&ctx, spec, root_seam.is_some(), n_strands)?;
    let guide_split_us = authored_split_us(&ctx, spec, &guide_segs)?;
    let probe_u = 0.5 * guide_split_us.iter().copied().fold(f64::INFINITY, f64::min);

    let order = order_strands(&ctx, spec, &guide_segs, root_seam, probe_u)?;
    let root_segs: Vec<usize> = order.strands.iter().map(|&i| guide_segs[i]).collect();
    let split_us: Vec<f64> = order.strands.iter().map(|&i| guide_split_us[i]).collect();
    let pairs = seam_pairs(n_strands, spec.wrap, order.parting.as_ref());
    let n_seams = pairs.len();
    let mut seams_of = vec![[None, None]; n_strands];
    for (s, &(l, r)) in pairs.iter().enumerate() {
        seams_of[l][1] = Some(s);
        seams_of[r][0] = Some(s);
    }

    let mut flutes: Vec<(u32, Vec<f64>)> = (0..).zip(resolve_seam_flute_profiles(spec, n_seams)?).collect();
    if order.reversed {
        flutes.reverse();
        if spec.wrap {
            // The closing seam keeps joining the last strand to the first.
            flutes.rotate_left(1);
        }
    }

    let has_parting = order.parting.is_some();
    let closed = section.closed;
    let has_crown_dome_cap = has_parting || (spec.wrap && spec.cap_roots && closed);
    let (uv_slots, _) = ctx.uv_slots(&root_segs);

    let mut builder = ctx.builder();
    let outer_group = builder.alloc_group();
    let inner_group = builder.alloc_group();
    let lock_groups = lock_strip_groups(&ctx, &mut builder, n_strands, outer_group, inner_group);
    let strands: Vec<Strand> = lock_groups
        .into_iter()
        .enumerate()
        .map(|(i, lock_groups)| Strand {
            id: i32::try_from(order.strands[i]).unwrap_or(i32::MAX),
            segment: root_segs[i],
            split_u: split_us[i],
            uv: build_canopy_uv_bands(
                &uv_slots[i],
                seams_of[i][1].is_some(),
                (spec.cap_roots || has_parting) && closed,
                closed && ctx.tip_mode != TipMode::WeldedPoint,
                has_crown_dome_cap,
            ),
            root_regions: edge_regions(&ctx, ctx.segments[root_segs[i]].edge_indices[0]),
            ints: ctx.segment_ints(root_segs[i]),
            lock_groups,
            seams: seams_of[i],
        })
        .collect();

    let raw_seam_split_u: Vec<f64> = pairs.iter().map(|&(l, r)| split_us[l].min(split_us[r])).collect();
    let (u_grid, seam_split_u) = build_canopy_u_grid(&ctx, &root_segs, &pairs, &raw_seam_split_u, &split_us);
    let root_flute_avg = if flutes.is_empty() {
        spec.flute_depth_profile
            .as_ref()
            .and_then(|p| p.first().copied())
            .unwrap_or(spec.flute_depth)
    } else {
        flutes.iter().map(|(_, p)| sample_profile(p, 0.0)).sum::<f64>() / (n_seams as f64)
    };

    let m = section.vertices.len();
    let right_edge = section.right_edge;
    let inner_edges = if closed { m - right_edge } else { 0 };
    let heights = |range: &[crate::section::ProfileVertex]| {
        range
            .iter()
            .map(|v| v.y)
            .fold((f64::INFINITY, f64::NEG_INFINITY), |(lo, hi), y| (lo.min(y), hi.max(y)))
    };
    let shell = Shell {
        ctx: &ctx,
        strands,
        seams: pairs
            .iter()
            .zip(flutes)
            .zip(&seam_split_u)
            .map(|((&(left, right), (id, flute)), &split_u)| Seam {
                id,
                left,
                right,
                split_u,
                flute,
            })
            .collect(),
        outer_group,
        inner_group,
        right_edge,
        crown_rows: if has_parting {
            3
        } else if has_crown_dome_cap {
            2
        } else {
            0
        },
        inner_edges,
        outer_u: section.vertices[..=right_edge].iter().map(|v| v.u_s).collect(),
        inner_u: (0..=inner_edges)
            .map(|j| 1.0 - section.vertices[(right_edge + j) % m].u_s)
            .collect(),
        max_outer_y: heights(&section.vertices[..=right_edge]).1.max(0.1),
        min_inner_y: if closed {
            heights(&section.vertices[right_edge..]).0.min(-0.1)
        } else {
            0.0
        },
    };

    // Emit stations along `u_grid`, bridging welded canopy steps and manifoldly detaching seams.
    let mut sweep = RingSweep::new(&shell);
    let mut previous: Option<Station> = None;
    let mut handed_off = vec![false; n_strands];
    let mut handoffs: Vec<DetachedHandoff> = Vec::with_capacity(n_strands);
    let mut warnings = Vec::new();
    let mut seam_records: Vec<SeamRecord> = Vec::with_capacity(n_seams);
    let mut parting_record: Option<PartingRecord> = None;
    for &u in &u_grid {
        let station = sweep.station(&mut builder, u, previous.as_ref(), &handed_off);
        if let Some(previous) = &previous {
            bridge::bridge_strands(&shell, &mut builder, previous, &station, &handed_off);
            bridge::detach_seams(&shell, &mut builder, previous, &station, &mut seam_records);
        } else {
            let rings: Vec<ShellRing> = station.rings.iter().flatten().cloned().collect();
            if let Some(layout) = &order.parting {
                let (record, warning) = parting::cap_parted_crown_seam(
                    &shell,
                    &mut builder,
                    spec,
                    layout,
                    &rings,
                    &station.samples,
                    root_flute_avg,
                );
                parting_record = Some(record);
                warnings.extend(warning);
            } else if spec.cap_roots && closed {
                if spec.wrap {
                    caps::cap_wrapped_crown_dome(&shell, &mut builder, &rings, &station.samples);
                } else {
                    caps::cap_open_canopy_roots(&shell, &mut builder, &rings);
                }
            }
        }
        hand_off_locks(&shell, &station, &mut handed_off, &mut handoffs);
        previous = Some(station);
    }

    let mut totals = SweepTotals::new();
    sweep_locks(&shell, &mut builder, handoffs, &mut totals);

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let measured = measure(&ctx, &builder, n_seams, totals.forks.len());
    let mesh = builder.build()?;
    let polygons = mesh.polygon_count();
    let [min_uv_width_px_at_1k, min_uv1_width_px_at_1k] = totals.min_widths_px_at_1k();
    let report = CanopyReport {
        strands: n_strands,
        seams_welded: n_seams,
        splits: totals.forks.len(),
        wrap: spec.wrap,
        parted: has_parting,
        section: section.name.clone(),
        tip: spec.tip.clone(),
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k,
        min_uv1_width_px_at_1k,
        warnings,
        seams: measured_seams(seam_records, &measured),
        forks: totals.measured_forks(&measured),
        parting: parting_record,
        diagnostics: measured.sweep,
    };
    Ok((mesh, report))
}
