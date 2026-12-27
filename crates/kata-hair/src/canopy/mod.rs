//! Continuous sculpted upper-crown canopy shell whose seams open from `split_u` on into individual locks,
//! curved parting-seam (`root_seam`) crowns, and per-seam / longitudinal `flute_depth` sculpting.

mod caps;
mod flute;
mod grid;
mod order;
mod parting;
mod rings;

use kata_model::Mesh;

use self::flute::resolve_seam_flute_profiles;
use self::grid::plan_shell;
use self::order::{order_strands, seam_pairs};
use self::rings::Station;
use crate::blend::sample_profile;
use crate::builder::CardBuilder;
use crate::diag::{Measurement, measure};
use crate::findings::{Around, clearance, coarse, strand_name, strand_names};
use crate::report::{CanopyReport, PartingRecord, SeamRecord};
use crate::sheet::opening::SeamSchedule;
use crate::sheet::ring::LobeRing;
use crate::spec::CanopySpec;
use crate::station::{edge_regions, sample_segment};
use crate::sweep::{BranchState, SweepContext, SweepRing, SweepTotals, sweep_segment};
use crate::taper::guides;
use crate::uv::bands::{CleftBand, CleftSlot, StrandCanopyUv, build_canopy_uv_bands};

/// One root strand of the shell.
struct Strand {
    /// Index of the strand in guide order, as written to `face["curve_index"]`.
    id: i32,
    segment: usize,
    uv: StrandCanopyUv,
    root_regions: Vec<usize>,
    ints: Vec<i32>,
    /// Smooth group of each section strip once the strand is a separate lock.
    lock_groups: Vec<u32>,
    /// Seams on the left and right side.
    seams: [Option<usize>; 2],
    /// UV1 slots of the side walls below an opening seam, or beside the notch of an open parted crown.
    clefts: [Option<CleftSlot>; 2],
}

/// The weld between two neighboring strands.
struct Seam {
    /// Index of the seam in the authored per-seam order.
    id: u32,
    left: usize,
    right: usize,
    schedule: SeamSchedule,
}

/// Everything about the canopy shell that stays fixed while its rings are emitted.
struct Shell<'a> {
    ctx: &'a SweepContext<'a>,
    strands: Vec<Strand>,
    seams: Vec<Seam>,
    outer_group: u32,
    inner_group: u32,
    /// Ring rows between the crown's ridge or apex and the first ring.
    crown_rows: u32,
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
}

/// Collects every strand whose left and right seams are now both fully open.
fn hand_off_locks(station: &Station, handed_off: &mut [bool], handoffs: &mut Vec<DetachedHandoff>) {
    for (i, handed) in handed_off.iter_mut().enumerate() {
        let Some(ring) = station.rings[i].as_ref().filter(|ring| ring.is_free()) else {
            continue;
        };
        handoffs.push(DetachedHandoff {
            strand: i,
            start: SweepRing {
                points: ring.closed_loop(),
                station: station.index,
                v: station.u,
                s: ring.s,
                t: ring.t,
            },
        });
        *handed = true;
    }
}

/// Sweeps every detached lock from its lock-start ring down to its tip (including any late-u Y-splits).
fn sweep_locks(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    handoffs: Vec<DetachedHandoff>,
    clefts: &mut [CleftBand],
    totals: &mut SweepTotals,
) -> Result<(), String> {
    let ctx = shell.ctx;
    for handoff in handoffs {
        let strand = &shell.strands[handoff.strand];
        let uv = &strand.uv;
        let own_seams = strand.seams.iter().flatten().map(|&s| &shell.seams[s].schedule);
        let min_gap = own_seams
            .map(|schedule| schedule.min_ring_gap(ctx.spec.release_rings))
            .reduce(f64::min)
            .unwrap_or(0.0);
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
            start_vertex_idx: ctx.first_vertex_below(strand.segment, handoff.start.v + min_gap),
            start: Some(handoff.start),
            strip_groups: strand.lock_groups.clone(),
        };
        sweep_segment(
            ctx,
            builder,
            strand.segment,
            &state,
            &mut clefts[handoff.strand],
            totals,
        )
        .map_err(|error| {
            format!(
                "{}: {error}",
                strand_name(ctx.graph, ctx.segments[strand.segment].edge_indices[0], handoff.strand)
            )
        })?;
    }
    Ok(())
}

/// The seams in authored order, with the extremes measured on their faces.
fn seam_records(shell: &Shell<'_>, u_grid: &[f64], measured: &Measurement) -> Vec<SeamRecord> {
    let ctx = shell.ctx;
    let mut records: Vec<SeamRecord> = shell
        .seams
        .iter()
        .map(|seam| {
            let schedule = &seam.schedule;
            let strands = [seam.left, seam.right].map(|i| &shell.strands[i]);
            let [l, r] = strands.map(|strand| sample_segment(ctx, strand.segment, schedule.u_end));
            let [m_left, m_right] = strands.map(|strand| ctx.metres_per_u(strand.segment));
            let (left_rim, right_rim) = (ctx.section.vertices[0], ctx.section.vertices[ctx.section.right_edge]);
            let across = (l.s + r.s).try_normalize().unwrap_or(l.s);
            let rings = u_grid.iter().filter(|&&u| u > schedule.u_start && u <= schedule.u_end);
            let extremes = &measured.seams[seam.id as usize];
            SeamRecord {
                seam: seam.id,
                strands: strands.map(|strand| strand.id),
                split_u: schedule.u_start,
                release_end_u: schedule.u_end,
                release_len_m: (schedule.u_end - schedule.u_start) * f64::midpoint(m_left, m_right),
                release_clamped: schedule.clamped,
                rings_in_release: u32::try_from(rings.count()).unwrap_or(u32::MAX),
                gap_at_release_end_m: (r.section_point(left_rim) - l.section_point(right_rim)).dot(across),
                max_fold_deg: extremes.fold_deg,
                max_normal_step_m: extremes.normal_step_m,
                max_lateral_step_m: extremes.lateral_step_m,
            }
        })
        .collect();
    records.sort_by_key(|record| record.seam);
    records
}

/// Sweeps ordered adjacent guide curves as a continuous canopy shell (`u in [0, split_u]`) whose seams
/// open over a release length below `split_u` into individual locks.
///
/// Supports open fans, closed 360-degree rings (`wrap = true`), curved parting-seam (`root_seam`) crowns,
/// per-seam and longitudinal `flute_depth`, all `hair_cards` sections/tips, and downstream `out_degree >= 2`
/// Y-splits below `split_u`.
#[allow(clippy::too_many_lines, clippy::cast_precision_loss, clippy::similar_names)]
pub fn canopy(
    curves: &Mesh,
    spec: &CanopySpec,
    root_seam: Option<&Mesh>,
    around: Around<'_>,
) -> Result<(Mesh, CanopyReport), String> {
    let cards_spec = spec.cards();
    let resolved = cards_spec.resolve()?;
    if let Some(d) = spec.seam_depth_m
        && (!d.is_finite() || d < 0.0)
    {
        return Err("seam_depth_m must be finite and nonnegative".into());
    }

    let tip = resolved.tip.mode;
    let guides = guides(curves, &cards_spec, &resolved, |strand| {
        let own = spec
            .split_u_per_strand
            .as_ref()
            .and_then(|per| per.get(strand).copied());
        own.unwrap_or(spec.split_u)
    })?;
    let ctx = SweepContext::new(&guides, &cards_spec, resolved);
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
    let (uv_slots, _) = ctx.uv_slots(&root_segs)?;

    let mut builder = ctx.builder();
    let outer_group = builder.alloc_group();
    let inner_group = builder.alloc_group();
    let lock_groups = lock_strip_groups(&ctx, &mut builder, n_strands, outer_group, inner_group);
    let root_flute_avg = if flutes.is_empty() {
        spec.flute_depth_profile
            .as_ref()
            .and_then(|p| p.first().copied())
            .unwrap_or(spec.flute_depth)
    } else {
        flutes.iter().map(|(_, p)| sample_profile(p, 0.0)).sum::<f64>() / (n_seams as f64)
    };
    let (seam_ids, seam_plans): (Vec<u32>, Vec<_>) = pairs
        .iter()
        .zip(flutes)
        .map(|(&(l, r), (id, flute))| (id, ([root_segs[l], root_segs[r]], split_us[l].min(split_us[r]), flute)))
        .unzip();
    let (u_grid, schedules) = plan_shell(&ctx, &root_segs, seam_plans);
    let mut cleft_bands = Vec::with_capacity(n_strands);
    let strands: Vec<Strand> = lock_groups
        .into_iter()
        .enumerate()
        .map(|(i, lock_groups)| {
            let seams = seams_of[i];
            // A side needs a wall where its seam opens, and a free side of a parted crown one beside the notch.
            let wall_spans = seams.map(|seam| match seam {
                Some(s) if closed => Some([schedules[s].u_start, schedules[s].u_end]),
                None if closed && has_parting && spec.cap_roots => Some([0.0, 1.0]),
                _ => None,
            });
            let (uv, mut band) = build_canopy_uv_bands(
                &uv_slots[i],
                wall_spans.iter().flatten().count() + ctx.fork_walls(root_segs[i]),
                (spec.cap_roots || has_parting) && closed,
                ctx.has_capped_end(root_segs[i]),
                has_crown_dome_cap,
            );
            let clefts = wall_spans.map(|span| span.map(|span| band.take(span, builder.alloc_group())));
            cleft_bands.push(band);
            Strand {
                id: i32::try_from(order.strands[i]).unwrap_or(i32::MAX),
                segment: root_segs[i],
                uv,
                root_regions: edge_regions(&ctx, ctx.segments[root_segs[i]].edge_indices[0]),
                ints: ctx.segment_ints(root_segs[i]),
                lock_groups,
                seams,
                clefts,
            }
        })
        .collect();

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
            .zip(seam_ids)
            .zip(schedules)
            .map(|((&(left, right), id), schedule)| Seam {
                id,
                left,
                right,
                schedule,
            })
            .collect(),
        outer_group,
        inner_group,
        crown_rows: if has_parting {
            3
        } else if has_crown_dome_cap {
            2
        } else {
            0
        },
        max_outer_y: heights(&section.vertices[..=section.right_edge]).1.max(0.1),
        min_inner_y: if closed {
            heights(&section.vertices[section.right_edge..]).0.min(-0.1)
        } else {
            0.0
        },
    };

    let mut previous: Option<Station> = None;
    let mut handed_off = vec![false; n_strands];
    let mut handoffs: Vec<DetachedHandoff> = Vec::with_capacity(n_strands);
    let mut warnings = Vec::new();
    let mut parting_record: Option<PartingRecord> = None;
    for (index, &u) in (shell.crown_rows..).zip(&u_grid) {
        let station = shell.station(&mut builder, u, index, &handed_off);
        if let Some(previous) = &previous {
            shell.bridge(&mut builder, previous, &station, &handed_off);
            hand_off_locks(&station, &mut handed_off, &mut handoffs);
        } else if order.parting.is_none() && spec.cap_roots && closed {
            let rings: Vec<LobeRing> = station.rings.iter().flatten().cloned().collect();
            if spec.wrap {
                caps::cap_wrapped_crown_dome(&shell, &mut builder, &rings, &station.samples);
            } else {
                caps::cap_open_canopy_roots(&shell, &mut builder, &rings);
            }
        }
        // The crown takes over the direction of the shell between its first two rings.
        if let (Some(parting), Some(first), true) = (&order.parting, &previous, index == shell.crown_rows + 1) {
            let (record, warning) =
                parting::cap_parted_crown_seam(&shell, &mut builder, spec, parting, [first, &station], root_flute_avg);
            parting_record = Some(record);
            warnings.extend(warning);
        }
        previous = Some(station);
    }

    let mut totals = SweepTotals::new();
    sweep_locks(&shell, &mut builder, handoffs, &mut cleft_bands, &mut totals)?;

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let measured = measure(&ctx, &builder, n_seams, totals.forks.len());
    let names = strand_names(&ctx, &guide_segs);
    warnings.extend(coarse(names.iter().zip(&measured.turns), spec.max_turn_deg));
    let cover = clearance(&ctx, &builder, &names, around, &mut warnings)?;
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
        tip,
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k,
        min_uv1_width_px_at_1k,
        warnings,
        cover,
        seams: seam_records(&shell, &u_grid, &measured),
        forks: totals.measured_forks(&measured),
        parting: parting_record,
        diagnostics: measured.sweep,
    };
    Ok((mesh, report))
}
