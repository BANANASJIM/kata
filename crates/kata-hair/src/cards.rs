//! Strand-by-strand card sweep.

use kata_model::{Level, Mesh};

use crate::builder::split_cap_v_ranges;
use crate::diag::measure;
use crate::findings::{Around, strand_name, warnings};
use crate::report::CardsReport;
use crate::spec::CardsSpec;
use crate::sweep::{BranchState, SweepContext, SweepTotals, alloc_strip_groups, sweep_segment};
use crate::taper::guides;
use crate::uv::bands::CleftBand;

/// Sweeps directed-tree edge-curve `Geometry` IR into anime hair cards.
///
/// Supports closed 6-8-vert cross-sections, crease-split ridge normals, manifold `out_degree >= 2`
/// Y-splits, clean anime tips, dual UV0/UV1 (`single_row`, `atlas_rows`, `shared_slots`), `tangent`,
/// `flow`, `curve_u`, `curve_index`, `region/outer`, `region/inner`, and `morph/*` propagation.
///
/// The report warns of strands that run into what is `around` them.
#[allow(clippy::similar_names)]
pub fn cards(curves: &Mesh, spec: &CardsSpec, around: Around<'_>) -> Result<(Mesh, CardsReport), String> {
    let resolved = spec.resolve()?;
    let tip = resolved.tip.mode;
    let guides = guides(curves, spec, &resolved, |_| 0.0)?;
    let ctx = SweepContext::new(&guides, spec, resolved);
    let root_segs = ctx.root_segments();
    let (uv_slots, phys_aspects) = ctx.uv_slots(&root_segs)?;
    let buckets = ctx.section.strip_smooth_buckets();

    let mut builder = ctx.builder();
    let mut totals = SweepTotals::new();
    let mut max_aspect_distortion = 1.0_f64;

    for (ri, (&si, slot)) in root_segs.iter().zip(&uv_slots).enumerate() {
        let du = (slot.u0_range[1] - slot.u0_range[0]).max(1e-9);
        let dv = (slot.v0_range[1] - slot.v0_range[0]).max(1e-9);
        let uv_ar = dv / du;
        let phys_ar = phys_aspects[ri];
        let dist = (phys_ar / uv_ar).max(uv_ar / phys_ar);
        if dist > max_aspect_distortion {
            max_aspect_distortion = dist;
        }

        let (mut uv1_inner_v_range, uv1_root_cap_v, uv1_tip_cap_v) = split_cap_v_ranges(
            slot.uv1_v_range,
            ctx.section.closed && spec.cap_roots,
            ctx.has_capped_end(si),
        );
        let mut clefts = CleftBand::reserve(slot.uv1_inner_u, &mut uv1_inner_v_range, ctx.fork_walls(si));
        let state = BranchState {
            strand_index: i32::try_from(ri).unwrap_or(i32::MAX),
            u0_range: slot.u0_range,
            v0_range: slot.v0_range,
            uv1_outer_u: slot.uv1_outer_u,
            uv1_inner_u: slot.uv1_inner_u,
            uv1_v_range: slot.uv1_v_range,
            uv1_inner_v_range,
            uv1_root_cap_v,
            uv1_tip_cap_v,
            start: None,
            start_vertex_idx: 1,
            strip_groups: alloc_strip_groups(&mut builder, &buckets),
        };
        sweep_segment(&ctx, &mut builder, si, &state, &mut clefts, &mut totals).map_err(|error| {
            format!(
                "{}: {error}",
                strand_name(ctx.graph, ctx.segments[si].edge_indices[0], ri)
            )
        })?;
    }

    let outer_faces = builder.outer_face_count();
    let inner_faces = builder.inner_face_count();
    let measured = measure(&ctx, &builder, 0, totals.forks.len());
    let spans = curves.column(Level::Edge, "point").expect("validated guides").rows();
    let (warnings, cover) = warnings(&ctx, &root_segs, &builder, &measured, spans, around)?;
    let mesh = builder.build()?;
    let polygons = mesh.polygon_count();

    let [min_uv_width_px_at_1k, min_uv1_width_px_at_1k] = totals.min_widths_px_at_1k();
    let report = CardsReport {
        strands: root_segs.len(),
        segments: ctx.segments.len(),
        splits: totals.forks.len(),
        section: ctx.section.name,
        tip,
        uv_layout: spec.uv_layout.clone(),
        uv_density: spec.uv_density.clone(),
        polygons,
        outer_faces,
        inner_faces,
        min_uv_width_px_at_1k,
        min_uv1_width_px_at_1k,
        max_aspect_distortion,
        warnings,
        cover,
        forks: totals.measured_forks(&measured),
        diagnostics: measured.sweep,
    };
    Ok((mesh, report))
}
