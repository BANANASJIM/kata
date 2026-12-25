//! Turns guides into the curves a card is swept along: smooth between the given points, and narrow at the tip.

use kata_lib::curve::rmf::{ResampleSpec, curve_resample};
use kata_lib::curve::{CurveGraph, UNTAPERED, to_f32};
use kata_model::{Mesh, Values};

use crate::section::{CHISEL_WIDTH, TipMode};
use crate::spec::CardsSpec;

/// Share of the length over which a strand keeps its width by default.
const FULL_SHARE: f64 = 0.5;
/// Relative difference up to which widths count as one.
const SAME: f32 = 1e-4;

/// The guides of `curves` as the sweep follows them.
///
/// A strand narrows if its width is one number or that of a surface it was cut from. Widths that were given point by
/// point are kept, unless `spec` asks for a tip. `held[k]` is the parameter down to which the `k`-th strand keeps its full
/// width in any case.
pub fn guides(
    curves: &Mesh,
    spec: &CardsSpec,
    tip: TipMode,
    held: impl Fn(usize) -> f64,
) -> Result<CurveGraph, String> {
    let from = spec.taper_from.unwrap_or(FULL_SHARE);
    let smooth = spec
        .max_turn_deg
        .map(|max_turn_deg| {
            curve_resample(
                curves,
                &ResampleSpec {
                    step_m: None,
                    count: None,
                    curvature_weight: 0.0,
                    max_turn_deg: Some(max_turn_deg),
                    interpolation: "catmull_rom".into(),
                    recompute_normals: false,
                    keep_points: Some(from),
                },
            )
        })
        .transpose()?;
    let mut graph = CurveGraph::from_mesh(smooth.as_ref().map_or(curves, |(mesh, _)| mesh))?;
    let left = spec.tip_left(tip);
    if left < 1.0 {
        let asked = spec.tip_width.is_some() || spec.taper_from.is_some();
        Taper { tip, left, from, asked }.apply(&mut graph, &held);
    }
    Ok(graph)
}

struct Taper {
    tip: TipMode,
    /// Share of the width that is left at the tip.
    left: f64,
    from: f64,
    /// Whether the author asked for it, so that it also narrows widths given point by point.
    asked: bool,
}

impl Taper {
    fn apply(&self, graph: &mut CurveGraph, held: &impl Fn(usize) -> f64) {
        let (_, u) = graph.vertex_arc_parameters();
        let segments = graph.segments();
        let untapered: Option<Vec<f32>> =
            graph
                .extra_point_attrs
                .get(UNTAPERED)
                .and_then(|column| match &column.values {
                    Values::F32(values) => Some(values.to_vec()),
                    Values::I32(_) => None,
                });
        let mut strand = vec![0; segments.len()];
        let mut roots = 0;
        for (i, segment) in segments.iter().enumerate() {
            if let Some(parent) = segment.parent_segment {
                strand[i] = strand[parent];
            } else {
                strand[i] = roots;
                roots += 1;
            }
            let last = segment.vertices[segment.vertices.len() - 1];
            if graph.out_degree(last) > 0 {
                continue;
            }
            // The first vertex of a child is the junction, which has the trunk's size.
            let own = &segment.vertices[usize::from(segment.parent_segment.is_some())..];
            let [narrow, wide] = own
                .iter()
                .map(|&v| graph.widths[v])
                .fold([f32::MAX, 0.0], |[low, high], w| [low.min(w), high.max(w)]);
            let whole = untapered.as_ref().is_some_and(|marks| marks[last] > 0.5);
            if !(self.asked || whole || wide - narrow <= SAME * wide) {
                continue;
            }
            let start = self.from.max(u[segment.vertices[0]]).max(held(strand[i]));
            let chisel = self.tip == TipMode::QuadChisel;
            let end = if chisel { self.left.max(CHISEL_WIDTH) } else { self.left };
            for &v in &segment.vertices {
                // The chisel itself takes its share of the full size at the tip.
                if u[v] > start && !(chisel && v == last) {
                    let t = (u[v] - start) / (1.0 - start);
                    let factor = to_f32((1.0 - end).mul_add(-t * t, 1.0));
                    graph.widths[v] *= factor;
                    graph.thicknesses[v] *= factor;
                }
            }
        }
    }
}
