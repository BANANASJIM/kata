//! Turns guides into the curves a card is swept along: smooth between the given points, and narrow at the tip.

use std::collections::BTreeMap;

use kata_lib::curve::rmf::{ResampleSpec, curve_resample};
use kata_lib::curve::{CurveGraph, TAPER_FROM, TIP_WIDTH, to_f32};
use kata_lib::loft::step;
use kata_model::Mesh;

use crate::findings::strand_name;
use crate::section::{TipMode, hair_config};
use crate::spec::{CardsSpec, ResolvedSpec};

/// Relative difference up to which widths count as one.
const SAME: f32 = 1e-4;

/// Smoothly scales cross-section crest thickness near `u -> 0` according to `root_flatness` in `[0, 1]`.
#[must_use]
pub fn root_flat_factor(u: f64, root_flatness: f64) -> f64 {
    if root_flatness <= 0.0 {
        return 1.0;
    }
    let span = hair_config().taper.root_flat_span_u;
    let open = step(0.0, span, u);
    root_flatness.mul_add(-(1.0 - open), 1.0)
}

/// How a strand ends.
#[derive(Clone, Copy)]
pub struct TipShape {
    pub mode: TipMode,
    /// Share of its width that is left at the tip.
    pub left: f64,
}

impl TipShape {
    /// A point, or flat where some of the width is left.
    pub fn of(left: f64) -> Self {
        let mode = if left > 0.0 {
            TipMode::BluntCap
        } else {
            TipMode::WeldedPoint
        };
        Self { mode, left }
    }

    /// The end of a strand that says itself how much is left.
    fn with(self, left: f64) -> Self {
        if self.mode == TipMode::QuadChisel && left > 0.0 {
            Self { left, ..self }
        } else {
            Self::of(left)
        }
    }
}

/// Curves as the sweep follows them.
pub struct Guides {
    pub graph: CurveGraph,
    /// How the strand ends at each last point.
    pub tips: BTreeMap<usize, TipMode>,
}

/// The guides of `curves` as the sweep follows them.
///
/// A strand narrows if its width is one number or that of a surface it was cut from. Widths that were given point by
/// point are kept, unless `spec` or the strand itself asks for a tip. What a strand says of its own tip goes first.
/// `held[k]` is the parameter down to which the `k`-th strand keeps its full width in any case. All run in the middle of
/// their strands.
pub fn guides(
    curves: &Mesh,
    spec: &CardsSpec,
    resolved: &ResolvedSpec,
    held: impl Fn(usize) -> f64,
) -> Result<Guides, String> {
    let taper_cfg = hair_config().taper;
    let tip = resolved.tip;
    let from = spec.taper_from.unwrap_or(taper_cfg.full_share);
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
    let taper = Taper {
        tip,
        asked_width: spec.tip_width,
        asked_thickness: spec.tip_thickness,
        root_flatness: spec.root_flatness,
        from,
        asked: spec.tip_width.is_some() || spec.tip_thickness.is_some() || spec.taper_from.is_some(),
    };
    let tips = taper.apply(&mut graph, &held)?;
    if resolved.section.closed {
        // QuadChisel scales tip thickness by chisel_height during sweep, so sink the tip by that height.
        let mut restore = Vec::new();
        for (&last, &mode) in &tips {
            if mode == TipMode::QuadChisel {
                restore.push((last, graph.thicknesses[last]));
                graph.thicknesses[last] =
                    to_f32((f64::from(graph.thicknesses[last]) * taper_cfg.chisel_height).max(2e-4));
            }
        }
        graph.sink_to_middle();
        for (last, thickness) in restore {
            graph.thicknesses[last] = thickness;
        }
    }
    Ok(Guides { graph, tips })
}

struct Taper {
    tip: TipShape,
    from: f64,
    /// Share of the width that the author asked for at every tip.
    asked_width: Option<f64>,
    /// Optional independent share of thickness kept at every tip.
    asked_thickness: Option<f64>,
    /// Root crest flattening in `[0, 1]`.
    root_flatness: f64,
    /// Whether the author asked for it, so that it also narrows widths given point by point.
    asked: bool,
}

impl Taper {
    fn apply(&self, graph: &mut CurveGraph, held: &impl Fn(usize) -> f64) -> Result<BTreeMap<usize, TipMode>, String> {
        let taper_cfg = hair_config().taper;
        let (_, u) = graph.vertex_arc_parameters();
        if self.root_flatness > 0.0 {
            for (v, th) in graph.thicknesses.iter_mut().enumerate() {
                *th *= to_f32(root_flat_factor(u[v], self.root_flatness));
            }
        }
        let segments = graph.segments();
        let mut strand = vec![0; segments.len()];
        let mut roots = 0;
        let mut tips = BTreeMap::new();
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
            let own_from = graph.given(TAPER_FROM, last);
            let own_left = graph.given(TIP_WIDTH, last);
            let own = own_left.map_or(self.tip, |left| self.tip.with(left));
            // An outline says how the end narrows, so the card runs down to it as wide as it is.
            let TipShape { mode, left } = match graph.cut(last) {
                Some(_) => TipShape {
                    mode: TipMode::BluntCap,
                    left: own_left.or(self.asked_width).unwrap_or(1.0),
                },
                None if graph.widths[last] <= 0.0 && own_left.is_none() && own_from.is_none() => TipShape {
                    mode: TipMode::WeldedPoint,
                    left: 1.0,
                },
                None => own,
            };
            tips.insert(last, mode);
            let th_left = self.asked_thickness.unwrap_or(left);
            if left >= 1.0 && th_left >= 1.0 {
                if own_from.is_some() {
                    let why = if graph.cut(last).is_some() {
                        "its `cut` goes across the whole width; give it a `tip_width` below 1 to narrow it as well"
                    } else {
                        "its tip keeps its whole width; give it a `tip_width` below 1, or 0 for a point"
                    };
                    return Err(format!(
                        "{} gives `taper_from`, but {why}",
                        strand_name(graph, segment.edge_indices[0], strand[i])
                    ));
                }
                continue;
            }
            let asked = self.asked || own_from.is_some() || own_left.is_some();
            let whole = graph.is_untapered(last);
            if !(asked || whole || wide - narrow <= SAME * wide) {
                continue;
            }
            let start = own_from
                .unwrap_or(self.from)
                .max(u[segment.vertices[0]])
                .max(held(strand[i]));
            let chisel = mode == TipMode::QuadChisel;
            let w_end = if chisel { left.max(taper_cfg.chisel_width) } else { left };
            let th_end = if chisel {
                th_left.max(taper_cfg.chisel_height)
            } else {
                th_left
            };
            for &v in &segment.vertices {
                // The chisel itself takes its share of the full size at the tip.
                if u[v] > start && !(chisel && v == last) {
                    let t = (u[v] - start) / (1.0 - start);
                    let w_factor = to_f32((1.0 - w_end).mul_add(-t * t, 1.0));
                    let th_factor = to_f32((1.0 - th_end).mul_add(-t * t, 1.0));
                    graph.widths[v] *= w_factor;
                    graph.thicknesses[v] *= th_factor;
                }
            }
        }
        Ok(tips)
    }
}
