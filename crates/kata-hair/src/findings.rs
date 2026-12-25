//! What a finished sweep tells its author, by the name of the strand.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::CurveGraph;
use kata_lib::signed_surface::SignedSurface;
use kata_model::Mesh;

use crate::builder::CardBuilder;
use crate::diag::Measurement;
use crate::report::{Extreme, Zone};
use crate::sweep::SweepContext;

/// Depth below the body's skin that still counts as lying on it.
const SKIN_M: f64 = 5e-4;
/// A strand is coarse where it turns by more than this many times `max_turn_deg` from one ring to the next.
const COARSE: f64 = 3.0;
/// Distance at which the middle of a card is held against the body.
const STEP_M: f64 = 2e-3;

/// The most specific region of each strand's first edge, or its number.
fn strand_names(graph: &CurveGraph, ctx: &SweepContext<'_>, strands: &[usize]) -> Vec<String> {
    strands
        .iter()
        .enumerate()
        .map(|(number, &segment)| {
            let edge = ctx.segments[segment].edge_indices[0];
            graph
                .edge_regions
                .iter()
                .filter(|(_, held)| held[edge])
                .min_by_key(|(_, held)| held.iter().filter(|&&h| h).count())
                .map_or_else(
                    || format!("strand {number}"),
                    |(name, _)| format!("strand {}", name.trim_start_matches("region/")),
                )
        })
        .collect()
}

/// Strands that fold over themselves or bend too tightly for their rings, and strands whose middle runs under the skin of
/// `body`. Strands may cross each other: layered hair does.
pub fn warnings(
    ctx: &SweepContext<'_>,
    strands: &[usize],
    builder: &CardBuilder,
    measured: &Measurement,
    max_turn_deg: Option<f64>,
    body: Option<&Mesh>,
) -> Result<Vec<String>, String> {
    let names = strand_names(ctx.graph, ctx, strands);
    let name = |strand: i32| usize::try_from(strand).map_or("strand", |i| names[i].as_str());
    let folded = &measured.folded;
    let mut out: Vec<String> = folded
        .iter()
        .map(|(&strand, first)| {
            format!(
                "{} folds over itself at {:.2} of its length: it bends more tightly than it is wide",
                name(strand),
                first.curve_u
            )
        })
        .collect();
    let limit = max_turn_deg.map_or(f64::INFINITY, |given| COARSE * given);
    let coarse = |turn: &&Extreme| turn.value > limit && !folded.contains_key(&turn.strand);
    out.extend(measured.turns.iter().filter(coarse).map(|turn| {
        format!(
            "{} turns {:.0} degrees from one ring to the next at {:.2} of its length: it bends too tightly for its width. \
             Curl it less, make it narrower or give it more points",
            name(turn.strand),
            turn.value,
            turn.curve_u
        )
    }));
    let Some(body) = body else {
        return Ok(out);
    };
    let skin = SignedSurface::from_region(body, None)?.surface;
    for (strand, middle) in middles(ctx, builder) {
        let depth = |&(point, u): &(DVec3, f64)| {
            let (height, _, _) = skin.signed_clearance(point)?;
            Some((-height, u))
        };
        // A root may sit in the scalp. What counts is where the strand goes back under it.
        let below: Vec<(f64, f64)> = middle.iter().filter_map(depth).collect();
        let Some(out_at) = below.iter().position(|&(depth, _)| depth <= SKIN_M) else {
            if !below.is_empty() {
                out.push(format!("{} lies inside the body over its whole length", name(strand)));
            }
            continue;
        };
        if let Some(&(depth, u)) = below[out_at..].iter().max_by(|a, b| a.0.total_cmp(&b.0))
            && depth > SKIN_M
        {
            out.push(format!(
                "{} goes {:.1} mm into the body at {u:.2} of its length",
                name(strand),
                depth * 1e3
            ));
        }
    }
    Ok(out)
}

/// The same line with a point at least every [`STEP_M`], since a card may cross the body between two of its rings.
fn filled(line: &[(DVec3, f64)]) -> Vec<(DVec3, f64)> {
    let mut out: Vec<(DVec3, f64)> = line.first().copied().into_iter().collect();
    for pair in line.windows(2) {
        let [(from, u), (to, v)] = [pair[0], pair[1]];
        let steps = (from.distance(to) / STEP_M).ceil().max(1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        for k in 1..=(steps as u32) {
            let t = f64::from(k) / steps;
            out.push((from.lerp(to, t), (v - u).mul_add(t, u)));
        }
    }
    out
}

/// Points down the middle of every strand's outer wall with their curve parameters, root to tip.
fn middles(ctx: &SweepContext<'_>, builder: &CardBuilder) -> BTreeMap<i32, Vec<(DVec3, f64)>> {
    let section = &ctx.section;
    let strip = (0..section.right_edge)
        .find(|&j| section.lateral(j + 1) >= 0.0)
        .unwrap_or(0);
    let [left, right] = [section.lateral(strip), section.lateral(strip + 1)];
    let share = -left / (right - left);
    let mut middles: BTreeMap<i32, Vec<(DVec3, f64)>> = BTreeMap::new();
    for face in builder.faces() {
        if !face.is_outer || face.tag.column as usize != strip || !matches!(face.tag.zone, Zone::Body | Zone::Tip) {
            continue;
        }
        // Strips run [a_j, b_j, b_j+1, a_j+1] from one ring to the next, or [a_j, apex, a_j+1] to the tip.
        let points: Vec<u64> = face.corners.iter().map(|corner| corner.point_id).collect();
        for (a, b) in [
            (points[0], points[points.len() - 1]),
            (points[1], points[points.len() - 2]),
        ] {
            let place = builder.point(a).lerp(builder.point(b), share);
            middles
                .entry(face.strand_index)
                .or_default()
                .push((place, f64::from(builder.point_u(a))));
        }
    }
    for middle in middles.values_mut() {
        middle.sort_by(|a, b| a.1.total_cmp(&b.1));
        *middle = filled(middle);
    }
    middles
}
