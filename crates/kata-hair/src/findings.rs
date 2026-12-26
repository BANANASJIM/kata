//! What a finished sweep tells its author, by the name of the strand.

use std::collections::BTreeMap;

use glam::DVec3;
use kata_lib::curve::CurveGraph;
use kata_lib::signed_surface::SignedSurface;
use kata_model::Mesh;

use crate::builder::CardBuilder;
use crate::cover::{Lines, check};
use crate::diag::Measurement;
use crate::report::{CoverReport, Zone};
use crate::sweep::SweepContext;

/// Depth below the body's skin that still counts as lying on it.
const SKIN_M: f64 = 5e-4;
/// A strand is coarse where it turns by more than this many times `max_turn_deg` from one ring to the next.
const COARSE: f64 = 3.0;
/// Depth below it that counts for the edge of a card, which hugs the body closer than its middle.
const RIM_M: f64 = 1e-3;
/// Up to this many strands with the same trouble are told one by one; of more, only the worst, and the names of the first.
pub const APART: usize = 3;
const LISTED: usize = 12;
/// Distance at which a line down a card is held against the body.
const STEP_M: f64 = 2e-3;

/// The most specific region of a strand's first edge, or its number.
pub fn strand_name(graph: &CurveGraph, edge: usize, number: usize) -> String {
    graph
        .edge_regions
        .iter()
        .filter(|(_, held)| held[edge])
        .min_by_key(|(_, held)| held.iter().filter(|&&h| h).count())
        .map_or_else(
            || format!("strand {number}"),
            |(name, _)| format!("strand {}", name.trim_start_matches("region/")),
        )
}

fn strand_names(ctx: &SweepContext<'_>, strands: &[usize]) -> Vec<String> {
    strands
        .iter()
        .enumerate()
        .map(|(number, &segment)| strand_name(ctx.graph, ctx.segments[segment].edge_indices[0], number))
        .collect()
}

/// Strands of the guides that bend too tightly for the rings `max_turn_deg` asks for, leaving out those that fold.
pub fn coarse(
    ctx: &SweepContext<'_>,
    strands: &[usize],
    measured: &Measurement,
    max_turn_deg: Option<f64>,
) -> Vec<String> {
    let limit = max_turn_deg.map_or(f64::INFINITY, |given| COARSE * given);
    let names = strand_names(ctx, strands);
    names
        .iter()
        .zip(&measured.turns)
        .filter(|(_, turn)| turn.value > limit && !measured.folded.contains_key(&turn.strand))
        .map(|(name, turn)| {
            format!(
                "{name} turns {:.0} degrees from one ring to the next at {:.2} of its length: it bends too tightly for \
                 its width. Curl it less, make it narrower or give it more points",
                turn.value, turn.curve_u
            )
        })
        .collect()
}

/// What the hair is held against: strands run over `body` and under `cover`, another layer of hair.
#[derive(Clone, Copy, Default)]
pub struct Around<'a> {
    pub body: Option<&'a Mesh>,
    pub cover: Option<&'a Mesh>,
}

/// Strands that fold over themselves or bend too tightly for their rings, strands that run under the skin of the body
/// and strands that lie outside the layer over them. Strands may cross each other: layered hair does.
pub fn warnings(
    ctx: &SweepContext<'_>,
    strands: &[usize],
    builder: &CardBuilder,
    measured: &Measurement,
    max_turn_deg: Option<f64>,
    around: Around<'_>,
) -> Result<(Vec<String>, Option<CoverReport>), String> {
    let names = strand_names(ctx, strands);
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
    out.extend(coarse(ctx, strands, measured, max_turn_deg));
    let section = &ctx.section;
    let middle = (0..section.right_edge)
        .find(|&j| section.lateral(j + 1) >= 0.0)
        .unwrap_or(0);
    let [left, right] = [section.lateral(middle), section.lateral(middle + 1)];
    let middles = lines(builder, middle, -left / (right - left));
    let mut rims = [lines(builder, 0, 0.0), lines(builder, section.right_edge - 1, 1.0)];
    for (strand, line) in rims.iter_mut().flatten() {
        look_like(line, &middles[strand]);
    }
    let held = Lines {
        middles: &middles,
        edges: &rims,
    };
    let covered = around.cover.map(|cover| check(cover, &held, name)).transpose()?;
    let covered = covered.map(|(report, told)| {
        out.extend(told);
        report
    });
    let Some(body) = around.body else {
        return Ok((out, covered));
    };
    let skin = SignedSurface::from_region(body, None)?.surface;
    let mut whole = Vec::new();
    let mut under: [Vec<(&str, Buried)>; 2] = Default::default();
    for (strand, line) in middles {
        let Some(found) = buried(&skin, &line, None) else {
            continue;
        };
        let Some(out_at) = found.out_at else {
            whole.push(name(strand));
            continue;
        };
        if found.depth > SKIN_M {
            under[0].push((name(strand), found));
        } else if let Some(edge) = rims
            .iter()
            .filter_map(|rim| buried(&skin, rim.get(&strand)?, Some(out_at)))
            .max_by(|a, b| a.depth.total_cmp(&b.depth))
            && edge.depth > RIM_M
        {
            under[1].push((name(strand), edge));
        }
    }
    if whole.len() > APART {
        out.push(format!(
            "{} lie inside the body over their whole length",
            listed(&whole)
        ));
    } else {
        out.extend(
            whole
                .iter()
                .map(|name| format!("{name} lies inside the body over its whole length")),
        );
    }
    for (found, [one, many]) in under.iter().zip([["goes", "go"], ["dips an edge", "dip an edge"]]) {
        if found.len() > APART {
            let names: Vec<&str> = found.iter().map(|&(name, _)| name).collect();
            out.extend(
                found
                    .iter()
                    .max_by(|a, b| a.1.depth.total_cmp(&b.1.depth))
                    .map(|(name, at)| {
                        format!(
                            "{} {many} into the body, {name} the furthest: {:.1} mm at {:.2} of its length",
                            listed(&names),
                            at.depth * 1e3,
                            at.u
                        )
                    }),
            );
        } else {
            out.extend(found.iter().map(|(name, at)| {
                format!(
                    "{name} {one} {:.1} mm into the body at {:.2} of its length",
                    at.depth * 1e3,
                    at.u
                )
            }));
        }
    }
    Ok((out, covered))
}

/// Names of strands in one phrase.
pub fn listed(names: &[&str]) -> String {
    let short: Vec<&str> = names
        .iter()
        .map(|name| name.trim_start_matches("strand "))
        .take(LISTED)
        .collect();
    let more = match names.len().saturating_sub(LISTED) {
        0 => String::new(),
        rest => format!(" and {rest} more"),
    };
    format!("{} strands ({}{more})", names.len(), short.join(", "))
}

/// How deep a line down a strand lies in the body, and the curve parameter there.
struct Buried {
    depth: f64,
    u: f64,
    /// Where it comes out of the scalp, or `None` if it never does.
    out_at: Option<f64>,
}

/// Where a line goes back under the skin, once it is out of it or past the parameter `from`.
fn buried(skin: &SignedSurface, line: &[Spot], from: Option<f64>) -> Option<Buried> {
    let below: Vec<(f64, f64)> = line
        .iter()
        .filter_map(|spot| skin.signed_clearance(spot.at).map(|(height, _, _)| (-height, spot.u)))
        .collect();
    let out = |&(depth, u): &(f64, f64)| from.map_or(depth <= SKIN_M, |from| u >= from);
    let out_at = below.iter().position(out);
    let (depth, u) = *below[out_at.unwrap_or(0)..].iter().max_by(|a, b| a.0.total_cmp(&b.0))?;
    Some(Buried {
        depth,
        u,
        out_at: out_at.map(|k| below[k].1),
    })
}

/// A point of a line down the outer wall of a strand.
#[derive(Clone, Copy)]
pub struct Spot {
    pub at: DVec3,
    /// Its curve parameter.
    pub u: f64,
    /// Where the wall looks.
    pub out: DVec3,
}

pub type Line = Vec<Spot>;

/// The same line with a point at least every [`STEP_M`], since a card may cross the body between two of its rings.
fn filled(line: &[Spot]) -> Line {
    let mut out: Line = line.first().copied().into_iter().collect();
    for pair in line.windows(2) {
        let [from, to] = [pair[0], pair[1]];
        let steps = (from.at.distance(to.at) / STEP_M).ceil().max(1.0);
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        for k in 1..=(steps as u32) {
            let t = f64::from(k) / steps;
            out.push(Spot {
                at: from.at.lerp(to.at, t),
                u: (to.u - from.u).mul_add(t, from.u),
                out: from.out.lerp(to.out, t),
            });
        }
    }
    out
}

/// Turns the spots of an edge, whose own wall looks sideways, to where the middle of the strand looks.
fn look_like(edge: &mut Line, middle: &Line) {
    if middle.is_empty() {
        return;
    }
    for spot in edge {
        let k = middle.partition_point(|other| other.u < spot.u).min(middle.len() - 1);
        spot.out = middle[k].out;
    }
}

/// Points down the outer wall of every strand, root to tip: `share` of the way from column `strip` of the section to the
/// next.
fn lines(builder: &CardBuilder, strip: usize, share: f64) -> BTreeMap<i32, Line> {
    let mut lines: BTreeMap<i32, Line> = BTreeMap::new();
    for face in builder.faces() {
        if !face.is_outer || face.tag.column as usize != strip || !matches!(face.tag.zone, Zone::Body | Zone::Tip) {
            continue;
        }
        // Strips run [a_j, b_j, b_j+1, a_j+1] from one ring to the next, or [a_j, apex, a_j+1] to the tip.
        let points: Vec<u64> = face.corners.iter().map(|corner| corner.point_id).collect();
        let [first, second, last] = [0, 1, points.len() - 1].map(|k| builder.point(points[k]));
        let out = (second - first).cross(last - first).normalize_or_zero();
        for (a, b) in [
            (points[0], points[points.len() - 1]),
            (points[1], points[points.len() - 2]),
        ] {
            lines.entry(face.strand_index).or_default().push(Spot {
                at: builder.point(a).lerp(builder.point(b), share),
                u: f64::from(builder.point_u(a)),
                out,
            });
        }
    }
    for line in lines.values_mut() {
        line.sort_by(|a, b| a.u.total_cmp(&b.u));
        *line = filled(line);
    }
    lines
}
