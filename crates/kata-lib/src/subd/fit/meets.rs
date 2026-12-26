//! Coupled same-mesh limit-curve contact constraints (`seal` and `clear`).
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeSet;

use super::{Cage, Goal, Grid, Row, apply, lines, outer, pull_weight, regularize::Fans};
use crate::subd::{Surface, blend};
use crate::topology::edge_key;

/// Extra normal-direction stiffness multiplier when sealing curves approach or cross zero gap.
const SEAL_CROSS_BOOST: f64 = 3.0;
/// Normal-direction stiffness multiplier for active one-sided clearance terms.
const CLEAR_PULL_SCALE: f64 = 2.0;

#[derive(Clone, Copy, Default, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum Mode {
    #[default]
    Seal,
    Clear,
}

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    pub(super) a: Vec<usize>,
    pub(super) b: Vec<usize>,
    #[serde(default)]
    pub(super) gap_m: f64,
    pub(super) tolerance_m: Option<f64>,
    #[serde(default)]
    pub(super) mode: Mode,
}

pub(super) struct Pair {
    pub(super) row_a: Row,
    pub(super) row_b: Row,
    pub(super) row_diff: Row,
    /// Unit direction pointing from `b` toward `a` on the start surface.
    pub(super) normal: DVec3,
    pub(super) tolerance: f64,
    pub(super) pull: f64,
}

pub(super) struct Meet {
    pub(super) mode: Mode,
    pub(super) gap_m: f64,
    pub(super) pairs: Vec<Pair>,
}

fn validate_chain(
    vertices: &[usize],
    cage: &Cage,
    edges: &BTreeSet<(usize, usize)>,
    label: &str,
) -> Result<Vec<usize>, String> {
    if vertices.len() < 2 {
        return Err(format!("{label} needs a chain of at least two cage points"));
    }
    let controls = cage.controls(vertices)?;
    for pair in controls.windows(2) {
        if !edges.contains(&edge_key(pair[0], pair[1])) {
            return Err(format!(
                "{label}: consecutive points {}-{} are not connected by a cage edge",
                cage.point_ids[pair[0]], cage.point_ids[pair[1]]
            ));
        }
    }
    Ok(controls)
}

fn orient_pair(a: &[usize], b: &mut Vec<usize>, x: &[DVec3]) {
    let closed_a = a.first() == a.last() && a.len() >= 3;
    let closed_b = b.first() == b.last() && b.len() >= 3;
    if closed_a && closed_b {
        let ring_a = &a[..a.len() - 1];
        let ring_b = &b[..b.len() - 1];
        let mut best_cost = f64::INFINITY;
        let mut best_seq = Vec::new();
        for reversed in [false, true] {
            let candidate: Vec<usize> = if reversed {
                ring_b.iter().rev().copied().collect()
            } else {
                ring_b.to_vec()
            };
            for shift in 0..candidate.len() {
                let mut rotated = candidate.clone();
                rotated.rotate_left(shift);
                let cost: f64 = (0..ring_a.len())
                    .map(|k| {
                        let j = (k * rotated.len()) / ring_a.len();
                        x[ring_a[k]].distance_squared(x[rotated[j]])
                    })
                    .sum();
                if cost < best_cost {
                    best_cost = cost;
                    best_seq = rotated;
                }
            }
        }
        if !best_seq.is_empty() {
            let first = best_seq[0];
            best_seq.push(first);
            *b = best_seq;
        }
        return;
    }
    let same = x[a[0]].distance(x[b[0]]) + x[*a.last().expect("nonempty")].distance(x[*b.last().expect("nonempty")]);
    let rev = x[a[0]].distance(x[*b.last().expect("nonempty")]) + x[*a.last().expect("nonempty")].distance(x[b[0]]);
    if rev < same {
        b.reverse();
    }
}

pub(super) type ChainPair = (Vec<usize>, Vec<usize>);

pub(super) fn resolve_chains(specs: &[Spec], cage: &Cage) -> Result<Vec<ChainPair>, String> {
    if specs.is_empty() {
        return Ok(Vec::new());
    }
    let edges = cage.edges();
    let mut out = Vec::with_capacity(specs.len());
    for (index, spec) in specs.iter().enumerate() {
        let label = format!("meets[{index}]");
        if !spec.gap_m.is_finite() || spec.gap_m < 0.0 {
            return Err(format!("{label}: gap_m must be finite and nonnegative"));
        }
        if spec.tolerance_m.is_some_and(|t| !t.is_finite() || t <= 0.0) {
            return Err(format!("{label}: tolerance_m must be finite and positive"));
        }
        let a = validate_chain(&spec.a, cage, &edges, &format!("{label}.a"))?;
        let mut b = validate_chain(&spec.b, cage, &edges, &format!("{label}.b"))?;
        let edges_a: BTreeSet<_> = a.windows(2).map(|e| edge_key(e[0], e[1])).collect();
        let edges_b: BTreeSet<_> = b.windows(2).map(|e| edge_key(e[0], e[1])).collect();
        if !edges_a.is_disjoint(&edges_b) {
            return Err(format!("{label}: chains a and b must not share edges"));
        }
        orient_pair(&a, &mut b, &cage.positions);
        out.push((a, b));
    }
    Ok(out)
}

fn arc_fractions(samples: &[usize], surface: &Surface, rest: &[DVec3]) -> Vec<f64> {
    let mut dists = Vec::with_capacity(samples.len());
    dists.push(0.0);
    let mut prev = apply(&surface.rows[samples[0]], rest);
    for &s in &samples[1..] {
        let cur = apply(&surface.rows[s], rest);
        dists.push(dists.last().copied().unwrap_or(0.0) + prev.distance(cur));
        prev = cur;
    }
    let total = dists.last().copied().unwrap_or(0.0);
    if total <= 0.0 {
        let denom = (samples.len().saturating_sub(1)).max(1) as f64;
        return (0..samples.len()).map(|k| k as f64 / denom).collect();
    }
    dists.into_iter().map(|d| d / total).collect()
}

fn interpolated_row(u: f64, fracs: &[f64], samples: &[usize], surface: &Surface) -> Row {
    if u <= 0.0 || samples.len() == 1 {
        return surface.rows[samples[0]].clone();
    }
    let last = samples.len() - 1;
    if u >= 1.0 {
        return surface.rows[samples[last]].clone();
    }
    let hi = fracs.partition_point(|&f| f < u).clamp(1, last);
    let lo = hi - 1;
    let span = fracs[hi] - fracs[lo];
    let alpha = if span > 0.0 {
        ((u - fracs[lo]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    blend([
        (1.0 - alpha, &surface.rows[samples[lo]]),
        (alpha, &surface.rows[samples[hi]]),
    ])
}

fn diff_row(row_a: &Row, row_b: &Row) -> Row {
    blend([(1.0, row_a), (-1.0, row_b)])
        .into_iter()
        .filter(|&(_, w)| w.abs() > 1e-12)
        .collect()
}

fn chain_side_vector(chain: &[usize], cage: &Cage, rest: &[DVec3]) -> DVec3 {
    let fans = Fans::new(&cage.faces, cage.first.len());
    let chain_set: BTreeSet<usize> = chain.iter().copied().collect();
    let mut sum = DVec3::ZERO;
    for &i in chain {
        for &j in fans.neighbors(i) {
            if !chain_set.contains(&j) {
                sum += rest[j] - rest[i];
            }
        }
    }
    sum
}

fn fallback_normal(chain_a: &[usize], chain_b: &[usize], cage: &Cage, rest: &[DVec3]) -> DVec3 {
    let tangent = (rest[*chain_a.last().expect("nonempty")] - rest[chain_a[0]]).normalize_or_zero();
    let side = chain_side_vector(chain_a, cage, rest) - chain_side_vector(chain_b, cage, rest);
    let perp = side - tangent * side.dot(tangent);
    perp.try_normalize()
        .or_else(|| side.try_normalize())
        .unwrap_or(DVec3::Y)
}

impl Goal<'_> {
    pub(super) fn build_meets(&self, grid: &Grid) -> Vec<Meet> {
        if self.settings.meets.is_empty() {
            return Vec::new();
        }
        let edge = self.edge * self.whole.size;
        let mut out = Vec::with_capacity(self.settings.meets.len());
        for (idx, (spec, (chain_a, chain_b))) in self.settings.meets.iter().zip(&self.meet_chains).enumerate() {
            let samples_a = &grid.surface.chains[grid.meet_chain_start + 2 * idx];
            let samples_b = &grid.surface.chains[grid.meet_chain_start + 2 * idx + 1];
            let raw_rows: Vec<(Row, Row)> = if samples_a.len() == samples_b.len() {
                samples_a
                    .iter()
                    .zip(samples_b)
                    .map(|(&sa, &sb)| (grid.surface.rows[sa].clone(), grid.surface.rows[sb].clone()))
                    .collect()
            } else {
                let fa = arc_fractions(samples_a, &grid.surface, &self.rest);
                let fb = arc_fractions(samples_b, &grid.surface, &self.rest);
                if samples_a.len() >= samples_b.len() {
                    samples_a
                        .iter()
                        .zip(&fa)
                        .map(|(&sa, &u)| {
                            (
                                grid.surface.rows[sa].clone(),
                                interpolated_row(u, &fb, samples_b, &grid.surface),
                            )
                        })
                        .collect()
                } else {
                    samples_b
                        .iter()
                        .zip(&fb)
                        .map(|(&sb, &u)| {
                            (
                                interpolated_row(u, &fa, samples_a, &grid.surface),
                                grid.surface.rows[sb].clone(),
                            )
                        })
                        .collect()
                }
            };

            let mut normals: Vec<Option<DVec3>> = raw_rows
                .iter()
                .map(|(ra, rb)| {
                    let d = apply(ra, &self.rest) - apply(rb, &self.rest);
                    (d.length() > 1e-9).then(|| d.normalize())
                })
                .collect();
            let default_n = fallback_normal(chain_a, chain_b, self.cage, &self.rest);
            let known: Vec<(usize, DVec3)> = normals
                .iter()
                .enumerate()
                .filter_map(|(k, n)| n.map(|v| (k, v)))
                .collect();
            for (k, slot) in normals.iter_mut().enumerate() {
                if slot.is_none() {
                    *slot = known
                        .iter()
                        .min_by_key(|(j, _)| j.abs_diff(k))
                        .map_or(Some(default_n), |&(_, v)| Some(v));
                }
            }

            let n_active = raw_rows
                .iter()
                .filter(|(ra, rb)| !diff_row(ra, rb).is_empty())
                .count()
                .max(1) as f64;
            let chain_len = chain_a
                .windows(2)
                .map(|e| self.rest[e[0]].distance(self.rest[e[1]]))
                .sum::<f64>();
            let sample_weight = (chain_len / edge / n_active).max(1.0 / n_active);

            let mut pairs = Vec::new();
            for ((row_a, row_b), normal) in raw_rows.into_iter().zip(normals) {
                let row_diff = diff_row(&row_a, &row_b);
                if row_diff.is_empty() {
                    continue;
                }
                let local_edge = f64::midpoint(self.edge_at(&row_a), self.edge_at(&row_b));
                let tolerance = spec
                    .tolerance_m
                    .or(self.settings.tolerance_m)
                    .unwrap_or(local_edge * lines::TOLERANCE);
                let pull = pull_weight(edge, tolerance) * sample_weight;
                pairs.push(Pair {
                    row_a,
                    row_b,
                    row_diff,
                    normal: normal.unwrap_or(default_n),
                    tolerance,
                    pull,
                });
            }
            out.push(Meet {
                mode: spec.mode,
                gap_m: spec.gap_m,
                pairs,
            });
        }
        out
    }

    pub(super) fn meet_terms(&self, meets: &[Meet], x: &[DVec3], firm: &[Vec<f64>]) -> Vec<(Row, DMat3, DVec3)> {
        let mut terms = Vec::new();
        for (meet, firms) in meets.iter().zip(firm) {
            for (pair, &f) in meet.pairs.iter().zip(firms) {
                let diff = apply(&pair.row_diff, x);
                let signed_gap = diff.dot(pair.normal);
                match meet.mode {
                    Mode::Seal => {
                        let boost = if signed_gap < meet.gap_m { SEAL_CROSS_BOOST } else { 1.0 };
                        let metric = (DMat3::IDENTITY + outer(pair.normal) * boost) * (pair.pull * f);
                        terms.push((pair.row_diff.clone(), metric, pair.normal * meet.gap_m));
                    }
                    Mode::Clear => {
                        if signed_gap < meet.gap_m {
                            let metric = outer(pair.normal) * (pair.pull * f * CLEAR_PULL_SCALE);
                            terms.push((pair.row_diff.clone(), metric, pair.normal * meet.gap_m));
                        }
                    }
                }
            }
        }
        self.both_sides(&mut terms);
        terms
    }

    pub(super) fn meets_report(&self, grid: &Grid, x: &[DVec3]) -> Value {
        let meets = self.build_meets(grid);
        let entries: Vec<Value> = meets
            .iter()
            .map(|meet| {
                let mut min_signed_gap = f64::INFINITY;
                let mut max_gap = 0_f64;
                let mut max_violation = 0_f64;
                let mut crossings = 0_usize;
                for pair in &meet.pairs {
                    let pa = apply(&pair.row_a, x);
                    let pb = apply(&pair.row_b, x);
                    let diff = pa - pb;
                    let signed = diff.dot(pair.normal);
                    let gap = diff.length();
                    let violation = match meet.mode {
                        Mode::Seal => (diff - pair.normal * meet.gap_m).length(),
                        Mode::Clear => (meet.gap_m - signed).max(0.0),
                    };
                    let rounding = f64::from(f32::EPSILON) * pa.length().max(pb.length()).max(1.0) * 4.0;
                    if signed < -rounding {
                        crossings += 1;
                    }
                    min_signed_gap = min_signed_gap.min(signed);
                    max_gap = max_gap.max(gap);
                    max_violation = max_violation.max(violation);
                }
                if meet.pairs.is_empty() {
                    min_signed_gap = 0.0;
                }
                json!({
                    "mode": meet.mode,
                    "gap_m": meet.gap_m,
                    "samples": meet.pairs.len(),
                    "min_signed_gap_m": min_signed_gap,
                    "max_gap_m": max_gap,
                    "max_violation_m": max_violation,
                    "crossings": crossings,
                })
            })
            .collect();
        json!(entries)
    }
}

pub(super) fn tighten(meets: &[Meet], x: &[DVec3], firm: &mut [Vec<f64>], still: bool) -> bool {
    let mut any_short = false;
    for (meet, firms) in meets.iter().zip(firm.iter_mut()) {
        for (pair, f) in meet.pairs.iter().zip(firms.iter_mut()) {
            let diff = apply(&pair.row_diff, x);
            let violation = match meet.mode {
                Mode::Seal => (diff - pair.normal * meet.gap_m).length(),
                Mode::Clear => (meet.gap_m - diff.dot(pair.normal)).max(0.0),
            };
            any_short |= lines::tighten(f, violation / pair.tolerance, pair.pull, still);
        }
    }
    any_short
}
