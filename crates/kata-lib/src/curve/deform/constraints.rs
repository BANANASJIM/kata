//! Coupled length and inter-strand constraints at a cinch.

use glam::DVec3;

use super::{CurveGraph, GatherSpec, MIN_LEN, Scope};
use crate::curve::fair::restore_bracketed_run;
use crate::distance::closest_segments;

const LENGTH_PASSES: usize = 128;
const REBALANCE_INTERVAL: usize = 8;
const PACKING_PASSES: usize = 32;

/// Vertices with a fixed descendant cannot be restored by a root-to-tip pass.
fn bounded_vertices(graph: &CurveGraph, selected: &[bool]) -> Vec<bool> {
    let mut bounded: Vec<_> = selected.iter().map(|&on| !on).collect();
    for v in graph.topological_order().into_iter().rev() {
        bounded[v] = bounded[v] || graph.out_children(v).iter().any(|&child| bounded[child]);
    }
    bounded
}

fn reach(points: &mut [DVec3], original: &[DVec3], from: usize, to: usize) {
    let edge = original[to] - original[from];
    let direction = (points[to] - points[from]).try_normalize();
    points[to] = points[from] + direction.map_or(edge, |unit| unit * edge.length());
}

/// FABRIK, with the original configuration as a known feasible solution if the span is taut
/// or a nearly straight run does not converge within the iteration budget.
fn fit_span(points: &mut [DVec3], original: &[DVec3], span: &[usize], fixed_start: bool) -> bool {
    let start = span[0];
    let end = span[span.len() - 1];
    let rest: Vec<_> = span
        .windows(2)
        .map(|e| original[e[0]].distance(original[e[1]]))
        .collect();
    if !fixed_start || rest.iter().sum::<f64>() > original[start].distance(original[end]) + MIN_LEN {
        for pass in 1..=LENGTH_PASSES {
            points[end] = original[end];
            for edge in span.windows(2).rev() {
                reach(points, original, edge[1], edge[0]);
            }
            if !fixed_start {
                return true;
            }
            points[start] = original[start];
            for edge in span.windows(2) {
                reach(points, original, edge[0], edge[1]);
            }
            if points[end].distance(original[end]) <= MIN_LEN {
                points[end] = original[end];
                return true;
            }
            // Near full extension FABRIK alone converges slowly. Redistribute the residual
            // across the entire arch before fitting the individual links again.
            if pass.is_multiple_of(REBALANCE_INTERVAL) {
                points[end] = original[end];
                let mut scaled: Vec<_> = span.iter().map(|&v| points[v]).collect();
                restore_bracketed_run(&mut scaled, &rest, f64::EPSILON);
                for (&v, p) in span.iter().zip(scaled) {
                    points[v] = p;
                }
            }
        }
    }
    let changed = span.iter().any(|&v| points[v].distance(original[v]) > MIN_LEN);
    for &v in span {
        points[v] = original[v];
    }
    !changed
}

struct Sample {
    tree: usize,
    arc: f64,
    point: DVec3,
    exact: bool,
    movable: bool,
    push: DVec3,
}

/// A crossing is a point span [i, i]. Coplanar edges share their endpoint samples.
struct Section {
    samples: Vec<Sample>,
    spans: Vec<[usize; 2]>,
}

pub(super) struct Cinch<'a> {
    pub spec: &'a GatherSpec,
    pub scope: &'a Scope,
    pub original: &'a [DVec3],
    pub axis: DVec3,
    pub center: DVec3,
    pub slots: &'a [(DVec3, f64)],
    pub arc: &'a [f64],
    pub parameter: &'a [f64],
}

impl Cinch<'_> {
    fn restore_bounded(&self, graph: &mut CurveGraph, bounded: &[bool]) -> bool {
        if !bounded.iter().any(|&held| held) {
            return true;
        }
        // A fork on a path to a fixed child is a common anchor for all its incident runs.
        let fixed: Vec<_> = (0..bounded.len())
            .map(|v| {
                !self.scope.selected[v]
                    || (bounded[v] && (graph.out_degree(v) > 1 || (self.spec.pin_root && graph.in_deg[v] == 0)))
            })
            .collect();
        for (v, &pin) in fixed.iter().enumerate() {
            if pin {
                graph.positions[v] = self.original[v];
            }
        }
        let mut satisfied = true;
        for segment in graph.segments() {
            let mut start = 0;
            let line = segment.vertices;
            for end in 1..line.len() {
                if fixed[line[end]] {
                    if end > start + 1 || !fixed[line[start]] {
                        satisfied &= fit_span(
                            &mut graph.positions,
                            self.original,
                            &line[start..=end],
                            fixed[line[start]],
                        );
                    }
                    start = end;
                }
            }
        }
        satisfied
    }

    fn plane_coordinate(&self, point: DVec3) -> (f64, bool) {
        let height = (point - self.center).dot(self.axis);
        // Rounding can put an endpoint just off the plane. Keep the signed height
        // for interpolation even if the vertex also counts as a contact.
        let scale = point.abs().max(self.center.abs()).dot(self.axis.abs());
        (height, height.abs() <= f64::from(f32::EPSILON) * scale)
    }

    fn section(
        &self,
        edges: &[[usize; 2]],
        points: &[DVec3],
        movable: &[bool],
        coordinate: impl Fn(usize) -> (f64, bool),
    ) -> Section {
        let mut samples = Vec::new();
        let mut spans = Vec::new();
        let coordinates: Vec<_> = (0..points.len()).map(coordinate).collect();
        let vertex = |i: usize| Sample {
            tree: self.scope.tree[i],
            arc: self.arc[i],
            point: points[i],
            exact: coordinates[i].0 == 0.0,
            movable: movable[i],
            push: DVec3::ZERO,
        };
        let mut shared = vec![None; points.len()];
        let mut incident = vec![false; points.len()];
        for &[a, b] in edges {
            if !self.scope.selected[a] && !self.scope.selected[b] {
                continue;
            }
            // Both ends of a moving edge can touch the plane, even when only one can move.
            incident[a] = true;
            incident[b] = true;
            let (u, on_a) = coordinates[a];
            let (v, on_b) = coordinates[b];
            if on_a && on_b {
                spans.push([a, b].map(|i| {
                    *shared[i].get_or_insert_with(|| {
                        samples.push(vertex(i));
                        samples.len() - 1
                    })
                }));
            }
            let straddles = (u > 0.0 && v < 0.0) || (u < 0.0 && v > 0.0);
            if straddles {
                let t = u / (u - v);
                spans.push([samples.len(); 2]);
                samples.push(Sample {
                    tree: self.scope.tree[a],
                    arc: (self.arc[b] - self.arc[a]).mul_add(t, self.arc[a]),
                    point: points[a].lerp(points[b], t),
                    exact: true,
                    movable: movable[a] || movable[b],
                    push: DVec3::ZERO,
                });
            }
        }
        for (i, &(_, contact)) in coordinates.iter().enumerate() {
            if contact && incident[i] && shared[i].is_none() {
                spans.push([samples.len(); 2]);
                samples.push(vertex(i));
            }
        }
        Section { samples, spans }
    }

    fn separate(&self, section: &mut Section) -> f64 {
        let Section { samples, spans } = section;
        let mut gap = f64::INFINITY;
        for (index, &first) in spans.iter().enumerate() {
            let tree = samples[first[0]].tree;
            for &second in &spans[..index] {
                let other = samples[second[0]].tree;
                if tree == other || self.scope.reflected[tree] != self.scope.reflected[other] {
                    continue;
                }
                let [a, b] = first.map(|i| &samples[i]);
                let [c, d] = second.map(|i| &samples[i]);
                let (left_t, right_t, distance_sq) = closest_segments(a.point, b.point, c.point, d.point);
                let left = a.point.lerp(b.point, left_t);
                let right = c.point.lerp(d.point, right_t);
                gap = gap.min(distance_sq.sqrt());
                let delta = (left + a.push.lerp(b.push, left_t)) - (right + c.push.lerp(d.push, right_t));
                if delta.length() >= self.spec.min_clearance_m {
                    continue;
                }
                let across = delta - self.axis * delta.dot(self.axis);
                let direction = across
                    .try_normalize()
                    .unwrap_or_else(|| (self.slots[tree].0 - self.slots[other].0).normalize());
                // Leave room for the next float32 rounding in the direction of separation.
                let scale = left
                    .abs()
                    .max(right.abs())
                    .dot(direction.abs())
                    .max(self.spec.min_clearance_m);
                let target = f64::from(f32::EPSILON).mul_add(scale, self.spec.min_clearance_m);
                // Renormalize the share of the correction that can actually move.
                let weights = [
                    (first[0], 1.0 - left_t),
                    (first[1], left_t),
                    (second[0], right_t - 1.0),
                    (second[1], -right_t),
                ]
                .map(|(i, w)| (i, if samples[i].movable { w } else { 0.0 }));
                let total: f64 = weights.iter().map(|(_, weight)| weight.abs()).sum();
                if total > 0.0 {
                    let push = (target - across.length()) * direction;
                    for (i, weight) in weights {
                        samples[i].push += (weight / total) * push;
                    }
                }
            }
        }
        gap
    }

    pub(super) fn solve(
        &self,
        graph: &mut CurveGraph,
        lengths: &[f64],
        project: impl Fn(usize, DVec3, DVec3, f64) -> DVec3,
    ) -> Vec<String> {
        let bounded = bounded_vertices(graph, &self.scope.selected);
        let mut warnings = Vec::new();
        let mut satisfied = true;
        let clearance = self.spec.min_clearance_m;
        let movable: Vec<_> = self
            .scope
            .selected
            .iter()
            .zip(&graph.in_deg)
            .map(|(&selected, &incoming)| selected && !(self.spec.pin_root && incoming == 0))
            .collect();
        let mut emitted = Vec::new();
        for pass in 0..=PACKING_PASSES {
            if self.spec.preserve_length {
                satisfied &= self.restore_bounded(graph, &bounded);
                graph.restore_lengths_with(
                    lengths,
                    |v| !bounded[v],
                    |v, parent, candidate, rest| {
                        let candidate = if candidate == parent {
                            parent + self.axis * rest
                        } else {
                            candidate
                        };
                        if pass == 0 {
                            project(v, parent, candidate, rest)
                        } else {
                            candidate
                        }
                    },
                );
            }
            if clearance <= 0.0 {
                break;
            }

            // Score the positions to_mesh emits, but keep the length solver in f64.
            emitted.clear();
            emitted.extend(graph.positions.iter().map(|p| p.as_vec3().as_dvec3()));
            if emitted.iter().any(|p| !p.is_finite()) {
                warnings.push(
                    "curve_gather: min_clearance_m cannot be verified for positions outside float32 range".to_owned(),
                );
                break;
            }
            let mut tie = self.section(&graph.edges, &emitted, &movable, |i| {
                if self.spec.cinch_mode == "plane" {
                    self.plane_coordinate(self.original[i])
                } else {
                    let offset = self.parameter[i] - self.spec.gather_u;
                    (offset, offset == 0.0)
                }
            });
            let mut plane = self.section(&graph.edges, &emitted, &movable, |i| self.plane_coordinate(emitted[i]));
            let tie_gap = self.separate(&mut tie);
            let plane_gap = self.separate(&mut plane);
            if (tie_gap >= clearance && plane_gap >= clearance) || pass == PACKING_PASSES {
                let shortfalls = [(tie_gap, "the original tie"), (plane_gap, "the final plane crossing")]
                    .into_iter()
                    .filter(|(gap, _)| *gap < clearance)
                    .map(|(gap, location)| format!("Minimum gap {gap:.6} m at {location}."))
                    .collect::<Vec<_>>();
                if !shortfalls.is_empty() {
                    warnings.push(format!(
                        "curve_gather: min_clearance_m={clearance} could not be met. {} Widen the cinch or reduce clearance",
                        shortfalls.join(" ")
                    ));
                }
                if self.spec.cinch_mode == "plane"
                    && tie
                        .samples
                        .iter()
                        .any(|s| !plane.samples.iter().any(|p| p.tree == s.tree && (!s.exact || p.exact)))
                {
                    warnings.push("curve_gather: a strand no longer reaches the plane, so min_clearance_m cannot be verified there. Move the plane or allow length changes".to_owned());
                }
                break;
            }

            // Spread each correction along the arc so that one edge need not absorb the whole push.
            let mut pushes = vec![Vec::new(); graph.roots.len()];
            for sample in tie.samples.into_iter().chain(plane.samples) {
                if sample.push != DVec3::ZERO {
                    pushes[sample.tree].push((sample.arc, sample.push));
                }
            }
            for (i, point) in graph.positions.iter_mut().enumerate() {
                if movable[i] {
                    for &(arc, push) in &pushes[self.scope.tree[i]] {
                        let d = (self.arc[i] - arc) / clearance;
                        *point += push * (-0.5 * d * d).exp();
                    }
                }
            }
        }
        if !satisfied {
            warnings.push("curve_gather: kept the original shape of a fixed-end span to preserve edge lengths. Extend the selection or disable preserve_length".to_owned());
        }
        warnings
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::curve::deform::{GatherReport, curve_gather};

    fn gather_pair(
        y: f64,
        strands: [Vec<DVec3>; 2],
        selected: Option<&[bool]>,
        clearance: f64,
    ) -> (Vec<DVec3>, GatherReport) {
        let split = strands[0].len();
        let n = split + strands[1].len();
        let edges = (1..n).filter(|&i| i != split).map(|i| [i - 1, i]).collect();
        let mesh = CurveGraph::from_parts(
            strands.into_iter().flatten().collect(),
            vec![0.02; n],
            vec![0.005; n],
            vec![0.0; n],
            vec![DVec3::Z; n],
            true,
            edges,
            std::collections::BTreeMap::new(),
        )
        .expect("pair")
        .to_mesh()
        .expect("mesh");
        let spec: GatherSpec = serde_json::from_value(serde_json::json!({
            "center": [0, y, 0], "axis": [0, -1, 0], "cinch_mode": "plane", "radius_m": 0,
            "preserve_length": true, "min_clearance_m": clearance, "selected": selected,
        }))
        .expect("gather spec");
        let (result, report) = curve_gather(&mesh, &spec).expect("gather");
        (CurveGraph::from_mesh(&result).expect("result").positions, report)
    }

    #[test]
    fn an_isolated_fixed_root_on_the_plane_counts_at_every_scale() {
        for scale in [1e-5, 1.0, 1e5] {
            for tail in [false, true] {
                let line = |x: f64, heights: &[f64]| -> Vec<_> {
                    heights.iter().map(|&y| DVec3::new(x, y, 0.0) * scale).collect()
                };
                let first = if tail {
                    line(0.001, &[0., -0.3, -0.6])
                } else {
                    line(0.001, &[0., -0.3])
                };
                let second = first.len();
                let strands = [first, line(0.15, &[0.3, 0., -0.3])];
                let mut selected = vec![true; second + 3];
                selected[0] = false;
                selected[second] = false;
                let clearance = 0.04 * scale;
                let (all, reference) = gather_pair(0., strands.clone(), None, clearance);
                let (partial, report) = gather_pair(0., strands, Some(&selected), clearance);
                assert_eq!(partial[0], (DVec3::X * (0.001 * scale)).as_vec3().as_dvec3());
                assert_eq!(partial, all);
                assert_eq!(report.warnings, reference.warnings);
            }
        }
    }

    #[test]
    fn a_final_endpoint_deficit_is_reported_alongside_the_original_tie() {
        let strands = [-1.0, 1.0].map(|side| vec![DVec3::X * (side * 0.001), DVec3::new(side * 0.05, 0.0, 0.02)]);
        let (_, report) = gather_pair(0., strands, Some(&[false, true, false, true]), 0.04);
        assert!(report.warnings.iter().any(|s| s.contains("original tie")));
        assert!(report.warnings.iter().any(|s| s.contains("final plane crossing")));
    }

    #[test]
    fn coplanar_edges_keep_their_fixed_roots_in_the_clearance_check() {
        let strands = [
            vec![DVec3::new(0.090, 0.0, -0.073), DVec3::new(0.002, 0.0, -0.093)],
            vec![DVec3::new(0.051, 0.0, -0.039), DVec3::new(0.010, 0.0, -0.004)],
        ];
        let (all, report) = gather_pair(0.0, strands.clone(), None, 0.04);
        let (tips, partial) = gather_pair(0.0, strands, Some(&[false, true, false, true]), 0.04);
        assert_eq!(tips, all);
        assert_eq!(partial.warnings, report.warnings);
        let (_, _, gap_sq) = closest_segments(tips[0], tips[1], tips[2], tips[3]);
        assert!(gap_sq.sqrt() >= 0.04);
    }

    #[test]
    fn short_nearly_parallel_guides_clear_at_their_tips() {
        for length in [0.0001, 0.0002, 0.00025] {
            let strands =
                [-0.020_000_001, 0.020_000_001].map(|z| vec![DVec3::new(-length, 0.0, z), DVec3::new(0.0, 0.0, z)]);
            let (points, report) = gather_pair(0.0, strands, None, 0.04);
            assert!(points[1].distance(points[3]) >= 0.04);
            assert_eq!(report.warnings, Vec::<String>::new());
        }
    }

    #[test]
    fn grazing_crossings_survive_near_plane_endpoints_in_either_order() {
        let step = 2.0_f64.powi(-24);
        for y in [0.5, 0.0] {
            for reversed in [false, true] {
                let mut strands = [[-0.06, 0.08], [-0.12, 0.07]].map(|[a, b]| {
                    vec![
                        DVec3::new(a, y + step, 0.0),
                        DVec3::new(b, 2.0_f64.mul_add(-step, y), 0.0),
                    ]
                });
                if reversed {
                    strands.reverse();
                }
                let (points, report) = gather_pair(y, strands, None, 0.04);
                let crossing = |a: DVec3, b: DVec3| {
                    assert!(a.y > y && b.y < y);
                    a.lerp(b, (a.y - y) / (a.y - b.y))
                };
                let gap = crossing(points[0], points[1]).distance(crossing(points[2], points[3]));
                if gap < 0.04 {
                    assert!(
                        report
                            .warnings
                            .iter()
                            .any(|s| s.contains(&format!("Minimum gap {gap:.6} m at the final plane crossing")))
                    );
                }
            }
        }
    }

    #[test]
    fn rounded_plane_endpoint_cannot_hide_infeasible_clearance() {
        let strands = [-0.0001, 0.0001].map(|x| vec![DVec3::new(x, 0.61, 0.0), DVec3::new(x, 0.60, 0.0)]);
        let (points, report) = gather_pair(0.6, strands, None, 0.04);
        assert!(points[1].distance(points[3]) < 0.04);
        assert!(report.warnings.iter().any(|s| s.contains("Minimum gap")));
        assert!(report.warnings.iter().any(|s| s.contains("no longer reaches")));
    }

    #[test]
    fn coplanar_first_edge_includes_the_end_away_from_the_root() {
        for trailing in [false, true] {
            let strands = [-0.06, 0.06].map(|x| {
                let mut line = vec![DVec3::X * x, DVec3::ZERO];
                if trailing {
                    line.push(DVec3::NEG_Y * 0.2);
                }
                line
            });
            let (points, report) = gather_pair(0.0, strands, None, 0.04);
            assert!(points[1].distance(points[1 + points.len() / 2]) >= 0.04);
            assert_eq!(report.warnings, Vec::<String>::new());
        }
    }

    #[test]
    fn taut_span_requires_both_pins_to_prevent_bending() {
        let original = [DVec3::ZERO, DVec3::X, 2.0 * DVec3::X];
        let mut points = original;
        points[1].y = 1.0;
        assert!(!fit_span(&mut points, &original, &[0, 1, 2], true));
        assert_eq!(points, original);

        points[1].y = 1.0;
        assert!(fit_span(&mut points, &original, &[0, 1, 2], false));
        assert_eq!(points[2], original[2]);
        assert!(points[1].y > 0.0);
        for edge in points.windows(2) {
            assert!((edge[0].distance(edge[1]) - 1.0).abs() < MIN_LEN);
        }
    }

    #[test]
    fn slack_span_can_move_while_retaining_unequal_lengths() {
        let original = [DVec3::ZERO, DVec3::Y, DVec3::X];
        let mut points = [DVec3::ZERO, 0.8 * DVec3::Z, DVec3::X];
        assert!(fit_span(&mut points, &original, &[0, 1, 2], true));
        assert_eq!(points[0], original[0]);
        assert_eq!(points[2], original[2]);
        assert!(points[1].distance(DVec3::Z) < 2.0 * MIN_LEN);
    }
}
