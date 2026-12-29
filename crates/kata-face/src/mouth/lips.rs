use glam::DVec3;
use kata_lib::intersect::{self_intersecting_faces, surface};
use kata_model::Mesh;
use serde::Serialize;
use std::collections::VecDeque;

use super::{
    data::{Design, Line, LipPair, LipSpec},
    frame::MouthFrame,
    opening::MouthOpening,
};
use crate::{Error, input};

pub const REST: &str = "rest";

/// Cubic Hermite smoothstep falloff from 1 at d=0 to 0 at d>=1.
#[must_use]
pub fn falloff(distance: f64) -> f64 {
    let s = (1.0 - distance).max(0.0);
    s * s * (3.0 - 2.0 * s)
}

/// Cumulative horizontal-dominated parameter in `[0, 1]` along a lip chain from right (-X) to left (+X).
#[must_use]
pub fn chain_params(points: &[DVec3], right: DVec3) -> Vec<f64> {
    if points.len() <= 1 {
        return vec![0.0; points.len()];
    }
    let mut s = vec![0.0_f64; points.len()];
    for i in 1..points.len() {
        let step = (points[i] - points[i - 1]).dot(right).abs().max(1e-6);
        s[i] = s[i - 1] + step;
    }
    let total = s.last().copied().expect("nonempty").max(1e-9);
    for v in &mut s {
        *v /= total;
    }
    s
}

/// Evaluate a polyline at normalized parameter `t in [0, 1]`.
#[must_use]
pub fn eval_polyline(params: &[f64], points: &[DVec3], t: f64) -> DVec3 {
    let t = t.clamp(0.0, 1.0);
    let idx = params.partition_point(|&u| u <= t).clamp(1, params.len() - 1);
    let span = params[idx] - params[idx - 1];
    let f = if span > 1e-12 {
        ((t - params[idx - 1]) / span).clamp(0.0, 1.0)
    } else {
        0.0
    };
    points[idx - 1].lerp(points[idx], f)
}

/// Topological upper/lower side ownership and nearest rim influence for every mesh vertex around the mouth.
pub struct MouthField {
    /// For each affected vertex: `(vertex, upper_chain_weight, lower_chain_weight, upper_param, lower_param, weight)`.
    pub entries: Vec<FieldEntry>,
    pub pinned: Vec<bool>,
}

#[derive(Clone, Copy, Debug)]
pub struct FieldEntry {
    pub vertex: usize,
    /// Weight in `[0, 1]` attributing this vertex to the upper lip (1.0) vs lower lip (0.0).
    pub upper_share: f64,
    pub upper_t: f64,
    pub lower_t: f64,
    pub weight: f64,
}

fn mesh_adjacency(mesh: &Mesh) -> Vec<Vec<usize>> {
    let mut adj = vec![Vec::new(); mesh.positions.len()];
    for tri in mesh.indices.iter() {
        for k in 0..3 {
            let a = tri[k] as usize;
            let b = tri[(k + 1) % 3] as usize;
            if a != b {
                if !adj[a].contains(&b) {
                    adj[a].push(b);
                }
                if !adj[b].contains(&a) {
                    adj[b].push(a);
                }
            }
        }
    }
    adj
}

fn bfs_hops(adj: &[Vec<usize>], seeds: &[usize], blocked: &[bool]) -> Vec<u32> {
    let mut dist = vec![u32::MAX; adj.len()];
    let mut queue = VecDeque::new();
    for &s in seeds {
        dist[s] = 0;
        queue.push_back(s);
    }
    while let Some(u) = queue.pop_front() {
        let next_d = dist[u] + 1;
        for &v in &adj[u] {
            if !blocked[v] && dist[v] == u32::MAX {
                dist[v] = next_d;
                queue.push_back(v);
            }
        }
    }
    dist
}

fn nearest_on_chain(p: DVec3, points: &[DVec3], params: &[f64]) -> (f64, f64) {
    let mut best_d2 = f64::INFINITY;
    let mut best_t = 0.5;
    for i in 0..points.len() - 1 {
        let a = points[i];
        let b = points[i + 1];
        let ab = b - a;
        let len2 = ab.length_squared();
        let f = if len2 > 1e-18 {
            ((p - a).dot(ab) / len2).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let q = a.lerp(b, f);
        let d2 = p.distance_squared(q);
        if d2 < best_d2 {
            best_d2 = d2;
            best_t = params[i] + f * (params[i + 1] - params[i]);
        }
    }
    (best_d2.sqrt(), best_t)
}

impl MouthField {
    #[must_use]
    pub fn build(mesh: &Mesh, opening: &MouthOpening, frame: &MouthFrame, d: &Design) -> Self {
        let n = mesh.positions.len();
        let pos: Vec<DVec3> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
        let upper_pts: Vec<DVec3> = opening.upper.iter().map(|&v| pos[v]).collect();
        let lower_pts: Vec<DVec3> = opening.lower.iter().map(|&v| pos[v]).collect();
        let upper_params = chain_params(&upper_pts, frame.right);
        let lower_params = chain_params(&lower_pts, frame.right);

        let adj = mesh_adjacency(mesh);
        let mut is_lower_inner = vec![false; n];
        for &v in &opening.lower[1..opening.lower.len() - 1] {
            is_lower_inner[v] = true;
        }
        let mut is_upper_inner = vec![false; n];
        for &v in &opening.upper[1..opening.upper.len() - 1] {
            is_upper_inner[v] = true;
        }
        let d_up_hops = bfs_hops(&adj, &opening.upper[1..opening.upper.len() - 1], &is_lower_inner);
        let d_lo_hops = bfs_hops(&adj, &opening.lower[1..opening.lower.len() - 1], &is_upper_inner);

        let r_up = d.spread_upper * frame.width;
        let r_lo = d.spread_lower * frame.width;

        let mut is_rim = vec![false; n];
        for v in opening.ring() {
            is_rim[v] = true;
        }

        let mut entries = Vec::new();
        let mut pinned = vec![true; n];
        for (v, &p) in pos.iter().enumerate() {
            if is_rim[v] {
                continue;
            }
            let (dist_up, t_up) = nearest_on_chain(p, &upper_pts, &upper_params);
            let (dist_lo, t_lo) = nearest_on_chain(p, &lower_pts, &lower_params);

            // Topological hop comparison prevents upper/lower lip leakage across a tightly sealed slit.
            // Outside the mouth corners (|x| >= 0.42), blend smoothly across the continuous cheek surface
            // so adjacent cheek rows never see a step jump in falloff radius.
            let loc = frame.to_local(p);
            let hop_share = match (d_up_hops[v], d_lo_hops[v]) {
                (u, l) if u < l => 1.0,
                (u, l) if l < u => 0.0,
                _ => (0.5 + loc.y * 2.5).clamp(0.0, 1.0),
            };
            let cheek_t = ((loc.x.abs() - 0.42) / 0.25).clamp(0.0, 1.0);
            let smooth_y = (0.5 + loc.y * 1.5).clamp(0.0, 1.0);
            let upper_share = hop_share * (1.0 - cheek_t) + smooth_y * cheek_t;

            let r_lip = r_lo + (r_up - r_lo) * upper_share;
            let r_mid = f64::midpoint(r_up, r_lo);
            let radius = r_lip * (1.0 - cheek_t) + r_mid * cheek_t;
            let dist_lip = dist_lo + (dist_up - dist_lo) * upper_share;
            let dist = dist_lip * (1.0 - cheek_t) + dist_up.min(dist_lo) * cheek_t;
            if dist < radius {
                let weight = falloff(dist / radius);
                if weight > 1e-6 {
                    entries.push(FieldEntry {
                        vertex: v,
                        upper_share,
                        upper_t: t_up,
                        lower_t: t_lo,
                        weight,
                    });
                    pinned[v] = false;
                }
            }
        }
        for v in opening.ring() {
            pinned[v] = true;
        }
        Self { entries, pinned }
    }

    /// Spread rim target displacements onto the surrounding skin and relax to avoid folds.
    #[must_use]
    pub fn spread_and_relax(
        &self,
        mesh: &Mesh,
        opening: &MouthOpening,
        frame: &MouthFrame,
        upper_deltas: &[DVec3],
        lower_deltas: &[DVec3],
        relax: &kata_kernel::curves::Relaxation,
    ) -> Vec<DVec3> {
        let n = mesh.positions.len();
        let pos: Vec<DVec3> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
        let upper_pts: Vec<DVec3> = opening.upper.iter().map(|&v| pos[v]).collect();
        let lower_pts: Vec<DVec3> = opening.lower.iter().map(|&v| pos[v]).collect();
        let upper_params = chain_params(&upper_pts, frame.right);
        let lower_params = chain_params(&lower_pts, frame.right);

        let mut delta = vec![DVec3::ZERO; n];
        for (&v, &d) in opening.upper.iter().zip(upper_deltas) {
            delta[v] = d;
        }
        for (&v, &d) in opening.lower.iter().zip(lower_deltas) {
            delta[v] = d;
        }
        for entry in &self.entries {
            let d_up = eval_polyline(&upper_params, upper_deltas, entry.upper_t);
            let d_lo = eval_polyline(&lower_params, lower_deltas, entry.lower_t);
            let combined = d_lo.lerp(d_up, entry.upper_share);
            delta[entry.vertex] = combined * entry.weight;
        }

        if opening.is_symmetric {
            symmetrize_deltas(&mut delta, &opening.symmetry_pairs);
        }

        let graph = kata_kernel::curves::Graph::new(mesh);
        let mut shifts: Vec<[f32; 3]> = delta.iter().map(|p| p.as_vec3().to_array()).collect();
        graph.relax(mesh, &mut shifts, &self.pinned, relax);
        let mut out: Vec<DVec3> = shifts.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
        if opening.is_symmetric {
            symmetrize_deltas(&mut out, &opening.symmetry_pairs);
        }
        unwind_reversals(mesh, &mut out, &self.pinned, opening);
        out
    }
}

/// Directly unwind any remaining reversed triangles on free vertices while preserving bilateral symmetry.
fn unwind_reversals(mesh: &Mesh, deltas: &mut [DVec3], pinned: &[bool], opening: &MouthOpening) {
    let rest: Vec<DVec3> = mesh.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    for _ in 0..32 {
        let posed = Mesh {
            positions: mesh
                .positions
                .iter()
                .zip(deltas.iter())
                .map(|(p, d)| [p[0] + d.x as f32, p[1] + d.y as f32, p[2] + d.z as f32])
                .collect(),
            indices: mesh.indices.clone(),
            ..Mesh::default()
        };
        let bad = kata_kernel::curves::reversals(mesh, &posed);
        if bad.is_empty() {
            break;
        }
        let mut step = vec![DVec3::ZERO; deltas.len()];
        let mut moved_any = false;
        for (tri_id, at) in bad {
            let ids = mesh.indices[tri_id].map(|v| v as usize);
            let r = ids.map(|v| rest[v]);
            let d = ids.map(|v| deltas[v]);
            let rest_n = (r[1] - r[0]).cross(r[2] - r[0]);
            let n_len = rest_n.length();
            if n_len < 1e-16 {
                continue;
            }
            let n_hat = rest_n / n_len;
            let t = at.max(0.1);
            let p = [0, 1, 2].map(|i| r[i] + d[i] * t);
            let signed = (p[1] - p[0]).cross(p[2] - p[0]).dot(n_hat);
            let target = (0.04 * n_len).max(1e-9);
            if signed >= target {
                continue;
            }
            let grads = [
                (p[1] - p[2]).cross(n_hat) * t,
                (p[2] - p[0]).cross(n_hat) * t,
                (p[0] - p[1]).cross(n_hat) * t,
            ];
            let mut denom = 0.0_f64;
            for (k, &v) in ids.iter().enumerate() {
                if !pinned[v] {
                    denom += grads[k].length_squared();
                }
            }
            if denom < 1e-18 {
                continue;
            }
            let alpha = 0.5 * (target - signed) / denom;
            for (k, &v) in ids.iter().enumerate() {
                if !pinned[v] {
                    step[v] += grads[k] * alpha;
                    moved_any = true;
                }
            }
        }
        if !moved_any {
            break;
        }
        for (d, s) in deltas.iter_mut().zip(&step) {
            *d += *s;
        }
        if opening.is_symmetric {
            symmetrize_deltas(deltas, &opening.symmetry_pairs);
        }
    }
}

/// Enforce exact bilateral X=0 symmetry on displacement vectors.
pub fn symmetrize_deltas(deltas: &mut [DVec3], pairs: &[(usize, usize)]) {
    for &(l, r) in pairs {
        if l == r {
            deltas[l].x = 0.0;
        } else {
            let dl = deltas[l];
            let dr = deltas[r];
            let dx = 0.5 * (dl.x - dr.x);
            let dy = f64::midpoint(dl.y, dr.y);
            let dz = f64::midpoint(dl.z, dr.z);
            deltas[l] = DVec3::new(dx, dy, dz);
            deltas[r] = DVec3::new(-dx, dy, dz);
        }
    }
}

/// Enforce exact bilateral X=0 symmetry on absolute vertex positions.
pub fn symmetrize_positions(positions: &mut [DVec3], pairs: &[(usize, usize)]) {
    for &(l, r) in pairs {
        if l == r {
            positions[l].x = 0.0;
        } else {
            let pl = positions[l];
            let pr = positions[r];
            let x = 0.5 * (pl.x - pr.x);
            let y = f64::midpoint(pl.y, pr.y);
            let z = f64::midpoint(pl.z, pr.z);
            positions[l] = DVec3::new(x, y, z);
            positions[r] = DVec3::new(-x, y, z);
        }
    }
}

/// Parse a user-supplied line in metres, checking finiteness, dimension (2 or 3), and right-to-left X ordering.
pub fn parse_line(name: &str, line: &Line, frame: &MouthFrame) -> Result<(Vec<DVec3>, bool), Error> {
    let dims = line.first().map_or(0, Vec::len);
    if line.len() < 2 || !(2..=3).contains(&dims) || line.iter().any(|p| p.len() != dims) {
        return Err(input(format!(
            "lips {name}: give at least two points from right corner to left corner, each [x, y] or [x, y, z]"
        )));
    }
    let mut points = Vec::with_capacity(line.len());
    for pt in line {
        if !pt.iter().all(|v| v.is_finite()) {
            return Err(input(format!("lips {name}: point coordinates must be finite")));
        }
        let z = if dims == 3 { pt[2] } else { frame.center.z };
        points.push(DVec3::new(pt[0], pt[1], z));
    }
    if points[0].x >= points[points.len() - 1].x {
        return Err(input(format!(
            "lips {name}: order points from right corner (-X) to left corner (+X)"
        )));
    }
    Ok((points, dims == 3))
}

/// Sample target positions for upper and lower rim chains from a custom `LipSpec`.
pub fn evaluate_lip_spec(
    name: &str,
    spec: &LipSpec,
    rest_upper: &[DVec3],
    rest_lower: &[DVec3],
    frame: &MouthFrame,
    min_sep: f64,
) -> Result<(Vec<DVec3>, Vec<DVec3>), Error> {
    let u_params = chain_params(rest_upper, frame.right);
    let l_params = chain_params(rest_lower, frame.right);

    let sample_onto = |line: &Line, rest: &[DVec3], params: &[f64]| -> Result<Vec<DVec3>, Error> {
        let (pts, has_z) = parse_line(name, line, frame)?;
        let line_params = chain_params(&pts, frame.right);
        Ok(rest
            .iter()
            .zip(params)
            .map(|(&p, &t)| {
                let q = eval_polyline(&line_params, &pts, t);
                if has_z { q } else { DVec3::new(q.x, q.y, p.z) }
            })
            .collect())
    };

    let (mut target_up, mut target_lo) = match spec {
        LipSpec::Both(line) => {
            let up = sample_onto(line, rest_upper, &u_params)?;
            let lo = sample_onto(line, rest_lower, &l_params)?;
            (up, lo)
        }
        LipSpec::Each(LipPair { upper, lower }) => {
            let up = match upper {
                Some(line) => sample_onto(line, rest_upper, &u_params)?,
                None => rest_upper.to_vec(),
            };
            let lo = match lower {
                Some(line) => sample_onto(line, rest_lower, &l_params)?,
                None => rest_lower.to_vec(),
            };
            (up, lo)
        }
    };

    // Keep corners coincident and enforce non-crossing along the interior.
    let right_corner = target_up[0].midpoint(target_lo[0]);
    let left_corner = target_up[target_up.len() - 1].midpoint(target_lo[target_lo.len() - 1]);
    target_up[0] = right_corner;
    target_lo[0] = right_corner;
    *target_up.last_mut().expect("nonempty upper chain") = left_corner;
    *target_lo.last_mut().expect("nonempty lower chain") = left_corner;

    enforce_non_crossing(&mut target_up, &mut target_lo, frame, min_sep);
    Ok((target_up, target_lo))
}

/// Ensure upper lip stays at or above lower lip by at least `min_sep` along every interior station.
///
/// Iterates across updated arc parameters so concave or curved chords remain separated after f32 rounding.
pub fn enforce_non_crossing(upper: &mut [DVec3], lower: &mut [DVec3], frame: &MouthFrame, min_sep: f64) {
    let sep = min_sep + 2e-6;
    for _ in 0..4 {
        let mut max_deficit = 0.0_f64;
        let u_params = chain_params(upper, frame.right);
        let l_params = chain_params(lower, frame.right);
        let lo_snapshot = lower.to_vec();
        for i in 1..upper.len() - 1 {
            let t = u_params[i];
            let taper = (std::f64::consts::PI * t).sin().max(0.0).sqrt();
            let req = sep * taper;
            let opp = eval_polyline(&l_params, &lo_snapshot, t);
            let gap = (upper[i] - opp).dot(frame.up);
            if gap < req {
                let deficit = req - gap;
                max_deficit = max_deficit.max(deficit);
                upper[i] += frame.up * (0.5 * deficit);
            }
        }
        let u_params = chain_params(upper, frame.right);
        let up_snapshot = upper.to_vec();
        for j in 1..lower.len() - 1 {
            let t = l_params[j];
            let taper = (std::f64::consts::PI * t).sin().max(0.0).sqrt();
            let req = sep * taper;
            let opp = eval_polyline(&u_params, &up_snapshot, t);
            let gap = (opp - lower[j]).dot(frame.up);
            if gap < req {
                let deficit = req - gap;
                max_deficit = max_deficit.max(deficit);
                lower[j] -= frame.up * deficit;
            }
        }
        if max_deficit < 1e-7 {
            break;
        }
    }
}

fn lips_within_gap(upper: &[DVec3], lower: &[DVec3], frame: &MouthFrame, min_gap: f64, max_gap: f64) -> bool {
    let upper_params = chain_params(upper, frame.right);
    let lower_params = chain_params(lower, frame.right);
    (1..upper.len() - 1).all(|i| {
        let gap = (upper[i] - eval_polyline(&lower_params, lower, upper_params[i])).dot(frame.up);
        (min_gap..=max_gap).contains(&gap)
    }) && (1..lower.len() - 1).all(|j| {
        let gap = (eval_polyline(&upper_params, upper, lower_params[j]) - lower[j]).dot(frame.up);
        (min_gap..=max_gap).contains(&gap)
    })
}

fn converge_sealed_lips(
    rest_up: &[DVec3],
    rest_lo: &[DVec3],
    frame: &MouthFrame,
    d: &Design,
) -> (Vec<DVec3>, Vec<DVec3>) {
    let mut up = rest_up.to_vec();
    let mut lo = rest_lo.to_vec();
    let stop_tol = d.seal_gap_m + 1e-6;
    for iter in 0..32 {
        let upper_params = chain_params(&up, frame.right);
        let lower_params = chain_params(&lo, frame.right);
        if iter == 0 {
            let x_min = up[0].dot(frame.right) + 0.0015 * frame.width;
            let x_max = up[up.len() - 1].dot(frame.right) - 0.0015 * frame.width;
            let clamp_x = |pt: DVec3| -> DVec3 {
                if x_min < x_max {
                    let x = pt.dot(frame.right);
                    let clamped = x.clamp(x_min, x_max);
                    pt + frame.right * (clamped - x)
                } else {
                    pt
                }
            };
            let next_up: Vec<DVec3> = up
                .iter()
                .enumerate()
                .map(|(i, &p)| {
                    if i == 0 || i + 1 == up.len() {
                        p
                    } else {
                        let t = upper_params[i];
                        let opp = eval_polyline(&lower_params, &lo, t);
                        let mid = clamp_x(opp.lerp(p, d.seal_height));
                        let taper = (std::f64::consts::PI * t).sin().max(0.0).sqrt();
                        mid + frame.up * (0.5 * d.seal_gap_m * taper)
                    }
                })
                .collect();
            let next_lo: Vec<DVec3> = lo
                .iter()
                .enumerate()
                .map(|(j, &p)| {
                    if j == 0 || j + 1 == lo.len() {
                        p
                    } else {
                        let t = lower_params[j];
                        let opp = eval_polyline(&upper_params, &up, t);
                        let mid = clamp_x(p.lerp(opp, d.seal_height));
                        let taper = (std::f64::consts::PI * t).sin().max(0.0).sqrt();
                        mid - frame.up * (0.5 * d.seal_gap_m * taper)
                    }
                })
                .collect();
            up = next_up;
            lo = next_lo;
        } else {
            // Refine residual vertical gap bidirectionally along `frame.up` without flattening X/Z curvature.
            let up_snap = up.clone();
            let lo_snap = lo.clone();
            for i in 1..up.len() - 1 {
                let t = upper_params[i];
                let opp = eval_polyline(&lower_params, &lo_snap, t);
                let gap = (up_snap[i] - opp).dot(frame.up);
                let target = d.seal_gap_m * (std::f64::consts::PI * t).sin().max(0.0).sqrt();
                up[i] -= frame.up * (0.5 * (gap - target));
            }
            for j in 1..lo.len() - 1 {
                let t = lower_params[j];
                let opp = eval_polyline(&upper_params, &up_snap, t);
                let gap = (opp - lo_snap[j]).dot(frame.up);
                let target = d.seal_gap_m * (std::f64::consts::PI * t).sin().max(0.0).sqrt();
                lo[j] += frame.up * (0.5 * (gap - target));
            }
        }
        if lips_within_gap(&up, &lo, frame, -1e-7, stop_tol) {
            break;
        }
    }
    if !lips_within_gap(&up, &lo, frame, -1e-7, f64::INFINITY) {
        enforce_non_crossing(&mut up, &mut lo, frame, d.seal_gap_m);
    }
    (up, lo)
}

/// Seal the resting lip opening into a clean zero-gap, zero-crossing lip profile.
pub fn seal_rest(
    face: &mut Mesh,
    opening: &MouthOpening,
    frame: &MouthFrame,
    d: &Design,
    rest_override: Option<&LipSpec>,
    relax: &kata_kernel::curves::Relaxation,
) -> Result<bool, Error> {
    if !d.seal_rest && rest_override.is_none() {
        return Ok(false);
    }
    let pos: Vec<DVec3> = face.positions.iter().map(|p| DVec3::from(p.map(f64::from))).collect();
    let rest_up: Vec<DVec3> = opening.upper.iter().map(|&v| pos[v]).collect();
    let rest_lo: Vec<DVec3> = opening.lower.iter().map(|&v| pos[v]).collect();

    let (target_up, target_lo) = if let Some(spec) = rest_override {
        evaluate_lip_spec(REST, spec, &rest_up, &rest_lo, frame, d.seal_gap_m)?
    } else {
        // Idempotent no-op when resting lips are already sealed within target gap without crossings.
        let tol = (d.seal_gap_m * 1.25).max(d.seal_gap_m + 3e-6);
        if lips_within_gap(&rest_up, &rest_lo, frame, -1e-6, tol) {
            return Ok(false);
        }
        converge_sealed_lips(&rest_up, &rest_lo, frame, d)
    };

    let upper_deltas: Vec<DVec3> = target_up.iter().zip(&rest_up).map(|(&a, &b)| a - b).collect();
    let lower_deltas: Vec<DVec3> = target_lo.iter().zip(&rest_lo).map(|(&a, &b)| a - b).collect();
    let max_shift = upper_deltas
        .iter()
        .chain(&lower_deltas)
        .map(|v| v.length())
        .fold(0.0_f64, f64::max);
    if max_shift < 1e-7 {
        return Ok(false);
    }

    let field = MouthField::build(face, opening, frame, d);
    let delta = field.spread_and_relax(face, opening, frame, &upper_deltas, &lower_deltas, relax);
    let mut new_pos: Vec<DVec3> = pos.iter().zip(&delta).map(|(&p, &s)| p + s).collect();
    if opening.is_symmetric {
        symmetrize_positions(&mut new_pos, &opening.symmetry_pairs);
    }
    face.positions = new_pos.iter().map(|p| p.as_vec3().to_array()).collect();
    face.normals = Some(kata_lib::mesh::vertex_normals(&face.positions, &face.indices));
    Ok(true)
}

/// Pure diagnostic measurements of a posed mouth lip profile (Decision 0009 compliant).
#[derive(Clone, Debug, Serialize)]
pub struct LipMeasurement {
    pub opening_height_m: f64,
    pub opening_width_m: f64,
    pub max_gap_m: f64,
    pub lip_crossings: usize,
    pub self_intersections: usize,
}

/// Measure lip gap, opening height/width, lip crossing count, and mouth-zone self-intersections.
#[must_use]
pub fn measure_profile(
    positions: &[[f32; 3]],
    indices: &[[u32; 3]],
    opening: &MouthOpening,
    frame: &MouthFrame,
) -> LipMeasurement {
    let pos = |v: usize| DVec3::from(positions[v].map(f64::from));
    let up: Vec<DVec3> = opening.upper.iter().map(|&v| pos(v)).collect();
    let lo: Vec<DVec3> = opening.lower.iter().map(|&v| pos(v)).collect();
    let u_params = chain_params(&up, frame.right);
    let l_params = chain_params(&lo, frame.right);

    let mut max_gap = 0.0_f64;
    let mut crossings = 0_usize;
    for i in 1..up.len() - 1 {
        let opp = eval_polyline(&l_params, &lo, u_params[i]);
        let signed = (up[i] - opp).dot(frame.up);
        if signed < -1e-6 {
            crossings += 1;
        }
        max_gap = max_gap.max(signed.max(0.0));
    }
    for j in 1..lo.len() - 1 {
        let opp = eval_polyline(&u_params, &up, l_params[j]);
        let signed = (opp - lo[j]).dot(frame.up);
        if signed < -1e-6 {
            crossings += 1;
        }
    }

    let mid_up = eval_polyline(&u_params, &up, 0.5);
    let mid_lo = eval_polyline(&l_params, &lo, 0.5);
    let opening_height_m = (mid_up - mid_lo).dot(frame.up).max(0.0);
    let opening_width_m = up[0].distance(*up.last().expect("left corner"));

    // Restrict BVH self-intersection test to triangles near the mouth zone for speed & accuracy.
    let zone = frame.width * 1.8;
    let mouth_tris: Vec<[u32; 3]> = indices
        .iter()
        .copied()
        .filter(|tri| tri.iter().any(|&v| pos(v as usize).distance(frame.center) <= zone))
        .collect();
    let self_intersections =
        surface(positions, &mouth_tris).map_or(0, |surf| self_intersecting_faces(&surf, 0.0).crossing.len());

    LipMeasurement {
        opening_height_m,
        opening_width_m,
        max_gap_m: max_gap,
        lip_crossings: crossings,
        self_intersections,
    }
}

/// Format upper and lower lip chains as round-trippable head-space lines for the report.
#[must_use]
pub fn report_lip_pair(positions: &[[f32; 3]], opening: &MouthOpening) -> LipSpec {
    let round = |v: f32| (f64::from(v) * 1e6).round() / 1e6;
    let line = |chain: &[usize]| -> Line { chain.iter().map(|&v| positions[v].map(round).to_vec()).collect() };
    LipSpec::Each(LipPair {
        upper: Some(line(&opening.upper)),
        lower: Some(line(&opening.lower)),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::mouth::data::data;
    use serde_json::json;

    fn slit_mouth(gap_m: f32) -> (Mesh, MouthOpening) {
        let half = 0.5 * gap_m;
        let positions = vec![
            [-0.015, 0.0, 0.06],
            [0.0, half, 0.06],
            [0.015, 0.0, 0.06],
            [0.0, -half, 0.06],
            [-0.035, 0.0, 0.06],
            [0.0, 0.014, 0.06],
            [0.035, 0.0, 0.06],
            [0.0, -0.014, 0.06],
        ];
        let mut indices = Vec::new();
        for i in 0..4_u32 {
            let n = (i + 1) % 4;
            indices.push([i, n, 4 + n]);
            indices.push([i, 4 + n, 4 + i]);
        }
        let mesh = Mesh {
            positions: positions.into(),
            indices: indices.into(),
            ..Mesh::default()
        };
        let opening = MouthOpening {
            upper: vec![0, 1, 2],
            lower: vec![0, 3, 2],
            width: 0.03,
            symmetry_pairs: vec![(2, 0), (1, 1), (3, 3), (6, 4), (5, 5), (7, 7)],
            symmetry_max_error_m: 0.0,
            is_symmetric: true,
        };
        (mesh, opening)
    }

    #[test]
    fn seal_rest_closes_sub_quarter_millimeter_slits_to_target_gap() {
        let cfg = data().expect("mouth data");
        for (slit_m, target_gap_m) in [(1.5e-4_f32, 5e-5_f64), (2.5e-5_f32, 6e-6_f64)] {
            let (mut mesh, opening) = slit_mouth(slit_m);
            let design = cfg
                .resolve(None, Some(&json!({"seal_gap_m": target_gap_m})))
                .expect("design");
            let frame = MouthFrame::from_mesh(&mesh, &opening, &design, None);

            let sealed = seal_rest(&mut mesh, &opening, &frame, &design, None, &cfg.motion.relax).expect("seal");
            assert!(sealed, "slit {slit_m} should seal toward {target_gap_m}");
            let measured = measure_profile(&mesh.positions, &mesh.indices, &opening, &frame);
            assert_eq!(measured.lip_crossings, 0);
            assert!(
                measured.max_gap_m <= target_gap_m + 1e-6,
                "gap {} exceeded target {}",
                measured.max_gap_m,
                target_gap_m
            );

            let after = mesh.positions.clone();
            let frame2 = MouthFrame::from_mesh(&mesh, &opening, &design, None);
            let sealed_again =
                seal_rest(&mut mesh, &opening, &frame2, &design, None, &cfg.motion.relax).expect("idempotent");
            assert!(
                !sealed_again,
                "second pass should be idempotent for target {target_gap_m}"
            );
            assert_eq!(mesh.positions, after);
        }

        let (mut mesh, opening) = slit_mouth(1.5e-4);
        let design = cfg.resolve(None, Some(&json!({"seal_rest": false}))).expect("design");
        let frame = MouthFrame::from_mesh(&mesh, &opening, &design, None);
        assert!(!seal_rest(&mut mesh, &opening, &frame, &design, None, &cfg.motion.relax).expect("no seal"));
    }

    fn ring_mouth(upper_pts: &[[f32; 3]], lower_interior: &[[f32; 3]]) -> (Mesh, MouthOpening) {
        let mut inner = upper_pts.to_vec();
        inner.extend(lower_interior.iter().rev().copied());
        let n = inner.len();
        let mut positions = inner.clone();
        for &p in &inner {
            let v = DVec3::new(f64::from(p[0]), f64::from(p[1]), 0.0);
            let dir = if v.length() > 1e-6 { v.normalize() } else { DVec3::Y };
            positions.push([p[0] + (dir.x * 0.015) as f32, p[1] + (dir.y * 0.015) as f32, p[2]]);
        }
        let mut indices = Vec::new();
        for i in 0..n {
            let next = (i + 1) % n;
            let [a, b, c, d] = [i, next, n + next, n + i].map(|k| k as u32);
            indices.push([a, b, c]);
            indices.push([a, c, d]);
        }
        let upper: Vec<usize> = (0..upper_pts.len()).collect();
        let mut lower = vec![0];
        lower.extend((upper_pts.len()..n).rev());
        lower.push(upper_pts.len() - 1);
        let opening = MouthOpening {
            upper,
            lower,
            width: 0.03,
            symmetry_pairs: Vec::new(),
            symmetry_max_error_m: 0.0,
            is_symmetric: false,
        };
        (
            Mesh {
                positions: positions.into(),
                indices: indices.into(),
                ..Mesh::default()
            },
            opening,
        )
    }

    #[test]
    fn seal_rest_converges_mismatched_and_staggered_lip_stations_idempotently() {
        let cfg = data().expect("mouth data");
        let design = cfg.resolve(None, Some(&json!({"seal_gap_m": 5e-5}))).expect("design");

        // Mismatched 5-upper / 3-lower chains with dipped upper shoulders that cross on iteration 0.
        let mismatched = ring_mouth(
            &[
                [-0.015, 0.0, 0.06],
                [-0.0075, -0.0012, 0.06],
                [0.0, 0.0015, 0.06],
                [0.0075, -0.0012, 0.06],
                [0.015, 0.0, 0.06],
            ],
            &[[0.0, -0.0020, 0.06]],
        );
        // Equal-count 5v5 chains with staggered interior X stations and curved upper/lower contours.
        let staggered = ring_mouth(
            &[
                [-0.015, 0.0, 0.06],
                [-0.010, 0.0028, 0.06],
                [-0.002, 0.0034, 0.06],
                [0.008, 0.0026, 0.06],
                [0.015, 0.0, 0.06],
            ],
            &[[-0.007, -0.0032, 0.06], [0.002, -0.0038, 0.06], [0.011, -0.0024, 0.06]],
        );

        for (label, (mut mesh, opening)) in [("mismatched_5v3", mismatched), ("staggered_5v5", staggered)] {
            let frame = MouthFrame::from_mesh(&mesh, &opening, &design, None);
            let sealed = seal_rest(&mut mesh, &opening, &frame, &design, None, &cfg.motion.relax).expect("seal");
            assert!(sealed, "{label} should seal");
            let measured = measure_profile(&mesh.positions, &mesh.indices, &opening, &frame);
            assert_eq!(measured.lip_crossings, 0, "{label} must not cross");
            assert!(
                measured.max_gap_m <= design.seal_gap_m + 2e-6,
                "{label} gap {} exceeded {}",
                measured.max_gap_m,
                design.seal_gap_m
            );

            let after = mesh.positions.clone();
            let frame2 = MouthFrame::from_mesh(&mesh, &opening, &design, None);
            let sealed_again =
                seal_rest(&mut mesh, &opening, &frame2, &design, None, &cfg.motion.relax).expect("idempotent");
            assert!(!sealed_again, "{label} pass 2 must be idempotent");
            assert_eq!(mesh.positions, after, "{label} pass 2 must be bit-exact");
        }
    }
}
