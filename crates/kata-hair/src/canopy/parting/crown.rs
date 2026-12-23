//! Points of the parted crown: the recessed ridge along the seam and the shoulder rows beside it.

use glam::DVec3;

use super::seam::PartingLayout;
use crate::blend::hermite_dome_point;
use crate::builder::CardBuilder;
use crate::canopy::Shell;
use crate::section::Wall;
use crate::sheet::ring::LobeRing;
use crate::spec::CanopySpec;
use crate::station::{SampledStation, avg_morphs, avg_root_uv};

const MIN_LEN: f64 = 1e-9;
/// Heights of the two shoulder rows between ridge and first ring: valley fillet, then crown shoulder.
///
/// Two C1 rows let both the parting trough and the shoulder curve smoothly without sharp V-cleft creases.
pub const SHOULDER_ROWS: [f64; 2] = [0.28, 0.68];
/// Ring index of each shoulder row; the ridge is ring 0.
pub const SHOULDER_STATIONS: [u32; 2] = [1, 2];
/// Least wall thickness between the shoulder rows, as a share of the local half thickness.
pub const MIN_SHOULDER_GAP: f64 = 0.15;

/// Builds strictly monotone per-strand `tau` boundary intervals covering `[0, 1]`.
#[allow(clippy::cast_precision_loss)]
fn build_monotone_bounds(taus_asc: &[f64]) -> Vec<f64> {
    let n = taus_asc.len();
    let mut bounds = Vec::with_capacity(n + 1);
    bounds.push(0.0_f64);
    for k in 1..n {
        bounds.push(f64::midpoint(taus_asc[k - 1], taus_asc[k]).clamp(0.0, 1.0));
    }
    bounds.push(1.0_f64);
    let min_step = (1e-3 / (n as f64)).min(0.25 / (n as f64));
    for k in 1..n {
        let lo = bounds[k - 1] + min_step;
        let hi = ((n - k) as f64).mul_add(-min_step, 1.0);
        bounds[k] = bounds[k].clamp(lo, hi);
    }
    bounds
}

/// The crown surface over one seam parameter.
pub struct RidgePoint {
    outer: DVec3,
    inner: DVec3,
    normal: DVec3,
    hth: f64,
    /// Height of the outer ridge above the seam.
    pub height: f64,
    /// The least wall thickness raised the ridge.
    pub depth_clamped: bool,
    /// Strand of the right bank that shaped this point.
    pub right_strand: usize,
    morphs: Vec<[f32; 3]>,
    root_uv: [f32; 2],
}

/// The ridge interpolated between its points.
pub struct RidgeSample {
    pub outer: DVec3,
    pub inner: DVec3,
    pub normal: DVec3,
    pub hth: f64,
}

/// Outer and inner points of the two shoulder rows along one strand boundary.
#[derive(Clone, Copy, Default)]
pub struct Shoulder {
    pub outer: [u64; 2],
    pub inner: [u64; 2],
}

/// Emitted ridge and strand-boundary points of a parted crown.
pub struct Crown {
    /// Seam parameter of every ridge point.
    pub tau: Vec<f64>,
    pub outer: Vec<u64>,
    /// Empty for open sections.
    pub inner: Vec<u64>,
    /// Ridge index of every strand boundary, front to back along the right bank.
    pub right_bounds: Vec<usize>,
    /// Ridge index of every strand boundary, back to front along the left bank.
    pub left_bounds: Vec<usize>,
    /// Left and right boundary shoulders of every strand.
    pub shoulders: Vec<[Shoulder; 2]>,
    pub ridge: Vec<RidgePoint>,
}

/// Sorted seam parameters of the ridge: every `root_seam` vertex and every strand boundary, once each.
fn ridge_parameters(seam_tau: &[f64], right_bounds: &[f64], left_bounds: &[f64]) -> Vec<f64> {
    let mut raw = [seam_tau, right_bounds, left_bounds].concat();
    raw.sort_by(f64::total_cmp);
    let mut tau: Vec<f64> = Vec::with_capacity(raw.len());
    for t in raw {
        if tau.last().is_none_or(|&prev| (t - prev).abs() > 1e-7) {
            tau.push(t.clamp(0.0, 1.0));
        }
    }
    if let Some(first) = tau.first_mut() {
        *first = 0.0;
    }
    if let Some(last) = tau.last_mut() {
        *last = 1.0;
    }
    tau
}

/// Index of the value nearest to `t`, the first one on a tie.
fn nearest(values: &[f64], t: f64) -> usize {
    values
        .iter()
        .enumerate()
        .min_by(|(_, a), (_, b)| (*a - t).abs().total_cmp(&(*b - t).abs()))
        .map_or(0, |(i, _)| i)
}

impl Crown {
    /// Emits the recessed ridge along the seam.
    pub fn ridge(
        shell: &Shell<'_>,
        builder: &mut CardBuilder,
        parting: &PartingLayout,
        rings_0: &[LobeRing],
        stations_0: &[SampledStation],
        spec: &CanopySpec,
        root_flute_avg: f64,
    ) -> Self {
        let n_r = parting.n_right;
        let closed = shell.ctx.section.closed;
        let right_tau = build_monotone_bounds(&parting.right_taus);
        let left_asc: Vec<f64> = parting.left_taus.iter().copied().rev().collect();
        let mut left_tau = build_monotone_bounds(&left_asc);
        left_tau.reverse(); // Descending from 1.0 down to 0.0 matching Left-bank +s order.
        let tau = ridge_parameters(&parting.polyline.tau, &right_tau, &left_tau);
        let last = tau.len() - 1;
        let mut crown = Self {
            outer: Vec::with_capacity(tau.len()),
            inner: Vec::new(),
            right_bounds: right_tau.iter().map(|&t| nearest(&tau, t)).collect(),
            left_bounds: left_tau.iter().map(|&t| nearest(&tau, t)).collect(),
            shoulders: Vec::new(),
            ridge: Vec::with_capacity(tau.len()),
            tau,
        };
        let front_anchor = builder.point(rings_0[0].outer[0]);
        builder.begin_ring(0);
        let back_anchor = builder.point(rings_0[n_r - 1].outer[shell.ctx.section.right_edge]);

        for (p, &t) in crown.tau.iter().enumerate() {
            let (mut q_pos, t_seam, seam_nrm) = parting.polyline.sample(t);
            let right_strand = nearest(&parting.right_taus, t);
            let sr = &stations_0[right_strand];
            let sl = &stations_0[n_r + nearest(&parting.left_taus, t)];

            let bank_n = (sr.r + sl.r).try_normalize().unwrap_or(sr.r);
            let normal = seam_nrm.map_or(bank_n, |sn| {
                let aligned = if sn.dot(bank_n) < 0.0 { -sn } else { sn };
                (aligned + bank_n).try_normalize().unwrap_or(bank_n)
            });
            let hth = f64::midpoint(sr.hth, sl.hth);
            let mut depth_clamped = false;
            let h_out = spec
                .seam_depth_m
                .map_or(shell.max_outer_y * (1.0 - root_flute_avg) * hth, |depth_m| {
                    let raw = shell.max_outer_y.mul_add(hth, -depth_m);
                    if closed {
                        let floor = shell.min_inner_y.mul_add(hth, 0.15 * hth);
                        depth_clamped = raw < floor;
                        raw.max(floor)
                    } else {
                        raw
                    }
                });
            // A wrapped ridge end on top of a ring point would collapse the faces between them.
            if spec.wrap {
                let step = t_seam * (0.005 * parting.polyline.total_len);
                let end = q_pos + normal * h_out;
                if p == 0 && end.distance(front_anchor) < 1e-4 {
                    q_pos += step;
                } else if p == last && end.distance(back_anchor) < 1e-4 {
                    q_pos -= step;
                }
            }
            let point = RidgePoint {
                outer: q_pos + normal * h_out,
                inner: q_pos + normal * (shell.min_inner_y * hth),
                normal,
                hth,
                height: h_out,
                depth_clamped,
                right_strand,
                morphs: avg_morphs(&sr.morphs, &sl.morphs),
                root_uv: avg_root_uv(sr.root_uv, sl.root_uv),
            };
            builder.set_active_root_uv(point.root_uv);
            crown.outer.push(builder.alloc_point(point.outer, 0.0, &point.morphs));
            if closed {
                crown.inner.push(builder.alloc_point(point.inner, 0.0, &point.morphs));
            }
            crown.ridge.push(point);
        }
        crown
    }

    /// The ridge at seam parameter `t`.
    pub fn sample(&self, t: f64) -> RidgeSample {
        let last = self.tau.len() - 1;
        let lo = (0..last)
            .find(|&p| self.tau[p + 1] >= t || p + 1 == last)
            .unwrap_or_default();
        let hi = (lo + 1).min(last);
        let dt = self.tau[hi] - self.tau[lo];
        let alpha = if dt > MIN_LEN {
            ((t - self.tau[lo]) / dt).clamp(0.0, 1.0)
        } else {
            0.0
        };
        let (a, b) = (&self.ridge[lo], &self.ridge[hi]);
        RidgeSample {
            outer: a.outer.lerp(b.outer, alpha),
            inner: a.inner.lerp(b.inner, alpha),
            normal: a.normal.lerp(b.normal, alpha).try_normalize().unwrap_or(a.normal),
            hth: (b.hth - a.hth).mul_add(alpha, a.hth),
        }
    }

    /// Emits the shoulder points on every strand boundary, which neighboring strands share.
    pub fn emit_boundary_shoulders(
        &mut self,
        shell: &Shell<'_>,
        builder: &mut CardBuilder,
        parting: &PartingLayout,
        rings_0: &[LobeRing],
        stations_0: &[SampledStation],
        wrap: bool,
    ) {
        let n_r = parting.n_right;
        let n_strands = n_r + parting.n_left;
        let last = self.tau.len() - 1;
        let mut shoulders = vec![[Shoulder::default(); 2]; n_strands];
        let bank_normal = |a: usize, b: usize| {
            (stations_0[a].r + stations_0[b].r)
                .try_normalize()
                .unwrap_or(stations_0[a].r)
        };
        for (first, bounds) in [(0, &self.right_bounds), (n_r, &self.left_bounds)] {
            for k in 1..(bounds.len() - 1) {
                let (i, ridge) = (first + k - 1, &self.ridge[bounds[k]]);
                let st = &stations_0[i];
                let morphs = avg_morphs(&ridge.morphs, &st.morphs);
                builder.set_active_root_uv(avg_root_uv(ridge.root_uv, st.root_uv));
                let shoulder = alloc_shoulder(shell, builder, ridge, &rings_0[i], 1, bank_normal(i, i + 1), &morphs);
                shoulders[i][1] = shoulder;
                shoulders[i + 1][0] = shoulder;
            }
        }

        // End shoulders at tau = 0 (front) and tau = 1 (back).
        let (front, back) = (&self.ridge[0], &self.ridge[last]);
        if wrap {
            builder.set_active_root_uv(front.root_uv);
            let normal = bank_normal(0, n_strands - 1);
            let shoulder = alloc_shoulder(shell, builder, front, &rings_0[0], 0, normal, &front.morphs);
            shoulders[0][0] = shoulder;
            shoulders[n_strands - 1][1] = shoulder;
            builder.set_active_root_uv(back.root_uv);
            let normal = bank_normal(n_r - 1, n_r);
            let shoulder = alloc_shoulder(shell, builder, back, &rings_0[n_r - 1], 1, normal, &back.morphs);
            shoulders[n_r - 1][1] = shoulder;
            shoulders[n_r][0] = shoulder;
        } else {
            // Open parted banks: free outer/inner rim meets at shared rim vertices along the free side edge.
            for (ridge, i, side) in [
                (front, 0, 0),
                (front, n_strands - 1, 1),
                (back, n_r - 1, 1),
                (back, n_r, 0),
            ] {
                let from = if shell.ctx.section.closed {
                    (ridge.outer + ridge.inner) * 0.5
                } else {
                    ridge.outer
                };
                let to = builder.point(rings_0[i].outer[side * shell.ctx.section.right_edge]);
                builder.set_active_root_uv(ridge.root_uv);
                let rim = [0, 1].map(|row| {
                    let pos = hermite_dome_point(from, ridge.normal, to, stations_0[i].r, SHOULDER_ROWS[row]);
                    builder.begin_ring(SHOULDER_STATIONS[row]);
                    builder.alloc_point(pos, 0.0, &ridge.morphs)
                });
                shoulders[i][side] = Shoulder { outer: rim, inner: rim };
            }
        }
        self.shoulders = shoulders;
    }
}

/// Emits both shoulder rows between a ridge point and the left (`side` 0) or right (1) boundary of `ring`.
fn alloc_shoulder(
    shell: &Shell<'_>,
    builder: &mut CardBuilder,
    ridge: &RidgePoint,
    ring: &LobeRing,
    side: usize,
    normal: DVec3,
    morphs: &[[f32; 3]],
) -> Shoulder {
    let ring_outer = builder.point(ring.outer[side * shell.ctx.section.right_edge]);
    let ring_inner = (shell.ctx.section.closed)
        .then(|| builder.point(ring.inner[(1 - side) * shell.ctx.section.wall_strips(Wall::Inner)]));
    let mut shoulder = Shoulder::default();
    let n_mid = (ridge.normal + normal).try_normalize().unwrap_or(ridge.normal);
    let min_gap = MIN_SHOULDER_GAP * ridge.hth;
    for (row, t) in SHOULDER_ROWS.into_iter().enumerate() {
        let outer = hermite_dome_point(ridge.outer, ridge.normal, ring_outer, normal, t);
        builder.begin_ring(SHOULDER_STATIONS[row]);
        shoulder.outer[row] = builder.alloc_point(outer, 0.0, morphs);
        if let Some(ring_inner) = ring_inner {
            let mut inner = hermite_dome_point(ridge.inner, ridge.normal, ring_inner, normal, t);
            let gap = (outer - inner).dot(n_mid);
            if gap < min_gap {
                inner -= n_mid * (min_gap - gap);
            }
            shoulder.inner[row] = builder.alloc_point(inner, 0.0, morphs);
        }
    }
    shoulder
}
