//! How the guide banks lie around the parting line.
//!
//! `chi` runs once around the seam like the outline of a stadium: along the right side from 0 to 1, around the back
//! end, along the left side, and around the front end back to the start. Roots beyond an end get an angle there, not
//! the end itself, so every strand has its own place in the ring and its own part of the crown.

use std::f64::consts::PI;

use glam::DVec3;
use kata_lib::curve::stable_orthogonal;

use super::curve::PartingCurve;
use crate::blend::smoothstep01;
use crate::sheet::ring::Carry;
use crate::station::SampledStation;

/// Bank roots closer to `root_seam` than this share of `seam_depth_m` leave the crown shoulders no width to roll over.
const ROOT_CLEARANCE_DEPTH_FRAC: f64 = 0.25;
const MIN_ROOT_CLEARANCE_M: f64 = 1e-3;
/// Roots closer than this along `chi` have no order around the seam.
const MIN_CHI_STEP: f64 = 1e-6;
/// How far a closed crown's ridge ends inside the frontmost and backmost root, in mean root distances. A ridge that
/// reached the ring of roots or crossed it would have to fold back onto it.
const RIDGE_INSET: f64 = 0.65;
/// Most of the seam that one end may lose that way.
const MAX_TRIM: f64 = 0.45;
const MIN_FADE: f64 = 1e-6;

/// Which way the crown leaves the seam at one `chi`.
pub struct Foot {
    pub tau: f64,
    /// Unit direction in the seam's tangent plane: square to the seam beside it, radial at an end.
    pub away: DVec3,
}

/// Unit axes of the seam: along it, to its right side, and up.
struct SeamFrame {
    tangent: DVec3,
    right: DVec3,
    normal: DVec3,
}

/// One bank root and its place around the seam.
struct Root {
    /// Index in guide order.
    id: usize,
    left: bool,
    station: SampledStation,
    /// Nearest seam parameter.
    tau: f64,
    chi: f64,
}

/// Both guide banks in shell order: the right bank from front to back, then the left one from back to front.
pub struct PartingLayout {
    pub curve: PartingCurve,
    pub n_right: usize,
    /// First and last `chi` of every strand's part of the crown.
    pub bounds: Vec<[f64; 2]>,
    roots: Vec<Root>,
    /// Length of one rounded end in `chi`.
    cap: f64,
    /// Share of the seam over which the valley fades out at an end that strands fan around.
    fade: f64,
    fades_at: [bool; 2],
    /// Length cut off the authored seam at its front and back end.
    pub inset_m: [f64; 2],
}

/// Sideways distance of a root to the seam; height is ignored, a root straight above the seam still collapses.
fn clearance(curve: &PartingCurve, root: DVec3, normal: DVec3) -> f64 {
    (root - curve.sample(curve.project(root)).pos)
        .reject_from(normal)
        .length()
}

/// Shares of a closed crown's seam to cut off its ends where it comes too close to the ring of roots or leaves it.
fn ridge_insets(curve: &PartingCurve, roots: &[SampledStation], distance: f64) -> [f64; 2] {
    [(0.0, -1.0), (1.0, 1.0)].map(|(tau, outward)| {
        let end = curve.sample(tau);
        let reach = roots
            .iter()
            .map(|root| (root.pos - end.pos).dot(end.tangent * outward))
            .fold(f64::NEG_INFINITY, f64::max);
        (RIDGE_INSET.mul_add(distance, -reach) / curve.length).clamp(0.0, MAX_TRIM)
    })
}

impl PartingLayout {
    /// Orders the roots, given as `(on the left bank, station)` in guide order, around the seam.
    #[allow(clippy::cast_precision_loss)]
    pub fn new(curve: &PartingCurve, roots: Vec<(bool, SampledStation)>, wrap: bool) -> Result<Self, String> {
        let (sides, stations): (Vec<bool>, Vec<SampledStation>) = roots.into_iter().unzip();
        let up: DVec3 = stations.iter().map(|root| root.r).sum();
        let up = up.normalize_or(stations[0].r);
        let distance = stations.iter().map(|root| clearance(curve, root.pos, up)).sum::<f64>() / stations.len() as f64;
        let insets = if wrap {
            ridge_insets(curve, &stations, distance)
        } else {
            [0.0; 2]
        };
        let inset_m = insets.map(|share| share * curve.length);
        let curve = curve.trimmed([insets[0], 1.0 - insets[1]]);
        let share = distance / curve.length;
        let mut layout = Self {
            n_right: sides.iter().filter(|&&left| !left).count(),
            bounds: Vec::new(),
            roots: sides
                .into_iter()
                .zip(stations)
                .enumerate()
                .map(|(id, (left, station))| Root {
                    id,
                    left,
                    tau: curve.project(station.pos),
                    chi: 0.0,
                    station,
                })
                .collect(),
            curve,
            cap: PI * share,
            fade: share.clamp(MIN_FADE, 0.5),
            fades_at: [wrap; 2],
            inset_m,
        };
        let chi: Vec<f64> = layout.roots.iter().map(|root| layout.chi_of(root)).collect();
        for (root, chi) in layout.roots.iter_mut().zip(chi) {
            root.chi = chi;
        }
        layout
            .roots
            .sort_by(|a, b| a.left.cmp(&b.left).then(a.chi.total_cmp(&b.chi)));
        for end in 0..2 {
            layout.fades_at[end] |= !layout.pole_strands(end).is_empty();
        }

        let n = layout.roots.len();
        for i in 0..n {
            let (root, next) = (&layout.roots[i], &layout.roots[(i + 1) % n]);
            let step = next.chi - root.chi + if i + 1 == n { layout.period() } else { 0.0 };
            if step < MIN_CHI_STEP {
                return Err(format!(
                    "hair_canopy(root_seam=...): the roots of strands {} and {} do not follow each other around \
                     root_seam; move them apart or put them on the bank they lie on",
                    root.id, next.id
                ));
            }
        }
        layout.bounds = layout.strand_bounds(wrap);
        Ok(layout)
    }

    /// Guide indices in shell order.
    pub fn strands(&self) -> Vec<usize> {
        self.roots.iter().map(|root| root.id).collect()
    }

    /// Nearest seam parameter of strand `i`.
    pub fn tau(&self, i: usize) -> f64 {
        self.roots[i].tau
    }

    const fn period(&self) -> f64 {
        2.0f64.mul_add(self.cap, 2.0)
    }

    /// Splits the way around the seam halfway between neighboring roots; the banks meet at the seam's ends.
    fn strand_bounds(&self, wrap: bool) -> Vec<[f64; 2]> {
        let chi: Vec<f64> = self.roots.iter().map(|root| root.chi).collect();
        let (n, last_right) = (chi.len(), self.n_right - 1);
        let half = 0.5 * self.cap;
        // Around the end at `end`: where the bank before it stops and the one after it starts.
        let meet = |before: f64, after: f64, end: f64| {
            if wrap {
                [f64::midpoint(before, after).clamp(end, end + self.cap); 2]
            } else {
                // An open crown leaves a notch between the banks.
                let middle = end + half;
                let edge = |chi: f64| 0.5f64.mul_add(chi - middle, middle);
                [
                    edge(before).clamp(end, middle),
                    edge(after).clamp(middle, end + self.cap),
                ]
            }
        };
        let back = meet(chi[last_right], chi[self.n_right], 1.0);
        let front = meet(chi[n - 1], chi[0] + self.period(), 2.0 + self.cap);
        (0..n)
            .map(|i| {
                let low = match i {
                    0 => front[1] - self.period(),
                    _ if i == self.n_right => back[1],
                    _ => f64::midpoint(chi[i - 1], chi[i]),
                };
                let high = match i {
                    _ if i == last_right => back[0],
                    _ if i == n - 1 => front[0],
                    _ => f64::midpoint(chi[i], chi[i + 1]),
                };
                [low, high]
            })
            .collect()
    }

    /// `chi` of a root, within half a turn of the middle of its bank's side.
    fn chi_of(&self, root: &Root) -> f64 {
        let (tau, left) = (root.tau, root.left);
        let frame = self.frame(tau);
        let offset = root.station.pos - self.curve.sample(tau).pos;
        let (along, right) = (offset.dot(frame.tangent), offset.dot(frame.right));
        let around = |sine: f64, cosine: f64| self.cap * (pxfm::f_atan2(sine.max(0.0), cosine) / PI);
        let chi = if tau >= 1.0 && along > 0.0 {
            1.0 + around(along, right)
        } else if tau <= 0.0 && along < 0.0 {
            2.0 + self.cap + around(-along, -right)
        } else if left {
            2.0 + self.cap - tau
        } else {
            tau
        };
        let middle = if left { 1.5 + self.cap } else { 0.5 };
        self.period().mul_add(-((chi - middle) / self.period()).round(), chi)
    }

    /// Where and in which direction the crown leaves the seam at `chi`.
    pub fn foot(&self, chi: f64) -> Foot {
        let chi = chi.rem_euclid(self.period());
        let (tau, angle) = if chi <= 1.0 {
            (chi, 0.0)
        } else if chi < 1.0 + self.cap {
            (1.0, PI * (chi - 1.0) / self.cap)
        } else if chi <= 2.0 + self.cap {
            (2.0 + self.cap - chi, PI)
        } else {
            (0.0, PI + PI * (chi - 2.0 - self.cap) / self.cap)
        };
        let frame = self.frame(tau);
        let (sin_a, cos_a) = pxfm::f_sincos(angle);
        Foot {
            tau,
            away: frame.right * cos_a + frame.tangent * sin_a,
        }
    }

    /// `chi` at which a strand's bank passes seam parameter `tau`.
    pub fn chi_at(&self, strand: usize, tau: f64) -> f64 {
        if self.roots[strand].left {
            2.0 + self.cap - tau
        } else {
            tau
        }
    }

    /// Seam parameter at which a strand's bank passes `chi`, clamped to the seam's ends.
    pub fn tau_at(&self, strand: usize, chi: f64) -> f64 {
        // Both banks run linearly along the seam, so the map is its own inverse.
        self.chi_at(strand, chi).clamp(0.0, 1.0)
    }

    /// Strands, in shell order, that root beyond the front (0) or back (1) end.
    pub fn pole_strands(&self, end: usize) -> Vec<usize> {
        #[allow(clippy::cast_precision_loss)]
        let tau = end as f64;
        (0..self.roots.len())
            .filter(|&i| (self.roots[i].tau - tau).abs() < f64::EPSILON)
            .collect()
    }

    /// Weights of the strands that shape the crown at `tau`: half from each bank, linear between its roots.
    pub fn weights(&self, tau: f64) -> Vec<(usize, f64)> {
        let mut weights = Vec::new();
        for left in [false, true] {
            let bank = || self.roots.iter().enumerate().filter(move |(_, root)| root.left == left);
            // Several strands share a parameter only at an end; they count together there.
            let at = |value: f64| -> Vec<usize> {
                bank()
                    .filter(|(_, root)| (root.tau - value).abs() < f64::EPSILON)
                    .map(|(i, _)| i)
                    .collect()
            };
            let taus = || bank().map(|(_, root)| root.tau);
            let below = taus().filter(|&t| t <= tau).fold(f64::NEG_INFINITY, f64::max);
            let above = taus().filter(|&t| t >= tau).fold(f64::INFINITY, f64::min);
            let share = if !below.is_finite() {
                1.0
            } else if !above.is_finite() || above <= below {
                0.0
            } else {
                (tau - below) / (above - below)
            };
            for (strands, share) in [(at(below), 1.0 - share), (at(above), share)] {
                #[allow(clippy::cast_precision_loss)]
                let each = 0.5 * share / strands.len().max(1) as f64;
                weights.extend(strands.into_iter().filter(|_| share > 0.0).map(|i| (i, each)));
            }
        }
        weights
    }

    /// Half thickness of the crown at `tau`.
    pub fn half_thickness(&self, tau: f64) -> f64 {
        self.weights(tau)
            .into_iter()
            .map(|(i, w)| w * self.roots[i].station.hth)
            .sum()
    }

    /// Morphs and root UV of the crown at `tau`.
    pub fn carry(&self, tau: f64) -> Carry {
        Carry::weighted(&self.weights(tau), |i| self.roots[i].station.carry())
    }

    /// Outward normal of the seam at `tau`: between the authored normal and the one of the banks.
    pub fn normal(&self, tau: f64) -> DVec3 {
        self.frame(tau).normal
    }

    fn frame(&self, tau: f64) -> SeamFrame {
        let seam = self.curve.sample(tau);
        let banks: DVec3 = self
            .weights(tau)
            .into_iter()
            .map(|(i, w)| self.roots[i].station.r * w)
            .sum();
        let banks = banks.normalize_or(self.roots[0].station.r);
        let normal = seam
            .normal
            .map_or(banks, |n| if n.dot(banks) < 0.0 { banks - n } else { banks + n });
        let normal = normal
            .reject_from_normalized(seam.tangent)
            .try_normalize()
            .unwrap_or_else(|| stable_orthogonal(seam.tangent));
        SeamFrame {
            tangent: seam.tangent,
            right: seam.tangent.cross(normal),
            normal,
        }
    }

    /// Share of the authored valley depth left at `tau`: it fades out toward an end that strands fan around.
    pub fn valley(&self, tau: f64) -> f64 {
        let [front, back] = [tau, 1.0 - tau].map(|distance| smoothstep01(distance / self.fade));
        let [fades_front, fades_back] = self.fades_at;
        (if fades_front { front } else { 1.0 }) * (if fades_back { back } else { 1.0 })
    }

    /// Sideways distance from each root to the seam.
    pub fn clearances(&self) -> Vec<f64> {
        self.roots
            .iter()
            .map(|root| clearance(&self.curve, root.station.pos, self.normal(root.tau)))
            .collect()
    }
}

/// Reports bank roots so close to `root_seam` that both shoulder rings of the recessed parting fold into a slot.
pub fn root_clearance_warning(clearances: &[f64], strand_ids: &[i32], seam_depth_m: f64) -> Option<String> {
    if seam_depth_m <= 0.0 {
        return None;
    }
    let required = (ROOT_CLEARANCE_DEPTH_FRAC * seam_depth_m).max(MIN_ROOT_CLEARANCE_M);
    let mut strands = Vec::new();
    let mut min_clearance = f64::INFINITY;
    for (&clearance, &strand) in clearances.iter().zip(strand_ids) {
        if clearance < required {
            strands.push(strand);
            min_clearance = min_clearance.min(clearance);
        }
    }
    if strands.is_empty() {
        return None;
    }
    strands.sort_unstable();
    Some(format!(
        "parted crown shoulders collapse into a vertical slot: bank guide roots of strands {strands:?} sit as close as \
         {:.2} mm sideways to root_seam, below the {:.2} mm needed for seam_depth_m {seam_depth_m}; move those roots \
         away from root_seam",
        min_clearance * 1e3,
        required * 1e3,
    ))
}
