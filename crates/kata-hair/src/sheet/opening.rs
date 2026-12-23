//! When and how fast a seam opens along the curve parameter.

use crate::blend::{interval_share, sample_profile, smoothstep01};

/// Share of the welded run after which the groove takes on the section's own profile.
const NATIVE_ONSET: f64 = 0.55;
/// Shortest release where the guides leave room for it: its rings stay apart in the single-precision `curve_u`.
const MIN_RELEASE_DU: f64 = 1e-3;

/// Opening curve of one seam.
#[derive(Clone, Debug)]
pub struct SeamSchedule {
    /// `split_u` of a canopy seam or the junction of a fork.
    pub u_start: f64,
    /// First parameter at which both sides are free.
    pub u_end: f64,
    /// The guides were too short for the full release length.
    pub clamped: bool,
    /// Groove depth along the welded run; empty at a fork.
    pub flute: Vec<f64>,
}

impl SeamSchedule {
    /// A release over `length_m` of guide, but never longer than `u_room`; `m_per_u` converts the parameter.
    pub fn new(u_start: f64, length_m: f64, m_per_u: f64, u_room: f64, flute: Vec<f64>) -> Self {
        let wanted = length_m / m_per_u;
        Self {
            u_start,
            u_end: u_start + wanted.max(MIN_RELEASE_DU).min(u_room),
            clamped: wanted > u_room,
            flute,
        }
    }

    /// `omega`: 0 while welded, 1 once free, with zero slope at both ends.
    pub fn opening(&self, u: f64) -> f64 {
        smoothstep01(interval_share(self.u_start, self.u_end, u))
    }

    /// How far the groove has turned from a cosine flute into the section's own profile.
    pub fn nativeness(&self, u: f64) -> f64 {
        smoothstep01((u / self.u_start - NATIVE_ONSET) / (1.0 - NATIVE_ONSET))
    }

    pub fn flute_depth(&self, u: f64) -> f64 {
        sample_profile(&self.flute, u / self.u_start)
    }

    /// Whether the seam is opening just below `u`.
    pub fn releasing(&self, u: f64) -> bool {
        (self.u_start..self.u_end).contains(&u)
    }

    /// Parameters of the `rings` release rings, the last one at `u_end`.
    pub fn stations(&self, rings: usize) -> impl Iterator<Item = f64> + '_ {
        #[allow(clippy::cast_precision_loss)]
        (1..=rings).map(move |i| {
            if i == rings {
                self.u_end
            } else {
                (self.u_end - self.u_start).mul_add(i as f64 / rings as f64, self.u_start)
            }
        })
    }

    /// Least distance between a release ring and any other ring, so that no row of slivers appears.
    #[allow(clippy::cast_precision_loss)]
    pub fn min_ring_gap(&self, rings: usize) -> f64 {
        0.5 * (self.u_end - self.u_start) / rings as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn opening_is_monotone_with_flat_ends() {
        let seam = SeamSchedule::new(0.35, 0.05, 0.4, 0.5, vec![0.3]);
        assert!(!seam.clamped);
        assert!((seam.u_end - 0.475).abs() < 1e-12);
        assert!(seam.opening(seam.u_start).abs() < f64::EPSILON);
        assert!((seam.opening(seam.u_end) - 1.0).abs() < f64::EPSILON);
        let h = 1e-8;
        assert!((seam.opening(seam.u_start + h) - seam.opening(seam.u_start - h)) / (2.0 * h) < 1e-6);
        assert!((seam.opening(seam.u_end + h) - seam.opening(seam.u_end - h)) / (2.0 * h) < 1e-6);
        let samples: Vec<f64> = (0..=1000).map(|i| seam.opening(f64::from(i) / 1000.0)).collect();
        assert!(samples.windows(2).all(|pair| pair[0] <= pair[1]));
    }

    #[test]
    fn a_short_guide_clamps_the_release() {
        let seam = SeamSchedule::new(0.5, 0.4, 0.4, 0.45, Vec::new());
        assert!(seam.clamped);
        assert!((seam.u_end - 0.95).abs() < 1e-12);
    }

    #[test]
    fn a_release_without_length_still_takes_some_guide() {
        for length in [0.0, 1e-200] {
            let seam = SeamSchedule::new(0.5, length, 0.4, 0.45, Vec::new());
            assert!((seam.u_end - seam.u_start - MIN_RELEASE_DU).abs() < 1e-12);
            assert!(!seam.clamped);
        }
    }

    #[test]
    fn a_release_without_room_opens_in_one_step() {
        let seam = SeamSchedule::new(0.5, 0.1, 0.4, 0.0, Vec::new());
        assert_eq!(
            [0.4, 0.5, 0.6].map(|u| seam.opening(u).to_bits()),
            [0.0, 1.0, 1.0].map(f64::to_bits)
        );
    }
}
