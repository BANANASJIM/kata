//! Two directed lines on one part meet: each pair of points at the same arc-length fraction moves
//! to a target between them, recomputed from the lines as they stand rather than from old offsets.
use crate::{Rows, labels};
use glam::Vec3;
use kata_kernel::field::{geodesic, radial_kernel, referenced};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Clone, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct Meet {
    #[serde(default)]
    pub id: String,
    /// Stable point IDs along the first line, in order.
    pub a: Vec<u64>,
    /// Stable point IDs along the second line, in the same direction.
    pub b: Vec<u64>,
    /// Where the lines meet between them: 0 on `a`, 1 on `b`.
    #[serde(default = "half")]
    pub at: f32,
    /// Signed gap left between the lines along the direction from `a` to `b` before they meet.
    #[serde(default)]
    pub gap_m: f32,
    /// Surface distance over which the points around the lines follow, fading out.
    #[serde(default)]
    pub fade_m: f32,
    /// Close the lines in this morph instead of in the rest shape.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub morph: Option<String>,
}

const fn half() -> f32 {
    0.5
}

/// Why the relation could not be recomputed. The points stay where the earlier steps put them.
pub struct Lost {
    pub missing: Vec<u64>,
    pub reason: String,
}

/// One displacement per row, and what the caller reports.
pub struct Solved {
    pub shifts: Vec<Vec3>,
    pub notes: Value,
}

struct Line {
    rows: Vec<usize>,
    open: Vec<Vec3>,
    closed: Vec<Vec3>,
    fractions: Vec<f32>,
}

impl Line {
    fn new(ids: &[u64], used: &[bool], lookup: &Rows, open: &[Vec3], closed: &[Vec3]) -> Result<Self, Lost> {
        let missing: Vec<_> = ids
            .iter()
            .copied()
            .filter(|id| !lookup.get(id).is_some_and(|rows| rows.iter().any(|&r| used[r])))
            .collect();
        if !missing.is_empty() {
            return Err(Lost {
                missing,
                reason: "line points are no longer on the part".into(),
            });
        }
        let rows: Vec<_> = ids
            .iter()
            .map(|id| lookup[id].iter().copied().find(|&r| used[r]).expect("used row"))
            .collect();
        let closed: Vec<_> = rows.iter().map(|&r| closed[r]).collect();
        let mut lengths = vec![0.];
        for pair in closed.windows(2) {
            lengths.push(lengths.last().expect("start") + pair[0].distance(pair[1]));
        }
        let total = *lengths.last().expect("length");
        if total <= 0. || !total.is_finite() {
            return Err(Lost {
                missing: Vec::new(),
                reason: "a line collapsed to a point".into(),
            });
        }
        Ok(Self {
            open: rows.iter().map(|&r| open[r]).collect(),
            fractions: lengths.iter().map(|l| l / total).collect(),
            rows,
            closed,
        })
    }

    fn sample(&self, points: &[Vec3], t: f32) -> Vec3 {
        let k = self.fractions.partition_point(|&f| f < t).clamp(1, points.len() - 1);
        let (f0, f1) = (self.fractions[k - 1], self.fractions[k]);
        let u = if f1 > f0 {
            ((t - f0) / (f1 - f0)).clamp(0., 1.)
        } else {
            0.
        };
        points[k - 1].lerp(points[k], u)
    }
}

impl Meet {
    pub fn validate(&self) -> Result<(), String> {
        for line in [&self.a, &self.b] {
            let mut seen = line.clone();
            seen.sort_unstable();
            seen.dedup();
            if line.len() < 2 || seen.len() != line.len() {
                return Err("each line needs two or more distinct point IDs".into());
            }
        }
        if !(0.0..=1.).contains(&self.at) || !self.gap_m.is_finite() || !(0.0..f32::INFINITY).contains(&self.fade_m) {
            return Err("at lies in [0, 1], gap_m is finite and fade_m is a nonnegative distance".into());
        }
        Ok(())
    }

    /// Displacements that bring the lines together in `closed`, the rest positions or a morph's
    /// target. The gap direction comes from the rest positions, where the lines are apart.
    pub fn solve(&self, mesh: &Mesh, lookup: &Rows, closed: &[Vec3]) -> Result<Solved, Lost> {
        let used = referenced(mesh);
        let (twins, _) = labels(&[], mesh, lookup).map_err(|reason| Lost {
            missing: Vec::new(),
            reason,
        })?;
        let open: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
        let a = Line::new(&self.a, &used, lookup, &open, closed)?;
        let b = Line::new(&self.b, &used, lookup, &open, closed)?;
        let ids: HashMap<usize, u64> = a
            .rows
            .iter()
            .zip(&self.a)
            .chain(b.rows.iter().zip(&self.b))
            .map(|(&r, &id)| (r, id))
            .collect();
        let mut moves = HashMap::<usize, (Vec3, f32)>::new();
        // A point on both lines, such as a shared corner, goes to the meeting point itself.
        for (line, other, side) in [(&a, &b, -0.5_f32), (&b, &a, 0.5)] {
            for (k, (&row, &t)) in line.rows.iter().zip(&line.fractions).enumerate() {
                let (here, there) = (line.closed[k], other.sample(&other.closed, t));
                let meeting = if side < 0. {
                    here.lerp(there, self.at)
                } else {
                    there.lerp(here, self.at)
                };
                let gap = if self.gap_m == 0. || other.rows.contains(&row) {
                    Vec3::ZERO
                } else {
                    let across = (line.open[k] - other.sample(&other.open, t)) * side.signum();
                    let direction = across.try_normalize().ok_or_else(|| Lost {
                        missing: vec![ids[&row]],
                        reason: "the lines touch at rest, so the gap has no direction".into(),
                    })?;
                    direction * (side * self.gap_m)
                };
                let entry = moves.entry(row).or_default();
                entry.0 += meeting + gap - here;
                entry.1 += 1.;
            }
        }
        let curve: Vec<(usize, Vec3)> = moves.into_iter().map(|(r, (sum, n))| (r, sum / n)).collect();
        let mut shifts = vec![Vec3::ZERO; mesh.positions.len()];
        for &(r, shift) in &curve {
            shifts[r] = shift;
        }
        let faded = self.fade(mesh, &twins, &used, &open, &curve, &mut shifts);
        for row in 0..shifts.len() {
            shifts[row] = shifts[twins[row] as usize];
        }
        let mut peak = 0_f32;
        let mut count = 0;
        for shift in &shifts {
            if *shift != Vec3::ZERO {
                count += 1;
                peak = peak.max(shift.length());
            }
        }
        let after = |line: &Line| -> Vec<Vec3> {
            line.rows
                .iter()
                .zip(&line.closed)
                .map(|(&r, &p)| p + shifts[r])
                .collect()
        };
        let (a_after, b_after) = (after(&a), after(&b));
        let gap_error = a
            .fractions
            .iter()
            .zip(&a_after)
            .zip(&a.rows)
            .filter(|(_, row)| !b.rows.contains(*row))
            .map(|((&t, &p), _)| (b.sample(&b_after, t).distance(p) - self.gap_m.abs()).abs())
            .fold(0_f32, f32::max);
        Ok(Solved {
            shifts,
            notes: json!({"state":"recomputed", "pairs": a.rows.len().max(b.rows.len()),
                "gap_error_m": gap_error, "peak_move_m": peak, "moved": count, "faded": faded}),
        })
    }

    // Points near the lines take the inverse-distance blend of the line moves, fading with
    // surface distance so the lines do not crease the surface.
    fn fade(
        &self,
        mesh: &Mesh,
        twins: &[u32],
        used: &[bool],
        open: &[Vec3],
        curve: &[(usize, Vec3)],
        shifts: &mut [Vec3],
    ) -> usize {
        if self.fade_m == 0. {
            return 0;
        }
        let distance = geodesic::distances(mesh, twins, curve.iter().map(|&(r, _)| (r, 0.)));
        let on_line: std::collections::HashSet<_> = curve.iter().map(|&(r, _)| twins[r]).collect();
        let mut faded = 0;
        for (row, shift) in shifts.iter_mut().enumerate() {
            let d = distance[twins[row] as usize];
            if !used[row] || on_line.contains(&twins[row]) || d >= self.fade_m {
                continue;
            }
            let (mut sum, mut weight) = (Vec3::ZERO, 0.);
            for &(r, s) in curve {
                let w = open[row].distance_squared(open[r]).max(f32::MIN_POSITIVE).powi(-2);
                sum += s * w;
                weight += w;
            }
            let k = radial_kernel(f64::from(d / self.fade_m).powi(2), true);
            #[allow(clippy::cast_possible_truncation)]
            let k = k as f32;
            *shift = sum / weight * k;
            faded += 1;
        }
        faded
    }
}
