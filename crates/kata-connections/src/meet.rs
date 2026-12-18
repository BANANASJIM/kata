//! Two directed lines on one part meet: each pair of points at the same arc-length fraction moves
//! to a target between them, recomputed from the lines as they stand rather than from old offsets.
use crate::{Rows, labels};
use glam::Vec3;
use kata_kernel::field::{radial_kernel, referenced};
use kata_model::Mesh;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::cmp::Reverse;
use std::collections::{BTreeMap, BinaryHeap};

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

fn absent(ids: &[u64], used: &[bool], lookup: &Rows) -> Vec<u64> {
    ids.iter()
        .copied()
        .filter(|id| !lookup.get(id).is_some_and(|rows| rows.iter().any(|&r| used[r])))
        .collect()
}

impl Line {
    fn new(ids: &[u64], used: &[bool], lookup: &Rows, open: &[Vec3], closed: &[Vec3]) -> Result<Self, Lost> {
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
                missing: ids.to_vec(),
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

    fn at(&self, points: &[Vec3], t: f32) -> Vec3 {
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
        let missing: Vec<u64> = [&self.a, &self.b]
            .into_iter()
            .flat_map(|ids| absent(ids, &used, lookup))
            .collect();
        if !missing.is_empty() {
            return Err(Lost {
                missing,
                reason: "line points are no longer on the part".into(),
            });
        }
        let (twins, _) = labels(&[], mesh, lookup).map_err(|reason| Lost {
            missing: Vec::new(),
            reason,
        })?;
        let open: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
        let a = Line::new(&self.a, &used, lookup, &open, closed)?;
        let b = Line::new(&self.b, &used, lookup, &open, closed)?;
        let curve = self.moves(&a, &b)?;
        let mut shifts = vec![Vec3::ZERO; mesh.positions.len()];
        for (&r, &shift) in &curve {
            shifts[r] = shift;
        }
        let faded = self.fade(mesh, &twins, &open, &curve, &mut shifts);
        for row in 0..shifts.len() {
            shifts[row] = shifts[twins[row] as usize];
        }
        if let Some(row) = shifts.iter().position(|s| !s.is_finite()) {
            return Err(Lost {
                missing: lookup
                    .iter()
                    .filter(|(_, r)| r.contains(&row))
                    .map(|(&id, _)| id)
                    .collect(),
                reason: "the meeting point is not finite".into(),
            });
        }
        let mut peak = 0_f32;
        let mut count = 0;
        for shift in &shifts {
            if *shift != Vec3::ZERO {
                count += 1;
                peak = peak.max(shift.length());
            }
        }
        Ok(Solved {
            notes: json!({"state":"recomputed", "pairs": a.rows.len().max(b.rows.len()),
                "gap_error_m": self.gap_error(&a, &b, &shifts), "peak_move_m": peak, "moved": count, "faded": faded}),
            shifts,
        })
    }

    // Each point on a line goes to the meeting point at its fraction, less half the gap. A point
    // on both lines, such as a shared corner, goes to the meeting point itself. Rows stay sorted
    // so the result does not depend on iteration order.
    fn moves(&self, a: &Line, b: &Line) -> Result<BTreeMap<usize, Vec3>, Lost> {
        let mut moves = BTreeMap::<usize, (Vec3, f32)>::new();
        for (line, other, side) in [(a, b, -0.5_f32), (b, a, 0.5)] {
            let ids = if side < 0. { &self.a } else { &self.b };
            for (k, (&row, &t)) in line.rows.iter().zip(&line.fractions).enumerate() {
                let (here, there) = (line.closed[k], other.at(&other.closed, t));
                let meeting = if side < 0. {
                    here.lerp(there, self.at)
                } else {
                    there.lerp(here, self.at)
                };
                let gap = if self.gap_m == 0. || other.rows.contains(&row) {
                    Vec3::ZERO
                } else {
                    let across = (line.open[k] - other.at(&other.open, t)) * side.signum();
                    let direction = across.try_normalize().ok_or_else(|| Lost {
                        missing: vec![ids[k]],
                        reason: "the lines touch at rest, so the gap has no direction".into(),
                    })?;
                    direction * (side * self.gap_m)
                };
                let entry = moves.entry(row).or_default();
                entry.0 += meeting + gap - here;
                entry.1 += 1.;
            }
        }
        Ok(moves.into_iter().map(|(r, (sum, n))| (r, sum / n)).collect())
    }

    // Measured at every sample of both lines: the separation from the other line at the same
    // fraction against the signed gap along the direction the lines had at rest.
    fn gap_error(&self, a: &Line, b: &Line, shifts: &[Vec3]) -> f32 {
        let after = |line: &Line| -> Vec<Vec3> {
            line.rows
                .iter()
                .zip(&line.closed)
                .map(|(&r, &p)| p + shifts[r])
                .collect()
        };
        let (a_after, b_after) = (after(a), after(b));
        let miss = |line: &Line, points: &[Vec3], other: &Line, others: &[Vec3], side: f32| {
            line.fractions
                .iter()
                .enumerate()
                .filter(|(k, _)| !other.rows.contains(&line.rows[*k]))
                .map(|(k, &t)| {
                    let separation = (other.at(others, t) - points[k]) * side;
                    let direction = ((other.at(&other.open, t) - line.open[k]) * side).normalize_or_zero();
                    separation.distance(direction * self.gap_m)
                })
                .fold(0_f32, f32::max)
        };
        miss(a, &a_after, b, &b_after, 1.).max(miss(b, &b_after, a, &a_after, -1.))
    }

    /// The gap error as the part stands now: `open` holds the rest positions from before the
    /// meets, `closed` the positions now (rest or the morph's target).
    /// When a line has collapsed to a point, the error names its points.
    pub fn measure(&self, open: &Mesh, lookup: &Rows, closed: &[Vec3]) -> Result<f32, Lost> {
        let used = referenced(open);
        let missing: Vec<u64> = [&self.a, &self.b]
            .into_iter()
            .flat_map(|ids| absent(ids, &used, lookup))
            .collect();
        if !missing.is_empty() {
            return Err(Lost {
                missing,
                reason: "line points are no longer on the part".into(),
            });
        }
        let rest: Vec<Vec3> = open.positions.iter().copied().map(Vec3::from).collect();
        let a = Line::new(&self.a, &used, lookup, &rest, closed)?;
        let b = Line::new(&self.b, &used, lookup, &rest, closed)?;
        Ok(self.gap_error(&a, &b, &vec![Vec3::ZERO; closed.len()]))
    }

    // Each point near the lines takes the move of the line point it is nearest to across the
    // surface, faded with that distance. Points on other sheets, even coincident ones, are not reached.
    fn fade(
        &self,
        mesh: &Mesh,
        twins: &[u32],
        open: &[Vec3],
        curve: &BTreeMap<usize, Vec3>,
        shifts: &mut [Vec3],
    ) -> usize {
        if self.fade_m == 0. {
            return 0;
        }
        let mut neighbors = vec![Vec::new(); twins.len()];
        for face in mesh.indices.iter() {
            let [p, q, r] = face.map(|v| twins[v as usize] as usize);
            for (u, v) in [(p, q), (q, r), (r, p)] {
                neighbors[u].push(v);
                neighbors[v].push(u);
            }
        }
        let mut nearest: Vec<Option<(f32, usize)>> = vec![None; twins.len()];
        let mut queue = BinaryHeap::new();
        for &row in curve.keys() {
            let v = twins[row] as usize;
            nearest[v] = Some((0., row));
            queue.push(Reverse((0_u32, v)));
        }
        while let Some(Reverse((bits, v))) = queue.pop() {
            let (distance, source) = nearest[v].expect("queued");
            if bits != distance.to_bits() {
                continue;
            }
            for &next in &neighbors[v] {
                let d = distance + open[v].distance(open[next]);
                if d < self.fade_m && nearest[next].is_none_or(|(old, _)| d < old) {
                    nearest[next] = Some((d, source));
                    queue.push(Reverse((d.to_bits(), next)));
                }
            }
        }
        let mut faded = 0;
        for (v, found) in nearest.iter().enumerate() {
            let Some((distance, source)) = *found else { continue };
            if curve.contains_key(&v) || twins[v] as usize != v {
                continue;
            }
            let k = radial_kernel(f64::from(distance / self.fade_m).powi(2), true);
            #[allow(clippy::cast_possible_truncation)]
            let k = k as f32;
            shifts[v] = curve[&source] * k;
            faded += 1;
        }
        faded
    }
}
