//! A line of places on a surface, and how it goes on past its ends.
use glam::DVec3;

/// Points taken over at the ends of a loop or a mirrored line, so that it runs on smoothly.
const LAP: usize = 6;

/// How the line goes on past its first and last point.
#[derive(Clone, Copy)]
pub(super) struct Ends {
    pub(super) closed: bool,
    pub(super) mirrored: [bool; 2],
}

#[derive(Clone, Copy)]
pub(super) struct Place {
    pub(super) point: DVec3,
    pub(super) normal: DVec3,
}

fn flip(v: DVec3) -> DVec3 {
    v * DVec3::new(-1., 1., 1.)
}

/// The natural cubic spline through `points`, read at the middle of each step between them.
fn middles(points: &[DVec3]) -> Vec<DVec3> {
    let steps: Vec<_> = points.windows(2).map(|w| w[0].distance(w[1])).collect();
    let count = points.len();
    // Second derivatives, by the Thomas algorithm.
    let mut upper = vec![0.; count];
    let mut bend = vec![DVec3::ZERO; count];
    for i in 1..count - 1 {
        let slope = |k: usize| (points[k + 1] - points[k]) / steps[k];
        let pivot = steps[i - 1].mul_add(-upper[i - 1], 2. * (steps[i - 1] + steps[i]));
        upper[i] = steps[i] / pivot;
        bend[i] = ((slope(i) - slope(i - 1)) * 6. - bend[i - 1] * steps[i - 1]) / pivot;
    }
    for i in (0..count - 1).rev() {
        let next = bend[i + 1];
        bend[i] -= next * upper[i];
    }
    (0..count - 1)
        .map(|i| (points[i] + points[i + 1]) / 2. - (bend[i] + bend[i + 1]) * (steps[i] * steps[i] / 16.))
        .collect()
}

impl Ends {
    /// The points with some more on either side, and how many were put in front.
    fn extend<T: Copy>(self, row: &[T], mirror: impl Fn(T) -> T) -> (Vec<T>, usize) {
        let count = row.len();
        let lap = LAP.min(count - 1);
        let (mut before, mut after) = (Vec::new(), Vec::new());
        if self.closed {
            before.extend((0..lap).map(|k| row[(count - lap + k) % count]));
            after.extend((0..=lap).map(|k| row[k % count]));
        }
        if self.mirrored[0] {
            before.extend((1..=lap).rev().map(|k| mirror(row[k])));
        }
        if self.mirrored[1] {
            after.extend((1..=lap).map(|k| mirror(row[count - 1 - k])));
        }
        let front = before.len();
        before.extend_from_slice(row);
        before.extend(after);
        (before, front)
    }

    /// Middles of the steps of the line. A closed one has a step back to its start.
    pub(super) fn middles(self, points: &[DVec3]) -> Vec<DVec3> {
        let (row, front) = self.extend(points, flip);
        let steps = points.len() - usize::from(!self.closed);
        middles(&row)[front..front + steps].to_vec()
    }
}

/// The way the line runs at `i`, over `span` points to both sides.
pub(super) fn direction(line: &[Place], i: usize, ends: Ends, span: usize) -> DVec3 {
    let last = line.len() - 1;
    for (end, inner) in [(0, 1), (last, last - 1)] {
        if i == end && ends.mirrored[usize::from(end > 0)] {
            return DVec3::X * (line[end.max(inner)].point.x - line[end.min(inner)].point.x).signum();
        }
    }
    let span = span.clamp(1, last / 2);
    let (before, after) = if ends.closed {
        ((i + line.len() - span) % line.len(), (i + span) % line.len())
    } else {
        (i.saturating_sub(span), (i + span).min(last))
    };
    (line[after].point - line[before].point).normalize_or_zero()
}

/// Distance of each place along the line, and the whole length.
pub(super) fn arc(line: &[Place], ends: Ends) -> (Vec<f64>, f64) {
    let mut s = vec![0.];
    for w in line.windows(2) {
        s.push(s[s.len() - 1] + w[0].point.distance(w[1].point));
    }
    let last = s[s.len() - 1];
    let back = if ends.closed {
        line[line.len() - 1].point.distance(line[0].point)
    } else {
        0.
    };
    (s, last + back)
}

pub(super) fn nearest(line: &[Place], p: DVec3) -> usize {
    (0..line.len())
        .min_by(|&a, &b| {
            line[a]
                .point
                .distance_squared(p)
                .total_cmp(&line[b].point.distance_squared(p))
        })
        .expect("a line")
}
