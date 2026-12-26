//! Alignment of members that cover different spans of a common structure.
use std::collections::BTreeMap;

use glam::DVec3;

use super::{MIN_ARC_LEN, usize_to_f64};

/// Fractional station of a point's nearest projection onto an arc-length sampled line.
fn projected_station(primary: &[DVec3], point: DVec3) -> f64 {
    let mut nearest = f64::INFINITY;
    let mut station = 0.0;
    for (k, edge) in primary.windows(2).enumerate() {
        let along = edge[1] - edge[0];
        let t = ((point - edge[0]).dot(along) / along.length_squared().max(f64::MIN_POSITIVE)).clamp(0.0, 1.0);
        let distance = point.distance_squared(edge[0] + t * along);
        if distance < nearest {
            nearest = distance;
            station = usize_to_f64(k) + t;
        }
    }
    station
}

pub(super) fn mean_line(members: &[usize], lines: &[Vec<DVec3>], lengths: &[f64], structures: &[i32]) -> Vec<DVec3> {
    let last = lines[0].len() - 1;
    let mut primary = BTreeMap::new();
    for &i in members {
        if structures[i] >= 0 {
            let longest = primary.entry(structures[i]).or_insert(i);
            if lengths[i] > lengths[*longest] {
                *longest = i;
            }
        }
    }
    let mut sum = vec![DVec3::ZERO; last + 1];
    let mut weights = vec![0.0; last + 1];
    for &i in members {
        let line = &lines[i];
        let weight = lengths[i].max(MIN_ARC_LEN);
        // A short member only contributes where it runs alongside its structure's primary arc.
        let (start, end) = match primary.get(&structures[i]) {
            Some(&p) if p != i => (
                projected_station(&lines[p], line[0]),
                projected_station(&lines[p], line[last]),
            ),
            _ => (0.0, usize_to_f64(last)),
        };
        if end <= start {
            continue;
        }
        for (k, point) in sum.iter_mut().enumerate() {
            let at = usize_to_f64(k);
            if !(start..=end).contains(&at) {
                continue;
            }
            let local = (at - start) / (end - start) * usize_to_f64(last);
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let lo = (local as usize).min(last - 1);
            *point += line[lo].lerp(line[lo + 1], local - usize_to_f64(lo)) * weight;
            weights[k] += weight;
        }
    }
    for (point, weight) in sum.iter_mut().zip(weights) {
        *point /= weight;
    }
    sum
}

#[cfg(test)]
mod tests {
    #[test]
    fn short_members_contribute_only_at_their_projected_stations() {
        use glam::DVec3;
        let primary: Vec<_> = (0..=4).map(|i| DVec3::Y * f64::from(i)).collect();
        let middle: Vec<_> = (0..=4)
            .map(|i| DVec3::new(1.0, 0.5_f64.mul_add(f64::from(i), 1.0), 0.0))
            .collect();
        let lines = [primary, middle];
        let line = super::mean_line(&[0, 1], &lines, &[4.0, 2.0], &[3, 3]);
        assert_eq!(line[0], lines[0][0]);
        assert_eq!(line[4], lines[0][4]);
        assert!(line[2].distance(DVec3::new(1.0 / 3.0, 2.0, 0.0)) < 1e-9);
        let separate = super::mean_line(&[0, 1], &lines, &[4.0, 2.0], &[3, 4]);
        assert!(separate[4].y < 4.0);
    }
}
