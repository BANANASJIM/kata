//! Symmetric influence selection for a fixed joint budget.
use std::collections::{BTreeMap, BTreeSet};

use kata_model::Skeleton;

/// Relative tolerance for small differences between mirrored samples after smoothing.
const SIBLING_TIE: f64 = 0.01;

/// The side token may precede both a chain number and a joint number.
pub(super) fn sibling_joints(skeleton: &Skeleton, columns: &BTreeMap<u16, usize>) -> BTreeMap<u16, (u16, usize)> {
    let mut siblings = BTreeMap::new();
    for (&joint, &column) in columns {
        let name = &skeleton.names[usize::from(joint)];
        let mut offset = 0;
        for token in name.split(['.', '_']) {
            if token == "L" {
                let mut other = name.clone();
                other.replace_range(offset..=offset, "R");
                if let Some(right) = skeleton.index(&other).and_then(|j| u16::try_from(j).ok())
                    && let Some(&peer) = columns.get(&right)
                {
                    siblings.insert(joint, (right, peer));
                    siblings.insert(right, (joint, column));
                    break;
                }
            }
            offset += token.len() + 1;
        }
    }
    siblings
}

/// Keep as much weight as possible without splitting ties across the mirror plane.
pub(super) fn truncate_influences(
    pairs: &mut Vec<(u16, f64)>,
    limit: usize,
    siblings: &BTreeMap<u16, (u16, usize)>,
    row: &[f64],
) {
    if pairs.len() <= limit || siblings.is_empty() || limit == 1 {
        pairs.truncate(limit);
        return;
    }
    let mut singles = Vec::new();
    let mut twins = Vec::new();
    for &entry @ (j, w) in pairs.iter() {
        if let Some(&(k, column)) = siblings.get(&j)
            && (row[column] - w).abs() <= SIBLING_TIE * w.max(row[column])
        {
            if j < k {
                twins.push([entry, (k, row[column])]);
            }
        } else {
            singles.push(entry);
        }
    }
    if twins.is_empty() {
        pairs.truncate(limit);
        return;
    }
    let total = |pair: &[(u16, f64); 2]| pair[0].1 + pair[1].1;
    twins.sort_by(|a, b| total(b).total_cmp(&total(a)));
    let mut best = 0;
    let mut kept = 0.0;
    let mut weight = 0.0;
    for count in 0..=twins.len().min(limit / 2) {
        if count > 0 {
            weight += total(&twins[count - 1]);
        }
        let score = weight + singles.iter().take(limit - 2 * count).map(|item| item.1).sum::<f64>();
        if score > kept {
            best = count;
            kept = score;
        }
    }
    let chosen: BTreeSet<_> = singles
        .iter()
        .take(limit - 2 * best)
        .chain(twins.iter().take(best).flatten())
        .map(|item| item.0)
        .collect();
    pairs.retain(|item| chosen.contains(&item.0));
}

#[cfg(test)]
mod tests {
    #[test]
    fn truncation_preserves_equal_siblings_across_an_odd_cut() {
        let mut weights = vec![(0, 0.3), (1, 0.2), (2, 0.18), (3, 0.16), (4, 0.16)];
        let siblings = [(3, (4, 4)), (4, (3, 3))].into_iter().collect();
        let dense: Vec<_> = weights.iter().map(|pair| pair.1).collect();
        super::truncate_influences(&mut weights, 4, &siblings, &dense);
        assert_eq!(weights, [(0, 0.3), (1, 0.2), (3, 0.16), (4, 0.16)]);
    }
}
