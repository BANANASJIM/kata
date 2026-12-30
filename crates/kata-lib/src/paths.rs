//! Shortest paths along the edges of a graph.

use std::cmp::Reverse;
use std::collections::BinaryHeap;

/// Paths that differ by no more are equally long, so that rounding does not decide which seed a point belongs to.
const TIE_M: f64 = 1e-12;

/// For each of `count` points the length of the shortest path from a seed, and the tag of that seed. None where no path
/// is within `limit`.
///
/// Seeds are points with the length their paths start at and a tag. The lowest tag wins between equally long paths.
/// `neighbors` gives the points an edge away with its length, which must not be negative.
pub fn nearest<T: Copy + PartialOrd, I: IntoIterator<Item = (usize, f64)>>(
    count: usize,
    seeds: impl IntoIterator<Item = (usize, f64, T)>,
    limit: f64,
    neighbors: impl Fn(usize) -> I,
) -> Vec<Option<(f64, T)>> {
    let mut found: Vec<Option<(f64, T)>> = vec![None; count];
    let mut queue = BinaryHeap::new();
    let mut offers: Vec<_> = seeds.into_iter().collect();
    loop {
        while let Some((point, length, tag)) = offers.pop() {
            let better = found[point]
                .is_none_or(|(best, holder)| length < best - TIE_M || (length <= best + TIE_M && tag < holder));
            if length <= limit && better {
                found[point] = Some((length, tag));
                queue.push(Reverse((length.to_bits(), point)));
            }
        }
        let Some(Reverse((bits, point))) = queue.pop() else {
            return found;
        };
        let (length, tag) = found[point].expect("a queued point has a path");
        if bits == length.to_bits() {
            offers.extend(
                neighbors(point)
                    .into_iter()
                    .map(|(next, edge)| (next, length + edge, tag)),
            );
        }
    }
}

#[test]
fn the_lowest_tag_takes_a_tie_and_the_limit_is_included() {
    let line = |i: usize| {
        [i.checked_sub(1), (i < 4).then_some(i + 1)]
            .into_iter()
            .flatten()
            .map(|j| (j, 1.))
    };
    let found = nearest(5, [(4, 0., 1), (0, 0., 2)], 2., line);
    assert_eq!(
        found,
        [
            Some((0., 2)),
            Some((1., 2)),
            Some((2., 1)),
            Some((1., 1)),
            Some((0., 1))
        ]
    );
    assert_eq!(nearest(5, [(0, 0., ())], 1., line)[2], None);
}
