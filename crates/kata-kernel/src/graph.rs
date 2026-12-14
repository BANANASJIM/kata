//! Deterministic independent sets for coupled vertex updates.

pub fn colors<I: Iterator<Item = usize>>(
    count: usize,
    moving: impl Iterator<Item = usize>,
    neighbors: impl Fn(usize) -> I,
) -> Vec<Vec<usize>> {
    let mut assigned = vec![usize::MAX; count];
    let mut groups: Vec<Vec<usize>> = vec![];
    for i in moving {
        let mut used = vec![false; groups.len()];
        for j in neighbors(i) {
            if let Some(taken) = used.get_mut(assigned[j]) {
                *taken = true;
            }
        }
        let color = used.iter().position(|&busy| !busy).unwrap_or(groups.len());
        if color == groups.len() {
            groups.push(vec![]);
        }
        assigned[i] = color;
        groups[color].push(i);
    }
    groups
}
