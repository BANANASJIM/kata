//! What stiffness between 0 and 1 takes back of a fit.
use glam::DVec3;

use super::{Goal, guard::Guard};

/// How little a control may lead its neighbor in the end, as a part of the edge between them. So nothing is held back
/// further away than about eight times the distance by which a stiff point stays behind. A triangle that turns over even
/// then is left to the report.
const LEAST_SLACK: f64 = 1. / 8.;

impl Goal<'_> {
    pub(super) fn has_partial_stiffness(&self) -> bool {
        self.compliance.iter().any(|&c| c > 0. && c < 1.)
    }

    /// The part of its move that each control keeps: what its stiffness leaves it, but no more than lets it lead a
    /// neighbor by `slack` of the edge between them.
    ///
    /// So a place is held back over a distance that goes by how far the stiff point stays behind, not by the number of
    /// edges, and narrow rows that rolled over go back as one.
    fn kept(&self, moves: &[f64], edges: &[(usize, usize, f64)], slack: &[f64]) -> Vec<f64> {
        // What is held stays without this.
        let keeps = |&c: &f64| if c == 0. { 1. } else { c };
        let mut part: Vec<_> = self.compliance.iter().map(keeps).collect();
        loop {
            let before = part.clone();
            for &(a, b, length) in edges {
                let lead = slack[a].min(slack[b]) * length / moves[a].max(moves[b]);
                part[a] = part[a].min(part[b] + lead);
                part[b] = part[b].min(part[a] + lead);
            }
            if let Some(twins) = &self.twins {
                part = (0..part.len()).map(|i| part[i].min(part[twins.of(i)])).collect();
            }
            self.locks.limit(&mut part);
            if part == before {
                return part;
            }
        }
    }

    /// The fit `x` with a part of the move taken back, first as stiffness alone says and then with the neighbors held
    /// back as well where a triangle would turn over between them.
    pub(super) fn damp(&self, guard: &Guard, x: &[DVec3]) -> [Vec<DVec3>; 2] {
        let start = &self.cage.positions;
        let ends = guard.ends([start, x]);
        let moves: Vec<_> = start.iter().zip(x).map(|(p, q)| p.distance(*q)).collect();
        let edges = self.cage.edges().into_iter();
        let edges: Vec<_> = edges
            .map(|(a, b)| (a, b, start[a].distance(start[b]).min(x[a].distance(x[b]))))
            .collect();
        let mut slack = vec![f64::INFINITY; x.len()];
        let mut damped = None;
        loop {
            let part = self.kept(&moves, &edges, &slack);
            let mut next: Vec<_> = (0..x.len()).map(|i| start[i].lerp(x[i], part[i])).collect();
            self.locks.project(start, &mut next);
            let mut tight = guard.between(&ends, &next);
            tight.retain(|&i, _| slack[i] > LEAST_SLACK);
            let damped = damped.get_or_insert_with(|| next.clone());
            if tight.is_empty() {
                return [std::mem::take(damped), next];
            }
            for i in tight.into_keys() {
                slack[i] = slack[i].min(2.) / 2.;
            }
        }
    }
}
