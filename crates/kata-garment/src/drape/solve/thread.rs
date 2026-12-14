//! Cords resist extension only. During basting the free length decreases
//! from the placed chord to the fed length, without shrinking the cloth.
use super::{Assembly, Draft, Node, Vec3, curvature};
use std::collections::BTreeSet;

pub(super) struct Spring {
    pub other: usize,
    pub rest: f32,
    pub k: f32,
    pub payout: Option<f32>,
}

pub(super) fn connect(nodes: &mut [Node], [a, b]: [usize; 2], rest: f32, k: f32, payout: Option<f32>) {
    if a != b {
        for (i, other) in [(a, b), (b, a)] {
            nodes[i].links.push(Spring { other, rest, k, payout });
        }
    }
}

impl Assembly {
    pub(super) fn threads(&self, draft: &Draft, nodes: &mut [Node], placed: Option<&[Vec3]>) {
        let cord = |nodes: &mut [Node], pair: [usize; 2], rest: f32, k: f32| {
            let ids = pair.map(|i| self.leader[i]);
            let slack = placed.map_or(0., |x| (x[ids[0]].distance(x[ids[1]]) - rest).max(0.));
            connect(nodes, ids, rest, k, Some(slack));
        };
        for (id, tracks) in &self.tracks {
            let machine = draft.interfaces[id].machine.as_ref().expect("compiled machine");
            for track in tracks {
                for span in &track.stitches {
                    cord(nodes, span.ends, span.fed_m, machine.tension);
                    if let Some(e) = &machine.elastic {
                        cord(nodes, span.ends, span.fed_m * e.ratio, e.stiffness);
                    }
                }
                if placed.is_some() && machine.foot > 0. {
                    for line in track.vertices.windows(3) {
                        let ids = [line[0], line[1], line[2]].map(|i| self.leader[i]);
                        curvature(nodes, ids, [1., -2., 1.], Vec3::ZERO, machine.foot);
                    }
                }
            }
        }
        if placed.is_some() {
            let mut sewn = BTreeSet::new();
            for [a, b] in draft.seams.values() {
                for (i, j) in self.pairs(a, b) {
                    if sewn.insert((i.min(j), i.max(j))) {
                        cord(nodes, [i, j], 0., draft.solve.stitch);
                    }
                }
            }
        }
    }
}
