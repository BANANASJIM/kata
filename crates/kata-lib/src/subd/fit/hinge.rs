use glam::DVec3;
use kata_model::interpolated_percentile;
use serde_json::{Value, json};
use std::collections::{BTreeMap, BTreeSet};

use super::{Cage, Row};
use crate::topology::edge_key;

pub(super) struct Hinges {
    rows: Vec<([usize; 4], bool)>,
}

impl Hinges {
    pub(super) fn new(cage: &Cage, chains: &[Vec<usize>]) -> Self {
        let guides: BTreeSet<_> = chains
            .iter()
            .flat_map(|chain| chain.windows(2).map(|e| edge_key(e[0], e[1])))
            .collect();
        let mut across = BTreeMap::new();
        let mut rows = Vec::new();
        for f in &cage.faces {
            for k in 1..f.len() - 1 {
                let mut tri = [f[0], f[k], f[k + 1]];
                for _ in 0..3 {
                    let [i, j, u] = tri;
                    let e = edge_key(i, j);
                    if let Some(v) = across.remove(&e) {
                        rows.push(([i, j, u, v], guides.contains(&e) || cage.sharp.edge(e) > 0.));
                    } else {
                        across.insert(e, u);
                    }
                    tri.rotate_left(1);
                }
            }
        }
        Self { rows }
    }

    // Unfold the two triangles around their shared edge. The difference
    // of cross-edge slopes is zero for any planar patch, even on a skew grid.
    pub(super) fn slopes(&self, x: &[DVec3]) -> Vec<Row> {
        self.rows
            .iter()
            .filter(|r| !r.1)
            .filter_map(|&([a, b, c, d], _)| {
                let e = x[b] - x[a];
                let projection = |i: usize| {
                    let t = (x[i] - x[a]).dot(e) / e.length_squared();
                    let h = x[i].distance(x[a] + t * e);
                    (t, h)
                };
                let (s, u) = projection(c);
                let (t, v) = projection(d);
                if !(u > 0. && v > 0.) {
                    return None;
                }
                let scale = (e.length() * (u + v)).sqrt();
                let (w, z) = (scale / u, scale / v);
                let m = s.mul_add(w, t * z);
                Some(vec![(a, m - w - z), (b, -m), (c, w), (d, z)])
            })
            .collect()
    }

    pub(super) fn inspect(&self, cage: &Cage, x: &[DVec3]) -> Value {
        let mut outside = Vec::new();
        let mut features = Vec::new();
        let mut worst = None;
        let mut peak = 0_f64;
        for &([a, b, c, d], protected) in &self.rows {
            let e = x[b] - x[a];
            let n = e.cross(x[c] - x[a]).normalize_or_zero();
            let m = (x[d] - x[a]).cross(e).normalize_or_zero();
            let deg = n.dot(m).clamp(-1., 1.).acos().to_degrees();
            if protected {
                features.push(deg);
            } else {
                outside.push(deg);
                if deg > peak {
                    peak = deg;
                    worst = Some([a, b].map(|i| cage.point_ids[i]));
                }
            }
        }
        json!({"off_feature_p95_deg":interpolated_percentile(&outside,95.),"off_feature_max_deg":peak,"worst_edge":worst,"feature_p95_deg":interpolated_percentile(&features,95.)})
    }
}
