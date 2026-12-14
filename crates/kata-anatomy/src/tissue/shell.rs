use super::slide::{Bond, normal};
use glam::DVec3;
use kata_lib::subd::Sampling;
use serde::Deserialize;
use std::collections::BTreeMap;

pub type Row = Vec<(usize, f64)>;

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Skin {
    pub level: u32,
    pub tension: f64,
    pub area_modulus: f64,
    pub bending: f64,
    pub rest_scale: Option<f64>,
    pub bond: Bond,
    pub anchors: Option<Vec<Row>>,
    #[serde(default)]
    pub contacts: Vec<([usize; 2], f64, f64)>,
}

pub(super) struct Edge {
    pub(super) ends: [usize; 2],
    pub(super) length: f64,
    pub(super) stiffness: f64,
}

pub(super) struct Hinge {
    pub(super) ids: [usize; 4],
    pub(super) angle: [f64; 2],
    pub(super) stiffness: f64,
}

struct Frame {
    angle: [f64; 2],
    derivative: [DVec3; 4],
}

fn frame([a, b, c, d]: [DVec3; 4]) -> Frame {
    let span = b - a;
    let axis = span.normalize();
    let left = axis.cross(c - a);
    let right = (d - a).cross(axis);
    let denom = left.length() * right.length();
    let angle = [left.dot(right) / denom, axis.dot(left.cross(right)) / denom];
    let dc = -left / left.length_squared();
    let dd = -right / right.length_squared();
    let db = -(dc * span.dot(c - a) + dd * span.dot(d - a)) / span.length_squared();
    Frame {
        angle,
        derivative: [-db - dc - dd, db, dc, dd],
    }
}

pub struct Shell<'a> {
    pub(super) map: &'a Sampling,
    pub(super) anchors: &'a [Row],
    pub(super) areas: Vec<f64>,
    pub(super) edges: Vec<Edge>,
    pub(super) hinges: Vec<Hinge>,
    pub(super) skin: &'a Skin,
}

pub fn sample(rows: &[Row], x: &[DVec3]) -> Vec<DVec3> {
    rows.iter().map(|r| r.iter().map(|&(i, w)| x[i] * w).sum()).collect()
}

#[cfg(test)]
pub(super) fn scatter(rows: &[Row], force: &[DVec3], g: &mut [DVec3]) {
    for (row, &f) in rows.iter().zip(force) {
        for &(i, w) in row {
            g[i] += f * w;
        }
    }
}

impl<'a> Shell<'a> {
    pub fn new(map: &'a Sampling, skin: &'a Skin, nodes: usize, scale: &mut [f64]) -> Result<Self, String> {
        let anchors = skin.anchors.as_deref().unwrap_or(&map.rows);
        if anchors.len() != map.rows.len()
            || anchors.iter().any(|r| {
                r.iter().any(|&(i, _)| i >= nodes)
                    || (r.iter().map(|p| p.1).sum::<f64>() - 1.).abs() > f64::EPSILON * 256.
            })
        {
            return Err("supply one unit-sum row of tissue node weights per geometric sample".into());
        }
        skin.bond.check()?;
        let rest = sample(&map.rows, &map.controls);
        let rest_scale = skin.rest_scale.unwrap_or(1.);
        if rest_scale <= 0.
            || skin.area_modulus < 0.
            || skin.tension < 0.
            || skin.bending < 0.
            || skin
                .contacts
                .iter()
                .any(|&([a, b], gap, k)| a >= rest.len() || b >= rest.len() || a == b || gap < 0. || k < 0.)
        {
            return Err(
                "check positive rest_scale, shell moduli and contact sample pairs, gaps and stiffnesses".into(),
            );
        }
        let mut areas = vec![];
        let mut edges = vec![];
        let mut hinges = vec![];
        let mut adjacency = BTreeMap::new();
        let mut diagonal = vec![0.; rest.len()];
        for &tri in &map.triangles {
            let area = normal(tri, &rest).length() * 0.5;
            if area <= 0. {
                return Err(format!("degenerate skin triangle {tri:?}"));
            }
            areas.push(area);
            let [a, b, c] = tri;
            for [i, j, k] in [tri, [b, c, a], [c, a, b]] {
                let key = (i.min(j), i.max(j));
                let length = rest[i].distance(rest[j]);
                let stiffness = area * skin.tension / (3. * length * length);
                let altitude = 2. * area / rest[j].distance(rest[k]);
                diagonal[i] +=
                    skin.area_modulus * area / altitude.powi(2) + area * skin.bond.compression / 3. + stiffness;
                diagonal[j] += stiffness;
                if let Some(&(index, l, other)) = adjacency.get(&key) {
                    let edge: &mut Edge = &mut edges[index];
                    edge.stiffness += stiffness;
                    let ids = [i, j, k, l];
                    let f = frame(ids.map(|id| rest[id]));
                    let stiffness: f64 = skin.bending * length * length / (area + other);
                    // Small digit and inset triangles can be much stiffer in bending than in stretch.
                    for (id, d) in ids.into_iter().zip(f.derivative) {
                        diagonal[id] = stiffness.mul_add(d.length_squared(), diagonal[id]);
                    }
                    hinges.push(Hinge {
                        ids,
                        angle: f.angle,
                        stiffness,
                    });
                } else {
                    adjacency.insert(key, (edges.len(), k, area));
                    edges.push(Edge {
                        ends: [i, j],
                        length: length * rest_scale,
                        stiffness,
                    });
                }
            }
        }
        for (row, s) in map.rows.iter().zip(diagonal) {
            for &(i, w) in row {
                scale[i] = f64::mul_add(w * w, s, scale[i]);
            }
        }
        Ok(Self {
            map,
            anchors,
            areas,
            edges,
            hinges,
            skin,
        })
    }

    pub fn points(&self, x: &[DVec3], q: &[DVec3]) -> (Vec<DVec3>, Vec<DVec3>) {
        (sample(self.anchors, x), sample(&self.map.rows, q))
    }

    #[cfg(test)]
    pub fn energy(&self, x: &[DVec3], q: &[DVec3], gx: &mut [DVec3], gq: &mut [DVec3]) -> f64 {
        let (base, p) = self.points(x, q);
        let mut gp = vec![DVec3::ZERO; p.len()];
        let mut gb = vec![DVec3::ZERO; p.len()];
        let mut total = 0.;
        let area_scale = self.skin.rest_scale.unwrap_or(1.).powi(2);
        for (&tri, &area) in self.map.triangles.iter().zip(&self.areas) {
            let (value, db, dp) = self.skin.bond.energy(area, tri.map(|i| base[i]), tri.map(|i| p[i]));
            total += value + membrane(&p, &mut gp, tri, area * area_scale, self.skin.area_modulus);
            for (k, i) in tri.into_iter().enumerate() {
                gp[i] += dp[k];
                gb[i] += db[k];
            }
        }
        for edge in &self.edges {
            total += spring(&p, &mut gp, edge.ends, edge.length, edge.stiffness);
        }
        for &([a, b], gap, k) in &self.skin.contacts {
            if p[a].distance_squared(p[b]) < gap * gap {
                total += spring(&p, &mut gp, [a, b], gap, k);
            }
        }
        for h in &self.hinges {
            let f = frame(h.ids.map(|i| p[i]));
            let [c, s] = f.angle;
            let [c0, s0] = h.angle;
            total = f64::mul_add(h.stiffness, f64::mul_add(s, -s0, f64::mul_add(c, -c0, 1.)), total);
            let moment = h.stiffness * f64::mul_add(c, -s0, s * c0);
            for (i, d) in h.ids.into_iter().zip(f.derivative) {
                gp[i] += moment * d;
            }
        }
        scatter(&self.map.rows, &gp, gq);
        scatter(self.anchors, &gb, gx);
        total
    }
}

#[cfg(test)]
fn spring(p: &[DVec3], g: &mut [DVec3], [a, b]: [usize; 2], length: f64, k: f64) -> f64 {
    let d = p[b] - p[a];
    let stretch = d.length() - length;
    let force = d.normalize() * (k * stretch);
    g[b] += force;
    g[a] -= force;
    0.5 * k * stretch * stretch
}

// Symmetric area strain diverges as a hinge loses its normal.
#[cfg(test)]
fn membrane(p: &[DVec3], g: &mut [DVec3], tri: [usize; 3], area: f64, k: f64) -> f64 {
    let [a, b, c] = tri;
    let n = normal(tri, p);
    let ratio = 0.5 * n.length() / area;
    let derivative = n.normalize() * (0.25 * k * (ratio.recip().mul_add(-ratio.recip(), 1.)));
    let db = (p[c] - p[a]).cross(derivative);
    let dc = derivative.cross(p[b] - p[a]);
    g[a] -= db + dc;
    g[b] += db;
    g[c] += dc;
    area * k * 0.5 * (ratio - 1.).powi(2) / ratio
}
