use glam::DVec3;

use super::slide::normal;

pub struct Wedge {
    pub ids: [usize; 4],
    pub area: f64,
    pub clearance: f64,
    pub compression: f64,
}

// Sweep the triangle one corner at a time. Ordering by shared edge endpoints
// makes adjacent prisms choose the same diagonal, even with opposite windings.
pub(super) fn prism(a: [usize; 3], b: [usize; 3]) -> [[usize; 4]; 3] {
    let mut order = [0, 1, 2];
    order.sort_unstable_by_key(|&i| a[i].min(b[i]));
    let mut side = a;
    order.map(|i| {
        let cell = [a[i], side[(i + 1) % 3], side[(i + 2) % 3], b[i]];
        side[i] = b[i];
        cell
    })
}

pub fn wedges(a: [usize; 3], b: [usize; 3], area: f64, clearance: f64, compression: f64) -> Vec<Wedge> {
    prism(a, b)
        .into_iter()
        .filter(|ids| ids[0] != ids[3])
        .map(|ids| Wedge {
            ids,
            area,
            clearance,
            compression,
        })
        .collect()
}

impl Wedge {
    pub fn height(&self, x: &[DVec3]) -> f64 {
        let [a, b, c, d] = self.ids;
        normal([a, b, c], x).dot(x[d] - x[a]) / (2. * self.area)
    }

    // A finite penalty also works at the coincident reference configuration.
    #[cfg(test)]
    pub fn energy(&self, x: &[DVec3], g: &mut [DVec3]) -> f64 {
        let strain = (self.height(x) / self.clearance - 1.).min(0.);
        let pressure = self.compression * self.clearance * strain.powi(3);
        let [a, b, c, d] = self.ids;
        let [u, v, w] = [b, c, d].map(|i| x[i] - x[a]);
        let [db, dc, dd] = [v.cross(w), w.cross(u), u.cross(v)].map(|n| n * (pressure / 6.));
        g[a] -= db + dc + dd;
        g[b] += db;
        g[c] += dc;
        g[d] += dd;
        self.area * pressure * self.clearance * strain / 12.
    }
}
