use glam::DVec3;
use serde::Deserialize;

#[derive(Deserialize, Clone, Copy)]
#[serde(deny_unknown_fields)]
pub struct Bond {
    pub compression: f64,
    pub separation: f64,
    pub tangent: f64,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Patch {
    pub bond: Bond,
    pub clearance_m: Option<f64>,
    pub faces: Vec<[[usize; 3]; 2]>,
}

impl Patch {
    pub fn offsets(&self, x: &[DVec3]) -> Vec<[[f64; 2]; 3]> {
        self.faces
            .iter()
            .map(|&[a, b]| {
                let n = normal(a, x).normalize();
                std::array::from_fn(|i| {
                    let d = x[b[i]] - x[a[i]];
                    let gap = d.dot(n);
                    [gap, (d - n * gap).length()]
                })
            })
            .collect()
    }
}

pub struct Interface {
    pub a: [usize; 3],
    pub b: [usize; 3],
    pub bond: Bond,
    pub area: f64,
}

impl Interface {
    pub fn energy(&self, x: &[DVec3], g: &mut [DVec3]) -> f64 {
        let (value, ga, gb) = self.bond.energy(self.area, self.a.map(|i| x[i]), self.b.map(|i| x[i]));
        for k in 0..3 {
            g[self.a[k]] += ga[k];
            g[self.b[k]] += gb[k];
        }
        value
    }
}

pub fn normal([a, b, c]: [usize; 3], x: &[DVec3]) -> DVec3 {
    (x[b] - x[a]).cross(x[c] - x[a])
}

impl Bond {
    pub fn check(self) -> Result<(), String> {
        if self.compression.min(self.separation).min(self.tangent) < 0. {
            return Err("negative interface stiffness".into());
        }
        Ok(())
    }

    // Three material pairs share one moving tangent plane. Its derivative
    // supplies the moment on the master face even when the layers slide.
    pub fn energy(self, area: f64, master: [DVec3; 3], slave: [DVec3; 3]) -> (f64, [DVec3; 3], [DVec3; 3]) {
        let u = master[1] - master[0];
        let v = master[2] - master[0];
        let cross = u.cross(v);
        let n = cross.normalize();
        let mut dn = DVec3::ZERO;
        let mut energy = 0.;
        let mut force = [DVec3::ZERO; 3];
        for i in 0..3 {
            let delta = slave[i] - master[i];
            let gap = delta.dot(n);
            let k = if gap < 0. { self.compression } else { self.separation };
            let pressure = (k - self.tangent) * gap;
            force[i] = (delta * self.tangent + n * pressure) * (area / 3.);
            dn += delta * (pressure * area / 3.);
            energy = delta.dot(force[i]).mul_add(0.5, energy);
        }
        let dc = (dn - n * dn.dot(n)) / cross.length();
        let du = v.cross(dc);
        let dv = dc.cross(u);
        (energy, [-force[0] - du - dv, du - force[1], dv - force[2]], force)
    }
}
