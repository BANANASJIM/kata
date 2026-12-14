use super::{
    design::{Controls, Head, Layout},
    layout::Net,
    openings, step,
};
use glam::{DVec2, DVec3};
use kata_lib::loft;
use std::collections::BTreeMap;
use std::f64::consts::FRAC_PI_2;

type Row = Vec<(usize, f64)>;

pub(super) struct Skin {
    pub contacts: Vec<usize>,
    pub names: Vec<String>,
    pub rows: Vec<Row>,
    pub rays: Vec<DVec3>,
    pub points: Vec<DVec3>,
}

fn volume([u, v]: [f64; 2], [x, y, w, h]: [f64; 4]) -> f64 {
    (-0.5 * ((v - y) / h).mul_add((v - y) / h, ((u - x) / w).powi(2))).exp()
}

fn relief(p: [f64; 2], shape: [f64; 4], symmetric: bool) -> f64 {
    let [x, y, a, b] = shape;
    let w = volume(p, shape);
    if symmetric && x != 0. {
        (w + volume(p, [-x, y, a, b])) / (1. + (-2. * (x / a).powi(2)).exp())
    } else {
        w
    }
}

fn ray(layout: &Layout, uv: DVec2, height: f64) -> (DVec3, DVec3) {
    let [a, b, lift] = layout.lift;
    let [enter, start, end, leave] = layout.fade;
    let [base, pole] = layout.dome;

    let [temple, back, top] = layout.occiput;
    let leave = (top - leave).mul_add(step(temple, back, uv.x.abs()), leave);
    let ramp = step(enter, start, uv.y) * step(leave, end, uv.y);
    let h = (lift * step(a, b, uv.x.abs())).mul_add(ramp, uv.y);
    let latitude = ((h - base) / (pole - base)).max(0.) * FRAC_PI_2;
    let [bottom, upper, radius] = layout.throat;
    let z = h - layout.pivot;
    let slope = z.min(0.) - (layout.blend - z.abs()).max(0.).powi(2) / (4. * layout.blend);
    let weight = step(bottom, upper, uv.y);
    let y = height.mul_add(latitude.sin(), h.min(base) - slope) + (1. - weight) * slope * radius / layout.slope;
    let angle = uv.x / layout.arc;
    let (s, c) = angle.sin_cos();
    (
        DVec3::new(0., y, layout.axis),
        DVec3::new(s * latitude.cos(), slope * weight / layout.slope, c * latitude.cos()),
    )
}

fn profile(head: &Head, c: &Controls, uv: DVec2, offset: f64) -> (DVec3, DVec3, bool) {
    let p = [uv.x.abs(), uv.y];
    let prior = &head.prior;
    let grid = &prior.grid;
    let n = grid.u.len();
    let weights = loft::tensor(&grid.u, &grid.v, p);
    let base = weights.iter().map(|&(i, w)| w * prior.radii[i / n][i % n]).sum::<f64>();
    let mut r = base;
    for &[x, y, w, h, gain] in &prior.ridge {
        r = volume(p, [x, y, w, h]).mul_add(gain, r);
    }
    for (name, &shape) in &head.volumes {
        if c[name] != 0. {
            let w = relief(p, shape, head.skull.is_some());
            r = c[name].mul_add(w, r);
        }
    }
    r += offset;
    let (mut origin, mut dir) = ray(&head.layout, uv, c["skull.height"]);
    let mut clipped = false;
    if let Some(skull) = &head.skull {
        let (level, tilt) = skull.frame(head, p, &weights);
        if uv.y <= head.layout.dome[0] {
            origin.y = level;
            dir.y = 0.;
            origin += dir * base;
            let (vertical, radial) = tilt.sin_cos();
            dir = dir * radial + DVec3::Y * vertical;
            origin -= dir * base;
        }
        for (key, &[x, y, w, h, dy, dz]) in &skull.shifts {
            if c[key] != 0. {
                origin += DVec3::new(0., dy, dz) * (c[key] * relief(p, [x, y, w, h], true));
            }
        }
        let min = skull.floor(level, uv.x / head.layout.arc);
        clipped = r < min;
        r = r.max(min);
    }
    (origin + dir * r, dir, clipped)
}

impl Skin {
    pub fn build(head: &Head, net: &Net, c: &Controls) -> Self {
        let mut skin = Self {
            contacts: Vec::new(),
            names: Vec::new(),
            rows: vec![Row::new(); net.uv.len()],
            rays: Vec::new(),
            points: Vec::new(),
        };
        skin.fields(head, net);
        skin.rings(head, net);
        let coefficients: Vec<_> = skin.names.iter().map(|key| c[key]).collect();
        for (&uv, row) in net.uv.iter().zip(&mut skin.rows) {
            let offset = row.iter().map(|&(i, w)| coefficients[i] * w).sum();
            let (point, dir, clipped) = profile(head, c, uv, offset);
            if clipped {
                row.clear();
                skin.contacts.push(skin.points.len());
            }
            skin.points.push(point);
            skin.rays.push(dir);
        }
        skin
    }

    fn fields(&mut self, head: &Head, net: &Net) {
        for (name, grid) in &head.fields {
            let offset = self.names.len();
            self.names.extend(grid.names(name));
            for (&p, row) in net.uv.iter().zip(&mut self.rows) {
                let [x, y] = [p.x.abs(), p.y];
                let gain = grid
                    .support
                    .map_or(1., |[a, b, d, e, f, g]| step(b, a, x) * step(d, e, y) * step(g, f, y));
                if gain > 0. {
                    row.extend(
                        loft::tensor(&grid.u, &grid.v, [x, y])
                            .into_iter()
                            .map(|(i, w)| (i + offset, w * gain)),
                    );
                }
            }
        }
    }

    fn rings(&mut self, head: &Head, net: &Net) {
        let mut offsets = BTreeMap::new();
        for (name, curve) in &head.curves {
            offsets.insert(name.as_str(), self.names.len());
            self.names.extend(curve.depths(name));
        }
        for (&part, rings) in &net.rings {
            let name = if part == "mouth" { "mouth" } else { "eye" };
            let curve = &head.curves[name];
            for (k, ring) in rings.iter().enumerate().skip(1) {
                let radial = loft::section(&curve.rows, k as f64);
                for (i, &point) in ring.iter().enumerate() {
                    let t = i as f64 / ring.len() as f64;
                    let basis = if name == "mouth" {
                        openings::lip(t, curve.depth)
                    } else {
                        loft::periodic(if part == "eye.R" { 0.5 - t } else { t }, curve.depth)
                    };
                    for &(j, h) in &radial {
                        if j > 0 {
                            let start = offsets[name] + (j - 1) * curve.depth;
                            self.rows[point].extend(basis.map(|(m, w)| (start + m, w * h)));
                        }
                    }
                }
            }
        }
    }
}
