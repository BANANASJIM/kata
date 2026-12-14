use super::{
    design::{Controls, Head, Layout},
    openings::outline,
};
use glam::DVec2;
use std::collections::BTreeMap;
use std::f64::consts::PI;

#[derive(Default)]
pub(super) struct Net {
    pub uv: Vec<DVec2>,
    pub quads: Vec<[usize; 4]>,
    pub rings: BTreeMap<&'static str, Vec<Vec<usize>>>,
    pub neck: Vec<usize>,
    pub crown: usize,
    pub mounts: BTreeMap<&'static str, Vec<usize>>,
    pub points: Vec<usize>,
    pub faces: Vec<usize>,
    pub ear_marks: BTreeMap<String, usize>,
}

fn inside([l, r, b, t]: [f64; 4], p: DVec2) -> bool {
    p.x > l && p.x < r && p.y > b && p.y < t
}

fn station(axis: &[f64], value: f64) -> usize {
    axis.iter()
        .position(|&x| x.to_bits() == value.to_bits())
        .expect("layout station")
}

fn perimeter(grid: &[Vec<usize>], [l, r, b, t]: [usize; 4]) -> Vec<usize> {
    let mid = usize::midpoint(b, t);
    (mid..t)
        .map(|j| grid[j][l])
        .chain((l..r).map(|i| grid[t][i]))
        .chain((b + 1..=t).rev().map(|j| grid[j][r]))
        .chain((l + 1..=r).rev().map(|i| grid[b][i]))
        .chain((b..mid).map(|j| grid[j][l]))
        .collect()
}

impl Net {
    pub fn build(head: &Head, c: &Controls, mount: Option<[f64; 4]>) -> Self {
        let layout = &head.layout;
        let half = layout.u.len();
        let mut u: Vec<_> = layout.u[1..]
            .iter()
            .rev()
            .map(|x| -x)
            .chain(layout.u.iter().copied())
            .collect();
        u.push(layout.arc * PI);
        let [l, r, b, t] = layout.eye;
        let windows = [
            ("eye.L", layout.eye),
            ("eye.R", [-r, -l, b, t]),
            ("mouth", layout.mouth),
        ];
        let mut net = Self::default();
        let mut grid = Vec::new();
        for &v in &layout.v {
            let mut row = Vec::new();
            for &x in &u {
                let p = DVec2::new(x, v);
                row.push(net.uv.len());
                if !windows.iter().any(|&(_, rect)| inside(rect, p)) {
                    net.uv.push(p);
                }
            }
            grid.push(row);
        }
        for (k, pair) in grid.windows(2).enumerate() {
            for i in 0..u.len() {
                let j = (i + 1) % u.len();
                let q = [pair[0][i], pair[0][j], pair[1][j], pair[1][i]];
                let center = DVec2::new(f64::midpoint(u[i], u[j]), f64::midpoint(layout.v[k], layout.v[k + 1]));
                if i + 1 == u.len() || !windows.iter().any(|&(_, rect)| inside(rect, center)) {
                    net.quads.push(q);
                }
            }
        }
        for (name, [a, d, y, z]) in windows {
            let idx = perimeter(
                &grid,
                [
                    station(&u, a),
                    station(&u, d),
                    station(&layout.v, y),
                    station(&layout.v, z),
                ],
            );
            net.opening(head, c, name, idx);
        }
        net.relax(layout);
        net.corners(layout);
        let mut top = grid.last().expect("skull").clone();
        top.rotate_left(half - 1);
        net.neck.clone_from(&grid[0]);
        net.neck.rotate_left(half - 1);
        let [start, end] = layout.redistribute;
        for p in &mut net.uv {
            if p.y > start {
                let i = layout.u.partition_point(|&x| x < p.x.abs());
                let target = p.x.signum() * layout.arc * PI * i as f64 / half as f64;
                p.x = (target - p.x).mul_add(super::step(start, end, p.y), p.x);
            }
        }
        net.cap(layout, &top);
        net.fair_cap(layout);
        if let Some(skull) = &head.skull {
            for uv in &mut net.uv {
                skull.temple(c, uv);
            }
        }
        if let Some(window) = mount {
            net.mount(&grid, &u, &layout.v, window);
        }
        net
    }

    fn mount(&mut self, grid: &[Vec<usize>], u: &[f64], v: &[f64], [a, d, y, z]: [f64; 4]) {
        let mut keep = vec![true; self.uv.len()];
        for (name, left, right) in [("ear.L", a, d), ("ear.R", -d, -a)] {
            let [l, r, b, t] = [station(u, left), station(u, right), station(v, y), station(v, z)];
            self.mounts.insert(name, perimeter(grid, [l, r, b, t]));
            for row in &grid[b + 1..t] {
                for &i in &row[l + 1..r] {
                    keep[i] = false;
                }
            }
        }
        self.cut(&keep);
    }

    fn cut(&mut self, keep: &[bool]) {
        let mut remap = vec![0; keep.len()];
        for (i, &valid) in keep.iter().enumerate() {
            if valid {
                remap[i] = self.points.len();
                self.points.push(i);
            }
        }
        self.uv = self.points.iter().map(|&i| self.uv[i]).collect();
        self.crown = remap[self.crown];
        for i in self
            .rings
            .values_mut()
            .flatten()
            .flatten()
            .chain(self.mounts.values_mut().flatten())
            .chain(&mut self.neck)
        {
            *i = remap[*i];
        }
        let mut quads = Vec::new();
        for (i, q) in self.quads.iter().enumerate() {
            if q.iter().all(|&v| keep[v]) {
                quads.push(q.map(|v| remap[v]));
                self.faces.push(i);
            }
        }
        self.quads = quads;
    }

    fn opening(&mut self, head: &Head, c: &Controls, name: &'static str, outer: Vec<usize>) {
        let count = outer.len();
        let key = if name == "mouth" { "mouth" } else { "eye" };
        let curve = &head.curves[key];
        let rim = |phase| {
            let mut p = outline(c, key, curve, phase);
            if key == "eye"
                && let Some(skull) = &head.skull
            {
                p += skull.lid_shift(c, phase);
            }
            p
        };
        let mut rings = vec![outer];
        for &f in &head.layout.rings {
            let start = self.uv.len();
            let prev = rings.last().expect("outer ring");
            for i in 0..count {
                let j = (i + 1) % count;
                let t = i as f64 / count as f64;
                let inner = if name == "eye.R" {
                    rim(0.5 - t) * DVec2::new(-1., 1.)
                } else {
                    rim(t)
                };
                self.uv.push(self.uv[rings[0][i]].lerp(inner, f));
                self.quads.push([prev[i], start + i, start + j, prev[j]]);
            }
            rings.push((start..start + count).collect());
        }
        self.rings.insert(name, rings);
    }

    fn relax(&mut self, l: &Layout) {
        let mut neighbors = vec![Vec::new(); self.uv.len()];
        for q in &self.quads {
            for i in 0..4 {
                neighbors[q[i]].push(q[(i + 1) % 4]);
            }
        }
        let mut next = self.uv.clone();
        for _ in 0..l.passes {
            for rings in self.rings.values() {
                for (row, &f) in rings.iter().zip(&l.relax) {
                    for &i in row {
                        let n = &neighbors[i];
                        let center = n.iter().map(|&k| self.uv[k]).sum::<DVec2>() / n.len() as f64;
                        next[i] = self.uv[i].lerp(center, f);
                    }
                }
            }
            std::mem::swap(&mut next, &mut self.uv);
        }
    }

    // The lip slit terminates tangentially. Center the support rows on its
    // endpoints so a smile does not pull one side across the other.
    fn corners(&mut self, l: &Layout) {
        let rings = &self.rings["mouth"];
        let rim = rings.last().expect("lip rim");
        for corner in [0, rim.len() / 2] {
            for (row, &gain) in rings.iter().skip(1).zip(&l.rings) {
                let shift = self.uv[rim[corner]].y - self.uv[row[corner]].y;
                for i in 0..l.corner_span {
                    let weight = super::step(l.corner_span as f64, 0., i as f64);
                    let up = (corner + i) % rim.len();
                    let down = (corner + rim.len() - i) % rim.len();
                    let delta = shift * weight * gain;
                    self.uv[row[up]].y += delta;
                    if up != down {
                        self.uv[row[down]].y += delta;
                    }
                }
            }
        }
    }

    fn fair_cap(&mut self, l: &Layout) {
        let mut plane: Vec<_> = self
            .uv
            .iter()
            .map(|p| DVec2::from_angle(p.x / l.arc) * (l.dome[1] - p.y))
            .collect();
        let mut edges = BTreeMap::<usize, Vec<usize>>::new();
        for q in &self.quads {
            for i in 0..4 {
                if self.uv[q[i]].y > l.redistribute[1] {
                    edges.entry(q[i]).or_default().push(q[(i + 1) % 4]);
                }
            }
        }
        let mut next = plane.clone();
        for _ in 0..l.passes {
            for (&i, row) in &edges {
                next[i] = plane[i].midpoint(row.iter().map(|&j| plane[j]).sum::<DVec2>() / row.len() as f64);
            }
            std::mem::swap(&mut plane, &mut next);
        }
        for &i in edges.keys() {
            self.uv[i] = DVec2::new(plane[i].to_angle() * l.arc, l.dome[1] - plane[i].length());
        }
    }

    // Concentric squares share the last latitude, avoiding a fan at the pole.
    fn cap(&mut self, l: &Layout, top: &[usize]) {
        let [_, pole] = l.dome;
        let base = l.v[l.v.len() - 1];
        disk(top, &mut self.quads, |angle, distance| {
            let i = self.uv.len();
            if distance == 0. {
                self.crown = i;
            }
            self.uv.push(DVec2::new(
                l.arc * angle.sin().atan2(angle.cos()),
                distance.mul_add(-(pole - base), pole),
            ));
            i
        });
    }
}

pub(super) fn disk(top: &[usize], quads: &mut Vec<[usize; 4]>, mut emit: impl FnMut(f64, f64) -> usize) {
    let size = top.len() / 4;
    let mut grid = vec![vec![0; size + 1]; size + 1];
    for (j, row) in grid.iter_mut().enumerate() {
        for (i, id) in row.iter_mut().enumerate() {
            let x = i as f64 * 2. / size as f64 - 1.;
            let y = j as f64 * 2. / size as f64 - 1.;
            let distance = x.abs().max(y.abs());
            let turn = if x.abs() > y.abs() {
                x.signum().mul_add(2., y / x)
            } else if y < 0. {
                -x / y
            } else if y > 0. {
                4. - x / y
            } else {
                0.
            };
            let angle = turn * PI / 4.;
            if i == 0 || j == 0 || i == size || j == size {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let k = (turn.rem_euclid(8.) * size as f64 / 2.).round() as usize;
                *id = top[k % top.len()];
            } else {
                *id = emit(angle, distance);
            }
        }
    }
    for pair in grid.windows(2) {
        for i in 0..size {
            quads.push([pair[0][i], pair[0][i + 1], pair[1][i + 1], pair[1][i]]);
        }
    }
}
