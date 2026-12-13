//! Implicit Euler vertex block descent. Alternate traversal for symmetry,
//! project compressed springs' negative transverse Hessian eigenvalues to zero.
mod gpu;
use super::{
    Assembly, Collider, Draft, Vec3,
    contact::{self, Limit, Obstacle},
    guide::Guide,
};
use glam::Mat3;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct Cloth {
    pub steps: u32,
    backend: gpu::Backend,
    smooth: u32,
    iterations: u32,
    dt: f32,
    damping: f32,
    gravity: [f32; 3],
    pub(super) density: f32,
    pub(super) stretch: f32,
    pub(super) shear: f32,
    pub(super) bend: f32,
    guide: f32,
    pub(super) self_gap: Option<f32>,
    pub(super) search: f32,
    contact: f32,
    relaxation: f32,
}

impl Default for Cloth {
    fn default() -> Self {
        Self {
            steps: 24,
            backend: gpu::Backend::Auto,
            smooth: 0,
            iterations: 8,
            dt: 0.008,
            damping: 0.66,
            gravity: [0., -9.81, 0.],
            density: 0.22,
            stretch: 165.,
            shear: 52.,
            bend: 0.32,
            guide: 85.,
            self_gap: None,
            search: 0.004,
            contact: 500.,
            relaxation: 0.88,
        }
    }
}

impl Cloth {
    fn device(&self, nodes: &[Node], groups: &[Vec<usize>]) -> Result<(Option<gpu::Solver>, String), String> {
        if self.steps == 0 {
            return Ok((None, "placement".into()));
        }
        match gpu::Solver::new(self.backend, nodes, groups) {
            Ok(Some(device)) => {
                let name = device.name();
                Ok((Some(device), name))
            }
            Ok(None) => Ok((None, "cpu".into())),
            Err(e) if self.backend == gpu::Backend::Auto => Ok((None, format!("cpu: {e}"))),
            Err(e) => Err(e),
        }
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.dt <= 0.
            || self.density <= 0.
            || self.search <= 0.
            || [self.stretch, self.shear, self.bend, self.guide, self.contact]
                .iter()
                .any(|&v| v < 0.)
            || !(0.0..=1.).contains(&self.damping)
            || !(0.0..=1.).contains(&self.relaxation)
            || self.self_gap.is_some_and(|g| g < 0. || g > self.search)
        {
            return Err("use positive dt, density, search, nonnegative stiffness, self_gap in 0..search and damping, relaxation in 0..1".into());
        }
        Ok(())
    }
}

#[derive(Default)]
struct Node {
    mass: f32,
    surface: contact::SurfaceProps,
    guide: f32,
    links: Vec<(usize, f32, f32)>,
    bends: Vec<Bend>,
}

struct Bend {
    ends: [usize; 2],
    weights: [f32; 3],
    target: Vec3,
}

fn outer(n: Vec3, k: f32) -> Mat3 {
    let v = n * k;
    Mat3::from_cols(n * v.x, n * v.y, n * v.z)
}

impl Node {
    fn step(&self, xyz: &[Vec3], index: usize, load: Vec3, old: Vec3, limit: &Limit, cloth: &Cloth) -> Vec3 {
        let p = xyz[index];
        let mut diag = self.mass + self.guide;
        let mut rhs = load - diag * p;
        let mut hessian = Mat3::ZERO;
        for &(j, rest, k) in &self.links {
            let delta = xyz[j] - p;
            let length = delta.length();
            if length > 0. {
                let axis = delta / length;
                let force = k * (length - rest);
                rhs += force * axis;
                let iso = (force / length).max(0.);
                diag += iso;
                hessian += outer(axis, k - iso);
            }
        }
        for bend in &self.bends {
            let [own, left, right] = bend.weights;
            let [j, l] = bend.ends;
            rhs += bend.target - (own * p + left * xyz[j] + right * xyz[l]);
            diag += own;
        }
        for plane in &limit.planes {
            let gap = plane.offset - plane.normal.dot(p - old);
            if gap > 0. {
                rhs += plane.normal * (cloth.contact * gap);
                hessian += outer(plane.normal, cloth.contact);
            }
        }
        hessian += Mat3::IDENTITY * diag;
        let step = hessian.inverse() * rhs;
        old + (p - old + step * cloth.relaxation).clamp_length_max(limit.radius)
    }
}

const fn order(iter: u32, k: usize, n: usize) -> usize {
    if iter.is_multiple_of(2) { k } else { n - 1 - k }
}

// Both endpoints of a spring and every vertex of a curvature stencil
// must belong to different batches, including across welded seams.
fn colors(nodes: &[Node], moving: &[usize]) -> Vec<Vec<usize>> {
    let mut assigned = vec![usize::MAX; nodes.len()];
    let mut groups: Vec<Vec<usize>> = vec![];
    for &i in moving {
        let node = &nodes[i];
        let neighbors = node
            .links
            .iter()
            .map(|l| l.0)
            .chain(node.bends.iter().flat_map(|b| b.ends));
        let mut used = vec![false; groups.len()];
        for j in neighbors {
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

impl Assembly {
    fn nodes(&self, draft: &Draft, fields: &[Guide]) -> Result<Vec<Node>, String> {
        let cloth = &draft.solve;
        let mut nodes: Vec<_> = (0..self.rest.len()).map(|_| Node::default()).collect();
        let mut gathered = BTreeMap::new();
        for (id, edges) in &self.edges {
            let factor = draft.interfaces[id].gather;
            if (factor - 1.0).abs() > f32::EPSILON {
                for &[i, j] in edges {
                    gathered.insert((i.min(j), i.max(j)), factor);
                }
            }
        }
        let length = |i: usize, j: usize| self.rest[i].distance(self.rest[j]);
        for (id, chart) in &self.layout {
            let cols = chart.columns;
            let cut = &draft.panels[id];
            let fabric = cut.material(draft)?;
            let stretch = |i: usize, j: usize| cut.stiffness(self.rest[i] - self.rest[j], [fabric.warp, fabric.weft]);
            let guide = cut.guide.unwrap_or(cloth.guide);
            let point = |i: usize| Vec3::from(self.strip.positions[i]);
            for (i, top, bottom) in chart.along() {
                let prop = &mut nodes[self.leader[i]].surface;
                prop.radius = prop.radius.max(0.5 * fabric.thickness);
                prop.friction = prop.friction.max(fabric.friction);
                let field = fields[i];
                let col = (i - chart.start) % cols;
                let row = (i - chart.start) / cols;
                let below = i != bottom;
                let right = col + 1 < cols;
                let mut link = |a: usize, b: usize, k: f32| {
                    let rest = length(a, b) / gathered.get(&(a.min(b), a.max(b))).copied().unwrap_or(1.);
                    let (u, v) = (self.leader[a], self.leader[b]);
                    nodes[u].links.push((v, rest, k));
                    nodes[v].links.push((u, rest, k));
                };
                if right {
                    link(i, i + 1, stretch(i, i + 1));
                }
                if below {
                    link(i, i + cols, stretch(i, i + cols));
                }
                if right && below {
                    let [a, b, sw, se] = [i, i + 1, i + cols, i + cols + 1];
                    link(a, se, fabric.shear);
                    link(b, sw, fabric.shear);
                    let [tl, tr, bl, br] = [a, b, sw, se].map(|j| self.rest[j]);
                    let area = f32::midpoint((tr - tl).perp_dot(bl - tl).abs(), (tr - br).perp_dot(bl - br).abs());
                    if area == 0. {
                        return Err(format!("panel {id}: zero material area at row {row}, column {col}"));
                    }
                    for j in [a, b, sw, se] {
                        let node = &mut nodes[self.leader[j]];
                        node.mass += area * 0.25 * fabric.density / cloth.dt.powi(2);
                        node.guide = (area * 0.25).mul_add(guide, node.guide);
                    }
                }
                let across = point(i + usize::from(right)) - point(i - usize::from(col > 0));
                let down = point(bottom) - point(top);
                let normal = down.cross(across).normalize_or_zero();
                for (stride, angle, interior) in [
                    (1, field.angle.x, right && col > 0),
                    (cols, field.angle.y, below && row > 0),
                ] {
                    if !interior {
                        continue;
                    }
                    // Difference of material tangents for a signed turn theta
                    // is -2 sin(theta/2) along the outward bisector.
                    let (a, b) = (length(i, i - stride), length(i, i + stride));
                    if a.min(b) == 0. {
                        return Err(format!("panel {id}: zero rest edge at row {row}, column {col}"));
                    }
                    let scale = 2. * a * b / (a + b);
                    let mut w = [scale / a, -2., scale / b];
                    let mut ids = [i - stride, i, i + stride].map(|j| self.leader[j]);
                    let target = normal * (-2. * scale * (0.5 * angle).sin());
                    let bend = cut.stiffness(self.rest[i + stride] - self.rest[i - stride], fabric.bend);
                    for _ in 0..3 {
                        let k = w[0] * bend;
                        nodes[ids[0]].bends.push(Bend {
                            ends: [ids[1], ids[2]],
                            weights: w.map(|v| v * k),
                            target: target * k,
                        });
                        ids.rotate_left(1);
                        w.rotate_left(1);
                    }
                }
            }
        }
        Ok(nodes)
    }

    pub(super) fn relax(
        &self,
        draft: &Draft,
        x: &mut [Vec3],
        guides: &[Guide],
        active: &[bool],
        colliders: &[Collider],
    ) -> Result<(f32, String), String> {
        let s = &draft.solve;
        let nodes = self.nodes(draft, guides)?;
        let props: Vec<_> = nodes.iter().map(|n| n.surface).collect();
        let mut free = active.to_vec();
        for (i, &j) in self.leader.iter().enumerate() {
            free[j] &= !self.pinned[i];
        }
        let moving: Vec<_> = (0..x.len()).filter(|&i| self.leader[i] == i && free[i]).collect();
        let groups = colors(&nodes, &moving);
        let (mut gpu, mut backend) = s.device(&nodes, &groups)?;
        let fixed: Vec<_> = colliders.iter().map(Obstacle::new).collect();
        let target = x.to_vec();
        let mut load = vec![Vec3::ZERO; x.len()];
        let mut velocity = load.clone();
        let gravity = Vec3::from(s.gravity) * s.dt.powi(2);
        let mut residual = 0.;
        if s.steps > 0 {
            for &i in &moving {
                for collider in colliders {
                    x[i] += collider.shift(x[i]);
                }
            }
        }
        for _ in 0..s.steps {
            let old = x.to_vec();
            let limits = contact::limits(self, x, s, colliders, &fixed, &free, &props);
            for &i in &moving {
                let inertia = x[i] + velocity[i] * s.damping + gravity;
                load[i] = inertia * nodes[i].mass + target[i] * nodes[i].guide;
            }
            if let Some(device) = &gpu
                && let Err(e) = device.sweep(x, &load, &limits, s)
            {
                if s.backend == gpu::Backend::Gpu {
                    return Err(e);
                }
                backend = format!("cpu: {e}");
                gpu = None;
                x.copy_from_slice(&old);
            }
            if gpu.is_none() {
                for iter in 0..s.iterations {
                    for k in 0..groups.len() {
                        for &i in &groups[order(iter, k, groups.len())] {
                            x[i] = nodes[i].step(x, i, load[i], old[i], &limits[i], s);
                        }
                    }
                }
            }
            residual = 0.0_f32;
            for &i in &moving {
                velocity[i] = x[i] - old[i];
            }
            for &i in &moving {
                // Directed contact also covers an open obstacle's plane outside
                // its boundary. Count that correction against the same DAT cap.
                for collider in colliders {
                    let step = x[i] - old[i] + collider.shift(x[i]);
                    x[i] = old[i] + step.clamp_length_max(limits[i].radius);
                }
                x[i] = old[i] + limits[i].project(x[i] - old[i], &velocity);
                if !x[i].is_finite() {
                    return Err(format!("non-finite solve at vertex {i}, check scale and stiffness"));
                }
            }
            for &i in &moving {
                velocity[i] = x[i] - old[i];
                residual = residual.max(velocity[i].length());
            }
        }
        // Filter simulation displacement, leaving the authored ridges and
        // the pinned boundary intact. As with post, inspect contact afterwards.
        for _ in 0..s.smooth {
            let old = x.to_vec();
            let limits = contact::limits(self, x, s, colliders, &fixed, &free, &props);
            for &i in &moving {
                let mut avg = Vec3::ZERO;
                let mut count = 0.;
                for &(j, _, _) in &nodes[i].links {
                    avg += old[j] - target[j];
                    count += 1.;
                }
                if count > 0. {
                    let goal = old[i].midpoint(target[i] + avg / count);
                    x[i] = old[i] + (goal - old[i]).clamp_length_max(limits[i].radius);
                }
            }
        }
        for (i, &j) in self.leader.iter().enumerate() {
            x[i] = x[j];
        }
        Ok((residual, backend))
    }
}
