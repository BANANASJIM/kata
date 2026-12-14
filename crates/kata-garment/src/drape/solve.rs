//! Implicit Euler vertex block descent. Alternate traversal for symmetry,
//! project compressed springs' negative transverse Hessian eigenvalues to zero.
mod external;
mod gpu;
pub use external::{Fit, Fitted};
mod motion;
mod press;
mod thread;
use thread::{Spring, connect};
pub(super) mod shared;
use super::{
    Assembly, Collider, Draft, Vec3,
    contact::{self, Limit, Obstacle},
    guide::Guide,
};
use glam::Mat3;
use kata_lib::topology::{Opposites, edge_key};
pub use motion::{Layer, MotionReport, MotionSettings, cloth_motion, garment_motion};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Clone, Serialize, Deserialize)]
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
    stitch: f32,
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
            stitch: 1000.,
            relaxation: 0.88,
        }
    }
}

impl Cloth {
    #[allow(clippy::cast_precision_loss)]
    const fn remaining(&self, tick: u32) -> f32 {
        (self.steps - tick - 1) as f32 / self.steps as f32
    }

    pub(super) fn validate(&self) -> Result<(), String> {
        if self.dt <= 0.
            || self.density <= 0.
            || self.search <= 0.
            || [
                self.stretch,
                self.shear,
                self.bend,
                self.guide,
                self.contact,
                self.stitch,
            ]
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
    links: Vec<Spring>,
    bends: Vec<(usize, f32)>,
    diagonal: f32,
    bias: Vec3,
}

// Accumulate the quadratic bending energy k/2 |sum(w_i x_i) - target|².
// A grid uses three consecutive points, a triangulation uses a four-point hinge.
fn curvature<const N: usize>(nodes: &mut [Node], ids: [usize; N], weights: [f32; N], target: Vec3, k: f32) {
    for (i, w) in ids.into_iter().zip(weights) {
        let node = &mut nodes[i];
        node.bias += target * (k * w);
        for (j, v) in ids.into_iter().zip(weights) {
            if i == j {
                node.diagonal = (k * w).mul_add(v, node.diagonal);
            } else if let Some((_, c)) = node.bends.iter_mut().find(|(key, _)| *key == j) {
                *c = (k * w).mul_add(v, *c);
            } else {
                node.bends.push((j, k * w * v));
            }
        }
    }
}

fn outer(n: Vec3, k: f32) -> Mat3 {
    let v = n * k;
    Mat3::from_cols(n * v.x, n * v.y, n * v.z)
}

impl Node {
    fn lump(&mut self, area: f32, density: f32, guide: f32, dt: f32) {
        self.mass += area * density / dt.powi(2);
        self.guide = area.mul_add(guide, self.guide);
    }

    fn step(
        &self,
        xyz: &[Vec3],
        index: usize,
        (load, old, remaining): (Vec3, Vec3, f32),
        limit: &Limit,
        cloth: &Cloth,
    ) -> Vec3 {
        let p = xyz[index];
        let mut diag = self.mass + self.guide + self.diagonal;
        let mut rhs = load - diag * p;
        let mut hessian = Mat3::ZERO;
        for link in &self.links {
            let delta = xyz[link.other] - p;
            let k = link.k;
            let rest = link.payout.unwrap_or(0.).mul_add(remaining, link.rest);
            let length = delta.length();
            if length > 0. && (link.payout.is_none() || length > rest) {
                let axis = delta / length;
                let force = k * (length - rest);
                rhs += force * axis;
                let iso = (force / length).max(0.);
                diag += iso;
                hessian += outer(axis, k - iso);
            }
        }
        for &(j, w) in &self.bends {
            rhs -= w * xyz[j];
        }
        for plane in &limit.planes {
            let gap = plane.offset - plane.normal.dot(p - old);
            if gap > 0. {
                rhs += plane.normal * (cloth.contact * gap);
                hessian += outer(plane.normal, cloth.contact);
            }
        }
        for &(normal, offset) in &limit.presses {
            rhs += normal * (offset - normal.dot(p - old));
            hessian += outer(normal, 1.);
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
        let neighbors = node.links.iter().map(|l| l.other).chain(node.bends.iter().map(|b| b.0));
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

#[derive(Default)]
struct Network {
    nodes: Vec<Node>,
    creases: Vec<press::Hinge>,
}

pub(super) struct Domain<'a> {
    pub active: &'a [bool],
    pub colliders: &'a [Collider<'a>],
}

impl Assembly {
    // Interpolate squared lengths in the two metrics. Keep density, UV,
    // sewing ease and reported strain in the original material space.
    pub(super) fn rest_length(&self, cut: &super::Cut, i: usize, j: usize, gather: f32) -> f32 {
        let flat = self.rest[i].distance_squared(self.rest[j]) / gather.powi(2);
        let [top, bottom] = cut.shape_rest;
        let t = self.strip.uvs[i][1].midpoint(self.strip.uvs[j][1]);
        let alpha = (bottom - top).mul_add(t, top);
        let placed = Vec3::from(self.strip.positions[i]).distance_squared(self.strip.positions[j].into());
        placed.mul_add(alpha, flat * (1. - alpha)).sqrt()
    }

    fn triangle_nodes(
        &self,
        nodes: &mut [Node],
        draft: &Draft,
        id: &super::Id,
        gathered: &BTreeMap<(usize, usize), f32>,
        fields: &[Guide],
    ) -> Result<(), String> {
        let cut = &draft.panels[id];
        let fabric = cut.material(draft)?;
        let mut opposite = Opposites::default();
        let cloth = &draft.solve;
        for face in &self.strip.indices[self.faces[id].clone()] {
            let tri = face.map(|i| i as usize);
            let [root, end, apex] = tri.map(|i| self.rest[i]);
            let share = (end - root).perp_dot(apex - root).abs() / 6.;
            for ([i, j, tip], far) in opposite.corners(tri) {
                nodes[self.leader[i]].lump(share, fabric.density, cut.guide.unwrap_or(cloth.guide), cloth.dt);
                let edge = self.rest[j] - self.rest[i];
                if let Some(far) = far {
                    // The line through opposite tips meets the common edge
                    // at the same affine point in the flat pattern.
                    let span = self.rest[far] - self.rest[tip];
                    let delta = self.rest[tip] - self.rest[i];
                    let det = edge.perp_dot(span);
                    let along = delta.perp_dot(span) / det;
                    let across = delta.perp_dot(edge) / det;
                    let ids = [i, j, tip, far].map(|v| self.leader[v]);
                    let weights = [along - 1., -along, 1. - across, across];
                    let direction = edge.perp().normalize();
                    let bend = cut.stiffness(direction, fabric.bend);
                    let angle = fields[i].angle.midpoint(fields[j].angle).dot(direction * direction);
                    let [left, right, peak] = [i, j, tip].map(|v| Vec3::from(self.strip.positions[v]));
                    let normal = (right - left).cross(peak - left).normalize_or_zero();
                    let height = det.abs() / edge.length();
                    let target = normal * (-2. * height * across * (1. - across) * (angle * 0.5).sin());
                    curvature(nodes, ids, weights, target, bend);
                } else {
                    let length = self.rest_length(cut, i, j, gathered.get(&edge_key(i, j)).copied().unwrap_or(1.));
                    let axial = cut.stiffness(edge, [fabric.warp, fabric.weft]);
                    let bias = cut.stiffness(edge, [1., 0.]);
                    let stiffness = (fabric.shear - axial).mul_add(4. * bias * (1. - bias), axial);
                    let [u, v] = [i, j].map(|v| self.leader[v]);
                    connect(nodes, [u, v], length, stiffness, None);
                }
            }
        }
        Ok(())
    }

    pub(super) fn gathered(&self, draft: &Draft) -> BTreeMap<(usize, usize), f32> {
        let mut gathered = BTreeMap::new();
        for (id, edges) in &self.edges {
            let factor = draft.interfaces[id].gather;
            if (factor - 1.0).abs() > f32::EPSILON {
                for &[i, j] in edges {
                    gathered.insert(edge_key(i, j), factor);
                }
            }
        }
        gathered
    }

    fn pulls(&self, id: &super::Id, cut: &super::Cut, nodes: &mut [Node]) -> Result<(), String> {
        for pull in &cut.pulls {
            if pull.stiffness <= 0. || pull.uv.iter().any(|u| !(0. ..=1.).contains(u)) {
                return Err(format!("{id}: use positive pull stiffness and UV in [0,1]"));
            }
            let node = &mut nodes[self.leader[self.nearest(id, pull.uv)]];
            node.diagonal += pull.stiffness;
            node.bias += pull.stiffness * Vec3::from(pull.to);
        }
        Ok(())
    }

    fn nodes(&self, draft: &Draft, fields: &[Guide]) -> Result<Vec<Node>, String> {
        let cloth = &draft.solve;
        let mut nodes: Vec<_> = (0..self.rest.len()).map(|_| Node::default()).collect();
        let gathered = self.gathered(draft);

        for (id, chart) in &self.layout {
            let cols = chart.columns;
            let cut = &draft.panels[id];
            self.pulls(id, cut, &mut nodes)?;
            let length = |i, j| self.rest_length(cut, i, j, 1.);
            let fabric = cut.material(draft)?;
            let stretch = |i: usize, j: usize| cut.stiffness(self.rest[i] - self.rest[j], [fabric.warp, fabric.weft]);
            let guide = cut.guide.unwrap_or(cloth.guide);
            let point = |i: usize| Vec3::from(self.strip.positions[i]);
            for (i, _, _) in chart.along() {
                let prop = &mut nodes[self.leader[i]].surface;
                prop.radius = prop.radius.max(0.5 * fabric.thickness);
                prop.friction = prop.friction.max(fabric.friction);
            }
            if let Some(construction) = self.construction.get(id) {
                for &[i, j] in &construction.stitches {
                    let rest = point(i).distance(point(j));
                    let [a, b] = [i, j].map(|v| self.leader[v]);
                    connect(&mut nodes, [a, b], rest, cloth.stitch, None);
                }
            }
            if chart.rows == 1 {
                self.triangle_nodes(&mut nodes, draft, id, &gathered, fields)?;
                continue;
            }
            for (i, top, bottom) in chart.along() {
                let field = fields[i];
                let col = (i - chart.start) % cols;
                let row = (i - chart.start) / cols;
                let below = i != bottom;
                let right = col + 1 < cols;
                let mut link = |a: usize, b: usize, k: f32| {
                    let rest = self.rest_length(cut, a, b, gathered.get(&edge_key(a, b)).copied().unwrap_or(1.));
                    let ends = [self.leader[a], self.leader[b]];
                    connect(&mut nodes, ends, rest, k, None);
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
                        nodes[self.leader[j]].lump(area * 0.25, fabric.density, guide, cloth.dt);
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
                    let (a, b) = (length(i, i - stride), length(i, i + stride));
                    if a.min(b) == 0. {
                        return Err(format!("panel {id}: zero rest edge at row {row}, column {col}"));
                    }
                    let scale = 2. * a * b / (a + b);
                    let w = [scale / a, -2., scale / b];
                    let ids = [i - stride, i, i + stride].map(|j| self.leader[j]);
                    let mut target = normal * (-2. * scale * (0.5 * angle).sin());
                    if stride == 1
                        && let Some(pleat) = &cut.pleat
                        && pleat.press == 0.
                    {
                        let turn = (point(i - 1) - point(i)) * w[0] + (point(i + 1) - point(i)) * w[2];
                        target += pleat.memory * turn;
                    }
                    let bend = cut.stiffness(self.rest[i + stride] - self.rest[i - stride], fabric.bend);
                    curvature(&mut nodes, ids, w, target, bend);
                }
            }
        }
        Ok(nodes)
    }

    fn simulation_faces(&self) -> Vec<[u32; 3]> {
        self.strip
            .indices
            .iter()
            .map(|f| f.map(|j| u32::try_from(self.leader[j as usize]).expect("mesh index")))
            .collect()
    }

    fn network(&self, draft: &Draft, guides: &[Guide], placed: Option<&[Vec3]>) -> Result<Network, String> {
        let mut nodes = self.nodes(draft, guides)?;
        self.threads(draft, &mut nodes, placed);
        let mut creases = press::build(self, draft);
        if placed.is_some() {
            for h in &mut creases {
                h.rest += h.release;
                h.release = 0.;
            }
        }
        Ok(Network { nodes, creases })
    }

    pub(super) fn relax(
        &self,
        draft: &Draft,
        x: &mut [Vec3],
        guides: &[Guide],
        domain: &Domain,
        basting: bool,
    ) -> Result<(f32, String), String> {
        let mut settings = draft.solve.clone();
        if basting {
            settings.steps = draft.sew.as_ref().expect("basting").steps;
            settings.smooth = 0;
        }
        let Network { nodes, creases } = self.network(draft, guides, basting.then_some(x))?;
        let mut free = domain.active.to_vec();
        for (i, &j) in self.leader.iter().enumerate() {
            free[j] &= !self.pinned[i];
        }
        let moving: Vec<_> = (0..x.len()).filter(|&i| self.leader[i] == i && free[i]).collect();
        let groups = colors(&nodes, &moving);
        let faces = self.simulation_faces();
        let scene = gpu::Scene {
            nodes: &nodes,
            groups: &groups,
            faces: &faces,
            creases: &creases,
            cloth: &settings,
            colliders: domain.colliders,
            motion: None,
        };
        let (residual, backend) = scene.settle(x, &free, &moving)?;
        for (i, &j) in self.leader.iter().enumerate() {
            x[i] = x[j];
        }
        Ok((residual, backend))
    }
}
impl gpu::Scene<'_> {
    fn sweeps(&self, x: &mut [Vec3], old: &[Vec3], load: &[Vec3], limits: &[Limit], remaining: f32) {
        for iter in 0..self.cloth.iterations {
            for k in 0..self.groups.len() {
                for &i in &self.groups[order(iter, k, self.groups.len())] {
                    x[i] = self.nodes[i].step(x, i, (load[i], old[i], remaining), &limits[i], self.cloth);
                }
            }
        }
    }

    fn settle(&self, x: &mut [Vec3], free: &[bool], moving: &[usize]) -> Result<(f32, String), String> {
        let s = self.cloth;
        let (residual, backend) = if s.steps == 0 {
            (0., "placement".to_owned())
        } else {
            match self.run(x) {
                Ok(Some(result)) => {
                    x.copy_from_slice(&result.frames);
                    (result.residual, result.name)
                }
                Ok(None) => (self.relax_cpu(x, free, moving)?, "cpu".into()),
                Err(e) if s.backend == gpu::Backend::Auto => (self.relax_cpu(x, free, moving)?, format!("cpu: {e}")),
                Err(e) => return Err(e),
            }
        };
        Ok((residual, backend))
    }

    fn relax_cpu(&self, x: &mut [Vec3], free: &[bool], moving: &[usize]) -> Result<f32, String> {
        let gpu::Scene {
            nodes,
            creases,
            cloth: s,
            colliders,
            ..
        } = *self;
        let props: Vec<_> = nodes.iter().map(|n| n.surface).collect();
        let fixed: Vec<_> = colliders.iter().map(Obstacle::new).collect();
        let target = x.to_vec();
        let mut load = vec![Vec3::ZERO; x.len()];
        let mut velocity = load.clone();
        let gravity = Vec3::from(s.gravity) * s.dt.powi(2);
        let mut residual = 0.;
        for &i in moving {
            for collider in colliders {
                x[i] += collider.shift(x[i]);
            }
        }
        for tick in 0..s.steps {
            let remaining = s.remaining(tick);
            let old = x.to_vec();
            let mut limits = contact::limits(self.faces, x, s, &fixed, free, &props);
            for hinge in creases {
                hinge.linearize(x, &mut limits, free, remaining);
            }
            for &i in moving {
                let inertia = x[i] + velocity[i] * s.damping + gravity;
                load[i] = inertia * nodes[i].mass + target[i] * nodes[i].guide + nodes[i].bias;
            }
            self.sweeps(x, &old, &load, &limits, remaining);
            residual = 0.0_f32;
            for &i in moving {
                velocity[i] = x[i] - old[i];
            }
            for &i in moving {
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
            for &i in moving {
                velocity[i] = x[i] - old[i];
                residual = residual.max(velocity[i].length());
            }
        }
        // Filter simulation displacement, leaving the authored ridges and
        // the pinned boundary intact. As with post, inspect contact afterwards.
        for _ in 0..s.smooth {
            let old = x.to_vec();
            let limits = contact::limits(self.faces, x, s, &fixed, free, &props);
            for &i in moving {
                let mut avg = Vec3::ZERO;
                let mut count = 0.;
                for link in &nodes[i].links {
                    let j = link.other;
                    avg += old[j] - target[j];
                    count += 1.;
                }
                if count > 0. {
                    let goal = old[i].midpoint(target[i] + avg / count);
                    x[i] = old[i] + (goal - old[i]).clamp_length_max(limits[i].radius);
                }
            }
        }
        Ok(residual)
    }
}
