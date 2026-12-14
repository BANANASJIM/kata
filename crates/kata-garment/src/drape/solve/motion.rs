//! Animate a welded simulation mesh. Rest shape is the supplied drape.
//! Solve elasticity by VBD, then impose swept half-spaces in parallel.
use super::shared::{FAN_ADVANCE, FAN_STEPS, MARGIN};
use super::{Cloth, Limit, Node, Vec3, colors, contact::closest, curvature, gpu, order};
use kata_lib::intersect::surface;
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

#[derive(Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct MotionSettings {
    backend: gpu::Backend,
    pins: Vec<usize>,
    fps: f32,
    substeps: u32,
    iterations: u32,
    projection_passes: u32,
    cache_substeps: bool,
    clearance: f32,
    self_gap: Option<f32>,
    friction: f32,
    gravity: [f32; 3],
    damping: f32,
    density: f32,
    stretch: f32,
    bend: f32,
    guide: f32,
}

impl Default for MotionSettings {
    fn default() -> Self {
        Self {
            backend: gpu::Backend::Auto,
            pins: vec![],
            fps: 30.,
            substeps: 4,
            iterations: 8,
            projection_passes: 6,
            cache_substeps: false,
            clearance: 0.003,
            self_gap: Some(0.001),
            friction: 0.2,
            gravity: [0., -9.81, 0.],
            damping: 0.97,
            density: 0.22,
            stretch: 165.,
            bend: 0.32,
            guide: 0.,
        }
    }
}

impl MotionSettings {
    #[must_use]
    pub fn defaults() -> serde_json::Value {
        serde_json::to_value(Self::default()).expect("motion defaults")
    }
    fn solver(&self, frames: usize) -> Result<Cloth, String> {
        if !(1..=256).contains(&self.substeps)
            || !(1..=256).contains(&self.projection_passes)
            || !(1..=1024).contains(&self.iterations)
            || self.fps <= 0.
            || !self.fps.is_finite()
            || [
                self.clearance,
                self.friction,
                self.self_gap.unwrap_or(0.),
                self.guide,
                self.bend,
                self.stretch,
                self.density,
            ]
            .iter()
            .any(|&k| k < 0. || !k.is_finite())
            || self.clearance == 0.
            || self.self_gap == Some(0.)
            || !Vec3::from(self.gravity).is_finite()
        {
            return Err("use positive fps, clearance and self_gap (or null), 1..256 substeps and projection_passes, 1..1024 iterations and finite nonnegative material parameters".into());
        }
        let steps = u32::try_from(frames - 1)
            .ok()
            .and_then(|n| n.checked_mul(self.substeps))
            .ok_or("motion cache too long")?;
        #[allow(clippy::cast_precision_loss)]
        let dt = 1. / (self.fps * self.substeps as f32);
        let cloth = Cloth {
            backend: self.backend,
            steps,
            iterations: self.iterations,
            dt,
            gravity: self.gravity,
            damping: self.damping,
            density: self.density,
            stretch: self.stretch,
            bend: self.bend,
            guide: self.guide,
            self_gap: self.self_gap,
            search: self.clearance.max(self.self_gap.unwrap_or(0.)),
            ..Cloth::default()
        };
        cloth.validate()?;
        Ok(cloth)
    }

    fn mesh(&self, x: &[Vec3], faces: &[[u32; 3]], cloth: &Cloth) -> Result<Vec<Node>, String> {
        let mut nodes: Vec<_> = (0..x.len()).map(|_| Node::default()).collect();
        let mut edges = BTreeMap::new();
        for face in faces {
            let mut tri = face.map(|i| i as usize);
            let [origin, end, tip] = tri.map(|i| x[i]);
            let area = (end - origin).cross(tip - origin).length() / 6.;
            if area <= 0. {
                return Err("degenerate cloth face, weld seams before simulation".into());
            }
            for _ in 0..3 {
                let [i, j, k] = tri;
                tri.rotate_left(1);
                nodes[i].mass += area * self.density / cloth.dt.powi(2);
                nodes[i].guide = area.mul_add(self.guide, nodes[i].guide);
                nodes[i].surface.friction = self.friction;
                if let Some(l) = edges.insert((i.min(j), i.max(j)), k) {
                    // Preserve the placed curvature of an interior edge.
                    let rest = x[k] + x[l] - x[i] - x[j];
                    curvature(&mut nodes, [i, j, k, l], [-1., -1., 1., 1.], rest, self.bend);
                } else {
                    let length = x[i].distance(x[j]);
                    nodes[i].links.push((j, length, self.stretch));
                    nodes[j].links.push((i, length, self.stretch));
                }
            }
        }
        if nodes.iter().any(|n| n.mass <= 0. || !n.mass.is_finite()) {
            return Err("each cloth vertex needs finite positive incident mass".into());
        }
        Ok(nodes)
    }
}

type Face = [u32; 3];
type Points = Vec<[f32; 3]>;

#[derive(Serialize)]
pub struct MotionReport {
    backend: String,
    steps: u32,
    sample_every: u32,
    body_lower_bound_m: f32,
    self_lower_bound_m: Option<f32>,
}

/// Body samples include the initial pose. The output starts with the same
/// initial drape and optionally includes every intermediate substep.
pub fn cloth_motion(
    positions: &[[f32; 3]],
    faces: &[Face],
    body: &[[f32; 3]],
    body_faces: &[Face],
    vertices: usize,
    settings: &MotionSettings,
) -> Result<(Points, MotionReport), String> {
    if vertices == 0
        || body.len() / vertices < 2
        || !body.len().is_multiple_of(vertices)
        || faces.is_empty()
        || body_faces.is_empty()
        || positions.iter().chain(body).flatten().any(|p| !p.is_finite())
        || faces.iter().flatten().any(|&i| i as usize >= positions.len())
        || body_faces.iter().flatten().any(|&i| i as usize >= vertices)
    {
        return Err("need finite cloth and body triangles with valid indices and at least two body frames".into());
    }
    let frames = body.len() / vertices;
    let cloth = settings.solver(frames)?;
    let x = positions.iter().copied().map(Vec3::from).collect::<Vec<_>>();
    let nodes = settings.mesh(&x, faces, &cloth)?;
    let mut free = vec![true; x.len()];
    for &i in &settings.pins {
        *free.get_mut(i).ok_or("pin outside cloth vertex range")? = false;
    }
    let moving = (0..x.len()).filter(|&i| free[i]).collect::<Vec<_>>();
    let groups = colors(&nodes, &moving);
    let motion = gpu::Motion {
        points: body,
        faces: body_faces,
        vertices,
        substeps: settings.substeps,
        clearance: settings.clearance,
        passes: settings.projection_passes,
        sample_every: if settings.cache_substeps { 1 } else { settings.substeps },
    };
    let scene = gpu::Scene {
        nodes: &nodes,
        groups: &groups,
        faces,
        creases: &[],
        cloth: &cloth,
        colliders: &[],
        motion: Some(motion),
    };
    let mut out = positions.to_vec();
    let (backend, lower) = if let Some(bake) = scene.run(&x)? {
        out.extend(bake.frames.into_iter().map(Into::<[f32; 3]>::into));
        (bake.name, bake.lower)
    } else {
        ("cpu".into(), simulate(&scene, motion, &free, &x, &mut out)?)
    };
    Ok((
        out,
        MotionReport {
            backend,
            steps: cloth.steps,
            sample_every: motion.sample_every,
            body_lower_bound_m: lower[1].min(settings.clearance),
            self_lower_bound_m: settings.self_gap.map(|g| g.min(lower[0])),
        },
    ))
}

#[allow(clippy::cast_precision_loss)]
fn simulate(
    scene: &gpu::Scene<'_>,
    body: gpu::Motion<'_>,
    free: &[bool],
    initial: &[Vec3],
    out: &mut Points,
) -> Result<[f32; 2], String> {
    let mut lower = [f32::INFINITY; 2];
    let c = scene.cloth;
    let n = initial.len();
    let mut x = initial.to_vec();
    x.extend(body.points[..body.vertices].iter().copied().map(Vec3::from));
    let mut velocity = vec![Vec3::ZERO; n];
    let mut load = velocity.clone();
    let limit = Limit {
        radius: f32::INFINITY,
        planes: vec![],
        presses: vec![],
    };
    let mut faces = scene.faces.to_vec();
    let offset = u32::try_from(n).map_err(|e| e.to_string())?;
    faces.extend(body.faces.iter().map(|f| f.map(|i| i + offset)));
    for tick in 0..c.steps {
        let old = x.clone();
        let start = (tick / body.substeps) as usize * body.vertices;
        let t = (tick % body.substeps + 1) as f32 / body.substeps as f32;
        for (i, p) in x[n..].iter_mut().enumerate() {
            *p = Vec3::from(body.points[start + i]).lerp(body.points[start + i + body.vertices].into(), t);
        }
        for (i, node) in scene.nodes.iter().enumerate() {
            let inertia = x[i] + velocity[i] * c.damping + Vec3::from(c.gravity) * c.dt.powi(2);
            if free[i] {
                x[i] = inertia;
            }
            load[i] = inertia * node.mass + initial[i] * node.guide + node.bias;
        }
        for iter in 0..c.iterations {
            for k in 0..scene.groups.len() {
                for &i in &scene.groups[order(iter, k, scene.groups.len())] {
                    x[i] = scene.nodes[i].step(&x, i, load[i], old[i], &limit, c);
                }
            }
        }
        let mut state = Step {
            lower: &mut lower,
            old: &old,
            x: &mut x,
            free,
            faces: &faces,
            count: scene.faces.len(),
            clearance: body.clearance,
            gap: c.self_gap,
            friction: scene.nodes[0].surface.friction,
        };
        for pass in 0..=body.passes {
            if !state.project(pass == body.passes) {
                return Err(format!(
                    "unresolved swept contact at substep {}, increase substeps or projection passes, check initial separation",
                    tick + 1
                ));
            }
        }
        for i in 0..n {
            velocity[i] = x[i] - old[i];
            if !velocity[i].is_finite() {
                return Err("non-finite cloth solve".into());
            }
        }
        if (tick + 1).is_multiple_of(body.sample_every) {
            out.extend(x[..n].iter().map(Vec3::to_array));
        }
    }
    Ok(lower)
}

struct Step<'a> {
    lower: &'a mut [f32; 2],
    old: &'a [Vec3],
    x: &'a mut [Vec3],
    free: &'a [bool],
    faces: &'a [Face],
    count: usize,
    clearance: f32,
    gap: Option<f32>,
    friction: f32,
}

type Tri = [usize; 3];
fn check_fan(a: Tri, b: Tri, old: &[Vec3], delta: &[Vec3]) -> bool {
    let mut rate = 0_f32;
    for i in a {
        for j in b {
            rate = rate.max(delta[i].distance(delta[j]));
        }
    }
    let mut t = 0.;
    for _ in 0..FAN_STEPS {
        let at = |i: usize| old[i] + delta[i] * t;
        let hit = closest(a.map(at), b.map(at), Some([a, b]));
        let safe = MARGIN.mul_add(-hit.margin, hit.distance);
        if safe > rate * (1. - t) {
            return true;
        }
        if safe <= 0. {
            break;
        }
        t += FAN_ADVANCE * safe / rate;
    }
    false
}

impl Step<'_> {
    fn project(&mut self, verify: bool) -> bool {
        let n = self.free.len();
        let delta = self.x.iter().zip(self.old).map(|(p, q)| p - q).collect::<Vec<_>>();
        let travel = delta.iter().map(|p| p.length()).fold(0., f32::max);
        let points = self.old.iter().map(Vec3::to_array).collect::<Vec<_>>();
        let cloth = surface(&points, &self.faces[..self.count]).expect("cloth");
        let body = surface(&points, &self.faces[self.count..]).expect("body");
        let mut best = vec![(0., Vec3::ZERO); n];
        let free = |i: usize| i < n && self.free[i];
        for (other, gap) in [(None, self.gap), (Some(&body), Some(self.clearance))] {
            let Some(gap) = gap else { continue };
            for (i, j) in cloth.nearby(other, 2.0_f32.mul_add(travel, gap)) {
                let a = self.faces[i as usize].map(|id| id as usize);
                let b = self.faces[j as usize + if other.is_some() { self.count } else { 0 }].map(|id| id as usize);
                if a.iter().any(|id| b.contains(id)) {
                    if verify && !check_fan(a, b, self.old, &delta) {
                        return false;
                    }
                    continue;
                }
                if !overlap(a, b, self.old, self.x, gap) {
                    continue;
                }
                let hit = closest(a.map(|i| self.old[i]), b.map(|i| self.old[i]), None);
                if hit.distance <= MARGIN * hit.margin {
                    return false;
                }
                // A face rotating around a pin can lose separation along
                // the initial normal. Only accept another axis if it gives
                // better separation over the entire interval.
                let mut normal = hit.gap.normalize();
                let support = |axis: Vec3| {
                    let mut lower = f32::INFINITY;
                    for u in a {
                        for w in b {
                            lower = lower
                                .min((self.old[u] - self.old[w]).dot(axis))
                                .min((self.x[u] - self.x[w]).dot(axis));
                        }
                    }
                    lower
                };
                let mut lower = support(normal);
                if lower < gap {
                    let end = closest(a.map(|i| self.x[i]), b.map(|i| self.x[i]), None);
                    if let Some(axis) = end.gap.try_normalize() {
                        let other_bound = support(axis);
                        if other_bound > lower
                            && a.iter()
                                .all(|&u| b.iter().all(|&w| (self.old[u] - self.old[w]).dot(axis) >= 0.5 * gap))
                        {
                            lower = other_bound;
                            normal = axis;
                        }
                    }
                }
                if verify {
                    let entry = &mut self.lower[usize::from(other.is_some())];
                    *entry = entry.min(lower);
                    if lower < (0.5 * gap).max(MARGIN * hit.margin) {
                        return false;
                    }
                    continue;
                }
                for (f, g, axis, w) in [(a, b, normal, hit.weights[1]), (b, a, -normal, hit.weights[0])] {
                    let peer: Vec3 = g.into_iter().zip(w).map(|(k, z)| delta[k] * z).sum();
                    for u in f.into_iter().filter(|&k| free(k)) {
                        for q in g {
                            let depth = (gap - (self.x[u] - self.x[q]).dot(axis)) * if free(q) { 0.5 } else { 1. };
                            if depth > best[u].0 {
                                let tangent = (delta[u] - peer).reject_from_normalized(axis);
                                best[u] = (depth, axis * depth - tangent.clamp_length_max(depth * self.friction));
                            }
                        }
                    }
                }
            }
        }
        for (p, (_, d)) in self.x.iter_mut().zip(best) {
            *p += d;
        }
        true
    }
}

fn overlap(a: Tri, b: Tri, old: &[Vec3], x: &[Vec3], gap: f32) -> bool {
    let bounds = |f: Tri| {
        f.into_iter().fold((Vec3::MAX, Vec3::MIN), |(lo, hi), i| {
            (lo.min(old[i]).min(x[i]), hi.max(old[i]).max(x[i]))
        })
    };
    let (lo, hi) = bounds(a);
    let (min, max) = bounds(b);
    (lo - max).max(min - hi).max_element() <= gap
}
