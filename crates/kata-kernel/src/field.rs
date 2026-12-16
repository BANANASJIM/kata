mod carry;
pub mod geodesic;
mod joints;
pub mod sculpt;
mod similarity;

use crate::fold::{self, Samples};
pub use carry::referenced;
pub use carry::{displace_mesh, morph_target};
use glam::{Mat3, Vec3};
pub use joints::{move_joints, rebind, worlds as rest_worlds};
use kata_model::{Anchor, FORWARD, LEFT, Mesh, PartTree, SemanticPath, Skeleton, UP};
use serde::{Deserialize, Serialize};
pub use similarity::{Similarity, polar_rotation};
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct FieldError(pub String);

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Axes(pub [Vec3; 3]);

impl Axes {
    pub const WORLD: Self = Self([Vec3::from_array(LEFT), Vec3::from_array(UP), Vec3::from_array(FORWARD)]);

    #[must_use]
    pub fn along(lateral: Vec3, up: Vec3) -> Self {
        let lateral = lateral.normalize();
        let up = (up - lateral * up.dot(lateral)).normalize();
        let normal = lateral.cross(up);
        Self([lateral, up, normal])
    }

    #[must_use]
    pub fn local(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        Vec3::new(v.dot(a), v.dot(b), v.dot(c))
    }

    #[must_use]
    pub fn world(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.0;
        a * v.x + b * v.y + c * v.z
    }

    #[must_use]
    pub fn mirrored(&self) -> Self {
        Self(self.0.map(mirror))
    }
}

#[must_use]
pub(crate) fn mirror(v: Vec3) -> Vec3 {
    let left = Vec3::from(LEFT);
    v - left * (2.0 * v.dot(left))
}

fn smootherstep([low, high]: [f32; 2], x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

#[derive(Clone, Debug)]
pub struct Term {
    pub group: usize,
    pub axes: Axes,
    pub space: Axes,
    pub origin: Vec3,
    pub reach: Vec3,
    pub falloff: [f32; 2],
    pub pivot: Vec3,
    pub shift: Vec3,
    pub scale: Vec3,
    pub turn: Mat3,
    pub parts: Option<Vec<SemanticPath>>,
    pub geodesic: Vec<SemanticPath>,
    pub seeds: Option<(SemanticPath, String)>,
}

impl Term {
    pub fn validate(&self) -> Result<(), FieldError> {
        let [low, high] = self.falloff;
        if !self.reach.is_finite() || self.reach.min_element() <= 0.0 {
            return Err(FieldError("reach must be finite and positive on every axis".into()));
        }
        if !low.is_finite() || !high.is_finite() || low < 0.0 || low >= high {
            return Err(FieldError(
                "falloff needs finite, ordered endpoints 0 <= full < none".into(),
            ));
        }
        for axes in [self.axes, self.space] {
            let [a, b, c] = axes.0;
            let basis = Mat3::from_cols(a, b, c);
            if !basis.is_finite()
                || !(basis.transpose() * basis).abs_diff_eq(Mat3::IDENTITY, 1e-5)
                || basis.determinant() < 0.0
            {
                return Err(FieldError("axes must be orthonormal and right-handed".into()));
            }
        }
        if !self.origin.is_finite()
            || !self.pivot.is_finite()
            || !self.shift.is_finite()
            || !self.scale.is_finite()
            || !self.turn.is_finite()
        {
            return Err(FieldError("field parameters must be finite".into()));
        }
        Ok(())
    }

    fn radius(&self, p: Vec3) -> f32 {
        (self.axes.local(p - self.origin) / self.reach).length()
    }

    fn pull(&self, p: Vec3, detour: f32) -> (f32, Vec3) {
        let weight = (1.0 - smootherstep(self.falloff, self.radius(p) * detour)).clamp(0.0, 1.0);
        let local = self.space.local(p - self.pivot);
        let moved = self.turn * (local * self.scale) + self.shift;
        (weight, self.space.world(moved - local) * weight)
    }

    #[must_use]
    pub fn mirrored(&self) -> Self {
        Self {
            axes: self.axes.mirrored(),
            space: self.space.mirrored(),
            origin: mirror(self.origin),
            pivot: mirror(self.pivot),
            ..self.clone()
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rigid {
    #[serde(default)]
    pub joint: Option<String>,
    pub parts: Vec<SemanticPath>,
    #[serde(skip)]
    pub(crate) vertices: BTreeMap<SemanticPath, BTreeSet<u32>>,
}

#[derive(Clone, Debug)]
pub struct Field {
    pub terms: Vec<Term>,
    pub parts: Option<Vec<SemanticPath>>,
    pub rigid: Vec<Rigid>,
    pub joints: Option<Vec<String>>,
    pub tolerance: f32,
}

#[must_use]
pub fn mean(points: impl ExactSizeIterator<Item = Vec3>) -> Vec3 {
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f32;
    points.sum::<Vec3>() / count
}

pub(crate) fn joint(skeleton: &Skeleton, name: &str) -> Result<usize, FieldError> {
    skeleton
        .index(name)
        .ok_or_else(|| FieldError(format!("no joint {name}; joints: {}", skeleton.names.join(", "))))
}

pub type Project = Box<dyn Fn(Vec3) -> Anchor>;

#[derive(Clone, Copy)]
pub struct Tools {
    pub remap: fn(&[[f32; 3]]) -> Vec<u32>,
    pub project: fn(&Mesh) -> Result<Project, String>,
}

#[derive(Default, Serialize)]
pub struct Diagnostics {
    pub unreachable: BTreeMap<SemanticPath, Vec<f64>>,
    pub joint_skin_mismatch: BTreeMap<String, f32>,
}

type Distances = Vec<Option<f32>>;
struct Local<'a> {
    terms: Vec<(&'a Term, Option<Distances>)>,
    surface: Option<(&'a Mesh, Project)>,
    factor: f32,
}

impl Local<'_> {
    fn displace(&self, vertex: Option<usize>, p: Vec3) -> Vec3 {
        let mut anchor = None;
        let detour = |distances: &Distances, anchor: &mut Option<Anchor>| -> Option<f32> {
            let (mesh, project) = self.surface.as_ref()?;
            if let Some(v) = vertex
                && p == Vec3::from(mesh.positions[v])
            {
                return distances[v];
            }
            let a = anchor.get_or_insert_with(|| project(p));
            let mut ratio = 0.0;
            for (corner, w) in mesh.indices[a.face as usize].into_iter().zip(a.barycentric) {
                ratio = distances[corner as usize]?.mul_add(w, ratio);
            }
            Some(ratio.max(1.0))
        };
        let mut result = Vec3::ZERO;
        for group in self.terms.chunk_by(|(a, _), (b, _)| a.group == b.group) {
            let mut total = 0.0;
            // Weight the envelope by w/(1-w). It is smooth at ties,
            // equals w for equal weights, and saturates on a full plateau.
            let mut numerator = 0.0;
            let mut denominator = 0.0;
            let mut full = false;
            let mut sum = Vec3::ZERO;
            for (term, distances) in group {
                if term.radius(p) >= term.falloff[1] {
                    continue;
                }
                let Some(d) = distances.as_ref().map_or(Some(1.0), |r| detour(r, &mut anchor)) else {
                    continue;
                };
                let (w, shift) = term.pull(p, d);
                total += w;
                if w >= 1.0 {
                    full = true;
                } else {
                    let odds = w / (1.0 - w);
                    numerator = w.mul_add(odds, numerator);
                    denominator += odds;
                }
                sum += shift;
            }
            if total > 0.0 {
                let envelope = if full { 1.0 } else { numerator / denominator };
                result += sum * (envelope / total);
            }
        }
        result * self.factor
    }
}

impl Field {
    /// The world field on free points, without per-part masks or geodesics.
    pub fn ambient(&self) -> impl Fn(Vec3) -> Vec3 + '_ {
        let local = Local {
            terms: self.terms.iter().map(|term| (term, None)).collect(),
            surface: None,
            factor: 1.,
        };
        move |p| p + local.displace(None, p)
    }

    /// Local bind-space response before rigid constraints, fold guards and transport.
    pub fn sample(&self, path: &SemanticPath, mesh: &Mesh, tools: Tools) -> Result<Vec<Vec3>, FieldError> {
        let local = self.local(path, mesh, tools, 1., &mut Diagnostics::default())?;
        if local.terms.is_empty() {
            return Ok(Vec::new());
        }
        Ok(mesh
            .positions
            .iter()
            .enumerate()
            .map(|(i, p)| local.displace(Some(i), Vec3::from(*p)))
            .collect())
    }

    fn covers(&self, term: &Term, path: &SemanticPath) -> bool {
        [self.parts.as_ref(), term.parts.as_ref()]
            .into_iter()
            .flatten()
            .all(|parts| parts.iter().any(|prefix| path.is_within(prefix)))
    }

    fn local<'a>(
        &'a self,
        path: &SemanticPath,
        mesh: &'a Mesh,
        tools: Tools,
        factor: f32,
        info: &mut Diagnostics,
    ) -> Result<Local<'a>, FieldError> {
        let mut terms = Vec::new();
        let mut surface = None;
        let mut twins = None;
        let mut unreachable = Vec::new();
        for term in self.terms.iter().filter(|t| self.covers(t, path)) {
            let distances = if term.geodesic.iter().any(|prefix| path.is_within(prefix)) && !mesh.indices.is_empty() {
                if surface.is_none() {
                    surface = Some((mesh, (tools.project)(mesh).map_err(FieldError)?));
                }
                let seeds = term
                    .seeds
                    .as_ref()
                    .filter(|(p, _)| p == path)
                    .and_then(|(_, name)| mesh.regions.get(name).map(AsRef::as_ref));
                let twins = twins.get_or_insert_with(|| (tools.remap)(&mesh.positions));
                let distances = geodesic::detours(mesh, twins, term.origin, seeds);
                let count = referenced(mesh).into_iter().filter(|v| *v).count();
                let reached = distances.iter().flatten().count();
                #[allow(clippy::cast_precision_loss)]
                let fraction = (count - reached) as f64 / count as f64;
                unreachable.push(fraction);
                Some(distances)
            } else {
                None
            };
            terms.push((term, distances));
        }
        if !unreachable.is_empty() {
            info.unreachable.insert(path.clone(), unreachable);
        }
        Ok(Local { terms, surface, factor })
    }

    fn motion(
        &self,
        tree: &PartTree,
        group: &Rigid,
        tools: Tools,
        factor: f32,
        info: &mut Diagnostics,
    ) -> Result<Similarity, FieldError> {
        let mut samples = Vec::new();
        let mut seen = BTreeSet::new();
        for path in group.parts.iter().chain(group.vertices.keys()) {
            let mesh = tree
                .parts
                .get(path)
                .ok_or_else(|| FieldError(format!("no rigid part {path}")))?;
            let local = self.local(path, mesh, tools, factor, info)?;
            for &v in mesh.indices.as_flattened() {
                if !group.parts.contains(path) && !group.vertices[path].contains(&v) {
                    continue;
                }
                let row = mesh.positions[v as usize];
                if seen.insert(row.map(f32::to_bits)) {
                    let p = Vec3::from(row);
                    samples.push((p, local.displace(Some(v as usize), p)));
                }
            }
        }
        Similarity::fit(&samples)
    }
}

pub fn apply(
    tree: &PartTree,
    field: &Field,
    tools: Tools,
    policy: fold::Policy,
    factor: f32,
    samples: &mut Samples,
    info: &mut Diagnostics,
) -> Result<PartTree, FieldError> {
    let mut edited = tree.clone();
    if field.terms.is_empty() || factor == 0.0 {
        return Ok(edited);
    }
    let mut overrides = BTreeMap::new();
    let mut patches = BTreeMap::<&SemanticPath, BTreeMap<u32, Similarity>>::new();
    for group in &field.rigid {
        let motion = field.motion(tree, group, tools, factor, info)?;
        for path in &group.parts {
            samples.rigid(path, motion.matrix())?;
            if let Some(mesh) = displace_mesh(&tree.parts[path], &|_, p| motion.shift(p)) {
                edited.parts.insert(path.clone(), mesh);
            }
        }
        for (path, vertices) in &group.vertices {
            let patch = patches.entry(path).or_default();
            for &v in vertices {
                patch.insert(v, motion);
            }
        }
        if let Some(name) = &group.joint {
            if let Some(rig) = &tree.skeleton {
                joint(rig, name)?;
            }
            overrides.insert(name, motion);
        }
    }
    for (path, mesh) in &tree.parts {
        if field.rigid.iter().any(|g| g.parts.contains(path)) {
            continue;
        }
        let local = field.local(path, mesh, tools, factor, info)?;
        if local.terms.is_empty() {
            continue;
        }
        let patch = patches.get(path);
        let shift = |vertex: Option<usize>, p: Vec3| {
            let motion = vertex.and_then(|v| patch?.get(&u32::try_from(v).expect("vertex index")));
            motion.map_or_else(|| local.displace(vertex, p), |motion| motion.shift(p))
        };
        samples.sample(path, mesh, policy.step, |face, p| {
            let corner = patch.and_then(|patch| face.iter().all(|v| patch.contains_key(v)).then_some(face[0] as usize));
            shift(corner, p)
        })?;
        if let Some(mesh) = displace_mesh(mesh, &|v, p| shift(Some(v), p)) {
            edited.parts.insert(path.clone(), mesh);
        }
    }
    if let Some(skeleton) = &tree.skeleton {
        let worlds = crate::worlds(skeleton);
        let skin = joints::skin(tree, &edited, field, &worlds);
        let mut shifts = vec![Vec3::ZERO; skin.len()];
        for (j, name) in skeleton.names.iter().enumerate() {
            let allowed = field.joints.as_ref().is_none_or(|names| names.contains(name));
            let d = overrides.get(name).map_or_else(
                || if allowed { skin[j] } else { Vec3::ZERO },
                |motion| motion.shift(worlds[j].w_axis.truncate()),
            );
            if d.length() > field.tolerance {
                shifts[j] = d;
            }
        }
        let moved = move_joints(skeleton, &shifts);
        for (j, now) in crate::worlds(&moved).iter().enumerate() {
            let actual = (now.w_axis - worlds[j].w_axis).truncate();
            let mismatch = actual.distance(skin[j]);
            if !mismatch.is_finite() {
                return Err(FieldError(format!(
                    "non-finite movement at joint {}",
                    skeleton.names[j]
                )));
            }
            if mismatch > field.tolerance {
                info.joint_skin_mismatch.insert(skeleton.names[j].clone(), mismatch);
            }
        }
        edited.skeleton = Some(moved);
    }
    Ok(edited)
}

pub fn displace_points(
    tree: &PartTree,
    field: &Field,
    path: Option<&SemanticPath>,
    points: &[[f32; 3]],
    tools: Tools,
    policy: fold::Policy,
) -> Result<Vec<[f32; 3]>, FieldError> {
    if points.iter().any(|p| !Vec3::from(*p).is_finite()) {
        return Err(FieldError("preview points must be finite".into()));
    }
    let mut info = Diagnostics::default();
    let (edited, report) = fold::guard(tree, policy, |factor, samples| {
        apply(tree, field, tools, policy, factor, samples, &mut info)
    })?;
    let factor = report.factor;
    if factor == 0.0 {
        return Ok(points.to_vec());
    }
    if let Some(path) = path
        && tree.parts.get(path).is_some_and(|m| m.positions.as_ref() == points)
    {
        return Ok(edited.parts[path].positions.to_vec());
    }
    let moved = |shift: &dyn Fn(Vec3) -> Vec3| {
        points
            .iter()
            .map(|&row| {
                let p = Vec3::from(row);
                (p + shift(p)).to_array()
            })
            .collect()
    };
    if let Some(path) = path {
        if let Some(group) = field.rigid.iter().find(|g| g.parts.contains(path)) {
            let motion = field.motion(tree, group, tools, factor, &mut info)?;
            return Ok(moved(&|p| motion.shift(p)));
        }
        if let Some(mesh) = tree.parts.get(path) {
            let local = field.local(path, mesh, tools, factor, &mut info)?;
            let mut patches = Vec::new();
            for group in &field.rigid {
                if let Some(rows) = group.vertices.get(path) {
                    patches.push((rows, field.motion(tree, group, tools, factor, &mut info)?));
                }
            }
            if patches.is_empty() {
                return Ok(moved(&|p| local.displace(None, p)));
            }
            let project = (tools.project)(mesh).map_err(FieldError)?;
            return Ok(moved(&|p| {
                let a = project(p);
                for (rows, motion) in &patches {
                    if mesh.indices[a.face as usize]
                        .iter()
                        .zip(a.barycentric)
                        .all(|(v, w)| w == 0.0 || rows.contains(v))
                    {
                        return motion.shift(p);
                    }
                }
                local.displace(None, p)
            }));
        }
    }
    let terms = field
        .terms
        .iter()
        .filter(|term| path.is_none_or(|p| field.covers(term, p)))
        .map(|t| (t, None))
        .collect();
    let local = Local {
        terms,
        surface: None,
        factor,
    };
    Ok(moved(&|p| local.displace(None, p)))
}

/// Median, 95th percentile and maximum.
#[must_use]
pub fn spread(mut values: Vec<f64>) -> Option<[f64; 3]> {
    if values.is_empty() {
        return None;
    }
    values.sort_by(f64::total_cmp);
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    let at = |q: f64| values[((values.len() - 1) as f64 * q).round() as usize];
    Some([at(0.5), at(0.95), values[values.len() - 1]])
}

#[must_use]
pub fn radial_kernel(r2: f64, compact: bool) -> f64 {
    if compact {
        let r = r2.sqrt();
        return (1. - r).max(0.).powi(4) * r.mul_add(4., 1.);
    }
    if r2 == 0. { 0. } else { 0.5 * r2 * r2.ln() }
}
