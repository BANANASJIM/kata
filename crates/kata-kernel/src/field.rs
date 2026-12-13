use std::cmp::Reverse;
use std::collections::BinaryHeap;

use glam::{DMat3, DMat4, DVec3, DVec4, Mat3, Mat4, Vec3};
use kata_model::{Column, FORWARD, LEFT, Mesh, Morph, PartTree, SemanticPath, Skeleton, UP};
use serde::{Deserialize, Serialize};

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
        Self([lateral, up, normal * normal.dot(Vec3::from(FORWARD)).signum()])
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
pub fn mirror(v: Vec3) -> Vec3 {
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
}

impl Term {
    fn radius(&self, p: Vec3) -> f32 {
        (self.axes.local(p - self.origin) / self.reach).length()
    }

    fn pull(&self, p: Vec3, detour: f32) -> (f32, Vec3) {
        let weight = 1.0 - smootherstep(self.falloff, self.radius(p) * detour);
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
}

#[derive(Clone, Debug)]
pub struct Field {
    pub terms: Vec<Term>,
    pub parts: Option<Vec<SemanticPath>>,
    pub rigid: Vec<Rigid>,
    pub joints: Option<Vec<String>>,
    pub iterations: usize,
}

pub type Normals = fn(&[[f32; 3]], &[[u32; 3]]) -> Column<[f32; 3]>;

#[derive(Clone, Copy)]
pub struct Tools {
    pub normals: Normals,
    pub remap: fn(&[[f32; 3]]) -> Vec<u32>,
}

struct Local<'a> {
    terms: Vec<(&'a Term, Option<Vec<f32>>)>,
}

impl Local<'_> {
    fn displace(&self, vertex: usize, p: Vec3) -> Vec3 {
        self.terms
            .chunk_by(|(a, _), (b, _)| a.group == b.group)
            .map(|group| {
                let (total, strongest, shift) = group
                    .iter()
                    .map(|(term, detours)| term.pull(p, detours.as_ref().map_or(1.0, |d| d[vertex])))
                    .fold((0.0, 0.0, Vec3::ZERO), |(total, strongest, sum), (weight, shift)| {
                        (total + weight, f32::max(strongest, weight), sum + shift)
                    });
                if total == 0.0 {
                    Vec3::ZERO
                } else {
                    shift / total * strongest
                }
            })
            .sum()
    }
}

impl Field {
    fn covers(&self, term: &Term, path: &SemanticPath) -> bool {
        term.parts
            .as_ref()
            .or(self.parts.as_ref())
            .is_none_or(|parts| parts.iter().any(|prefix| path.is_within(prefix)))
    }

    fn rigid(&self, path: &SemanticPath) -> bool {
        self.rigid.iter().any(|group| group.parts.contains(path))
    }

    fn plain(&self, path: &SemanticPath) -> Local<'_> {
        Local {
            terms: self
                .terms
                .iter()
                .filter(|term| self.covers(term, path))
                .map(|term| (term, None))
                .collect(),
        }
    }

    fn local(&self, path: &SemanticPath, mesh: &Mesh, tools: Tools) -> Local<'_> {
        let terms = self
            .terms
            .iter()
            .filter(|term| self.covers(term, path))
            .map(|term| {
                let geodesic = term.geodesic.iter().any(|prefix| path.is_within(prefix));
                (term, geodesic.then(|| detours(term, mesh, tools)))
            })
            .collect();
        Local { terms }
    }

    fn all(&self) -> Local<'_> {
        Local {
            terms: self.terms.iter().map(|term| (term, None)).collect(),
        }
    }
}

fn detours(term: &Term, mesh: &Mesh, tools: Tools) -> Vec<f32> {
    let positions: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
    let twins = (tools.remap)(&mesh.positions);
    let mut neighbors = vec![Vec::new(); positions.len()];
    for face in mesh.indices.iter() {
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let (a, b) = (twins[face[a] as usize], twins[face[b] as usize]);
            neighbors[a as usize].push(b);
            neighbors[b as usize].push(a);
        }
    }
    let straight: Vec<f32> = positions.iter().map(|p| p.distance(term.origin)).collect();
    let Some(seed) = (0..positions.len()).min_by(|&a, &b| straight[a].total_cmp(&straight[b])) else {
        return Vec::new();
    };
    let mut along = vec![f32::INFINITY; positions.len()];
    let seed = twins[seed] as usize;
    along[seed] = straight[seed];
    let mut queue = BinaryHeap::from([Reverse((straight[seed].to_bits(), seed))]);
    while let Some(Reverse((bits, vertex))) = queue.pop() {
        if bits != along[vertex].to_bits() {
            continue;
        }
        for &next in &neighbors[vertex] {
            let next = next as usize;
            let reached = along[vertex] + positions[vertex].distance(positions[next]);
            if reached < along[next] {
                along[next] = reached;
                queue.push(Reverse((reached.to_bits(), next)));
            }
        }
    }
    twins
        .iter()
        .zip(&straight)
        .map(|(&twin, &straight)| {
            if straight == 0.0 {
                1.0
            } else {
                along[twin as usize] / straight
            }
        })
        .collect()
}

#[must_use]
pub fn mean(points: impl ExactSizeIterator<Item = Vec3>) -> Vec3 {
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f32;
    points.sum::<Vec3>() / count
}

pub struct Similarity {
    center: Vec3,
    translation: DVec3,
    linear: DMat3,
}

impl Similarity {
    pub fn fit(points: &[Vec3], shift: impl Fn(Vec3) -> Vec3, iterations: usize) -> Self {
        let center = mean(points.iter().copied());
        let row = |p: Vec3| (p - center).as_dvec3().extend(1.0);
        let mut normal = DMat4::ZERO;
        let mut moments = [DVec4::ZERO; 3];
        for &p in points {
            let (x, d) = (row(p), shift(p).as_dvec3());
            normal += DMat4::from_cols(x * x.x, x * x.y, x * x.z, x * x.w);
            for (moment, value) in moments.iter_mut().zip(d.to_array()) {
                *moment += x * value;
            }
        }
        let inverse = normal.inverse();
        let [a, b, c] = moments.map(|moment| inverse * moment);
        let map = DMat3::from_cols(a.truncate(), b.truncate(), c.truncate()).transpose() + DMat3::IDENTITY;
        let turn = (0..iterations).fold(map, |turn, _| (turn + turn.inverse().transpose()) * 0.5);
        Self {
            center,
            translation: DVec3::new(a.w, b.w, c.w),
            linear: turn * map.determinant().cbrt() - DMat3::IDENTITY,
        }
    }

    #[must_use]
    pub fn shift(&self, point: Vec3) -> Vec3 {
        (self.translation + self.linear * (point - self.center).as_dvec3()).as_vec3()
    }
}

fn group_points(tree: &PartTree, group: &Rigid) -> Result<Vec<Vec3>, FieldError> {
    let mut points = Vec::new();
    for path in &group.parts {
        let mesh = tree.parts.get(path).ok_or_else(|| {
            FieldError(format!(
                "the field moves part {path} rigidly and the character has none"
            ))
        })?;
        points.extend(mesh.positions.iter().copied().map(Vec3::from));
    }
    Ok(points)
}

fn motion(tree: &PartTree, field: &Field, group: &Rigid) -> Result<Similarity, FieldError> {
    let local = Local {
        terms: field
            .terms
            .iter()
            .filter(|term| group.parts.iter().any(|path| field.covers(term, path)))
            .map(|term| (term, None))
            .collect(),
    };
    Ok(Similarity::fit(
        &group_points(tree, group)?,
        |p| local.displace(0, p),
        field.iterations,
    ))
}

pub fn apply(tree: &PartTree, field: &Field, tools: Tools) -> Result<PartTree, FieldError> {
    let mut edited = tree.clone();
    for (path, mesh) in tree.parts.iter().filter(|(path, _)| !field.rigid(path)) {
        let local = field.local(path, mesh, tools);
        if local.terms.is_empty() {
            continue;
        }
        if let Some(mesh) = carry(mesh, &|vertex, p| local.displace(vertex, p), tools) {
            edited.parts.insert(path.clone(), mesh);
        }
    }
    let Some(skeleton) = &tree.skeleton else {
        for group in &field.rigid {
            rigid(tree, field, group, tools, &mut edited)?;
        }
        return Ok(edited);
    };
    let worlds: Vec<Mat4> = crate::worlds(skeleton);
    let all = field.all();
    let mut shifts: Vec<Vec3> = skeleton
        .names
        .iter()
        .zip(&worlds)
        .map(|(name, world)| {
            let moved = field.joints.as_ref().is_none_or(|joints| joints.contains(name));
            if moved {
                all.displace(0, world.w_axis.truncate())
            } else {
                Vec3::ZERO
            }
        })
        .collect();
    for group in &field.rigid {
        let motion = rigid(tree, field, group, tools, &mut edited)?;
        if let Some(name) = &group.joint {
            let joint = joint(skeleton, name)?;
            shifts[joint] = motion.shift(worlds[joint].w_axis.truncate());
        }
    }
    edited.skeleton = Some(move_joints(skeleton, &shifts));
    Ok(edited)
}

fn rigid(
    tree: &PartTree,
    field: &Field,
    group: &Rigid,
    tools: Tools,
    edited: &mut PartTree,
) -> Result<Similarity, FieldError> {
    let motion = motion(tree, field, group)?;
    for path in &group.parts {
        if let Some(mesh) = carry(&tree.parts[path], &|_, p| motion.shift(p), tools) {
            edited.parts.insert(path.clone(), mesh);
        }
    }
    Ok(motion)
}

pub fn joint(skeleton: &Skeleton, name: &str) -> Result<usize, FieldError> {
    skeleton
        .names
        .iter()
        .position(|known| known == name)
        .ok_or_else(|| FieldError(format!("no joint {name}; joints: {}", skeleton.names.join(", "))))
}

pub fn displace_points(
    tree: &PartTree,
    field: &Field,
    path: Option<&SemanticPath>,
    points: &[[f32; 3]],
    tools: Tools,
) -> Result<Vec<[f32; 3]>, FieldError> {
    let moved = |shift: &dyn Fn(Vec3) -> Vec3| {
        points
            .iter()
            .map(|&p| (Vec3::from(p) + shift(p.into())).to_array())
            .collect()
    };
    let Some(path) = path else {
        let local = field.all();
        return Ok(moved(&|p| local.displace(0, p)));
    };
    if let Some(group) = field.rigid.iter().find(|group| group.parts.contains(path)) {
        let motion = motion(tree, field, group)?;
        return Ok(moved(&|p| motion.shift(p)));
    }
    let Some(mesh) = tree.parts.get(path) else {
        let local = field.plain(path);
        return Ok(moved(&|p| local.displace(0, p)));
    };
    let local = field.local(path, mesh, tools);
    let nearest = |p: Vec3| {
        (0..mesh.positions.len())
            .min_by(|&a, &b| {
                p.distance_squared(mesh.positions[a].into())
                    .total_cmp(&p.distance_squared(mesh.positions[b].into()))
            })
            .unwrap_or_default()
    };
    let geodesic = local.terms.iter().any(|(_, detours)| detours.is_some());
    Ok(moved(&|p| local.displace(if geodesic { nearest(p) } else { 0 }, p)))
}

fn touched(faces: &[[u32; 3]], twins: &[u32], moved: &[bool]) -> Vec<bool> {
    let mut near = vec![false; moved.len()];
    for face in faces.iter().filter(|face| face.iter().any(|&v| moved[v as usize])) {
        for &v in face {
            near[twins[v as usize] as usize] = true;
        }
    }
    twins.iter().map(|&twin| near[twin as usize]).collect()
}

fn splice(old: &[[f32; 3]], new: &[[f32; 3]], take: &[bool]) -> Column<[f32; 3]> {
    old.iter()
        .zip(new)
        .zip(take)
        .map(|((&old, &new), &take)| if take { new } else { old })
        .collect()
}

pub fn carry(mesh: &Mesh, displace: &dyn Fn(usize, Vec3) -> Vec3, tools: Tools) -> Option<Mesh> {
    let shifts: Vec<Vec3> = mesh
        .positions
        .iter()
        .enumerate()
        .map(|(vertex, &p)| displace(vertex, p.into()))
        .collect();
    let positions: Column<[f32; 3]> = mesh
        .positions
        .iter()
        .zip(&shifts)
        .map(|(&p, &d)| (Vec3::from(p) + d).to_array())
        .collect();
    let moved: Vec<bool> = shifts.iter().map(|&d| d != Vec3::ZERO).collect();
    let twins = (tools.remap)(&mesh.positions);
    let fresh = (tools.normals)(&positions, &mesh.indices);
    let normals = mesh
        .normals
        .as_ref()
        .map(|old| splice(old, &fresh, &touched(&mesh.indices, &twins, &moved)));
    let mut changed = moved.contains(&true);
    let morphs = mesh
        .morphs
        .iter()
        .map(|(name, morph)| {
            let shifted: Vec<Vec3> = mesh
                .positions
                .iter()
                .zip(morph.positions.iter())
                .enumerate()
                .map(|(vertex, (&p, &d))| displace(vertex, Vec3::from(p) + Vec3::from(d)))
                .collect();
            let deltas: Column<[f32; 3]> = morph
                .positions
                .iter()
                .zip(mesh.positions.iter().zip(positions.iter()))
                .zip(shifted.iter().zip(&shifts))
                .map(|((&d, (&rest, &moved)), (&target, &base))| {
                    if target == Vec3::ZERO && base == Vec3::ZERO {
                        return d;
                    }
                    ((Vec3::from(rest) + Vec3::from(d) + target) - Vec3::from(moved)).to_array()
                })
                .collect();
            let reached: Vec<bool> = shifted
                .iter()
                .zip(&moved)
                .map(|(&d, &moved)| moved || d != Vec3::ZERO)
                .collect();
            changed |= reached.contains(&true);
            let normals = morph.normals.as_ref().map(|old| {
                let targets: Vec<[f32; 3]> = positions
                    .iter()
                    .zip(deltas.iter())
                    .map(|(&p, &d)| (Vec3::from(p) + Vec3::from(d)).to_array())
                    .collect();
                let delta: Vec<[f32; 3]> = (tools.normals)(&targets, &mesh.indices)
                    .iter()
                    .zip(fresh.iter())
                    .map(|(&n, &base)| (Vec3::from(n) - Vec3::from(base)).to_array())
                    .collect();
                splice(old, &delta, &touched(&mesh.indices, &twins, &reached))
            });
            (
                name.clone(),
                Morph {
                    positions: deltas,
                    normals,
                },
            )
        })
        .collect();
    changed.then(|| Mesh {
        positions,
        normals,
        morphs,
        ..mesh.clone()
    })
}

fn matrix(rows: &[[f32; 4]; 4]) -> Mat4 {
    Mat4::from_cols_array_2d(rows).transpose()
}

#[must_use]
pub fn move_joints(skeleton: &Skeleton, shifts: &[Vec3]) -> Skeleton {
    let worlds = crate::worlds(skeleton);
    let mut translations = skeleton.translations.to_vec();
    for (joint, &shift) in shifts.iter().enumerate() {
        let parent = usize::try_from(skeleton.parents[joint]).ok();
        let carried = parent.map_or(Vec3::ZERO, |parent| shifts[parent]);
        if shift == carried {
            continue;
        }
        let frame = parent.map_or(Mat4::IDENTITY, |parent| worlds[parent]);
        translations[joint] =
            (Vec3::from(translations[joint]) + frame.inverse().transform_vector3(shift - carried)).to_array();
    }
    let moved = Skeleton {
        translations: translations.into(),
        ..skeleton.clone()
    };
    let inverse_binds = crate::worlds(&moved)
        .iter()
        .zip(&worlds)
        .zip(skeleton.inverse_binds.iter())
        .map(|((now, &was), bind)| {
            if *now == was {
                *bind
            } else {
                (now.inverse() * was * matrix(bind)).transpose().to_cols_array_2d()
            }
        })
        .collect();
    Skeleton { inverse_binds, ..moved }
}
