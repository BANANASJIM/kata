use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DMat4, DVec3, DVec4, Mat3, Mat4, Vec3};
use kata_lib::mesh::{position_remap, vertex_normals};
use kata_model::{Anchor, Column, FORWARD, LEFT, Mesh, Morph, PartTree, SemanticPath, Skeleton, UP};
use serde::{Deserialize, Serialize};

pub type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;
pub type Expression = BTreeMap<String, f32>;
pub type Edits = BTreeMap<String, f64>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rig {
    pub part: SemanticPath,
    pub parts: Vec<SemanticPath>,
    #[serde(default)]
    pub rigid: Vec<Rigid>,
    #[serde(default)]
    pub looks: Vec<kata_kernel::Turn>,
    pub features: BTreeMap<String, Feature>,
    pub controls: BTreeMap<String, Control>,
    #[serde(default)]
    pub measured: Vec<String>,
    #[serde(default)]
    pub spans: BTreeMap<String, [String; 2]>,
    #[serde(default)]
    pub expressions: BTreeMap<String, Expression>,
    #[serde(default)]
    pub closures: BTreeMap<String, Vec<String>>,
    pub gap: f32,
    pub tolerance: Tolerance,
    pub occlusion: f32,
    pub iterations: usize,
    #[serde(default)]
    pub framing: Vec<String>,
    pub markers: Markers,
    pub sheet: Sheet,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rigid {
    pub joint: String,
    pub parts: Vec<SemanticPath>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Tolerance {
    pub length: f32,
    pub angle: f32,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Sheet {
    pub rows: Vec<String>,
    pub views: Vec<String>,
    pub size: [u32; 2],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    #[serde(default)]
    pub marks: Vec<String>,
    #[serde(default)]
    pub parts: Vec<SemanticPath>,
    #[serde(default)]
    pub frame: Option<String>,
    #[serde(default)]
    pub extent: Option<f32>,
    #[serde(default)]
    pub offset: [f32; 3],
    #[serde(default)]
    pub iris: Option<SemanticPath>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub help: String,
    pub unit: String,
    pub range: [f64; 2],
    pub features: Vec<String>,
    #[serde(default)]
    pub at: At,
    #[serde(default)]
    pub pivot: [f32; 3],
    #[serde(default, rename = "move")]
    pub shift: [f32; 3],
    #[serde(default)]
    pub scale: [f32; 3],
    #[serde(default)]
    pub turn: f32,
    pub falloff: [f32; 2],
    #[serde(default = "round")]
    pub shape: [f32; 3],
    #[serde(default)]
    pub parts: Option<Vec<SemanticPath>>,
    #[serde(default)]
    pub changes: Vec<String>,
}

const fn round() -> [f32; 3] {
    [1.0; 3]
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum At {
    #[default]
    Center,
    Start,
    End,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Markers {
    pub render: [u8; 4],
    pub reference: [u8; 4],
    pub size: u32,
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub center: Vec3,
    pub start: Vec3,
    pub end: Vec3,
    pub axes: [Vec3; 3],
    pub extent: f32,
}

impl Frame {
    fn local(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.axes;
        Vec3::new(v.dot(a), v.dot(b), v.dot(c))
    }

    fn world(&self, v: Vec3) -> Vec3 {
        let [a, b, c] = self.axes;
        a * v.x + b * v.y + c * v.z
    }
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Measure {
    pub center: [f32; 3],
    pub start: [f32; 3],
    pub end: [f32; 3],
    pub width: f32,
    pub height: f32,
    pub tilt: f32,
    pub opening: Option<f32>,
}

#[derive(Clone, Debug, PartialEq, Serialize)]
pub struct Measures {
    pub features: BTreeMap<String, Measure>,
    pub spans: BTreeMap<String, f32>,
}

impl Rig {
    fn control(&self, name: &str) -> Result<&Control, Error> {
        self.controls.get(name).ok_or_else(|| {
            let known: Vec<_> = self.controls.keys().map(String::as_str).collect();
            Error(format!("no face control {name}; controls: {}", known.join(", ")))
        })
    }

    #[must_use]
    pub fn hints(&self, values: &Edits) -> Vec<String> {
        values
            .iter()
            .filter_map(|(name, &value)| {
                let control = self.controls.get(name)?;
                let [low, high] = control.range;
                (!(low..=high).contains(&value)).then(|| {
                    format!(
                        "{name}={value} is outside the typical range {low}..{high} {}",
                        control.unit
                    )
                })
            })
            .collect()
    }

    #[must_use]
    pub fn marks(&self, mesh: &Mesh) -> Vec<String> {
        self.features
            .values()
            .flat_map(|feature| &feature.marks)
            .flat_map(|mark| landmarks(mesh, mark))
            .map(|(name, _)| name.to_owned())
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect()
    }

    pub fn part<'a>(&self, tree: &'a PartTree) -> Result<&'a Mesh, Error> {
        tree.parts.get(&self.part).ok_or_else(|| {
            Error(format!(
                "the face rig marks part {} and the character has none",
                self.part
            ))
        })
    }

    fn covers(&self, warp: &Warp, path: &SemanticPath) -> bool {
        warp.parts
            .unwrap_or(&self.parts)
            .iter()
            .any(|prefix| path.is_within(prefix))
    }

    fn rigid(&self, path: &SemanticPath) -> bool {
        self.rigid.iter().any(|group| group.parts.contains(path))
    }
}

fn landmarks<'a>(mesh: &'a Mesh, name: &str) -> Vec<(&'a str, Anchor)> {
    if let Some((key, anchor)) = mesh.landmarks.get_key_value(name) {
        return vec![(key, *anchor)];
    }
    let prefix = format!("{name}.");
    mesh.landmarks
        .range(prefix.clone()..)
        .take_while(|(key, _)| key.starts_with(&prefix))
        .filter(|(key, _)| !key[prefix.len()..].contains('.'))
        .map(|(key, anchor)| (key.as_str(), *anchor))
        .collect()
}

#[must_use]
pub fn point(mesh: &Mesh, positions: &[[f32; 3]], anchor: Anchor) -> Vec3 {
    mesh.indices[anchor.face as usize]
        .iter()
        .zip(anchor.barycentric)
        .map(|(&vertex, weight)| Vec3::from(positions[vertex as usize]) * weight)
        .sum()
}

pub fn mark_points(mesh: &Mesh, positions: &[[f32; 3]], name: &str) -> Result<Vec<Vec3>, Error> {
    let found = landmarks(mesh, name);
    if found.is_empty() {
        return Err(Error(format!(
            "no landmark or correspondence {name}; give a landmark name or the prefix of numbered ones"
        )));
    }
    Ok(found
        .into_iter()
        .map(|(_, anchor)| point(mesh, positions, anchor))
        .collect())
}

fn mean(points: impl ExactSizeIterator<Item = Vec3>) -> Vec3 {
    #[allow(clippy::cast_precision_loss)]
    let count = points.len() as f32;
    points.sum::<Vec3>() / count
}

fn axes(ends: Option<(Vec3, Vec3)>) -> [Vec3; 3] {
    let (left, up, forward) = (Vec3::from(LEFT), Vec3::from(UP), Vec3::from(FORWARD));
    let Some((start, end)) = ends else {
        return [left, up, forward];
    };
    let lateral = (end - start).normalize();
    let up = (up - lateral * up.dot(lateral)).normalize();
    let normal = lateral.cross(up);
    [lateral, up, normal * normal.dot(forward).signum()]
}

pub struct Cloud {
    pub marks: Vec<Vec<Vec3>>,
    pub points: Vec<Vec3>,
}

fn cloud(rig: &Rig, mesh: &Mesh, positions: &Positions, name: &str, feature: &Feature) -> Result<Cloud, Error> {
    let marks = feature
        .marks
        .iter()
        .map(|mark| mark_points(mesh, &positions[&rig.part], mark))
        .collect::<Result<Vec<_>, _>>()?;
    let mut points: Vec<Vec3> = marks.iter().flatten().copied().collect();
    for path in &feature.parts {
        let column = positions.get(path).ok_or_else(|| {
            Error(format!(
                "face feature {name} uses part {path} and the character has none"
            ))
        })?;
        points.extend(column.iter().copied().map(Vec3::from));
    }
    if points.is_empty() {
        return Err(Error(format!("face feature {name} needs marks or parts")));
    }
    Ok(Cloud { marks, points })
}

fn extremes(points: &[Vec3], axis: Vec3, steps: usize) -> (Vec3, Vec3) {
    let center = mean(points.iter().copied());
    let spread: Mat3 = points
        .iter()
        .map(|&p| {
            let d = p - center;
            Mat3::from_cols(d * d.x, d * d.y, d * d.z)
        })
        .sum();
    let line = (0..steps).fold(axis, |line, _| (spread * line).normalize());
    let along = points.iter().map(|&p| (p - center).dot(line));
    let low = along.clone().fold(f32::INFINITY, f32::min);
    let high = along.fold(f32::NEG_INFINITY, f32::max);
    (center + line * low, center + line * high)
}

pub fn resolve(rig: &Rig, tree: &PartTree, positions: &Positions) -> Result<BTreeMap<String, (Frame, Cloud)>, Error> {
    let mesh = rig.part(tree)?;
    let mut resolved: BTreeMap<String, (Frame, Cloud)> = BTreeMap::new();
    for borrowed in [false, true] {
        for (name, feature) in rig.features.iter().filter(|(_, f)| f.frame.is_some() == borrowed) {
            let cloud = cloud(rig, mesh, positions, name, feature)?;
            let ends = cloud
                .marks
                .first()
                .filter(|points| points.len() > 1)
                .map(|points| (points[0], points[points.len() - 1]));
            let base = feature
                .frame
                .as_ref()
                .map(|other| {
                    resolved.get(other).map(|(frame, _)| *frame).ok_or_else(|| {
                        Error(format!(
                            "face feature {name} takes its frame from {other}, which needs its own marks or parts"
                        ))
                    })
                })
                .transpose()?;
            let axes = base.map_or_else(|| axes(ends), |frame| frame.axes);
            let extent = feature
                .extent
                .or_else(|| base.map(|frame| frame.extent))
                .or_else(|| ends.map(|(a, b)| a.distance(b) / 2.0))
                .ok_or_else(|| {
                    Error(format!(
                        "face feature {name} needs an extent, a frame or a mark with two points"
                    ))
                })?;
            let (start, end) = ends.unwrap_or_else(|| extremes(&cloud.points, axes[0], rig.iterations));
            let center = if cloud.marks.is_empty() {
                mean(cloud.points.iter().copied())
            } else {
                mean(cloud.marks.iter().map(|points| mean(points.iter().copied())))
            };
            let mut frame = Frame {
                center,
                start,
                end,
                axes,
                extent,
            };
            frame.center += frame.world(feature.offset.into());
            resolved.insert(name.clone(), (frame, cloud));
        }
    }
    Ok(resolved)
}

pub fn frames(rig: &Rig, tree: &PartTree, positions: &Positions) -> Result<BTreeMap<String, Frame>, Error> {
    Ok(resolve(rig, tree, positions)?
        .into_iter()
        .map(|(name, (frame, _))| (name, frame))
        .collect())
}

fn smootherstep([low, high]: [f32; 2], x: f32) -> f32 {
    let t = ((x - low) / (high - low)).clamp(0.0, 1.0);
    t * t * t * t.mul_add(t.mul_add(6.0, -15.0), 10.0)
}

pub struct Warp<'a> {
    control: &'a Control,
    frame: Frame,
    origin: Vec3,
    reach: Vec3,
    falloff: [f32; 2],
    pivot: Vec3,
    shift: Vec3,
    scale: Vec3,
    turn: f32,
    parts: Option<&'a [SemanticPath]>,
}

impl Warp<'_> {
    fn pull(&self, p: Vec3) -> (f32, Vec3) {
        let r = (self.frame.local(p - self.origin) / self.reach).length();
        let weight = 1.0 - smootherstep(self.falloff, r);
        let local = self.frame.local(p - self.pivot);
        let scaled = local * self.scale;
        let (sin, cos) = self.turn.sin_cos();
        let turned = Vec3::new(
            cos.mul_add(scaled.x, -sin * scaled.y),
            sin.mul_add(scaled.x, cos * scaled.y),
            scaled.z,
        );
        (weight, self.frame.world(turned + self.shift - local) * weight)
    }
}

pub fn warps<'a>(rig: &'a Rig, frames: &BTreeMap<String, Frame>, values: &Edits) -> Result<Vec<Warp<'a>>, Error> {
    let mut warps = Vec::new();
    for (name, &value) in values {
        let control = rig.control(name)?;
        if value == 0.0 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let value = value as f32;
        for feature in &control.features {
            let frame = *frames.get(feature).ok_or_else(|| {
                Error(format!(
                    "face control {name} moves feature {feature}, which the rig lacks"
                ))
            })?;
            let origin = match control.at {
                At::Center => frame.center,
                At::Start => frame.start,
                At::End => frame.end,
            };
            warps.push(Warp {
                control,
                frame,
                origin,
                reach: Vec3::from(control.shape) * frame.extent,
                falloff: control.falloff,
                pivot: origin + frame.world(control.pivot.into()),
                shift: Vec3::from(control.shift) * value,
                scale: Vec3::from(control.scale).mul_add(Vec3::splat(value), Vec3::ONE),
                turn: (control.turn * value).to_radians(),
                parts: control.parts.as_deref(),
            });
        }
    }
    Ok(warps)
}

fn displace(field: &[&Warp], p: Vec3) -> Vec3 {
    field
        .chunk_by(|a, b| std::ptr::eq(a.control, b.control))
        .map(|control| {
            let (total, strongest, shift) = control
                .iter()
                .map(|warp| warp.pull(p))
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

#[must_use]
pub fn rest(tree: &PartTree) -> Positions {
    tree.parts
        .iter()
        .map(|(path, mesh)| (path.clone(), mesh.positions.clone()))
        .collect()
}

pub fn edit(tree: &PartTree, rig: &Rig, values: &Edits) -> Result<PartTree, Error> {
    let frames = frames(rig, tree, &rest(tree))?;
    let warps = warps(rig, &frames, values)?;
    let mut edited = tree.clone();
    for (path, mesh) in tree.parts.iter().filter(|(path, _)| !rig.rigid(path)) {
        let field: Vec<_> = warps.iter().filter(|warp| rig.covers(warp, path)).collect();
        if field.is_empty() {
            continue;
        }
        if let Some(mesh) = carry(mesh, &|p| displace(&field, p)) {
            edited.parts.insert(path.clone(), mesh);
        }
    }
    let mut motions = Vec::new();
    for group in &rig.rigid {
        let motion = group_motion(tree, rig, &warps, group)?;
        for path in &group.parts {
            if let Some(mesh) = carry(&tree.parts[path], &|p| motion.shift(p)) {
                edited.parts.insert(path.clone(), mesh);
            }
        }
        motions.push((group.joint.as_str(), motion));
    }
    edited.skeleton = tree
        .skeleton
        .as_ref()
        .map(|skeleton| move_joints(skeleton, &motions))
        .transpose()?;
    Ok(edited)
}

fn group_motion(tree: &PartTree, rig: &Rig, warps: &[Warp], group: &Rigid) -> Result<Similarity, Error> {
    let mut points = Vec::new();
    for path in &group.parts {
        let mesh = tree.parts.get(path).ok_or_else(|| {
            Error(format!(
                "the face rig moves part {path} rigidly and the character has none"
            ))
        })?;
        points.extend(mesh.positions.iter().copied().map(Vec3::from));
    }
    let field: Vec<_> = warps
        .iter()
        .filter(|warp| group.parts.iter().any(|path| rig.covers(warp, path)))
        .collect();
    Ok(Similarity::fit(&points, |p| displace(&field, p), rig.iterations))
}

struct Similarity {
    center: Vec3,
    translation: DVec3,
    linear: DMat3,
}

impl Similarity {
    fn fit(points: &[Vec3], shift: impl Fn(Vec3) -> Vec3, iterations: usize) -> Self {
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

    fn shift(&self, point: Vec3) -> Vec3 {
        (self.translation + self.linear * (point - self.center).as_dvec3()).as_vec3()
    }
}

pub fn displace_points(
    tree: &PartTree,
    rig: &Rig,
    values: &Edits,
    path: &SemanticPath,
    points: &[[f32; 3]],
) -> Result<Vec<[f32; 3]>, Error> {
    let frames = frames(rig, tree, &rest(tree))?;
    let warps = warps(rig, &frames, values)?;
    let field: Vec<_> = warps.iter().filter(|warp| rig.covers(warp, path)).collect();
    let shift: Box<dyn Fn(Vec3) -> Vec3> =
        if let Some(group) = rig.rigid.iter().find(|group| group.parts.contains(path)) {
            let motion = group_motion(tree, rig, &warps, group)?;
            Box::new(move |p| motion.shift(p))
        } else {
            Box::new(|p| displace(&field, p))
        };
    Ok(points
        .iter()
        .map(|&p| (Vec3::from(p) + shift(p.into())).to_array())
        .collect())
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

fn carry(mesh: &Mesh, displace: &dyn Fn(Vec3) -> Vec3) -> Option<Mesh> {
    let shifts: Vec<Vec3> = mesh.positions.iter().map(|&p| displace(p.into())).collect();
    let positions: Column<[f32; 3]> = mesh
        .positions
        .iter()
        .zip(&shifts)
        .map(|(&p, &d)| (Vec3::from(p) + d).to_array())
        .collect();
    let moved: Vec<bool> = shifts.iter().map(|&d| d != Vec3::ZERO).collect();
    let twins = position_remap(&mesh.positions);
    let fresh = vertex_normals(&positions, &mesh.indices);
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
                .map(|(&p, &d)| displace(Vec3::from(p) + Vec3::from(d)))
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
                let delta: Vec<[f32; 3]> = vertex_normals(&targets, &mesh.indices)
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

fn move_joints(skeleton: &Skeleton, motions: &[(&str, Similarity)]) -> Result<Skeleton, Error> {
    let worlds: Vec<Mat4> = kata_kernel::world_matrices(skeleton).iter().map(matrix).collect();
    let mut translations = skeleton.translations.to_vec();
    for (name, motion) in motions {
        let joint = skeleton
            .names
            .iter()
            .position(|known| known == name)
            .ok_or_else(|| Error(format!("the face rig moves joint {name} and the skeleton has none")))?;
        let shift = motion.shift(worlds[joint].w_axis.truncate());
        let parent = usize::try_from(skeleton.parents[joint]).map_or(Mat4::IDENTITY, |parent| worlds[parent]);
        translations[joint] = (Vec3::from(translations[joint]) + parent.inverse().transform_vector3(shift)).to_array();
    }
    let moved = Skeleton {
        translations: translations.into(),
        ..skeleton.clone()
    };
    let inverse_binds = kata_kernel::world_matrices(&moved)
        .iter()
        .map(matrix)
        .zip(&worlds)
        .zip(skeleton.inverse_binds.iter())
        .map(|((now, &was), bind)| {
            if now == was {
                *bind
            } else {
                (now.inverse() * was * matrix(bind)).transpose().to_cols_array_2d()
            }
        })
        .collect();
    Ok(Skeleton { inverse_binds, ..moved })
}

fn polyline_distance(p: Vec3, line: &[Vec3]) -> f32 {
    line.windows(2)
        .map(|edge| {
            let (a, b) = (edge[0], edge[1]);
            let t = (p - a).dot(b - a) / (b - a).length_squared().max(f32::MIN_POSITIVE);
            p.distance(a + (b - a) * t.clamp(0.0, 1.0))
        })
        .fold(f32::INFINITY, f32::min)
}

pub fn measure(rig: &Rig, tree: &PartTree, positions: &Positions) -> Result<Measures, Error> {
    let resolved = resolve(rig, tree, positions)?;
    let found = |name: &String, what: &str| {
        resolved
            .get(name)
            .ok_or_else(|| Error(format!("the face rig {what} feature {name}, which it lacks")))
    };
    let mut features = BTreeMap::new();
    for name in &rig.measured {
        let (frame, cloud) = found(name, "measures")?;
        let heights = cloud.points.iter().map(|p| p.dot(frame.axes[1]));
        let chord = frame.end - frame.start;
        let opening = match cloud.marks.as_slice() {
            [upper, lower, ..] if upper.len() > 2 => Some(
                upper[1..upper.len() - 1]
                    .iter()
                    .map(|&p| polyline_distance(p, lower))
                    .fold(0.0, f32::max),
            ),
            _ => None,
        };
        features.insert(
            name.clone(),
            Measure {
                center: frame.center.to_array(),
                start: frame.start.to_array(),
                end: frame.end.to_array(),
                width: chord.length(),
                height: heights.clone().fold(f32::NEG_INFINITY, f32::max) - heights.fold(f32::INFINITY, f32::min),
                tilt: chord.normalize_or_zero().dot(Vec3::from(UP)).asin().to_degrees(),
                opening,
            },
        );
    }
    let spans = rig
        .spans
        .iter()
        .map(|(name, [a, b])| {
            Ok((
                name.clone(),
                found(a, "spans")?.0.start.distance(found(b, "spans")?.0.start),
            ))
        })
        .collect::<Result<_, Error>>()?;
    Ok(Measures { features, spans })
}
