use std::collections::BTreeMap;

use glam::{Mat3, Mat4, Vec3};
use kata_model::{Anchor, LEFT, Mesh, PartTree, SemanticPath, UP};
use serde::{Deserialize, Serialize};

use crate::Turn;
use crate::field::{Axes, Field, FieldError, Rigid, Term, joint, mean};

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Point {
    Center(SemanticPath),
    Landmark(SemanticPath, String),
    Region(SemanticPath, String),
    Joint(String),
    Point([f32; 3]),
    Mix(Vec<(Self, f32)>),
}

impl Point {
    pub fn collect_parts(&self, paths: &mut Vec<SemanticPath>) {
        match self {
            Self::Center(path) | Self::Landmark(path, _) | Self::Region(path, _) => paths.push(path.clone()),
            Self::Mix(terms) => {
                for (at, _) in terms {
                    at.collect_parts(paths);
                }
            }
            Self::Joint(_) | Self::Point(_) => {}
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Frame {
    #[default]
    World,
    Joint(String),
    Along(Along),
    Axes([[f32; 3]; 3]),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Along {
    pub from: Point,
    pub to: Point,
    #[serde(default = "up")]
    pub up: [f32; 3],
}

const fn up() -> [f32; 3] {
    UP
}

const fn left() -> [f32; 3] {
    LEFT
}

#[must_use]
pub const fn round() -> [f32; 3] {
    [1.0; 3]
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Extent {
    Meters(f32),
    Between([Point; 2]),
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TermSpec {
    pub at: Point,
    #[serde(default)]
    pub frame: Frame,
    #[serde(default)]
    pub space: Option<Frame>,
    pub extent: Extent,
    #[serde(default = "round")]
    pub shape: [f32; 3],
    pub falloff: [f32; 2],
    #[serde(default)]
    pub pivot: [f32; 3],
    #[serde(default, rename = "move")]
    pub shift: [f32; 3],
    #[serde(default)]
    pub scale: [f32; 3],
    #[serde(default)]
    pub turn: Option<Turn>,
    #[serde(default)]
    pub parts: Option<Vec<SemanticPath>>,
    #[serde(default)]
    pub geodesic: Vec<SemanticPath>,
    #[serde(default)]
    pub seeds: Option<(SemanticPath, String)>,
    #[serde(default)]
    pub mirror: bool,
    #[serde(default)]
    pub group: Option<String>,
}

impl TermSpec {
    pub fn collect_parts(&self, paths: &mut Vec<SemanticPath>) {
        self.at.collect_parts(paths);
        for frame in [Some(&self.frame), self.space.as_ref()].into_iter().flatten() {
            if let Frame::Along(axis) = frame {
                axis.from.collect_parts(paths);
                axis.to.collect_parts(paths);
            }
        }
        if let Extent::Between(points) = &self.extent {
            for point in points {
                point.collect_parts(paths);
            }
        }
        if let Some((path, _)) = &self.seeds {
            paths.push(path.clone());
        }
    }

    #[must_use]
    pub fn times(&self, value: f32) -> Self {
        Self {
            shift: (Vec3::from(self.shift) * value).to_array(),
            scale: (Vec3::from(self.scale) * value).to_array(),
            turn: self.turn.map(|turn| Turn {
                degrees: turn.degrees * value,
                ..turn
            }),
            ..self.clone()
        }
    }
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct FieldSpec {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub fixed: Vec<SemanticPath>,
    #[serde(default)]
    pub terms: Vec<TermSpec>,
    #[serde(default)]
    pub parts: Option<Vec<SemanticPath>>,
    #[serde(default)]
    pub joints: Option<Vec<String>>,
    #[serde(default)]
    pub rigid: Option<Vec<Rigid>>,
    #[serde(default)]
    pub changes: Vec<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Control {
    pub help: String,
    pub unit: String,
    pub range: [f64; 2],
    pub terms: Vec<TermSpec>,
    #[serde(default)]
    pub joints: Option<Vec<String>>,
    #[serde(default)]
    pub changes: Vec<String>,
}

#[must_use]
pub fn out_of_range(name: &str, value: f64, [low, high]: [f64; 2], unit: &str) -> Option<String> {
    (!(low..=high).contains(&value))
        .then(|| format!("{name}={value} is outside the typical range {low}..{high} {unit}"))
}

pub fn controls(
    known: &BTreeMap<String, Control>,
    values: &BTreeMap<String, f64>,
) -> Result<(FieldSpec, Vec<String>), FieldError> {
    let mut spec = FieldSpec {
        joints: Some(Vec::new()),
        ..FieldSpec::default()
    };
    let mut hints = Vec::new();
    for (name, &value) in values {
        let control = known.get(name).ok_or_else(|| {
            let names: Vec<_> = known.keys().map(String::as_str).collect();
            FieldError(format!("no control {name}; controls: {}", names.join(", ")))
        })?;
        hints.extend(out_of_range(name, value, control.range, &control.unit));
        if value == 0.0 {
            continue;
        }
        #[allow(clippy::cast_possible_truncation)]
        let value = value as f32;
        spec.terms.extend(control.terms.iter().map(|term| TermSpec {
            group: Some(term.group.clone().unwrap_or_else(|| name.clone())),
            ..term.times(value)
        }));
        spec.changes.extend(control.changes.iter().cloned());
        spec.joints = spec.joints.zip(control.joints.as_ref()).map(|(mut all, more)| {
            all.extend(more.iter().cloned());
            all
        });
    }
    Ok((spec, hints))
}

#[must_use]
pub fn landmarks<'a>(mesh: &'a Mesh, name: &str) -> Vec<(&'a str, Anchor)> {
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

pub fn mark_points(mesh: &Mesh, positions: &[[f32; 3]], name: &str) -> Result<Vec<Vec3>, FieldError> {
    let found = landmarks(mesh, name);
    if found.is_empty() {
        return Err(FieldError(format!(
            "no landmark or correspondence {name}; give a landmark name or the prefix of numbered ones"
        )));
    }
    Ok(found
        .into_iter()
        .map(|(_, anchor)| point(mesh, positions, anchor))
        .collect())
}

fn part<'a>(tree: &'a PartTree, path: &SemanticPath) -> Result<&'a Mesh, FieldError> {
    tree.parts.get(path).ok_or_else(|| {
        let known: Vec<_> = tree.parts.keys().map(SemanticPath::as_str).collect();
        FieldError(format!("no part {path}; parts: {}", known.join(", ")))
    })
}

pub(crate) fn region(tree: &PartTree, path: &SemanticPath, name: Option<&str>) -> Result<Vec<Vec3>, FieldError> {
    let mesh = part(tree, path)?;
    let vertices = match name {
        Some(name) => mesh.face_vertices(mesh.regions.get(name).ok_or_else(|| {
            let known: Vec<_> = mesh.regions.keys().map(String::as_str).collect();
            FieldError(format!("no region {name} on {path}; regions: {}", known.join(", ")))
        })?),
        None => mesh.indices.as_flattened().iter().copied().collect(),
    };
    Ok(vertices
        .into_iter()
        .map(|vertex| Vec3::from(mesh.positions[vertex as usize]))
        .collect())
}

pub type Bones = BTreeMap<String, String>;

pub(crate) const MIX_SUM: f32 = 1e-4;

fn named<'a>(bones: &'a Bones, name: &'a str) -> &'a str {
    bones.get(name).map_or(name, String::as_str)
}

fn world(tree: &PartTree, bones: &Bones, name: &str) -> Result<Mat4, FieldError> {
    let skeleton = tree
        .skeleton
        .as_ref()
        .ok_or_else(|| FieldError(format!("joint {name} needs a skeleton")))?;
    Ok(crate::worlds(skeleton)[joint(skeleton, named(bones, name))?])
}

pub fn locate(tree: &PartTree, bones: &Bones, at: &Point) -> Result<Vec3, FieldError> {
    match at {
        Point::Center(path) => Ok(mean(region(tree, path, None)?.into_iter())),
        Point::Landmark(path, name) => {
            let mesh = part(tree, path)?;
            Ok(mean(mark_points(mesh, &mesh.positions, name)?.into_iter()))
        }
        Point::Region(path, name) => Ok(mean(region(tree, path, Some(name))?.into_iter())),
        Point::Joint(name) => Ok(world(tree, bones, name)?.w_axis.truncate()),
        Point::Point(point) => Ok(Vec3::from(*point)),
        Point::Mix(terms) => {
            if (terms.iter().map(|(_, weight)| weight).sum::<f32>() - 1.0).abs() > MIX_SUM {
                return Err(FieldError("a mix needs weights that sum to 1".into()));
            }
            terms.iter().try_fold(Vec3::ZERO, |sum, (point, weight)| {
                Ok(locate(tree, bones, point)?.mul_add(Vec3::splat(*weight), sum))
            })
        }
    }
}

pub(crate) fn axes(tree: &PartTree, bones: &Bones, frame: &Frame) -> Result<Axes, FieldError> {
    match frame {
        Frame::World => Ok(Axes::WORLD),
        Frame::Joint(name) => {
            let linear = Mat3::from_mat4(world(tree, bones, name)?);
            Ok(Axes([linear.x_axis, linear.y_axis, linear.z_axis].map(Vec3::normalize)))
        }
        Frame::Along(along) => {
            let lateral = locate(tree, bones, &along.to)? - locate(tree, bones, &along.from)?;
            let up = Vec3::from(along.up);
            if lateral.cross(up).length_squared() == 0.0 {
                return Err(FieldError(
                    "an along frame runs parallel to its up; give an up across it, like [0, 0, 1]".into(),
                ));
            }
            Ok(Axes::along(lateral, up))
        }
        Frame::Axes(rows) => Ok(Axes(rows.map(Vec3::from))),
    }
}

pub(crate) fn term(tree: &PartTree, bones: &Bones, spec: &TermSpec, group: usize) -> Result<Term, FieldError> {
    let origin = locate(tree, bones, &spec.at)?;
    let axes = axes(tree, bones, &spec.frame)?;
    let space = spec
        .space
        .as_ref()
        .map_or(Ok(axes), |space| self::axes(tree, bones, space))?;
    let extent = match &spec.extent {
        Extent::Meters(meters) => *meters,
        Extent::Between([a, b]) => locate(tree, bones, a)?.distance(locate(tree, bones, b)?),
    };
    let turn = spec
        .turn
        .map(|turn| {
            Vec3::from(turn.axis)
                .try_normalize()
                .map(|axis| Mat3::from_axis_angle(axis, turn.degrees.to_radians()))
                .ok_or_else(|| FieldError("a turn needs a nonzero axis, like [0, 0, 1]".into()))
        })
        .transpose()?
        .unwrap_or(Mat3::IDENTITY);
    if !extent.is_finite() || extent <= 0.0 {
        return Err(FieldError("extent must be finite and positive".into()));
    }
    let term = Term {
        group,
        axes,
        space,
        origin,
        reach: Vec3::from(spec.shape) * extent,
        falloff: spec.falloff,
        pivot: origin + space.world(spec.pivot.into()),
        shift: spec.shift.into(),
        scale: Vec3::from(spec.scale) + Vec3::ONE,
        turn,
        parts: spec.parts.clone(),
        geodesic: spec.geodesic.clone(),
        seeds: spec.seeds.clone().or_else(|| match &spec.at {
            Point::Region(path, name) => Some((path.clone(), name.clone())),
            _ => None,
        }),
    };
    term.validate()?;
    Ok(term)
}

impl Rigid {
    #[must_use]
    pub fn resolve(&self, bones: &Bones) -> Self {
        Self {
            joint: self.joint.as_ref().map(|name| named(bones, name).to_owned()),
            ..self.clone()
        }
    }
}

fn rigid_groups(tree: &PartTree, spec: &FieldSpec, bones: &Bones) -> Result<Vec<Rigid>, FieldError> {
    if let Some(groups) = &spec.rigid {
        return Ok(groups.iter().map(|group| group.resolve(bones)).collect());
    }
    let mut by_joint = BTreeMap::new();
    for attachment in &tree.relations.rigid_attachments {
        let path = &attachment.part;
        let mesh = part(tree, path)?;
        let group = by_joint.entry(&attachment.joint).or_insert_with(|| Rigid {
            joint: Some(attachment.joint.clone()),
            parts: Vec::new(),
            vertices: BTreeMap::new(),
        });
        if let Some(name) = &attachment.region {
            let faces = mesh
                .regions
                .get(name)
                .ok_or_else(|| FieldError(format!("no rigid region {name} on {path}")))?;
            group
                .vertices
                .entry(path.clone())
                .or_default()
                .extend(faces.iter().flat_map(|&f| mesh.indices[f as usize]));
        } else {
            group.parts.push(path.clone());
        }
    }
    Ok(by_joint.into_values().collect())
}

pub fn resolve(tree: &PartTree, spec: &FieldSpec, bones: &Bones, tolerance: f32) -> Result<Field, FieldError> {
    let mut groups: BTreeMap<&str, usize> = BTreeMap::new();
    let mut terms = Vec::new();
    for (index, term_spec) in spec.terms.iter().enumerate() {
        let group = term_spec.group.as_deref().map_or(spec.terms.len() + index, |name| {
            let next = groups.len();
            *groups.entry(name).or_insert(next)
        });
        let made = term(tree, bones, term_spec, group).map_err(|error| FieldError(format!("term {index}: {error}")))?;
        if term_spec.mirror {
            terms.push(made.mirrored());
        }
        terms.push(made);
    }
    terms.sort_by_key(|term| term.group);
    let rigid = rigid_groups(tree, spec, bones)?;
    let mut parts = spec.parts.clone();
    if !spec.fixed.is_empty() {
        let paths = parts.get_or_insert_with(|| tree.parts.keys().cloned().collect());
        paths.retain(|p| !spec.fixed.contains(p));
    }
    Ok(Field {
        terms,
        parts,
        rigid,
        joints: spec
            .joints
            .as_ref()
            .map(|joints| joints.iter().map(|name| named(bones, name).to_owned()).collect()),
        tolerance,
    })
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    Span([Point; 2]),
    Height(Point),
    Tilt([Point; 2]),
    Width(Width),
    Extent {
        part: SemanticPath,
        region: Option<String>,
        axis: [f32; 3],
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Width {
    pub part: SemanticPath,
    #[serde(default)]
    pub region: Option<String>,
    pub at: Point,
    pub band: f32,
    #[serde(default = "left")]
    pub across: [f32; 3],
}

#[must_use]
pub fn width(points: &[Vec3], at: Vec3, up: Vec3, across: Vec3, band: f32) -> Option<f32> {
    let along: Vec<f32> = points
        .iter()
        .filter(|&&p| (p - at).dot(up).abs() < band)
        .map(|&p| p.dot(across))
        .collect();
    (!along.is_empty()).then(|| {
        along.iter().copied().fold(f32::NEG_INFINITY, f32::max) - along.iter().copied().fold(f32::INFINITY, f32::min)
    })
}

pub fn measure(tree: &PartTree, bones: &Bones, measure: &Measure) -> Result<f32, FieldError> {
    match measure {
        Measure::Span([a, b]) => Ok(locate(tree, bones, a)?.distance(locate(tree, bones, b)?)),
        Measure::Height(at) => Ok(locate(tree, bones, at)?.dot(Vec3::from(UP))),
        Measure::Tilt([a, b]) => Ok((locate(tree, bones, b)? - locate(tree, bones, a)?)
            .normalize_or_zero()
            .dot(Vec3::from(UP))
            .asin()
            .to_degrees()),
        Measure::Extent {
            part,
            region: area,
            axis,
        } => {
            let along = Vec3::from(*axis)
                .try_normalize()
                .ok_or_else(|| FieldError(format!("give a nonzero extent axis on {part}")))?;
            let points = region(tree, part, area.as_deref())?;
            width(&points, Vec3::ZERO, Vec3::ZERO, along, f32::INFINITY)
                .ok_or_else(|| FieldError(format!("no vertices on {part}")))
        }
        Measure::Width(spec) => width(
            &region(tree, &spec.part, spec.region.as_deref())?,
            locate(tree, bones, &spec.at)?,
            Vec3::from(UP),
            Vec3::from(spec.across).normalize(),
            spec.band,
        )
        .ok_or_else(|| {
            FieldError(format!(
                "no vertex of {} {} lies within the band; widen band",
                spec.part,
                spec.region.as_deref().unwrap_or_default()
            ))
        }),
    }
}
