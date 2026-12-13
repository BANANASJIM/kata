use std::collections::{BTreeMap, BTreeSet};

use glam::{Mat3, Vec3};
use kata_kernel::field::{Axes, Field, FieldError, Rigid, Term, Tools, mean};
use kata_kernel::spec::{landmarks, width};
pub use kata_kernel::spec::{mark_points, point};
use kata_lib::mesh::position_remap;
use kata_model::{Column, Mesh, PartTree, SemanticPath, UP};
use serde::{Deserialize, Serialize};

pub type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;
pub type Expression = BTreeMap<String, f32>;
pub type Edits = BTreeMap<String, f64>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        Self(error.0)
    }
}

pub const TOOLS: Tools = Tools {
    project: |mesh| {
        let projector = kata_lib::project::Projector::new(mesh, None)?;
        Ok(Box::new(move |p| projector.closest(p.to_array()).anchor))
    },
    remap: position_remap,
};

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
    pub widths: BTreeMap<String, Width>,
    #[serde(default)]
    pub expressions: BTreeMap<String, Expression>,
    #[serde(default)]
    pub closures: BTreeMap<String, Vec<String>>,
    pub gap: f32,
    pub tolerance: Tolerance,
    pub occlusion: f32,
    pub iterations: usize,
    pub folds: kata_kernel::fold::Policy,
    #[serde(default)]
    pub framing: Vec<String>,
    pub markers: Markers,
    pub sheet: Sheet,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Width {
    pub feature: String,
    pub region: String,
    pub band: f32,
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
    pub axes: Axes,
    pub extent: f32,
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
    pub widths: BTreeMap<String, f32>,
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
            let axes = base.map_or_else(
                || ends.map_or(Axes::WORLD, |(start, end)| Axes::along(end - start, Vec3::from(UP))),
                |frame| frame.axes,
            );
            let extent = feature
                .extent
                .or_else(|| base.map(|frame| frame.extent))
                .or_else(|| ends.map(|(a, b)| a.distance(b) / 2.0))
                .ok_or_else(|| {
                    Error(format!(
                        "face feature {name} needs an extent, a frame or a mark with two points"
                    ))
                })?;
            let (start, end) = ends.unwrap_or_else(|| extremes(&cloud.points, axes.0[0], rig.iterations));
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
            frame.center += frame.axes.world(feature.offset.into());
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

pub fn field(rig: &Rig, tree: &PartTree, values: &Edits) -> Result<Field, Error> {
    let frames = frames(rig, tree, &rest(tree))?;
    let mut terms = Vec::new();
    for (group, (name, &value)) in values.iter().enumerate() {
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
            let term = Term {
                group,
                axes: frame.axes,
                space: frame.axes,
                origin,
                reach: Vec3::from(control.shape) * frame.extent,
                falloff: control.falloff,
                pivot: origin + frame.axes.world(control.pivot.into()),
                shift: Vec3::from(control.shift) * value,
                scale: Vec3::from(control.scale).mul_add(Vec3::splat(value), Vec3::ONE),
                turn: Mat3::from_rotation_z((control.turn * value).to_radians()),
                parts: control.parts.clone(),
                geodesic: Vec::new(),
                seeds: None,
            };
            term.validate()?;
            terms.push(term);
        }
    }
    Ok(Field {
        terms,
        parts: Some(rig.parts.clone()),
        rigid: rig
            .rigid
            .iter()
            .map(|group| group.resolve(&tree.mapping.bones))
            .collect(),
        joints: Some(Vec::new()),
        tolerance: rig.tolerance.length,
    })
}

#[must_use]
pub fn rest(tree: &PartTree) -> Positions {
    tree.parts
        .iter()
        .map(|(path, mesh)| (path.clone(), mesh.positions.clone()))
        .collect()
}

pub fn edit(tree: &PartTree, rig: &Rig, values: &Edits) -> Result<PartTree, Error> {
    edit_with_report(tree, rig, values).map(|(tree, _)| tree)
}

pub fn edit_with_report(
    tree: &PartTree,
    rig: &Rig,
    values: &Edits,
) -> Result<(PartTree, kata_kernel::fold::Report), Error> {
    let field = field(rig, tree, values)?;
    Ok(kata_kernel::fold::guard(tree, rig.folds, |factor, samples| {
        kata_kernel::field::apply(
            tree,
            &field,
            TOOLS,
            rig.folds,
            factor,
            samples,
            &mut kata_kernel::field::Diagnostics::default(),
        )
    })?)
}

pub fn displace_points(
    tree: &PartTree,
    rig: &Rig,
    values: &Edits,
    path: &SemanticPath,
    points: &[[f32; 3]],
) -> Result<Vec<[f32; 3]>, Error> {
    Ok(kata_kernel::field::displace_points(
        tree,
        &field(rig, tree, values)?,
        Some(path),
        points,
        TOOLS,
        rig.folds,
    )?)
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
        let heights = cloud.points.iter().map(|p| p.dot(frame.axes.0[1]));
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
    let mesh = rig.part(tree)?;
    let widths = rig
        .widths
        .iter()
        .map(|(name, spec)| {
            let frame = found(&spec.feature, "measures a width at")?.0;
            let faces = mesh.regions.get(&spec.region).ok_or_else(|| {
                Error(format!(
                    "the face rig measures region {}, which {} lacks",
                    spec.region, rig.part
                ))
            })?;
            let vertices: BTreeSet<u32> = faces.iter().flat_map(|&face| mesh.indices[face as usize]).collect();
            let points: Vec<Vec3> = vertices
                .into_iter()
                .map(|vertex| Vec3::from(positions[&rig.part][vertex as usize]))
                .collect();
            let [across, up, _] = frame.axes.0;
            let measured = width(&points, frame.center, up, across, spec.band).ok_or_else(|| {
                Error(format!(
                    "no vertex of region {} lies within {name}'s band; widen it",
                    spec.region
                ))
            })?;
            Ok((name.clone(), measured))
        })
        .collect::<Result<_, Error>>()?;
    Ok(Measures {
        features,
        spans,
        widths,
    })
}
