//! Face readback from landmarks and regions, eyes, brows and mouths.
pub mod brows;
pub mod eyes;
pub mod mouth;
pub mod review;

use serde_json::Value;
use std::collections::BTreeMap;

use glam::{Mat3, Vec3};
use kata_kernel::field::{Axes, FieldError};
use kata_kernel::spec::mark_points;
use kata_model::{Column, Mesh, PartTree, SemanticPath, UP, mean};
use serde::{Deserialize, Serialize};

pub type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;
pub type Expression = BTreeMap<String, f32>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

impl From<FieldError> for Error {
    fn from(error: FieldError) -> Self {
        Self(error.0)
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rig {
    pub part: SemanticPath,
    pub features: BTreeMap<String, Feature>,
    #[serde(default)]
    pub measured: Vec<String>,
    #[serde(default)]
    pub spans: BTreeMap<String, [String; 2]>,
    #[serde(default)]
    pub expressions: BTreeMap<String, Expression>,
    #[serde(default)]
    pub closures: BTreeMap<String, Vec<String>>,
    pub closure: f32,
    pub iterations: usize,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Feature {
    #[serde(default)]
    pub marks: Vec<String>,
    #[serde(default)]
    pub regions: Vec<(SemanticPath, String)>,
    #[serde(default)]
    pub frame: Option<String>,
    #[serde(default)]
    pub iris: Option<SemanticPath>,
}

#[derive(Clone, Copy, Debug)]
pub struct Frame {
    pub center: Vec3,
    pub start: Vec3,
    pub end: Vec3,
    pub axes: Axes,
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

fn cloud(rig: &Rig, tree: &PartTree, positions: &Positions, name: &str, feature: &Feature) -> Result<Cloud, Error> {
    let mesh = rig.part(tree)?;
    let marks = feature
        .marks
        .iter()
        .map(|mark| mark_points(mesh, &positions[&rig.part], mark))
        .collect::<Result<Vec<_>, _>>()?;
    let mut points: Vec<Vec3> = marks.iter().flatten().copied().collect();
    for (path, region) in &feature.regions {
        let (mesh, faces) = tree
            .parts
            .get(path)
            .and_then(|mesh| Some((mesh, mesh.regions.get(region)?)))
            .ok_or_else(|| {
                Error(format!(
                    "face feature {name} uses region {region} of {path} and the character has none"
                ))
            })?;
        points.extend(
            mesh.face_vertices(faces)
                .into_iter()
                .map(|vertex| Vec3::from(positions[path][vertex as usize])),
        );
    }
    if points.is_empty() {
        return Err(Error(format!("face feature {name} needs marks or regions")));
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
    let line = (0..steps).fold(axis, |line, _| (spread * line).try_normalize().unwrap_or(line));
    let along = points.iter().map(|&p| (p - center).dot(line));
    let low = along.clone().fold(f32::INFINITY, f32::min);
    let high = along.fold(f32::NEG_INFINITY, f32::max);
    (center + line * low, center + line * high)
}

pub fn resolve(rig: &Rig, tree: &PartTree, positions: &Positions) -> Result<BTreeMap<String, (Frame, Cloud)>, Error> {
    let mut resolved: BTreeMap<String, (Frame, Cloud)> = BTreeMap::new();
    for borrowed in [false, true] {
        for (name, feature) in rig.features.iter().filter(|(_, f)| f.frame.is_some() == borrowed) {
            let cloud = cloud(rig, tree, positions, name, feature)?;
            let ends = cloud
                .marks
                .first()
                .filter(|points| points.len() > 1)
                .map(|points| (points[0], points[points.len() - 1]));
            let base = feature
                .frame
                .as_ref()
                .map(|other| {
                    resolved.get(other).map(|(frame, _)| frame.axes).ok_or_else(|| {
                        Error(format!(
                            "face feature {name} takes its frame from {other}, which needs its own marks or regions"
                        ))
                    })
                })
                .transpose()?;
            let axes = base
                .unwrap_or_else(|| ends.map_or(Axes::WORLD, |(start, end)| Axes::along(end - start, Vec3::from(UP))));
            let (start, end) = ends.unwrap_or_else(|| extremes(&cloud.points, axes.0[0], rig.iterations));
            let center = if cloud.marks.is_empty() {
                mean(cloud.points.iter().copied())
            } else {
                mean(cloud.marks.iter().map(|points| mean(points.iter().copied())))
            };
            let frame = Frame {
                center,
                start,
                end,
                axes,
            };
            resolved.insert(name.clone(), (frame, cloud));
        }
    }
    Ok(resolved)
}

// How far a point of the upper mark sits above the lower mark where the
// lower one spans it across the feature; lids that overlap give no gap.
fn gap(point: Vec3, line: &[Vec3], [across, up, _]: [Vec3; 3]) -> f32 {
    let at = point.dot(across);
    line.windows(2)
        .filter_map(|edge| {
            let (start, end) = (edge[0].dot(across), edge[1].dot(across));
            let t = (at - start) / (end - start);
            (0.0..=1.0)
                .contains(&t)
                .then(|| (point - edge[0].lerp(edge[1], t)).dot(up))
        })
        .fold(f32::NEG_INFINITY, f32::max)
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
                    .map(|&p| gap(p, lower, frame.axes.0))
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

fn input(message: impl std::fmt::Display) -> Error {
    Error(message.to_string())
}
fn bundled<T: serde::de::DeserializeOwned>(name: &str, text: &str) -> Result<T, Error> {
    serde_json::from_str(text).map_err(|e| input(format!("{name}: {e}")))
}

fn typed<T: serde::de::DeserializeOwned>(name: &str, value: &Value) -> Result<T, Error> {
    serde_path_to_error::deserialize(value).map_err(|e| match e.path().to_string() {
        path if path == "." => input(format!("{name}: {}", e.inner())),
        path => input(format!("{name}.{path}: {}", e.inner())),
    })
}
fn parse(path: &str) -> Result<SemanticPath, Error> {
    path.parse().map_err(input)
}
fn part<'a>(tree: &'a PartTree, path: &str) -> Result<&'a Mesh, Error> {
    tree.parts
        .get(&parse(path)?)
        .ok_or_else(|| input(format!("no part {path}")))
}
