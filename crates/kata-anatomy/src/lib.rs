mod openings;
mod surface;

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Column, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};

use openings::Opening;
use surface::{Frame, Hit, Surface, cut};

pub type Positions = BTreeMap<SemanticPath, Column<[f32; 3]>>;

#[derive(Debug, thiserror::Error)]
#[error("{0}")]
pub struct Error(String);

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Standard {
    pub schema: u32,
    pub scale: String,
    pub targets: BTreeMap<String, Target>,
    pub overlay: serde_json::Value,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Target {
    pub parts: Vec<SemanticPath>,
    pub openings: Openings,
    pub chin: Chin,
    pub structures: BTreeMap<String, Structure>,
    pub landmarks: BTreeMap<String, LandmarkDef>,
    pub curves: BTreeMap<String, CurveDef>,
    pub sections: BTreeMap<String, SectionDef>,
    pub volumes: BTreeMap<String, VolumeDef>,
    pub metrics: BTreeMap<String, MetricDef>,
    pub bands: Bands,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Openings {
    pub min_vertices: usize,
    pub mirror: f64,
    pub level: f64,
    pub apart: f64,
    pub closure: f64,
    pub opens: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chin {
    pub lateral: f64,
    pub behind: f64,
    pub reach: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Structure {
    pub help: String,
    #[serde(default)]
    pub landmarks: Vec<String>,
    #[serde(default)]
    pub curves: Vec<String>,
    #[serde(default)]
    pub sections: Vec<String>,
    #[serde(default)]
    pub volumes: Vec<String>,
    #[serde(default)]
    pub metrics: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct LandmarkDef {
    pub help: String,
    pub structure: String,
    pub find: Find,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Find {
    Chin,
    Opening { of: String, end: End },
    Front([f64; 2]),
    FrontAt(f64),
    Section { of: String, end: End },
    Support { of: String, at: f64 },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum End {
    Inner,
    Outer,
    Top,
    Bottom,
    Left,
    Right,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Side {
    Left,
    Right,
}

impl Side {
    const fn sign(self) -> f64 {
        match self {
            Self::Left => 1.0,
            Self::Right => -1.0,
        }
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CurveDef {
    pub help: String,
    pub structure: String,
    pub kind: CurveKind,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum CurveKind {
    Opening(String),
    Profile(Levels),
    Support(SupportDef),
    Contour(ContourDef),
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Levels {
    pub from: f64,
    pub to: f64,
    pub step: f64,
}

impl Levels {
    fn values(self) -> Vec<f64> {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = ((self.to - self.from) / self.step).round() as usize;
        #[allow(clippy::cast_precision_loss)]
        (0..=steps)
            .map(|i| self.from + (self.to - self.from) * i as f64 / steps as f64)
            .collect()
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SupportDef {
    pub side: Side,
    pub degrees: f64,
    pub from: f64,
    pub to: f64,
    pub step: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct ContourDef {
    pub side: Side,
    pub from: f64,
    pub to: f64,
    pub step: f64,
    pub front: Front,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Front {
    pub behind: String,
    pub depth: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionDef {
    pub help: String,
    pub structure: String,
    pub level: f64,
    pub front: Front,
    pub degrees: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VolumeDef {
    pub help: String,
    pub structure: String,
    pub above: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MetricDef {
    pub help: String,
    pub unit: String,
    pub of: Measure,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Measure {
    Opening { curves: Vec<String>, measure: Shape },
    BelowEyes(String),
    Depth { of: String, from: String },
    Width(String),
    Ratio { of: String, to: String },
    Bow { curves: Vec<String>, at: f64 },
    Peak { curves: Vec<String> },
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Shape {
    Width,
    Aspect,
    CornerDepth,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Bands {
    pub source: String,
    pub common_rule: String,
    pub pooled: Distribution,
    pub common: Vec<String>,
    pub styles: BTreeMap<String, Distribution>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Distribution {
    pub n: u32,
    pub metrics: BTreeMap<String, [f64; 3]>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Hints {
    #[serde(default)]
    pub eyes: Option<Eyes>,
    #[serde(default)]
    pub mouth: Option<String>,
    #[serde(default)]
    pub blink: Option<String>,
    #[serde(default)]
    pub open: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eyes {
    #[serde(rename = "L")]
    pub left: String,
    #[serde(rename = "R")]
    pub right: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Unknown {
    pub unknown: String,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Found<T> {
    Known(T),
    Unknown(Unknown),
}

impl<T> Found<T> {
    fn missing(reason: impl Into<String>) -> Self {
        Self::Unknown(Unknown { unknown: reason.into() })
    }

    pub const fn known(&self) -> Option<&T> {
        match self {
            Self::Known(value) => Some(value),
            Self::Unknown(_) => None,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Confidence {
    Geometric,
    Confirmed,
    Given,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct SurfacePoint {
    pub part: SemanticPath,
    pub face: u32,
    pub barycentric: [f64; 3],
    pub position: [f64; 3],
    pub at: [f64; 3],
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Scale {
    pub e: f64,
    pub origin: [f64; 3],
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Landmark {
    #[serde(flatten)]
    pub point: SurfacePoint,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Curve {
    pub points: Vec<SurfacePoint>,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Section {
    pub level: f64,
    pub width: f64,
    pub left: SurfacePoint,
    pub right: SurfacePoint,
    pub support: [f64; 2],
    pub confidence: Confidence,
    pub evidence: Vec<String>,
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Position {
    Below,
    Within,
    Above,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Band {
    pub p10: f64,
    pub p50: f64,
    pub p90: f64,
    pub n: u32,
    pub common: bool,
    pub position: Position,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metric {
    pub value: f64,
    pub unit: String,
    pub confidence: Confidence,
    pub evidence: Vec<String>,
    pub band: Option<Band>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Report {
    pub target: String,
    pub parts: Vec<SemanticPath>,
    pub scale: Found<Scale>,
    pub landmarks: BTreeMap<String, Found<Landmark>>,
    pub curves: BTreeMap<String, Found<Curve>>,
    pub sections: BTreeMap<String, Found<Section>>,
    pub volumes: BTreeMap<String, Unknown>,
    pub metrics: BTreeMap<String, Found<Metric>>,
}

pub fn parts(
    tree: &PartTree,
    standard: &Standard,
    target: &str,
    parts: Option<&[SemanticPath]>,
) -> Result<Vec<SemanticPath>, Error> {
    let spec = self::target(standard, target)?;
    if let Some(parts) = parts {
        if let Some(path) = parts.iter().find(|path| !tree.parts.contains_key(*path)) {
            return Err(Error(format!("no part {path}; parts: {}", list(tree.parts.keys()))));
        }
        return Ok(parts.to_vec());
    }
    let found: Vec<SemanticPath> = tree
        .parts
        .keys()
        .filter(|path| spec.parts.iter().any(|prefix| path.is_within(prefix)))
        .cloned()
        .collect();
    if found.is_empty() {
        return Err(Error(format!(
            "no part at or under {} for target {target}; pass parts, like the face parts of the head",
            list(spec.parts.iter())
        )));
    }
    Ok(found)
}

fn list<T: ToString>(items: impl Iterator<Item = T>) -> String {
    items.map(|item| item.to_string()).collect::<Vec<_>>().join(", ")
}

fn target<'a>(standard: &'a Standard, name: &str) -> Result<&'a Target, Error> {
    standard
        .targets
        .get(name)
        .ok_or_else(|| Error(format!("no target {name}; targets: {}", list(standard.targets.keys()))))
}

pub fn extract(
    tree: &PartTree,
    positions: &Positions,
    standard: &Standard,
    target: &str,
    parts: &[SemanticPath],
    hints: &Hints,
) -> Result<Report, Error> {
    let spec = self::target(standard, target)?;
    let surface = Surface::new(tree, positions, parts)?;
    let mut reader = Reader::new(surface, spec, hints);
    let landmarks = spec
        .landmarks
        .keys()
        .map(|name| (name.clone(), reader.landmark(name)))
        .collect();
    let curves = spec
        .curves
        .keys()
        .map(|name| (name.clone(), reader.curve(name)))
        .collect();
    let sections = spec
        .sections
        .keys()
        .map(|name| (name.clone(), reader.section(name)))
        .collect();
    let metrics = spec
        .metrics
        .keys()
        .map(|name| (name.clone(), reader.metric(name)))
        .collect();
    let volumes = spec
        .volumes
        .keys()
        .map(|name| {
            let reason = Unknown {
                unknown:
                    "not fitted: this reader takes landmarks, curves and sections; volume fits come with the controls that need them"
                        .into(),
            };
            (name.clone(), reason)
        })
        .collect();
    Ok(Report {
        target: target.to_owned(),
        parts: parts.to_vec(),
        scale: reader.scale,
        landmarks,
        curves,
        sections,
        volumes,
        metrics,
    })
}

type Point = (Hit, Confidence, Vec<String>);

struct Reader<'a> {
    surface: Surface,
    spec: &'a Target,
    hints: &'a Hints,
    scale: Found<Scale>,
    eyes: Option<[Opening; 2]>,
    mouth: Option<Result<Opening, String>>,
    points: BTreeMap<String, Found<Point>>,
    resolving: BTreeSet<String>,
}

impl<'a> Reader<'a> {
    fn new(mut surface: Surface, spec: &'a Target, hints: &'a Hints) -> Self {
        let mut points = BTreeMap::new();
        let mut eyes = None;
        let scale = match openings::eyes(&surface, &spec.openings, hints) {
            Err(reason) => Found::missing(format!("E needs both eye openings: {reason}")),
            Ok(found) => match chin(&surface, &spec.chin, &found) {
                Err(reason) => Found::missing(format!("E needs the chin bottom: {reason}")),
                Ok((vertex, frame, evidence)) => {
                    surface.reframe(frame);
                    let confidence = found[0].confidence.min(found[1].confidence);
                    let mut all = found[0].evidence.clone();
                    all.extend(evidence.iter().cloned());
                    points.insert(
                        "chin".to_owned(),
                        Found::Known((surface.vertex(vertex), confidence, evidence)),
                    );
                    eyes = Some(found.map(|eye| Opening {
                        points: eye.points.iter().map(|hit| surface.locate(hit)).collect(),
                        ..eye
                    }));
                    Found::Known(Scale {
                        e: frame.scale,
                        origin: frame.origin.to_array(),
                        confidence,
                        evidence: all,
                    })
                }
            },
        };
        Self {
            surface,
            spec,
            hints,
            scale,
            eyes,
            mouth: None,
            points,
            resolving: BTreeSet::new(),
        }
    }

    fn scaled(&self) -> Result<Confidence, String> {
        match &self.scale {
            Found::Known(scale) => Ok(scale.confidence),
            Found::Unknown(reason) => Err(reason.unknown.clone()),
        }
    }

    fn opening(&mut self, name: &str) -> Result<Opening, String> {
        self.scaled()?;
        let eyes = self.eyes.as_ref().expect("a scale has eyes");
        match name {
            "eye.L" => Ok(eyes[0].clone()),
            "eye.R" => Ok(eyes[1].clone()),
            "mouth" => self
                .mouth
                .get_or_insert_with(|| openings::mouth(&self.surface, &self.spec.openings, self.hints))
                .clone(),
            _ => Err(format!("no opening {name}; openings: eye.L, eye.R, mouth")),
        }
    }

    fn point(&mut self, name: &str) -> Found<Point> {
        if let Some(found) = self.points.get(name) {
            return found.clone();
        }
        if let Err(reason) = self.scaled() {
            return Found::missing(reason);
        }
        if !self.resolving.insert(name.to_owned()) {
            return Found::missing(format!("landmark {name} depends on itself"));
        }
        let find = self.spec.landmarks.get(name).map(|def| def.find.clone());
        let found = find.map_or_else(
            || Found::missing(format!("no landmark {name} in the standard")),
            |find| self.find(&find),
        );
        self.resolving.remove(name);
        self.points.insert(name.to_owned(), found.clone());
        found
    }

    fn find(&mut self, find: &Find) -> Found<Point> {
        let base = self.scaled().unwrap_or(Confidence::Geometric);
        match find {
            Find::Chin => self
                .points
                .get("chin")
                .cloned()
                .unwrap_or_else(|| Found::missing("no chin")),
            Find::Opening { of, end } => match self.opening(of) {
                Err(reason) => Found::missing(reason),
                Ok(opening) => {
                    let key = |hit: &Hit| match end {
                        End::Inner => -hit.p.x.abs(),
                        End::Outer => hit.p.x.abs(),
                        End::Top => hit.p.y,
                        End::Bottom => -hit.p.y,
                        End::Left => hit.p.x,
                        End::Right => -hit.p.x,
                    };
                    let hit = first_max(&opening.points, key).expect("openings have points");
                    Found::Known((hit, opening.confidence.min(base), opening.evidence))
                }
            },
            Find::Front([low, high]) => {
                let profile = self.surface.slice(0, 0.0);
                let mut hits: Vec<Hit> = profile
                    .iter()
                    .flatten()
                    .filter(|hit| (*low..=*high).contains(&hit.p.y))
                    .copied()
                    .collect();
                hits.extend(cut(&profile, 1, *low));
                hits.extend(cut(&profile, 1, *high));
                first_max(&hits, |hit| hit.p.z).map_or_else(
                    || Found::missing(format!("the midline crosses no face between t {low} and {high}")),
                    |hit| {
                        Found::Known((
                            hit,
                            base,
                            vec![format!("front-most midline point between t {low} and {high}")],
                        ))
                    },
                )
            }
            Find::FrontAt(level) => {
                let hits = cut(&self.surface.slice(0, 0.0), 1, *level);
                first_max(&hits, |hit| hit.p.z).map_or_else(
                    || Found::missing(format!("the midline crosses no face at t {level}")),
                    |hit| Found::Known((hit, base, vec![format!("front-most midline point at t {level}")])),
                )
            }
            Find::Section { of, end } => match self.cross(of) {
                Err(reason) => Found::missing(reason),
                Ok(cross) => {
                    let hit = if matches!(end, End::Right) {
                        cross.right
                    } else {
                        cross.left
                    };
                    Found::Known((
                        hit,
                        cross.confidence,
                        vec![format!("{end:?} end of section {of}").to_lowercase()],
                    ))
                }
            },
            Find::Support { of, at } => match self.spec.curves.get(of).map(|def| def.kind.clone()) {
                Some(CurveKind::Support(def)) => self
                    .support(*at, def.side, def.degrees)
                    .map_or_else(Found::missing, |(hit, _)| {
                        Found::Known((hit, base, vec![format!("point of {of} at t {at}")]))
                    }),
                _ => Found::missing(format!("{of} is not a support curve in the standard")),
            },
        }
    }

    fn support(&self, level: f64, side: Side, degrees: f64) -> Result<(Hit, f64), String> {
        let (lateral, forward) = degrees.to_radians().sin_cos();
        let sign = side.sign();
        let hits: Vec<Hit> = self
            .surface
            .slice(1, level)
            .into_iter()
            .flatten()
            .filter(|hit| hit.p.x * sign > 0.0)
            .collect();
        let value = |hit: &Hit| (hit.p.x * sign).mul_add(lateral, hit.p.z * forward);
        first_max(&hits, value)
            .map(|hit| (hit, value(&hit)))
            .ok_or_else(|| format!("the {side:?} side has no face at t {level}").to_lowercase())
    }

    fn front(&mut self, front: &Front) -> Result<(f64, Confidence), String> {
        match self.point(&front.behind) {
            Found::Known((hit, confidence, _)) => Ok((hit.p.z - front.depth, confidence)),
            Found::Unknown(reason) => Err(format!("{} sets the front: {}", front.behind, reason.unknown)),
        }
    }

    fn ends(&self, level: f64, limit: f64) -> Option<(Hit, Hit)> {
        let segments = self.surface.slice(1, level);
        let mut hits: Vec<Hit> = segments
            .iter()
            .flatten()
            .filter(|hit| hit.p.z > limit)
            .copied()
            .collect();
        hits.extend(cut(&segments, 2, limit));
        Some((first_max(&hits, |hit| hit.p.x)?, first_max(&hits, |hit| -hit.p.x)?))
    }

    fn cross(&mut self, name: &str) -> Result<Cross, String> {
        let def = self
            .spec
            .sections
            .get(name)
            .cloned()
            .ok_or_else(|| format!("no section {name} in the standard"))?;
        let (limit, confidence) = self.front(&def.front)?;
        let (left, right) = self.ends(def.level, limit).ok_or_else(|| {
            format!(
                "section {name} at t {} crosses no face in front of the limit",
                def.level
            )
        })?;
        let support =
            [Side::Left, Side::Right].map(|side| self.support(def.level, side, def.degrees).map(|(_, value)| value));
        let [Ok(l), Ok(r)] = support else {
            return Err(format!("section {name} at t {} misses one side", def.level));
        };
        Ok(Cross {
            level: def.level,
            left,
            right,
            support: [l, r],
            confidence,
        })
    }

    fn surface_point(&self, hit: &Hit) -> SurfacePoint {
        let (part, face, world) = self.surface.anchor_of(hit);
        SurfacePoint {
            part,
            face,
            barycentric: hit.bary,
            position: world.to_array(),
            at: hit.p.to_array(),
        }
    }

    fn landmark(&mut self, name: &str) -> Found<Landmark> {
        match self.point(name) {
            Found::Known((hit, confidence, evidence)) => Found::Known(Landmark {
                point: self.surface_point(&hit),
                confidence,
                evidence,
            }),
            Found::Unknown(reason) => Found::Unknown(reason),
        }
    }

    fn section(&mut self, name: &str) -> Found<Section> {
        match self.cross(name) {
            Err(reason) => Found::missing(reason),
            Ok(cross) => Found::Known(Section {
                level: cross.level,
                width: cross.left.p.x - cross.right.p.x,
                left: self.surface_point(&cross.left),
                right: self.surface_point(&cross.right),
                support: cross.support,
                confidence: cross.confidence,
                evidence: vec![format!("horizontal section at t {}", cross.level)],
            }),
        }
    }

    fn trace(&mut self, name: &str) -> Result<(Vec<Hit>, Confidence, Vec<String>), String> {
        let base = self.scaled()?;
        let def = self
            .spec
            .curves
            .get(name)
            .cloned()
            .ok_or_else(|| format!("no curve {name} in the standard"))?;
        match def.kind {
            CurveKind::Opening(of) => {
                let opening = self.opening(&of)?;
                let center = opening.mean();
                let mut points = opening.points;
                points.sort_by(|a, b| {
                    let angle = |hit: &Hit| (hit.p.y - center.y).atan2(hit.p.x - center.x);
                    angle(a).total_cmp(&angle(b))
                });
                Ok((points, opening.confidence.min(base), opening.evidence))
            }
            CurveKind::Profile(levels) => {
                let profile = self.surface.slice(0, 0.0);
                let points = levels
                    .values()
                    .into_iter()
                    .filter_map(|level| first_max(&cut(&profile, 1, level), |hit| hit.p.z))
                    .collect();
                Ok((points, base, vec!["front-most midline point per level".into()]))
            }
            CurveKind::Support(def) => {
                let levels = Levels {
                    from: def.from,
                    to: def.to,
                    step: def.step,
                };
                let points = levels
                    .values()
                    .into_iter()
                    .filter_map(|level| self.support(level, def.side, def.degrees).ok().map(|(hit, _)| hit))
                    .collect();
                let evidence = format!("farthest point of each section toward {} degrees", def.degrees);
                Ok((points, base, vec![evidence]))
            }
            CurveKind::Contour(def) => {
                let (limit, confidence) = self.front(&def.front)?;
                let levels = Levels {
                    from: def.from,
                    to: def.to,
                    step: def.step,
                };
                let points = levels
                    .values()
                    .into_iter()
                    .filter_map(|level| {
                        let (left, right) = self.ends(level, limit)?;
                        Some(if matches!(def.side, Side::Left) { left } else { right })
                    })
                    .collect();
                Ok((
                    points,
                    confidence,
                    vec![format!("{:?} end of each section", def.side).to_lowercase()],
                ))
            }
        }
    }

    fn curve(&mut self, name: &str) -> Found<Curve> {
        match self.trace(name) {
            Err(reason) => Found::missing(reason),
            Ok((hits, confidence, evidence)) => Found::Known(Curve {
                points: hits.iter().map(|hit| self.surface_point(hit)).collect(),
                confidence,
                evidence,
            }),
        }
    }

    fn bow(&self, curves: &[String], at: Option<f64>) -> Result<(f64, Confidence), String> {
        let base = self.scaled()?;
        let mut sum: Option<Vec<(f64, f64)>> = None;
        for name in curves {
            let Some(CurveKind::Support(def)) = self.spec.curves.get(name).map(|def| def.kind.clone()) else {
                return Err(format!("{name} is not a support curve in the standard"));
            };
            let levels = Levels {
                from: def.from,
                to: def.to,
                step: def.step,
            };
            let values = at.map_or_else(|| levels.values(), |at| vec![def.from, at, def.to]);
            let samples = values
                .into_iter()
                .map(|level| {
                    self.support(level, def.side, def.degrees)
                        .map(|(_, value)| (level, value))
                })
                .collect::<Result<Vec<_>, _>>()?;
            sum = Some(sum.map_or_else(
                || samples.clone(),
                |sum| sum.iter().zip(&samples).map(|(a, b)| (a.0, a.1 + b.1)).collect(),
            ));
        }
        let sum = sum.ok_or("a bow needs curves")?;
        #[allow(clippy::cast_precision_loss)]
        let count = curves.len() as f64;
        let (first, last) = (sum[0], sum[sum.len() - 1]);
        let bows: Vec<(f64, f64)> = sum
            .iter()
            .map(|&(level, value)| {
                let chord = first.1 + (last.1 - first.1) * (level - first.0) / (last.0 - first.0);
                (level, (value - chord) / count)
            })
            .collect();
        Ok(if at.is_some() {
            (bows[1].1, base)
        } else {
            let peak = first_max(&bows, |b| b.1).expect("a curve has levels");
            (peak.0, base)
        })
    }

    fn value(&mut self, measure: &Measure) -> Result<(f64, Confidence, Vec<String>), String> {
        match measure {
            Measure::Opening { curves, measure } => {
                let mut total = 0.0;
                let mut confidence = Confidence::Given;
                for name in curves {
                    let (points, level, _) = self.trace(name)?;
                    confidence = confidence.min(level);
                    let (low, high) = points
                        .iter()
                        .fold((DVec3::INFINITY, DVec3::NEG_INFINITY), |(l, h), hit| {
                            (l.min(hit.p), h.max(hit.p))
                        });
                    let size = high - low;
                    total += match measure {
                        Shape::Width => size.x,
                        Shape::Aspect => size.y / size.x,
                        Shape::CornerDepth => {
                            let inner = first_max(&points, |hit| -hit.p.x.abs()).expect("openings have points");
                            let outer = first_max(&points, |hit| hit.p.x.abs()).expect("openings have points");
                            inner.p.z - outer.p.z
                        }
                    };
                }
                #[allow(clippy::cast_precision_loss)]
                Ok((total / curves.len() as f64, confidence, curves.clone()))
            }
            Measure::BelowEyes(of) => {
                let (hit, confidence) = self.known(of)?;
                Ok((1.0 - hit.p.y, confidence, vec![of.clone()]))
            }
            Measure::Depth { of, from } => {
                let (a, ca) = self.known(of)?;
                let (b, cb) = self.known(from)?;
                Ok((a.p.z - b.p.z, ca.min(cb), vec![of.clone(), from.clone()]))
            }
            Measure::Width(of) => {
                let cross = self.cross(of)?;
                Ok((cross.left.p.x - cross.right.p.x, cross.confidence, vec![of.clone()]))
            }
            Measure::Ratio { of, to } => {
                let (a, b) = (self.cross(of)?, self.cross(to)?);
                let ratio = (a.left.p.x - a.right.p.x) / (b.left.p.x - b.right.p.x);
                Ok((ratio, a.confidence.min(b.confidence), vec![of.clone(), to.clone()]))
            }
            Measure::Bow { curves, at } => {
                let (value, confidence) = self.bow(curves, Some(*at))?;
                Ok((value, confidence, curves.clone()))
            }
            Measure::Peak { curves } => {
                let (value, confidence) = self.bow(curves, None)?;
                Ok((value, confidence, curves.clone()))
            }
        }
    }

    fn known(&mut self, name: &str) -> Result<(Hit, Confidence), String> {
        match self.point(name) {
            Found::Known((hit, confidence, _)) => Ok((hit, confidence)),
            Found::Unknown(reason) => Err(format!("{name}: {}", reason.unknown)),
        }
    }

    fn metric(&mut self, name: &str) -> Found<Metric> {
        let def = &self.spec.metrics[name];
        let bands = &self.spec.bands;
        match self.value(&def.of.clone()) {
            Err(reason) => Found::missing(reason),
            Ok((value, confidence, evidence)) => Found::Known(Metric {
                value,
                unit: def.unit.clone(),
                confidence,
                evidence,
                band: bands.pooled.metrics.get(name).map(|&[p10, p50, p90]| Band {
                    p10,
                    p50,
                    p90,
                    n: bands.pooled.n,
                    common: bands.common.iter().any(|c| c == name),
                    position: if value < p10 {
                        Position::Below
                    } else if value > p90 {
                        Position::Above
                    } else {
                        Position::Within
                    },
                }),
            }),
        }
    }
}

struct Cross {
    level: f64,
    left: Hit,
    right: Hit,
    support: [f64; 2],
    confidence: Confidence,
}

fn first_max<T: Copy>(items: &[T], key: impl Fn(&T) -> f64) -> Option<T> {
    items
        .iter()
        .copied()
        .fold(None, |best: Option<(T, f64)>, item| {
            let value = key(&item);
            match best {
                Some((_, top)) if top >= value => best,
                _ => Some((item, value)),
            }
        })
        .map(|(item, _)| item)
}

fn chin(surface: &Surface, rules: &Chin, eyes: &[Opening; 2]) -> Result<(usize, Frame, Vec<String>), String> {
    let (left, right) = (eyes[0].center(), eyes[1].center());
    let midline = f64::midpoint(left.x, right.x);
    let line = f64::midpoint(left.y, right.y);
    let spacing = (eyes[0].mean().x - eyes[1].mean().x).abs();
    let depth = f64::midpoint(eyes[0].mean().z, eyes[1].mean().z);
    let vertex = surface
        .used()
        .filter(|&v| {
            let p = surface.world[v];
            (p.x - midline).abs() < rules.lateral * spacing
                && p.z > rules.behind.mul_add(-spacing, depth)
                && p.y > rules.reach.mul_add(-spacing, line)
        })
        .fold(None, |best: Option<usize>, v| match best {
            Some(b) if surface.world[b].y <= surface.world[v].y => best,
            _ => Some(v),
        })
        .ok_or_else(|| {
            format!(
                "no vertex within {} eye spacings of the midline, {} behind the eye openings and {} below them",
                rules.lateral, rules.behind, rules.reach
            )
        })?;
    let bottom = surface.world[vertex];
    let frame = Frame {
        origin: DVec3::new(midline, bottom.y, bottom.z),
        scale: line - bottom.y,
    };
    let evidence = vec![format!(
        "chin bottom: the lowest vertex within {} eye spacings of the midline, at most {} behind the eye openings",
        rules.lateral, rules.behind
    )];
    Ok((vertex, frame, evidence))
}
