//! Anatomy read from an annotated character (landmarks, curves, sections, volumes and metrics), and body
//! structure and soft tissue: skeleton and muscles under a skin, soft-body equilibrium, muscle shaping, covers and
//! proportions.
pub mod cover;
mod frame;
pub mod muscle;
pub mod objects;
mod openings;
pub mod proportion;
pub mod structure;
mod surface;

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Column, PartTree, SemanticPath};
use serde::{Deserialize, Serialize};

use openings::Opening;
use surface::{Hit, Surface, cut};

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
    pub facing: Facing,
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
    pub eyes: [String; 2],
    pub mouth: String,
    pub closing_expressions: Vec<String>,
    pub opening_expressions: Vec<String>,
    pub width_fraction: [f64; 2],
    pub aspect: [f64; 2],
    pub min_vertices: usize,
    pub mirror: f64,
    pub level: f64,
    pub apart: f64,
    pub closure: f64,
    pub opens: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Facing {
    pub nose: String,
    pub min_wrap: f64,
    pub min_projection: f64,
    pub min_down_slope: f64,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Chin {
    pub ahead: f64,
    pub min_drop: f64,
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
    Section { of: String, end: Side },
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
    fn values(self) -> Result<Vec<f64>, String> {
        let span = self.to - self.from;
        if !span.is_finite() || span <= 0.0 || !self.step.is_finite() || self.step <= 0.0 {
            return Err("sampling needs increasing finite levels and a positive step".into());
        }
        let steps = (span / self.step).round().max(1.0);
        if steps > 10_000.0 {
            return Err("too many curve levels; increase the sampling step".into());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok((0..=steps as u32)
            .map(|i| span.mul_add(f64::from(i) / steps, self.from))
            .collect())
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
    pub pooled: Distribution,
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
    pub turn: bool,
    #[serde(default)]
    pub pitch: f64,
    #[serde(default)]
    pub chin: Option<String>,
    #[serde(default)]
    pub eyes: Option<Eyes>,
    #[serde(default)]
    pub mouth: Option<Outline>,
    #[serde(default)]
    pub blink: Option<String>,
    #[serde(default)]
    pub open: Option<String>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Eyes {
    #[serde(rename = "L")]
    pub left: Outline,
    #[serde(rename = "R")]
    pub right: Outline,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
#[serde(untagged)]
pub enum Outline {
    Prefix(String),
    Ordered(Vec<String>),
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
    pub axes: [[f64; 3]; 3],
    pub eye_confidence: Confidence,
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
    pub closed: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub silhouette_view: Option<[f64; 3]>,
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
            return Err(Error(tree.missing_part(path.as_str())));
        }
        return Ok(parts.to_vec());
    }
    let found: Vec<SemanticPath> = tree
        .parts
        .keys()
        // Annotation numbers additional parts of the same role. They can be
        // overlays with their own boundaries, so prefer the primary surface.
        .filter(|path| {
            spec.parts
                .iter()
                .any(|prefix| *path == prefix || (!tree.parts.contains_key(prefix) && path.is_within(prefix)))
        })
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
    extract_parts(
        &tree.parts,
        &tree.mapping.expressions,
        positions,
        standard,
        target,
        parts,
        hints,
    )
}
pub fn extract_parts(
    meshes: &BTreeMap<SemanticPath, kata_model::Mesh>,
    expressions: &BTreeMap<String, Vec<kata_model::MorphBind>>,
    positions: &Positions,
    standard: &Standard,
    target: &str,
    parts: &[SemanticPath],
    hints: &Hints,
) -> Result<Report, Error> {
    let spec = self::target(standard, target)?;
    let [left, right] = &spec.openings.eyes;
    if left == right || spec.openings.eyes.contains(&spec.openings.mouth) {
        return Err(Error("the eye and mouth opening names must be distinct".into()));
    }
    let surface = Surface::new(meshes, expressions, positions, parts, &spec.openings, hints)?;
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
        .map(|name| (name.clone(), reader.metric(name, &curves)))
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
    chin: Option<Point>,
    mouth: Option<Result<Opening, String>>,
    points: BTreeMap<String, Found<Point>>,
    resolving: BTreeSet<String>,
}

impl<'a> Reader<'a> {
    fn new(mut surface: Surface, spec: &'a Target, hints: &'a Hints) -> Self {
        let (scale, eyes, chin) = match frame::fit(&mut surface, spec, hints) {
            Err(reason) => (Found::missing(reason), None, None),
            Ok((scale, eyes, chin)) => (Found::Known(scale), Some(eyes), Some(chin)),
        };
        Self {
            surface,
            spec,
            hints,
            scale,
            eyes,
            chin,
            mouth: None,
            points: BTreeMap::new(),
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
        let rules = &self.spec.openings;
        if let Some(i) = rules.eyes.iter().position(|n| n == name) {
            Ok(eyes[i].clone())
        } else if name == rules.mouth {
            self.mouth
                .get_or_insert_with(|| openings::mouth(&self.surface, rules, self.hints))
                .clone()
        } else {
            Err(format!(
                "no opening {name}; openings: {}, {}",
                rules.eyes.join(", "),
                rules.mouth
            ))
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
        let base = Confidence::Geometric;
        match find {
            Find::Chin => Found::Known(self.chin.clone().expect("a scale has a chin")),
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
                frontmost(&profile, [*low, *high]).map_or_else(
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
                    let hit = if matches!(end, Side::Right) {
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
            Found::Known((hit, confidence, _)) => Ok((hit.p.z - front.depth, confidence.min(Confidence::Geometric))),
            Found::Unknown(reason) => Err(format!("{} sets the front: {}", front.behind, reason.unknown)),
        }
    }

    fn ends(&self, level: f64, limit: f64) -> Result<(Hit, Hit), String> {
        let segments = self.surface.slice(1, level);
        let cuts = cut(&segments, 2, limit);
        if !cuts.iter().any(|hit| hit.p.x > 0.0) || !cuts.iter().any(|hit| hit.p.x < 0.0) {
            return Err(format!(
                "at t {level} the parts end in front of the depth limit on one or both sides; include the full face or adjust the section depth"
            ));
        }
        let mut hits: Vec<Hit> = segments
            .iter()
            .flatten()
            .filter(|hit| hit.p.z > limit)
            .copied()
            .collect();
        hits.extend(cuts);
        Ok((
            first_max(&hits, |hit| hit.p.x).expect("left cut"),
            first_max(&hits, |hit| -hit.p.x).expect("right cut"),
        ))
    }

    fn cross(&mut self, name: &str) -> Result<Cross, String> {
        let def = self
            .spec
            .sections
            .get(name)
            .cloned()
            .ok_or_else(|| format!("no section {name} in the standard"))?;
        let (limit, confidence) = self.front(&def.front)?;
        let (left, right) = self
            .ends(def.level, limit)
            .map_err(|why| format!("section {name}: {why}"))?;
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
        self.scaled()?;
        let base = Confidence::Geometric;
        let def = self
            .spec
            .curves
            .get(name)
            .cloned()
            .ok_or_else(|| format!("no curve {name} in the standard"))?;
        match def.kind {
            CurveKind::Opening(of) => {
                let opening = self.opening(&of)?;
                Ok((opening.points, opening.confidence, opening.evidence))
            }
            CurveKind::Profile(levels) => {
                let profile = self.surface.slice(0, 0.0);
                let mut points = levels
                    .values()?
                    .into_iter()
                    .map(|level| {
                        first_max(&cut(&profile, 1, level), |hit| hit.p.z)
                            .ok_or_else(|| format!("missing midline at t {level}; include the complete face"))
                    })
                    .collect::<Result<Vec<_>, _>>()?;
                // Preserve the actual extremum and its surface anchor even
                // when the uniform sampling grid straddles the nose tip.
                for def in self.spec.landmarks.values() {
                    if let Find::Front(window) = def.find
                        && let Some(hit) = frontmost(&profile, window)
                        && (levels.from..=levels.to).contains(&hit.p.y)
                    {
                        points.push(hit);
                    }
                }
                points.sort_by(|a, b| a.p.y.total_cmp(&b.p.y));
                points.dedup_by(|a, b| a.p == b.p);
                Ok((
                    points,
                    base,
                    vec!["front-most midline per level including window extrema".into()],
                ))
            }
            CurveKind::Support(def) => {
                let levels = Levels {
                    from: def.from,
                    to: def.to,
                    step: def.step,
                };
                let points = levels
                    .values()?
                    .into_iter()
                    .map(|level| self.support(level, def.side, def.degrees).map(|(hit, _)| hit))
                    .collect::<Result<Vec<_>, _>>()?;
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
                    .values()?
                    .into_iter()
                    .map(|level| {
                        let (left, right) = self.ends(level, limit)?;
                        Ok(if matches!(def.side, Side::Left) { left } else { right })
                    })
                    .collect::<Result<Vec<_>, String>>()?;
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
                closed: matches!(self.spec.curves[name].kind, CurveKind::Opening(_)),
                silhouette_view: match &self.spec.curves[name].kind {
                    CurveKind::Support(def) => {
                        let (sin, cos) = def.degrees.to_radians().sin_cos();
                        Some([-def.side.sign() * cos, 0.0, sin])
                    }
                    CurveKind::Contour(_) => Some([0.0, 0.0, 1.0]),
                    _ => None,
                },
                points: hits.iter().map(|hit| self.surface_point(hit)).collect(),
                confidence,
                evidence,
            }),
        }
    }

    fn bow(&self, curves: &[String], at: Option<f64>) -> Result<(f64, Confidence), String> {
        self.scaled()?;
        let base = Confidence::Geometric;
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
            let grid = levels.values()?;
            let values = if let Some(at) = at {
                if !(def.from..=def.to).contains(&at) {
                    return Err(format!("t {at} is outside curve {name}"));
                }
                vec![def.from, at, def.to]
            } else {
                grid
            };
            let samples = values
                .into_iter()
                .map(|level| {
                    self.support(level, def.side, def.degrees)
                        .map(|(_, value)| (level, value))
                })
                .collect::<Result<Vec<_>, _>>()?;
            if let Some(sum) = &mut sum {
                if sum.iter().map(|v| v.0).ne(samples.iter().map(|v| v.0)) {
                    return Err("bow curves need matching levels".into());
                }
                for (a, b) in sum.iter_mut().zip(samples) {
                    a.1 += b.1;
                }
            } else {
                sum = Some(samples);
            }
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
                if curves.is_empty() {
                    return Err("an opening metric needs at least one opening curve".into());
                }
                let mut total = 0.0;
                let mut confidence = self.scaled()?;
                for name in curves {
                    if !self
                        .spec
                        .curves
                        .get(name)
                        .is_some_and(|c| matches!(c.kind, CurveKind::Opening(_)))
                    {
                        return Err(format!("{name} is not an opening curve"));
                    }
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

    fn metric(&mut self, name: &str, traced: &BTreeMap<String, Found<Curve>>) -> Found<Metric> {
        let def = &self.spec.metrics[name];
        let bands = &self.spec.bands;
        // A chord can still be computed from three points on a broken cheek.
        // Require its whole sampled curve before reporting either bow or peak.
        if let Measure::Bow { curves, .. } | Measure::Peak { curves } = &def.of {
            for curve in curves {
                if let Some(Found::Unknown(why)) = traced.get(curve) {
                    return Found::missing(format!("{curve}: {}", why.unknown));
                }
            }
        }
        match self.value(&def.of.clone()) {
            Err(reason) => Found::missing(reason),
            Ok((value, _, _)) if !value.is_finite() => {
                Found::missing(format!("{name} is not finite; check the metric inputs"))
            }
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

fn frontmost(profile: &[[Hit; 2]], [low, high]: [f64; 2]) -> Option<Hit> {
    let mut hits: Vec<Hit> = profile
        .iter()
        .flatten()
        .filter(|hit| (low..=high).contains(&hit.p.y))
        .copied()
        .collect();
    hits.extend(cut(profile, 1, low));
    hits.extend(cut(profile, 1, high));
    first_max(&hits, |hit| hit.p.z)
}
