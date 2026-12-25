//! Named curves the fitted surface should pass through.
use glam::{DMat3, DVec3};
use serde::{Deserialize, Serialize};
use std::{
    collections::{BTreeMap, BTreeSet},
    ops::Range,
};

use super::{Cage, EVEN_PULL_M, double, float, outer, regularize::Fans};
use crate::project::Projector;
use crate::subd::{
    Row, Surface, apply, blend,
    curve::{ArcTable, Curve, Path, project_segment},
};
use crate::topology::edge_key;

/// How far a surface may stay from a curve where nobody says.
pub const TOLERANCE_M: f64 = 1.5e-4;
const NORMAL_TOLERANCE_DEG: f64 = 5.;
/// Sine of the smallest angle between a normal and its curve that still says which way the surface turns.
const ALONG: f64 = 1e-6;
/// Places to try as the start of a loop of cage points on a closed curve.
const STARTS: usize = 256;
/// Square of the distance, in multiples of its area, from which a part of the surface counts like a point.
const FAR: f64 = 16.;
/// Least height over a triangle, in multiples of its outline, that keeps the integral over it finite.
const FLAT: f64 = 1e-4;
/// A place along the facing direction holds up to the first multiple of the closest distance. Past the second, as in a
/// sheet with its border far away, the closest place takes over. In between they blend, so that neither one jumps.
const DETOUR: [f64; 2] = [3., 6.];
/// Least agreement on the facing direction where the closest place is one of two about as near.
const AGREED: f64 = 0.2;
/// Part of a face within which a place counts as on its edge.
const EDGE: f64 = 1e-3;

#[derive(Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spec {
    curve: Curve,
    #[serde(default)]
    pub(super) vertices: Option<Vec<usize>>,
    #[serde(default)]
    paired: bool,
    #[serde(default)]
    normals: BTreeMap<String, [f64; 3]>,
    tolerance_m: Option<f64>,
    normal_tolerance_deg: Option<f64>,
}

pub(super) struct Line<'a> {
    pub(super) name: &'a str,
    spec: &'a Spec,
    path: Path<'a>,
    arc: ArcTable,
    /// Dense points on the curve, one for each entry of `arc.t`.
    points: Vec<DVec3>,
    /// Closed, or ending where it starts.
    looped: bool,
    /// Given normals with their distance along the curve, counted in controls.
    normals: Vec<(f64, DVec3)>,
    pub(super) tolerance: f64,
    normal_tolerance: f64,
}

/// A place on the surface that a curve holds.
pub(super) struct Site {
    pub(super) line: usize,
    pub(super) row: Row,
    /// Chords that lie in the tangent plane here to second order. Their weights make the squares of the components along
    /// a normal add up to the squared sine of the tilt, at the lengths they had where the curve was bound. Current
    /// lengths would reward the solve for shrinking them.
    pub(super) tangents: Vec<(Row, f64)>,
    /// On the border of the cage, which is as near to the curve as the surface gets.
    pub(super) border: bool,
    /// False where two parts of the surface are about as near.
    pub(super) steady: bool,
    /// The curve parameter this site follows, or starts from.
    pub(super) t: f64,
    hold: Hold,
    /// Curve length this site stands for, in cage edges.
    pub(super) weight: f64,
}

/// How a site keeps to its curve.
#[derive(Clone, Copy, PartialEq)]
enum Hold {
    /// The surface may slide under the curve.
    Under,
    /// On a chain of cage points, which may slide along the curve but not leave it.
    Along,
    /// A point of a chain with a fixed place on the curve.
    Fixed,
}

/// Points of a cage chain, each with its distance along the curve as a fraction of its length. On a loop these may
/// leave 0..1 and wrap around.
pub(super) struct Chain {
    pub(super) controls: Vec<usize>,
    stations: Vec<f64>,
}

/// What a curve wants at a site.
pub(super) struct Aim {
    pub(super) point: DVec3,
    /// Weight of each direction of the distance to `point`.
    pub(super) metric: DMat3,
    pub(super) normal: Option<DVec3>,
    pub(super) t: f64,
}

/// A place on a curve, with the normal wanted there.
pub(super) struct Mark {
    pub(super) point: DVec3,
    pub(super) normal: Option<DVec3>,
    pub(super) t: f64,
}

impl<'a> Line<'a> {
    pub(super) fn new(name: &'a str, spec: &'a Spec, shared_m: Option<f64>) -> Result<Self, String> {
        let fail = |e: String| format!("curve {name}: {e}");
        let tolerance = spec.tolerance_m.or(shared_m).unwrap_or(TOLERANCE_M);
        let degrees = spec.normal_tolerance_deg.unwrap_or(NORMAL_TOLERANCE_DEG);
        if !(tolerance > 0. && degrees > 0.) {
            return Err(fail("tolerance_m and normal_tolerance_deg must be positive".into()));
        }
        let path = spec.curve.path().map_err(fail)?;
        let arc = path.arc(tolerance * 0.1).map_err(fail)?;
        let points: Vec<_> = arc.t.iter().map(|&t| path.point(t)).collect();
        let count = spec.curve.order.len();
        let fits = |v: &Vec<usize>| v.len() == count || spec.curve.closed && v.len() == count + 1;
        if spec.paired && !spec.vertices.as_ref().is_some_and(fits) {
            return Err(fail(format!(
                "paired needs vertices, one for each of its {count} points"
            )));
        }
        let mut line = Self {
            name,
            spec,
            path,
            arc,
            looped: spec.curve.closed || points.first() == points.last(),
            points,
            normals: Vec::new(),
            tolerance,
            normal_tolerance: degrees.to_radians(),
        };
        line.normals = line.place(&spec.normals).map_err(fail)?;
        Ok(line)
    }

    pub(super) fn chain(&self, cage: &Cage) -> Result<Option<Chain>, String> {
        let Some(vertices) = &self.spec.vertices else {
            return Ok(None);
        };
        let fail = |e: &str| Err(format!("curve {}: {e}", self.name));
        if vertices.len() < 2 {
            return fail("vertices needs at least two cage points");
        }
        let mut chain = cage.controls(vertices)?;
        let edges = cage.edges();
        if let Some(e) = chain.windows(2).find(|e| !edges.contains(&edge_key(e[0], e[1]))) {
            return Err(format!(
                "curve {}: vertices must follow cage edges, and none joins points {} and {}",
                self.name, cage.point_ids[e[0]], cage.point_ids[e[1]]
            ));
        }
        let [first, last] = [chain[0], chain[chain.len() - 1]];
        // A loop may come with its first point repeated or not, as from topology.trace_loop.
        if self.looped && chain.len() > 2 && edges.contains(&edge_key(first, last)) {
            chain.push(first);
        }
        if self.looped != (chain[0] == chain[chain.len() - 1]) {
            return fail(if self.looped {
                "it is closed, but its vertices are not a closed chain of cage edges; add the missing points, or give an open curve"
            } else {
                "its vertices close into a loop, but it is open; close the curve, or give the points of one stretch"
            });
        }
        if !self.normals.is_empty() && chain.windows(2).any(|e| cage.creased(e[0], e[1])) {
            return Err(format!(
                "curve {}: its vertices follow a crease, where the surface has two normals; remove the normals or the crease",
                self.name
            ));
        }
        let stations = if self.spec.paired {
            let spans = self.path.spans() as f64;
            (0..chain.len())
                .map(|k| self.arc.distance(k as f64 / spans) / self.arc.length())
                .collect()
        } else {
            self.spread(&chain, &cage.positions)
        };
        Ok(Some(Chain {
            controls: chain,
            stations,
        }))
    }

    /// Order the given normals along the curve. On a closed one the first and last repeat, to blend across the seam.
    fn place(&self, given: &BTreeMap<String, [f64; 3]>) -> Result<Vec<(f64, DVec3)>, String> {
        let curve = &self.spec.curve;
        if let Some(extra) = given.keys().find(|k| !curve.controls.contains_key(*k)) {
            return Err(format!(
                "normal at unknown control {extra}, available: {:?}",
                curve.order
            ));
        }
        let spans = self.path.spans() as f64;
        let mut out = Vec::new();
        for (i, control) in curve.order.iter().enumerate() {
            if let Some(&n) = given.get(control) {
                let n = across(DVec3::from(n), self.tangent(i as f64 / spans))
                    .ok_or_else(|| format!("the normal at control {control} is zero or runs along the curve"))?;
                out.push((i as f64, n));
            }
        }
        if let (true, &[first, .., last]) = (curve.closed, &out[..]) {
            out.insert(0, (last.0 - spans, last.1));
            out.push((first.0 + spans, first.1));
        }
        Ok(out)
    }

    /// Direction of the curve, taken over a short piece around `t`: one side alone would favor it at a corner.
    fn tangent(&self, t: f64) -> DVec3 {
        let s = self.arc.distance(t) / self.arc.length();
        let step = self.tolerance / self.arc.length();
        let at = |f: f64| {
            self.path
                .point(self.at_fraction(if self.looped { f } else { f.clamp(0., 1.) }))
        };
        (at(s + step) - at(s - step)).normalize_or_zero()
    }

    /// Lay a chain out over the whole curve with the spacing it has at `x`, in the direction, and for two loops from
    /// the place, where it is closest.
    fn spread(&self, chain: &[usize], x: &[DVec3]) -> Vec<f64> {
        let points: Vec<_> = chain.iter().map(|&i| x[i]).collect();
        let mut along = vec![0.];
        for pair in points.windows(2) {
            along.push(along[along.len() - 1] + pair[0].distance(pair[1]));
        }
        let length = along[along.len() - 1].max(f64::MIN_POSITIVE);
        let turns = if self.looped { STARTS } else { 1 };
        (0..2 * turns)
            .map(|c| {
                let shift = (c / 2) as f64 / turns as f64;
                let stations: Vec<_> = along
                    .iter()
                    .map(|s| shift + if c % 2 == 0 { s / length } else { 1. - s / length })
                    .collect();
                let miss: f64 = points
                    .iter()
                    .zip(&stations)
                    .map(|(p, &f)| p.distance_squared(self.path.point(self.at_fraction(f))))
                    .sum();
                (miss, stations)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .expect("at least two layouts")
            .1
    }

    /// Parameter at a fraction of the length, wrapping around.
    fn at_fraction(&self, f: f64) -> f64 {
        let f = if (0. ..=1.).contains(&f) { f } else { f.rem_euclid(1.) };
        self.arc
            .parameter(f * self.arc.length())
            .expect("a fraction of the length")
    }

    /// Blend between the controls that have a normal. The outermost ones hold for half a control further.
    fn normal(&self, t: f64) -> Option<DVec3> {
        let s = t * self.path.spans() as f64;
        let next = self.normals.partition_point(|k| k.0 <= s);
        let n = match (next.checked_sub(1).map(|i| self.normals[i]), self.normals.get(next)) {
            (Some(a), Some(b)) => a.1.lerp(b.1, (s - a.0) / (b.0 - a.0)),
            (Some(k), None) if s - k.0 <= 0.5 => k.1,
            (None, Some(k)) if k.0 - s <= 0.5 => k.1,
            _ => return None,
        };
        across(n, self.tangent(t))
    }

    /// What the solve pulls a site to with the cage at `x`. `last` is the parameter it was pulled to before, and
    /// `slack` the weight of directions in which the surface may slide.
    pub(super) fn aim(&self, site: &Site, x: &[DVec3], last: Option<f64>, slack: f64) -> Aim {
        let t = match (site.hold, last) {
            (Hold::Along, Some(t)) => {
                let ahead = (apply(&site.row, x) - self.path.point(t)).dot(self.tangent(t));
                let f = (self.arc.distance(t) + ahead) / self.arc.length();
                self.at_fraction(if self.looped { f } else { f.clamp(0., 1.) })
            }
            (_, last) => last.unwrap_or(site.t),
        };
        let normal = self.normal(t);
        let across = |v: DVec3| DMat3::IDENTITY * slack + outer(v) * (1. - slack);
        let metric = match site.hold {
            Hold::Under => across(normal.unwrap_or_else(|| site.normal(x))),
            Hold::Along => DMat3::IDENTITY - outer(self.tangent(t)) * (1. - slack),
            Hold::Fixed => DMat3::IDENTITY,
        };
        Aim {
            point: self.path.point(t),
            metric,
            normal,
            t,
        }
    }

    /// Whether the curve lies on this chain of cage points, not anywhere on the surface.
    pub(super) const fn chained(&self) -> bool {
        self.spec.vertices.is_some()
    }

    /// The point of the curve that a report compares `p` with, and the wanted normal and parameter there. A chain
    /// counts as on its curve wherever it lies on it.
    pub(super) fn compare(&self, site: &Site, p: DVec3) -> Mark {
        let (point, t) = if site.hold == Hold::Under {
            (self.path.point(site.t), site.t)
        } else {
            self.closest(p)
        };
        Mark {
            point,
            normal: self.normal(t),
            t,
        }
    }

    pub(super) fn closest(&self, p: DVec3) -> (DVec3, f64) {
        let mut best = (f64::INFINITY, DVec3::ZERO, 0.);
        for (pair, t) in self.points.windows(2).zip(self.arc.t.windows(2)) {
            let edge = pair[1] - pair[0];
            let along = project_segment(p - pair[0], edge);
            let q = pair[0] + along;
            let d = q.distance_squared(p);
            if d < best.0 {
                let f = along.length() / edge.length().max(f64::MIN_POSITIVE);
                best = (d, q, (t[1] - t[0]).mul_add(f, t[0]));
            }
        }
        (best.1, best.2)
    }

    /// The control nearest to a parameter.
    pub(super) fn control(&self, t: f64) -> &str {
        let order = &self.spec.curve.order;
        let away = |i: usize| (i as f64 / self.path.spans() as f64 - t).abs();
        let nearest = (0..=self.path.spans()).min_by(|&a, &b| away(a).total_cmp(&away(b)));
        &order[nearest.expect("a curve has spans") % order.len()]
    }

    /// Sites for a chain of cage edges, at its `samples` on the refined surface.
    pub(super) fn along(
        &self,
        line: usize,
        chain: &Chain,
        samples: &[usize],
        surface: &Surface,
        x: &[DVec3],
    ) -> Vec<Site> {
        let last = samples.len() - 1;
        let stride = last / (chain.stations.len() - 1);
        let mut tangents = BTreeMap::<usize, Vec<Row>>::new();
        if !self.normals.is_empty() {
            let on: BTreeSet<_> = samples.iter().collect();
            for face in &surface.faces {
                for (k, i) in face.iter().enumerate().filter(|(_, i)| on.contains(i)) {
                    let [a, b] = [face[(k + 1) % 4], face[(k + 3) % 4]].map(|j| &surface.rows[j]);
                    tangents.entry(*i).or_default().push(blend([(1., b), (-1., a)]));
                }
            }
        }
        samples
            .iter()
            .enumerate()
            .map(|(k, sample)| {
                let from = (k / stride).min(chain.stations.len() - 2);
                let [a, b] = [chain.stations[from], chain.stations[from + 1]];
                let f = (k - from * stride) as f64 / stride as f64;
                Site {
                    line,
                    row: surface.rows[*sample].clone(),
                    tangents: weigh(tangents.get(sample).cloned().unwrap_or_default(), x),
                    border: false,
                    steady: true,
                    t: self.at_fraction((b - a).mul_add(f, a)),
                    hold: if self.spec.paired || !self.looped && (k == 0 || k == last) {
                        Hold::Fixed
                    } else {
                        Hold::Along
                    },
                    weight: if k == 0 || k == last { 0.5 } else { 1. } / stride as f64,
                }
            })
            .collect()
    }

    /// Sites under evenly spaced points of the curve, each at its place on a surface.
    pub(super) fn under(&self, line: usize, edge_m: f64, level: u32, view: &View) -> Result<Vec<Site>, String> {
        let length = self.arc.length();
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (length / edge_m * f64::from(1_u32 << level)).ceil().max(2.) as usize;
        let open = !self.spec.curve.closed;
        (0..steps + usize::from(open))
            .map(|k| {
                let t = self.arc.parameter((length * k as f64 / steps as f64).min(length))?;
                let place = view.place(self.path.point(t));
                Ok(Site {
                    line,
                    row: place.row,
                    tangents: place.tangents,
                    border: place.border,
                    steady: place.steady,
                    t,
                    hold: Hold::Under,
                    weight: length / edge_m / steps as f64 * if open && (k == 0 || k == steps) { 0.5 } else { 1. },
                })
            })
            .collect()
    }

    /// How strongly this curve pulls. A smaller tolerance pulls harder.
    pub(super) fn pull(&self) -> f64 {
        (EVEN_PULL_M / self.tolerance).powi(2)
    }

    pub(super) fn tilt_pull(&self) -> f64 {
        (EVEN_PULL_M / self.normal_tolerance).powi(2)
    }

    pub(super) const fn normal_tolerance_deg(&self) -> f64 {
        self.normal_tolerance.to_degrees()
    }
}

/// Which way a surface faces, around it as well as on it.
pub(super) struct Facing {
    triangles: Vec<[DVec3; 3]>,
    faces: Vec<Patch>,
}

/// The part of the surface over one cage face. Its triangles follow one another.
#[derive(Default)]
struct Patch {
    triangles: Range<usize>,
    center: DVec3,
    /// Area times normal.
    area: DVec3,
}

impl Facing {
    /// `positions` are those of the surface.
    pub(super) fn new(surface: &Surface, positions: &[DVec3]) -> Self {
        let mut triangles = Vec::with_capacity(surface.faces.len() * 2);
        let mut faces: Vec<Patch> = Vec::new();
        for (f, &parent) in surface.faces.iter().zip(&surface.parents) {
            let [a, b, c, d] = [0, 1, 2, 3].map(|k| positions[f[k]]);
            if faces.len() == parent {
                let start = triangles.len();
                faces.push(Patch {
                    triangles: start..start,
                    ..Patch::default()
                });
            }
            triangles.extend([[a, b, c], [a, c, d]]);
            faces[parent].triangles.end = triangles.len();
        }
        for face in &mut faces {
            let own = &triangles[face.triangles.clone()];
            face.center = own.iter().flatten().sum::<DVec3>() / (3 * own.len()) as f64;
            face.area = own.iter().map(area).sum();
        }
        Self { triangles, faces }
    }

    /// Direction in which the surface around `p` faces, and how far its parts agree on it, from 0 to 1.
    ///
    /// Every part counts by the inverse fourth power of its distance. So near a sheet this is its normal, however close
    /// the other side of a thin part is. Between the two sides of a ridge they share it, and it leads to the ridge,
    /// where the closest point would jump from one side to the other.
    pub(super) fn at(&self, p: DVec3) -> (DVec3, f64) {
        let mut sum = DVec3::ZERO;
        let mut total = 0.;
        let mut add = |area: DVec3, weight: f64| {
            sum += area.normalize_or_zero() * weight;
            total += weight;
        };
        let far = |center: DVec3, area: DVec3| center.distance_squared(p) > FAR * area.length();
        for face in &self.faces {
            if far(face.center, face.area) {
                add(face.area, face.area.length() / face.center.distance_squared(p).powi(2));
                continue;
            }
            for t in &self.triangles[face.triangles.clone()] {
                let (center, area) = (t.iter().sum::<DVec3>() / 3., area(t));
                if far(center, area) {
                    add(area, area.length() / center.distance_squared(p).powi(2));
                } else if area != DVec3::ZERO {
                    add(area, nearness(t, area.normalize(), p));
                }
            }
        }
        (
            sum.normalize_or_zero(),
            if total > 0. { sum.length() / total } else { 0. },
        )
    }
}

fn area([a, b, c]: &[DVec3; 3]) -> DVec3 {
    (b - a).cross(c - a) / 2.
}

/// Integral of the inverse fourth power of the distance to `p` over a triangle with unit normal `n`. In polar
/// coordinates around the foot of `p` it reduces to one term per edge.
fn nearness(t: &[DVec3; 3], n: DVec3, p: DVec3) -> f64 {
    let outline = t[0].distance(t[1]) + t[1].distance(t[2]) + t[2].distance(t[0]);
    let height = (p - t[0]).dot(n).abs().max(outline * FLAT);
    let sum: f64 = (0..3)
        .map(|k| {
            let (a, b) = (t[k] - p, t[(k + 1) % 3] - p);
            let along = (b - a).normalize_or_zero();
            let side = a.dot(along.cross(n));
            let reach = side.hypot(height);
            side / reach * ((b.dot(along) / reach).atan() - (a.dot(along) / reach).atan())
        })
        .sum();
    (sum / (2. * height * height)).max(0.)
}

struct Place {
    row: Row,
    tangents: Vec<(Row, f64)>,
    border: bool,
    steady: bool,
}

/// A surface at given controls, to look up the place of a curve on it.
pub(super) struct View<'a> {
    surface: &'a Surface,
    x: &'a [DVec3],
    projector: Projector,
    fans: Fans,
    facing: Facing,
}

impl<'a> View<'a> {
    pub(super) fn new(surface: &'a Surface, x: &'a [DVec3]) -> Result<Self, String> {
        let positions = surface.positions(x);
        let points: Vec<_> = positions.iter().map(|&p| float(p)).collect();
        Ok(Self {
            surface,
            x,
            projector: Projector::from_triangles(&points, surface.triangles()?, None)?,
            fans: Fans::new(&surface.faces, surface.rows.len()),
            facing: Facing::new(surface, &positions),
        })
    }

    /// The place that belongs to `p`. Past a border it is the closest one.
    fn place(&self, p: DVec3) -> Place {
        let (facing, agreed) = self.facing.at(p);
        let closest = self.projector.closest(float(p));
        let (mut hit, mut steady) = (closest.anchor, true);
        if let Some(ridge) = self.projector.along(float(p), facing.as_vec3()) {
            let [near, there] = [closest.point, ridge.point].map(double);
            let detour = there.distance(p) / near.distance(p).max(f64::MIN_POSITIVE);
            let back = ((detour - DETOUR[0]) / (DETOUR[1] - DETOUR[0])).clamp(0., 1.);
            hit = if back == 0. {
                ridge.anchor
            } else {
                self.projector.closest(float(there.lerp(near, back))).anchor
            };
            steady = back == 0. || agreed > AGREED;
        }
        let [_, q, r] = hit.barycentric.map(f64::from);
        let (u, v) = if hit.face.is_multiple_of(2) {
            (q + r, r)
        } else {
            (q, q + r)
        };
        let face = &self.surface.faces[hit.face as usize / 2];
        let weights = [(1. - u) * (1. - v), u * (1. - v), u * v, (1. - u) * v];
        let rows = &self.surface.rows;
        // Central differences at the corners, blended. The slope of one quad would jump at its edges and favor a side.
        let along = |neighbors: [(usize, f64); 4]| {
            let mut parts = Vec::new();
            for ((&i, w), (j, sign)) in face.iter().zip(weights).zip(neighbors) {
                let j = face[j];
                match self.fans.opposite(i, j) {
                    Some(k) => parts.extend([(w * sign, &rows[j]), (-w * sign, &rows[k])]),
                    None => parts.extend([(2. * w * sign, &rows[j]), (-2. * w * sign, &rows[i])]),
                }
            }
            blend(parts)
        };
        let border = (0..4).any(|k| {
            weights[(k + 2) % 4] + weights[(k + 3) % 4] < EDGE && self.fans.border(face[k], face[(k + 1) % 4])
        });
        Place {
            row: blend(weights.into_iter().zip(face.iter().map(|&i| &rows[i]))),
            tangents: weigh(
                vec![
                    along([(1, 1.), (0, -1.), (3, -1.), (2, 1.)]),
                    along([(3, 1.), (2, 1.), (1, -1.), (0, -1.)]),
                ],
                self.x,
            ),
            border,
            steady,
        }
    }
}

impl Site {
    /// Unit normal of the surface where two tangents describe it.
    pub(super) fn normal(&self, x: &[DVec3]) -> DVec3 {
        let [(u, _), (v, _)] = &self.tangents[..] else {
            return DVec3::ZERO;
        };
        apply(u, x).cross(apply(v, x)).normalize_or_zero()
    }

    /// Angle in degrees between the surface normal here and `n`, whichever side `n` points to.
    pub(super) fn tilt(&self, x: &[DVec3], n: DVec3) -> f64 {
        self.tangents
            .iter()
            .map(|(row, w)| w * apply(row, x).dot(n).powi(2))
            .sum::<f64>()
            .sqrt()
            .min(1.)
            .asin()
            .to_degrees()
    }
}

fn weigh(chords: Vec<Row>, x: &[DVec3]) -> Vec<(Row, f64)> {
    let share = 2. / chords.len() as f64;
    chords
        .into_iter()
        .map(|row| {
            let length = apply(&row, x).length_squared();
            (row, if length > 0. { share / length } else { 0. })
        })
        .collect()
}

/// The part of a normal that is perpendicular to the curve. The curve itself already sets the rest.
fn across(n: DVec3, tangent: DVec3) -> Option<DVec3> {
    let n = n.try_normalize()?;
    let Some(tangent) = tangent.try_normalize() else {
        return Some(n);
    };
    let side = n - tangent * n.dot(tangent);
    (side.length() > ALONG).then(|| side.normalize())
}
