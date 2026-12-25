//! The surface a line is laid on.
use std::{
    collections::{BTreeMap, HashMap},
    f64::consts::TAU,
};

use glam::{DVec3, Vec3};
use kata_model::Mesh;

use super::line::{Ends, Place};
use crate::{mesh::joined_borders, project::Projector, subd::curve::Curve, topology::edge_key};

/// The laid line has at least this many steps.
const STEPS: usize = 200;
/// A step whose surface lies this far from its middle, in lengths of the step, turns by more than a right angle.
const TURNED: f64 = 0.25;
/// Cosine to the surface normal under which the way from a point to its nearest place says that this is on a border.
const SIDEWAYS: f64 = 0.5;
/// Times a place goes back and forth between the mirror plane and the surface.
const LANDINGS: usize = 8;
/// Turn below which a face on the same edge is the back of this one.
const DOUBLED: f64 = 1e-3;
/// Part of the way to the middle of its face by which the start of a cross section moves.
const INWARDS: f64 = 1e-3;

/// Steps between picks where the surface is not under the spline, with the distance to it there.
#[derive(Default)]
pub(super) struct Strays {
    /// It turns by more than a right angle within the step.
    pub(super) turned: BTreeMap<usize, f64>,
    /// The nearest place is on an open border.
    pub(super) border: BTreeMap<usize, f64>,
}

pub(super) struct Ground {
    pub(super) projector: Projector,
    pub(super) positions: Vec<DVec3>,
    pub(super) faces: Vec<[u32; 3]>,
    /// The faces of each edge. An edge of one face ends a cross section.
    pub(super) beside: HashMap<(u32, u32), Vec<usize>>,
    /// The line stays in the mirror plane.
    pub(super) flat: bool,
}

impl Ground {
    pub(super) fn new(mesh: &Mesh, flat: bool) -> Result<Self, String> {
        let first = joined_borders(&mesh.positions, &mesh.indices);
        let faces: Vec<_> = mesh.indices.iter().map(|t| t.map(|i| first[i as usize])).collect();
        let mut around: HashMap<_, Vec<usize>> = HashMap::new();
        for (f, t) in faces.iter().enumerate() {
            for k in 0..3 {
                around.entry(edge_key(t[k], t[(k + 1) % 3])).or_default().push(f);
            }
        }
        Ok(Self {
            projector: Projector::from_triangles(&mesh.positions, faces.clone(), None)?,
            positions: mesh.positions.iter().map(|&p| Vec3::from(p).as_dvec3()).collect(),
            faces,
            beside: around,
            flat,
        })
    }

    /// The nearest place, on a face that looks the way `normal` does where there is one.
    pub(super) fn lay(&self, point: DVec3, normal: Option<DVec3>) -> Place {
        let start = single(point);
        let (hit, face) = normal
            .and_then(|n| self.projector.closest_aligned(start, n.as_vec3(), 0., f32::INFINITY))
            .unwrap_or_else(|| self.projector.oriented(start));
        let mut point = Vec3::from(hit.point).as_dvec3();
        if self.flat {
            point.x = 0.;
        }
        let normal = face.map_or_else(|| normal.unwrap_or(DVec3::ZERO), Vec3::as_dvec3);
        Place { point, normal }
    }

    /// The nearest place in the mirror plane.
    pub(super) fn lay_on_plane(&self, point: DVec3, normal: DVec3) -> Place {
        let mut place = self.lay(point.with_x(0.), Some(normal));
        for _ in 0..LANDINGS {
            place = self.lay(place.point.with_x(0.), Some(normal));
        }
        place.point.x = 0.;
        place
    }

    /// Put a point in the middle of each step until the steps are short.
    pub(super) fn fill(&self, mut line: Vec<Place>, ends: Ends) -> (Vec<Place>, Strays) {
        let mut strays = Strays::default();
        // Steps that came from one step of the line as given.
        let mut parts = 1;
        while line.len() <= STEPS {
            let points: Vec<_> = line.iter().map(|p| p.point).collect();
            let middles = ends.middles(&points);
            let mut next = Vec::with_capacity(2 * line.len());
            for (i, &place) in line.iter().enumerate() {
                next.push(place);
                let Some(&middle) = middles.get(i) else { continue };
                let after = line[(i + 1) % line.len()];
                let laid = self.lay(middle, (place.normal + after.normal).try_normalize());
                let way = middle - laid.point;
                if way.dot(laid.normal).abs() < SIDEWAYS * way.length() {
                    let most = strays.border.entry(i / parts).or_default();
                    *most = most.max(way.length());
                } else if parts == 1 && way.length() > TURNED * place.point.distance(after.point) {
                    strays.turned.insert(i, way.length());
                }
                next.push(laid);
            }
            line = next;
            parts *= 2;
        }
        (line, strays)
    }

    /// The cut of the surface by the plane through `place` across `along`, from there towards `side`, as distances
    /// from the start and points. It ends after `length` or where the surface does.
    fn cut(&self, place: Place, along: DVec3, side: DVec3, length: f64) -> Vec<(f64, DVec3)> {
        let height = |v: u32| (self.positions[v as usize] - place.point).dot(along);
        // Half-open: a corner on the plane counts as in front of it, so that a cut meets two edges of a face or none.
        let crossing = |a: u32, b: u32| {
            let (a, b) = edge_key(a, b);
            let (u, v) = (height(a), height(b));
            ((u < 0.) != (v < 0.)).then(|| self.positions[a as usize].lerp(self.positions[b as usize], u / (u - v)))
        };
        let exits = |face: usize| {
            let t = self.faces[face];
            (0..3).filter_map(move |k| {
                let edge = edge_key(t[k], t[(k + 1) % 3]);
                crossing(edge.0, edge.1).map(|p| (edge, p))
            })
        };
        // A quarter turn about this from the way the cut runs points out of the surface.
        let axis = side.cross(place.normal);
        let mut row = vec![(0., place.point)];
        let start = self.projector.closest(single(place.point)).anchor.face as usize;
        let mut face = start;
        let mut exit =
            exits(face).max_by(|a, b| (a.1 - place.point).dot(side).total_cmp(&(b.1 - place.point).dot(side)));
        while let Some((edge, point)) = exit {
            let (s, last) = row[row.len() - 1];
            row.push((s + point.distance(last), point));
            if s >= length {
                break;
            }
            let way = (point - last).normalize_or_zero();
            let out = axis.cross(way);
            // Where several faces meet, the outermost goes on: hidden ones that close a part lie behind it.
            let bend = |to: DVec3| {
                let angle = (to - point).dot(out).atan2(-(to - point).dot(way));
                if angle > DOUBLED { angle } else { angle + TAU }
            };
            let next = self.beside[&edge]
                .iter()
                .filter(|&&f| f != face)
                .filter_map(|&f| Some((f, exits(f).find(|&(e, _)| e != edge)?)))
                .min_by(|a, b| bend(a.1.1).total_cmp(&bend(b.1.1)));
            let Some((f, to)) = next.filter(|n| n.0 != start) else {
                break;
            };
            face = f;
            exit = Some(to);
        }
        row
    }

    pub(super) fn section(&self, mut place: Place, along: DVec3, length: f64) -> Section {
        // Off the corners and edges of its face, so that the cut leaves it on two sides.
        let face = self.faces[self.projector.closest(single(place.point)).anchor.face as usize];
        let middle = face.iter().map(|&i| self.positions[i as usize]).sum::<DVec3>() / 3.;
        place.point = place.point.lerp(middle, INWARDS);
        let side = place.normal.cross(along);
        let mut row: Vec<_> = self
            .cut(place, along, -side, length)
            .into_iter()
            .skip(1)
            .map(|(s, p)| (-s, p))
            .collect();
        row.reverse();
        row.extend(self.cut(place, along, side, length));
        Section { row, along }
    }
}

/// A cross section by distance from the line, positive towards normal x direction.
pub(super) struct Section {
    row: Vec<(f64, DVec3)>,
    along: DVec3,
}

impl Section {
    pub(super) fn spans(&self, length: f64) -> bool {
        self.row[0].0 <= -length && self.row[self.row.len() - 1].0 >= length
    }

    pub(super) fn point(&self, s: f64) -> Option<DVec3> {
        let i = self.row.partition_point(|&(a, _)| a < s);
        let (b, q) = *self.row.get(i)?;
        if b <= s {
            return Some(q);
        }
        let (a, p) = *self.row.get(i.checked_sub(1)?)?;
        Some(p.lerp(q, (s - a) / (b - a)))
    }

    /// The way the cut runs at `s`, seen over `step` to both sides.
    pub(super) fn across(&self, s: f64, step: f64) -> DVec3 {
        let end = |s: f64| self.point(s).or_else(|| self.point(0.));
        match (end(s - step), end(s + step)) {
            (Some(a), Some(b)) => (b - a).normalize_or_zero(),
            _ => DVec3::ZERO,
        }
    }

    /// Turn at `s` between the chords to `window` on either side, in degrees, positive on a ridge.
    pub(super) fn turn(&self, s: f64, window: f64) -> Option<f64> {
        let [a, b, c] = [self.point(s - window)?, self.point(s)?, self.point(s + window)?];
        let (u, v) = (b - a, c - b);
        Some(-u.cross(v).dot(self.along).atan2(u.dot(v)).to_degrees())
    }
}

impl Ground {
    /// The largest distance from a curve to the surface, with the curve parameter there.
    pub(super) fn farthest(&self, curve: &Curve) -> Result<(f64, f64), String> {
        let path = curve.path()?;
        let count = STEPS.max(4 * curve.order.len());
        Ok((0..=count)
            .map(|k| k as f64 / count as f64)
            .map(|t| (f64::from(self.projector.closest(single(path.point(t))).distance), t))
            .max_by(|a, b| a.0.total_cmp(&b.0))
            .expect("samples"))
    }
}

pub(super) fn single(p: DVec3) -> [f32; 3] {
    p.as_vec3().to_array()
}
