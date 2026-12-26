use std::collections::HashMap;

use glam::Vec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

type Point = [f32; 3];

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Plane {
    pub origin: Point,
    pub normal: Point,
    pub region: Option<String>,
    #[serde(default)]
    pub rays: Vec<Point>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SectionQuery {
    plane: Plane,
    near: Option<Point>,
    radius_m: Option<f32>,
    connected: bool,
}

#[derive(Serialize)]
pub struct Segment {
    pub face: usize,
    pub points: [Point; 2],
}

/// Segments that share their ends, in order.
#[derive(Serialize)]
pub struct Line {
    pub points: Vec<Point>,
    pub closed: bool,
    pub length_m: f32,
}

impl Line {
    fn new(points: Vec<Point>, closed: bool) -> Self {
        let mut line = Self {
            points,
            closed,
            length_m: 0.,
        };
        line.length_m = line.steps().map(|[a, b]| a.distance(b)).sum();
        line
    }

    /// The stretches between its points, with the one back to the start.
    pub(crate) fn steps(&self) -> impl Iterator<Item = [Vec3; 2]> {
        let next = self.points.iter().cycle().skip(1);
        let count = self.points.len() - usize::from(!self.closed);
        self.points
            .iter()
            .zip(next)
            .take(count)
            .map(|(&a, &b)| [a.into(), b.into()])
    }

    /// The place on it nearest to a point, with the stretch that has it and how far away it is.
    pub(crate) fn nearest(&self, to: Vec3) -> (Vec3, usize, f32) {
        self.steps()
            .enumerate()
            .map(|(i, [a, b])| {
                let step = b - a;
                let on = a + step * ((to - a).dot(step) / step.length_squared()).clamp(0., 1.);
                (on, i, on.distance(to))
            })
            .min_by(|a, b| a.2.total_cmp(&b.2))
            .expect("a line has a stretch")
    }

    pub(crate) fn middle(&self) -> Vec3 {
        self.steps().map(|[a, b]| (a + b) / 2. * a.distance(b)).sum::<Vec3>() / self.length_m
    }
}

#[derive(Serialize)]
pub struct Section {
    pub segments: Vec<Segment>,
    pub outlines: Vec<Line>,
    pub radii: Vec<Vec<f32>>,
}

pub fn surface_section(mesh: &Mesh, query: &SectionQuery) -> Result<Section, String> {
    if query.radius_m.is_some_and(|radius| !radius.is_finite() || radius <= 0.) {
        return Err("give a positive radius_m for the section".into());
    }
    let near = Vec3::from(query.near.unwrap_or(query.plane.origin));
    cut(mesh, &query.plane, near, query.radius_m, query.connected)
}

pub(crate) fn section(mesh: &Mesh, plane: &Plane) -> Result<Section, String> {
    cut(mesh, plane, plane.origin.into(), None, true)
}

/// Half-open cut: a vertex on the plane belongs to the nonnegative side.
/// Interpolate in the same direction on both faces of a shared edge.
fn cut(mesh: &Mesh, plane: &Plane, near: Vec3, radius: Option<f32>, connected: bool) -> Result<Section, String> {
    let origin = Vec3::from(plane.origin);
    let normal = Vec3::from(plane.normal)
        .try_normalize()
        .ok_or("give a nonzero plane normal")?;
    let mut segments = Vec::new();
    let mut cut = |face: usize| {
        let corners = mesh.indices[face].map(|i| Vec3::from(mesh.positions[i as usize]));
        let [a, b, c] = corners.map(|p| (p, (p - origin).dot(normal)));
        let mut hits = [(a, b), (b, c), (c, a)].into_iter().filter_map(|(u, v)| {
            let ((lo, low), (hi, high)) = if u.1 < v.1 { (u, v) } else { (v, u) };
            (low < 0.0 && high >= 0.0).then(|| hi.lerp(lo, high / (high - low)).to_array())
        });
        if let (Some(p), Some(q)) = (hits.next(), hits.next())
            && Vec3::from(p) != Vec3::from(q)
        {
            segments.push(Segment { face, points: [p, q] });
        }
    };
    if let Some(region) = &plane.region {
        for &id in mesh
            .regions
            .get(region)
            .ok_or_else(|| format!("no region {region}"))?
            .iter()
        {
            cut(id as usize);
        }
    } else {
        (0..mesh.indices.len()).for_each(cut);
    }
    let mut lines: Vec<_> = chain(&segments)
        .into_iter()
        .map(|(line, ids)| (line.nearest(near).2, line, ids))
        .collect();
    lines.sort_by(|a, b| a.0.total_cmp(&b.0));
    if let Some(radius) = radius {
        lines.retain(|(distance, _, _)| *distance <= radius);
    }
    if connected {
        lines.truncate(1);
    }
    if connected || radius.is_some() {
        let mut keep = vec![false; segments.len()];
        for &id in lines.iter().flat_map(|(_, _, ids)| ids) {
            keep[id] = true;
        }
        segments = segments
            .into_iter()
            .zip(keep)
            .filter_map(|(s, keep)| keep.then_some(s))
            .collect();
    }
    let outlines = lines.into_iter().map(|(_, line, _)| line).collect();
    let mut radii = Vec::new();
    for (i, &ray) in plane.rays.iter().enumerate() {
        let dir = Vec3::from(ray)
            .reject_from_normalized(normal)
            .try_normalize()
            .ok_or_else(|| format!("ray {i} needs a direction in the plane"))?;
        let across = normal.cross(dir);
        let mut hits = Vec::new();
        for segment in &segments {
            let [a, b] = segment.points.map(|p| Vec3::from(p) - origin);
            let (u, v) = (a.dot(across), b.dot(across));
            if (u < 0.0) != (v < 0.0) {
                let distance = a.lerp(b, u / (u - v)).dot(dir);
                if distance >= 0.0 {
                    hits.push(distance);
                }
            }
        }
        hits.sort_by(f32::total_cmp);
        radii.push(hits);
    }
    Ok(Section {
        segments,
        outlines,
        radii,
    })
}

/// Join segments at equal ends. Both faces of an edge cut it at the same point.
fn chain(segments: &[Segment]) -> Vec<(Line, Vec<usize>)> {
    let key = |p: Point| p.map(|v| (v + 0.).to_bits());
    let mut ends: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, segment) in segments.iter().enumerate() {
        for p in segment.points {
            ends.entry(key(p)).or_default().push(i);
        }
    }
    let mut left = vec![true; segments.len()];
    let walk = |from: Point, left: &mut Vec<bool>, ids: &mut Vec<usize>| {
        let mut points = vec![from];
        let mut at = from;
        while let Some(&i) = ends[&key(at)].iter().find(|&&i| left[i]) {
            left[i] = false;
            ids.push(i);
            let [a, b] = segments[i].points;
            at = if key(a) == key(at) { b } else { a };
            points.push(at);
        }
        points
    };
    (0..segments.len())
        .filter_map(|i| {
            let start = left[i].then(|| segments[i].points[0])?;
            let mut ids = Vec::new();
            let mut points = walk(start, &mut left, &mut ids);
            let closed = points.len() > 2 && key(points[points.len() - 1]) == key(start);
            if closed {
                points.pop();
            } else {
                let mut before = walk(start, &mut left, &mut ids);
                before.reverse();
                before.pop();
                before.append(&mut points);
                points = before;
            }
            Some((Line::new(points, closed), ids))
        })
        .collect()
}
