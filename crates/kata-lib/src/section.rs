use std::collections::HashMap;

use glam::Vec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use crate::topology::edge_key;

type Point = [f32; 3];
type End = (u32, u32);
type Corner = (u32, Vec3, f32);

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
    #[serde(skip)]
    ends: [End; 2],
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
fn crossing(a: Corner, b: Corner) -> Option<(End, Vec3)> {
    let ((i, lo, low), (j, hi, high)) = if a.2 < b.2 { (a, b) } else { (b, a) };
    if low >= 0. || high < 0. {
        return None;
    }
    Some((edge_key(i, j), hi.lerp(lo, high / (high - low))))
}

fn cut(mesh: &Mesh, plane: &Plane, near: Vec3, radius: Option<f32>, connected: bool) -> Result<Section, String> {
    let origin = Vec3::from(plane.origin);
    let normal = Vec3::from(plane.normal)
        .try_normalize()
        .ok_or("give a nonzero plane normal")?;
    let mut segments = Vec::new();
    let mut cut = |face: usize| {
        let [a, b, c] = mesh.indices[face].map(|i| {
            let p = Vec3::from(mesh.positions[i as usize]);
            (i, p, (p - origin).dot(normal))
        });
        let mut hits = [(a, b), (b, c), (c, a)].into_iter().filter_map(|(u, v)| crossing(u, v));
        if let (Some((from, start)), Some((to, finish))) = (hits.next(), hits.next()) {
            segments.push(Segment {
                face,
                points: [start.to_array(), finish.to_array()],
                ends: [from, to],
            });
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
    let mut keep = vec![false; segments.len()];
    for &id in lines.iter().flat_map(|(_, _, ids)| ids) {
        keep[id] = true;
    }
    let segments: Vec<_> = segments
        .into_iter()
        .zip(keep)
        .filter_map(|(s, keep)| keep.then_some(s))
        .collect();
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

/// Join across shared mesh edges. Distinct sheets may touch at the same XYZ.
fn chain(segments: &[Segment]) -> Vec<(Line, Vec<usize>)> {
    let mut ends: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, segment) in segments.iter().enumerate() {
        for end in segment.ends {
            ends.entry(end).or_default().push(i);
        }
    }
    let mut left = vec![true; segments.len()];
    let walk = |start: &Segment, left: &mut Vec<bool>, ids: &mut Vec<usize>| {
        let mut points = vec![start.points[0]];
        let mut at = start.ends[0];
        while let Some(&i) = ends[&at].iter().find(|&&i| left[i]) {
            left[i] = false;
            let next = usize::from(segments[i].ends[0] == at);
            at = segments[i].ends[next];
            // Near a vertex two edge hits can round to the same point.
            // Walk across that triangle without emitting a zero-length segment.
            if Vec3::from(segments[i].points[0]) != Vec3::from(segments[i].points[1]) {
                ids.push(i);
                points.push(segments[i].points[next]);
            }
            if at == start.ends[0] {
                points.pop();
                return (points, true);
            }
        }
        (points, false)
    };
    (0..segments.len())
        .filter_map(|i| {
            let start = left[i].then_some(&segments[i])?;
            let mut ids = Vec::new();
            let (mut points, closed) = walk(start, &mut left, &mut ids);
            if !closed {
                let (mut before, _) = walk(start, &mut left, &mut ids);
                before.reverse();
                before.pop();
                before.append(&mut points);
                points = before;
            }
            (!ids.is_empty()).then(|| (Line::new(points, closed), ids))
        })
        .collect()
}
