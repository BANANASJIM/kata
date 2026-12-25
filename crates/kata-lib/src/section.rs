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
}

#[derive(Serialize)]
pub struct Section {
    pub segments: Vec<Segment>,
    pub lines: Vec<Line>,
    pub radii: Vec<Vec<f32>>,
}

/// Half-open cut: a vertex on the plane belongs to the nonnegative side.
/// Interpolate in the same direction on both faces of a shared edge.
pub fn section(mesh: &Mesh, plane: &Plane) -> Result<Section, String> {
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
    let lines = chain(&segments);
    Ok(Section { segments, lines, radii })
}

/// Join segments at equal ends, the longest line first. Both faces of an edge cut it at the same point.
fn chain(segments: &[Segment]) -> Vec<Line> {
    let key = |p: Point| p.map(|v| (v + 0.).to_bits());
    let mut ends: HashMap<_, Vec<usize>> = HashMap::new();
    for (i, segment) in segments.iter().enumerate() {
        for p in segment.points {
            ends.entry(key(p)).or_default().push(i);
        }
    }
    let mut left = vec![true; segments.len()];
    let walk = |from: Point, left: &mut Vec<bool>| {
        let mut points = vec![from];
        let mut at = from;
        while let Some(&i) = ends[&key(at)].iter().find(|&&i| left[i]) {
            left[i] = false;
            let [a, b] = segments[i].points;
            at = if key(a) == key(at) { b } else { a };
            points.push(at);
        }
        points
    };
    let mut lines: Vec<_> = (0..segments.len())
        .filter_map(|i| {
            let start = left[i].then(|| segments[i].points[0])?;
            let mut points = walk(start, &mut left);
            let closed = points.len() > 2 && key(points[points.len() - 1]) == key(start);
            if closed {
                points.pop();
            } else {
                let mut before = walk(start, &mut left);
                before.reverse();
                before.pop();
                before.append(&mut points);
                points = before;
            }
            Some(Line { points, closed })
        })
        .collect();
    let length = |line: &Line| {
        line.points
            .windows(2)
            .map(|w| Vec3::from(w[0]).distance(w[1].into()))
            .sum::<f32>()
    };
    lines.sort_by(|a, b| length(b).total_cmp(&length(a)));
    lines
}
