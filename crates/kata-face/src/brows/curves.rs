use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, BinaryHeap, HashMap};

use glam::Vec3;
use kata_kernel::spec::point;
use kata_lib::{curve::to_f32, project::Projector};
use kata_model::{Attribute, Carry, Level, Mesh, Values, bounds, insert_column};

use crate::{Error, eyes::opening::SIDES, input};

pub type Lines = BTreeMap<String, Option<Vec<Vec<f32>>>>;

pub struct Ridge {
    pub side: &'static str,
    pub line: Vec<Vec3>,
    pub chain: Vec<usize>,
    pub width: f32,
}

pub fn mark(face: &Mesh, name: &str) -> Option<Vec3> {
    face.landmarks.get(name).map(|&a| point(face, &face.positions, a))
}

fn edges(face: &Mesh, name: &str) -> Vec<[usize; 2]> {
    let Some(attr) = face.column(Level::Edge, &format!("region/{name}")) else {
        return Vec::new();
    };
    let rows: HashMap<_, _> = face.point_keys().iter().copied().zip(0..).collect();
    attr.edges
        .as_deref()
        .expect("edge pairs")
        .iter()
        .enumerate()
        .filter(|&(i, _)| match &attr.values {
            Values::I32(values) => values[i] != 0,
            Values::F32(values) => values[i] != 0.0,
        })
        .map(|(_, pair)| pair.map(|id| rows[&id]))
        .collect()
}

pub fn pins(face: &Mesh) -> BTreeSet<usize> {
    let mut vertices = BTreeSet::new();
    for (side, _) in SIDES {
        let stem = format!("eye.{side}.");
        for lid in ["upper", "lower"] {
            vertices.extend(edges(face, &format!("{stem}{lid}")).into_iter().flatten());
        }
        for (_, a) in face.landmarks.iter().filter(|(key, _)| key.starts_with(&stem)) {
            for (v, weight) in face.indices[a.face as usize].into_iter().zip(a.barycentric) {
                if weight != 0.0 {
                    vertices.insert(v as usize);
                }
            }
        }
    }
    vertices
}

pub fn midline_x(face: &Mesh) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u32;
    for (left, right) in [
        ("brow.L.inner", "brow.R.inner"),
        ("brow.L.outer", "brow.R.outer"),
        ("eye.L.inner", "eye.R.inner"),
        ("eye.L.outer", "eye.R.outer"),
    ] {
        if let (Some(l), Some(r)) = (mark(face, left), mark(face, right)) {
            sum += f64::midpoint(f64::from(l.x), f64::from(r.x));
            count += 1;
        }
    }
    if count > 0 {
        return to_f32(sum / f64::from(count));
    }
    for (left, right) in [("brow.L", "brow.R"), ("eye.L.upper", "eye.R.upper")] {
        let (l_edges, r_edges) = (edges(face, left), edges(face, right));
        if !l_edges.is_empty() && !r_edges.is_empty() {
            let mean_x = |pairs: &[[usize; 2]]| -> f64 {
                let verts: BTreeSet<usize> = pairs.iter().flatten().copied().collect();
                let n = u32::try_from(verts.len()).expect("edge vertex count");
                verts.iter().map(|&v| f64::from(face.positions[v][0])).sum::<f64>() / f64::from(n)
            };
            return to_f32(f64::midpoint(mean_x(&l_edges), mean_x(&r_edges)));
        }
    }
    let [min, max] = bounds(face.positions.iter().copied());
    f32::midpoint(min[0], max[0])
}

fn region(face: &Mesh, name: &str, mid_x: f32) -> Result<Vec<usize>, Error> {
    let pairs = edges(face, name);
    let mut neighbors: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
    for &[a, b] in &pairs {
        neighbors.entry(a).or_default().push(b);
        neighbors.entry(b).or_default().push(a);
    }
    let mut ends: Vec<_> = neighbors
        .iter()
        .filter(|(_, row)| row.len() == 1)
        .map(|(&v, _)| v)
        .collect();
    ends.sort_by(|&a, &b| {
        (face.positions[a][0] - mid_x)
            .abs()
            .total_cmp(&(face.positions[b][0] - mid_x).abs())
    });
    let [start, end] = ends[..] else {
        return Err(input(format!(
            "give {name}.inner, .mid and .outer landmarks, an open region/{name} edge chain or a rest line"
        )));
    };
    let mut chain = vec![start];
    let mut at = start;
    while at != end {
        let mut next = neighbors
            .remove(&at)
            .expect("unvisited")
            .into_iter()
            .filter(|v| neighbors.contains_key(v));
        let (Some(v), None) = (next.next(), next.next()) else {
            return Err(input(format!("region/{name} must be one open chain")));
        };
        chain.push(v);
        at = v;
    }
    if chain.len() != pairs.len() + 1 {
        return Err(input(format!("region/{name} has disconnected edges")));
    }
    Ok(chain)
}

fn project(
    face: &Mesh,
    surface: &Projector,
    points: &[Vec<f32>],
    mirror: bool,
    mid_x: f32,
) -> Result<Vec<Vec3>, Error> {
    let [min, max] = bounds(face.positions.iter().copied());
    let front = max[2] + Vec3::from(min).distance(max.into());
    points
        .iter()
        .map(|p| {
            let mut v = match *p.as_slice() {
                [x, y, z] => Vec3::new(x, y, z),
                [x, y] => {
                    let (hit, _, _) = surface
                        .cast_exit_ray([x, y, front], Vec3::NEG_Z)
                        .ok_or_else(|| input(format!("brow rest point [{x}, {y}] misses the face in front view")))?;
                    hit.point.into()
                }
                _ => return Err(input("brow rest points need [x, y] or [x, y, z]")),
            };
            if mirror {
                v.x = 2.0f32.mul_add(mid_x, -v.x);
            }
            Ok(v)
        })
        .collect()
}

pub fn nearest(face: &Mesh, p: Vec3, allowed: impl Fn(usize) -> bool) -> Option<usize> {
    let distance = |i: usize| p.distance_squared(face.positions[i].into());
    (0..face.positions.len())
        .filter(|&i| allowed(i))
        .min_by(|&a, &b| distance(a).total_cmp(&distance(b)))
}

// The distance field includes chords across quads. A strip must instead follow actual polygon edges.
fn trace(face: &Mesh, line: &[Vec3]) -> Result<Vec<usize>, Error> {
    let ids = face.point_keys();
    let rows: HashMap<_, _> = ids.iter().copied().zip(0..).collect();
    let mut adjacent = vec![Vec::new(); face.positions.len()];
    for poly in face.polygons() {
        for (&a, &b) in poly.corners.iter().zip(poly.corners.iter().cycle().skip(1)) {
            let [a, b] = [a, b].map(|v| rows[&ids[v as usize]]);
            adjacent[a].push(b);
            adjacent[b].push(a);
        }
    }
    let position = |v: usize| Vec3::from(face.positions[v]);
    let closest = |p| nearest(face, p, |v| !adjacent[v].is_empty()).expect("face vertices");
    let mut chain = vec![closest(line[0])];
    for &p in &line[1..] {
        let from = *chain.last().expect("first point");
        let to = closest(p);
        if from == to {
            continue;
        }
        let start = position(from);
        let axis = position(to) - start;
        let mut cost = vec![f32::INFINITY; adjacent.len()];
        let mut parent = vec![None; adjacent.len()];
        let mut queue = BinaryHeap::from([Reverse((0_u32, from))]);
        cost[from] = 0.0;
        while let Some(Reverse((bits, v))) = queue.pop() {
            if v == to {
                break;
            }
            if bits != cost[v].to_bits() {
                continue;
            }
            for &next in &adjacent[v] {
                let q = position(next);
                let t = ((q - start).dot(axis) / axis.length_squared()).clamp(0., 1.);
                let proposed = cost[v] + q.distance(position(v)) + q.distance(start + axis * t);
                if proposed < cost[next] {
                    cost[next] = proposed;
                    parent[next] = Some(v);
                    queue.push(Reverse((proposed.to_bits(), next)));
                }
            }
        }
        let offset = chain.len();
        let mut at = to;
        while at != from {
            chain.push(at);
            at = parent[at].ok_or_else(|| input("brow rest points must be connected on the face"))?;
        }
        chain[offset..].reverse();
    }
    if chain.len() < 2 || chain.iter().collect::<BTreeSet<_>>().len() != chain.len() {
        return Err(input(
            "brow rest must trace a simple line spanning at least two face vertices",
        ));
    }
    Ok(chain)
}

pub fn resolve(face: &Mesh, surface: &Projector, side: &'static str, lines: &Lines) -> Result<Ridge, Error> {
    let name = format!("brow.{side}");
    let key = format!("rest.{side}");
    let explicit = lines.get(&key).or_else(|| lines.get("rest")).and_then(Option::as_ref);
    let marks: Option<Vec<_>> = ["inner", "mid", "outer"]
        .iter()
        .map(|k| mark(face, &format!("{name}.{k}")))
        .collect();
    let mid_x = midline_x(face);
    let (line, chain) = if explicit.is_some() || marks.is_some() {
        let line = if let Some(points) = explicit {
            project(face, surface, points, side == "R" && !lines.contains_key(&key), mid_x)?
        } else {
            marks.expect("three marks")
        };
        if line.len() < 2 || !line.iter().all(|v| v.is_finite()) || face.indices.is_empty() {
            return Err(input("give a face surface and at least two finite brow rest points"));
        }
        let chain = trace(face, &line)?;
        (line, chain)
    } else {
        let chain = region(face, &name, mid_x)?;
        (chain.iter().map(|&v| face.positions[v].into()).collect(), chain)
    };
    let width = line[0].distance(line[line.len() - 1]);
    if !width.is_finite() || width <= 0.0 {
        return Err(input(format!("{name} needs distinct inner and outer ends")));
    }
    Ok(Ridge {
        side,
        line,
        chain,
        width,
    })
}

pub fn tag(face: &mut Mesh, surface: &Projector, ridge: &Ridge) {
    // Edge chains start at the lowest stable ID, which can reverse the taper of a mirrored strip.
    let stem = format!("brow.{}.", ridge.side);
    face.landmarks
        .retain(|key, _| key.strip_prefix(&stem).is_none_or(|n| n.parse::<usize>().is_err()));
    for (i, point) in ridge.line.iter().enumerate() {
        face.landmarks
            .insert(format!("{stem}{i:02}"), surface.closest(point.to_array()).anchor);
    }

    let keys = face.point_keys();
    let pairs: Vec<_> = ridge
        .chain
        .windows(2)
        .map(|w| {
            let mut pair = [keys[w[0]], keys[w[1]]];
            pair.sort_unstable();
            pair
        })
        .collect();
    if let Some(table) = face.column_mut(Level::Edge, "point") {
        let mut all = table.edges.as_ref().expect("edge pairs").to_vec();
        let mut seen: BTreeSet<_> = all.iter().map(|&[a, b]| [a.min(b), a.max(b)]).collect();
        all.extend(pairs.iter().copied().filter(|&pair| seen.insert(pair)));
        let Values::I32(values) = &mut table.values else {
            unreachable!("edge points are integers")
        };
        let mut rows = values.to_vec();
        rows.resize(all.len() * table.width, 0);
        *values = rows.into();
        table.edges = Some(all.into());
    }
    insert_column(
        &mut face.attributes,
        &format!("region/brow.{}", ridge.side),
        Attribute {
            level: Level::Edge,
            carry: Carry::EdgeSplit,
            width: 1,
            values: Values::I32(vec![1; pairs.len()].into()),
            edges: Some(pairs.into()),
        },
    );
}
