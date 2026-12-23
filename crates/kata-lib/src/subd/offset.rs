//! Normal offset and inward manifold shell planning for subdivision cages.

use std::collections::{BTreeMap, BTreeSet};

use glam::DVec3;
use kata_model::{Anchor, Level, MM_PER_M, Mesh, Values, element_id, interpolated_percentile};
use serde_json::{Value, json};

use crate::intersect::{self_intersecting_faces, surface};
use crate::project::Projector;
use crate::subd::{self, patch::lining};
use crate::topology::edge_key;

pub struct ShellPlan {
    pub front_vertices: u32,
    pub front_triangles: usize,
    pub front_polygons: usize,
    pub point_ids: Vec<u64>,
    pub positions: Vec<[f32; 3]>,
    pub indices: Vec<[u32; 3]>,
    pub parents: Vec<Option<u32>>,
    pub polygon_sizes: Vec<u32>,
    pub face_ids: Vec<u64>,
}

struct TriangleMap {
    face_ids: Vec<u64>,
    tri_to_poly: Vec<u32>,
    poly_starts: Vec<u32>,
}

impl TriangleMap {
    fn new(mesh: &Mesh) -> Self {
        let face_ids = mesh.face_keys().into_owned();
        let tri_to_poly = mesh.triangle_polygons();
        let mut poly_starts = Vec::with_capacity(face_ids.len());
        let mut start = 0_u32;
        if let Some(sizes) = &mesh.polygon_sizes {
            for &size in sizes.iter() {
                poly_starts.push(start);
                start += size.saturating_sub(2);
            }
        } else {
            for i in 0..mesh.indices.len() {
                poly_starts.push(u32::try_from(i).expect("triangle count fits u32"));
            }
        }
        Self {
            face_ids,
            tri_to_poly,
            poly_starts,
        }
    }

    fn face_id(&self, triangle: usize) -> u64 {
        self.face_ids[self.tri_to_poly[triangle] as usize]
    }

    fn local_triangle(&self, triangle: usize) -> u32 {
        let poly = self.tri_to_poly[triangle] as usize;
        u32::try_from(triangle).expect("triangle index fits u32") - self.poly_starts[poly]
    }

    fn anchor(&self, anchor: Anchor) -> Value {
        let tri = anchor.face as usize;
        json!({
            "face_id": self.face_id(tri),
            "triangle": self.local_triangle(tri),
            "barycentric": anchor.barycentric,
        })
    }
}

fn area_normal(points: &[[f32; 3]], tri: [u32; 3]) -> DVec3 {
    let [a, b, c] = tri.map(|i| DVec3::from(points[i as usize].map(f64::from)));
    (b - a).cross(c - a)
}

fn polygon_area_normal(points: &[[f32; 3]], corners: &[u32]) -> DVec3 {
    let n = corners.len();
    if n < 3 {
        return DVec3::ZERO;
    }
    #[allow(clippy::cast_precision_loss)]
    let centroid = corners
        .iter()
        .map(|&i| DVec3::from(points[i as usize].map(f64::from)))
        .sum::<DVec3>()
        / (n as f64);
    let mut sum = DVec3::ZERO;
    for k in 0..n {
        let a = DVec3::from(points[corners[k] as usize].map(f64::from)) - centroid;
        let b = DVec3::from(points[corners[(k + 1) % n] as usize].map(f64::from)) - centroid;
        sum += a.cross(b);
    }
    sum
}

pub fn displaced(mesh: &Mesh, distance: f64, scale: Option<&str>) -> Result<(Mesh, Vec<f64>), String> {
    if !distance.is_finite() {
        return Err("offset distance must be finite".into());
    }
    let mut offsets = vec![distance; mesh.positions.len()];
    if let Some(name) = scale {
        let attr = mesh
            .attributes
            .get(name)
            .ok_or_else(|| format!("no scale attribute {name}"))?;
        let Values::F32(values) = &attr.values else {
            return Err("expected floating point scale".into());
        };
        if attr.level != Level::Point || attr.width != 1 {
            return Err("scale must be a scalar point attribute".into());
        }
        if values.iter().any(|k| !k.is_finite()) {
            return Err(format!("scale attribute {name} must be finite"));
        }
        for (d, &k) in offsets.iter_mut().zip(values.iter()) {
            *d *= f64::from(k);
        }
    }
    let ids = mesh.point_keys();
    let mut normals = BTreeMap::<u64, DVec3>::new();
    for poly in mesh.polygons() {
        let n = polygon_area_normal(&mesh.positions, &poly.corners);
        for v in poly.corners {
            *normals.entry(ids[v as usize]).or_default() += n;
        }
    }
    let mut updated = mesh.clone();
    let mut points = Vec::with_capacity(mesh.positions.len());
    for (v, &id) in ids.iter().enumerate() {
        let n = normals
            .get(&id)
            .and_then(|n| n.try_normalize())
            .ok_or_else(|| format!("undefined normal at point {id}"))?;
        points.push(
            (DVec3::from(mesh.positions[v].map(f64::from)) + offsets[v] * n)
                .as_vec3()
                .to_array(),
        );
    }
    updated.positions = points.into();
    Ok((updated, offsets))
}

pub fn shell_plan(front: &Mesh, back: &Mesh, rim: Option<Vec<[u64; 2]>>) -> Result<ShellPlan, String> {
    let ids = front.point_keys();
    let n = u32::try_from(ids.len()).map_err(|e| e.to_string())?;
    let front_triangles = front.indices.len();
    let polys = front.polygons();
    let front_polygons = polys.len();
    let mut edges = BTreeMap::new();
    let mut indices = front.indices.to_vec();
    let mut parents: Vec<Option<u32>> = (0..front_triangles).map(|i| u32::try_from(i).ok()).collect();
    let mut polygon_sizes: Vec<u32> = polys
        .iter()
        .map(|p| u32::try_from(p.corners.len()).expect("polygon size fits u32"))
        .collect();
    polygon_sizes.extend_from_within(..);
    let front_faces = front.face_keys();
    let mut face_ids = front_faces.to_vec();
    face_ids.extend(front_faces.iter().copied().map(lining));
    for poly in &polys {
        for i in poly.triangles.clone().rev() {
            let [a, b, c] = front.indices[i];
            indices.push([a + n, c + n, b + n]);
            parents.push(u32::try_from(i).ok());
            for (u, v) in [(a, b), (b, c), (c, a)] {
                edges
                    .entry(edge_key(ids[u as usize], ids[v as usize]))
                    .and_modify(|e| *e = None)
                    .or_insert(Some((u, v, i)));
            }
        }
    }
    let mut selected = rim.map(|pairs| pairs.into_iter().map(|[a, b]| edge_key(a, b)).collect::<BTreeSet<_>>());
    for ((a, b), edge) in edges {
        if let Some((u, v, i)) = edge
            && selected.as_mut().is_none_or(|wanted| wanted.remove(&(a, b)))
        {
            indices.extend([[v, u, u + n], [v, u + n, v + n]]);
            parents.extend([u32::try_from(i).ok(); 2]);
            polygon_sizes.push(4);
            face_ids.push(element_id(&[a, b, lining(a), lining(b)]));
        }
    }
    if let Some(edge) = selected.and_then(|s| s.into_iter().next()) {
        return Err(format!("missing boundary edge {edge:?}"));
    }
    let point_ids = ids.iter().copied().chain(ids.iter().copied().map(lining)).collect();
    let positions = front.positions.iter().chain(back.positions.iter()).copied().collect();
    Ok(ShellPlan {
        front_vertices: n,
        front_triangles,
        front_polygons,
        point_ids,
        positions,
        indices,
        parents,
        polygon_sizes,
        face_ids,
    })
}

fn separation(from: &Mesh, to: &Mesh, offsets: &[f64]) -> Result<Value, String> {
    let project = Projector::new(to, None)?;
    let to_map = TriangleMap::new(to);
    let mut worst = Value::Null;
    let mut min = f64::INFINITY;
    let mut max = -1.;
    let keys = from.point_keys();
    let mm = f64::from(MM_PER_M);
    for (i, &p) in from.positions.iter().enumerate() {
        let hit = project.closest(p);
        let actual = f64::from(hit.distance);
        min = min.min(actual);
        let error = (actual - offsets[i].abs()).abs();
        if error > max {
            max = error;
            worst = json!({
                "point_id": keys[i],
                "opposite": to_map.anchor(hit.anchor),
                "requested_mm": offsets[i].abs() * mm,
                "actual_mm": actual * mm,
            });
        }
    }
    Ok(json!({
        "min_mm": min * mm,
        "max_abs_error_mm": max * mm,
        "worst": worst,
    }))
}

fn stable_crossings(mesh: &Mesh) -> Result<Value, String> {
    let source = surface(&mesh.positions, &mesh.indices).ok_or("invalid surface")?;
    let pairs = self_intersecting_faces(&source, 0.).crossing;
    let map = TriangleMap::new(mesh);
    let first = pairs
        .first()
        .map(|&[a, b]| [map.face_id(a as usize), map.face_id(b as usize)]);
    Ok(json!({"count": pairs.len(), "first": first}))
}

pub fn offset_report(front: &Mesh, back: &Mesh, offsets: &[f64], result: &Mesh) -> Result<Value, String> {
    let front_map = TriangleMap::new(front);
    let mut flipped = Vec::new();
    let mut collapsed = Vec::new();
    for (i, &tri) in front.indices.iter().enumerate() {
        let n = area_normal(&back.positions, tri);
        let entry = || json!({"face_id": front_map.face_id(i), "triangle": front_map.local_triangle(i)});
        if n.length_squared() == 0. {
            collapsed.push(entry());
        } else if n.dot(area_normal(&front.positions, tri)) <= 0. {
            flipped.push(entry());
        }
    }
    Ok(json!({
        "front_to_offset": separation(front, back, offsets)?,
        "offset_to_front": separation(back, front, offsets)?,
        "flipped": flipped,
        "collapsed": collapsed,
        "crossings": stable_crossings(result)?,
    }))
}

pub fn limit_thickness(mesh: &Mesh) -> Result<Value, String> {
    let skin = subd::evaluate(mesh, 1)?;
    let cage_faces = mesh.face_keys();
    let parent_face = |tri: u32| cage_faces[skin.basis.parents[tri as usize / 2]];
    let view = Mesh {
        positions: skin.positions,
        indices: skin.indices,
        regions: skin.regions,
        ..Mesh::default()
    };
    let source = surface(&view.positions, &view.indices).ok_or("invalid surface")?;
    let pairs = self_intersecting_faces(&source, 0.).crossing;
    let first = pairs.first().map(|&[a, b]| [parent_face(a), parent_face(b)]);
    let mut report = json!({
        "level": 1,
        "crossings": {"count": pairs.len(), "first": first},
    });
    for (from, to) in [("front", "lining"), ("lining", "front")] {
        let vertices: BTreeSet<_> = view.regions[from]
            .iter()
            .flat_map(|&f| view.indices[f as usize])
            .collect();
        let projector = Projector::new(&view, Some(to))?;
        let mut distances = Vec::with_capacity(vertices.len());
        let mut min = f64::INFINITY;
        let mut worst = Value::Null;
        for v in vertices {
            let p = view.positions[v as usize];
            let hit = projector.closest(p);
            let mm = f64::from(hit.distance) * f64::from(MM_PER_M);
            distances.push(mm);
            if mm < min {
                min = mm;
                worst = json!({
                    "point": p,
                    "opposite": {
                        "face_id": parent_face(hit.anchor.face),
                        "barycentric": hit.anchor.barycentric,
                    },
                });
            }
        }
        report[from] = json!({
            "min_mm": min,
            "median_mm": interpolated_percentile(&distances, 50.),
            "samples": distances.len(),
            "worst": worst,
        });
    }
    Ok(report)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn quad_corner_mesh(quad_a: [u32; 4], quad_b: [u32; 4]) -> Mesh {
        // L-shaped hinge of two quads meeting at 90 degrees along edge (1, 2).
        let positions = vec![
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [0.0, 1.0, 0.0],
            [1.0, 0.0, -1.0],
            [1.0, 1.0, -1.0],
        ];
        let indices = vec![
            [quad_a[0], quad_a[1], quad_a[2]],
            [quad_a[0], quad_a[2], quad_a[3]],
            [quad_b[0], quad_b[1], quad_b[2]],
            [quad_b[0], quad_b[2], quad_b[3]],
        ];
        Mesh {
            positions: positions.into(),
            indices: indices.into(),
            polygon_sizes: Some(vec![4, 4].into()),
            ..Mesh::default()
        }
    }

    #[test]
    fn displaced_is_invariant_to_cyclic_quad_vertex_order() {
        let mesh_a = quad_corner_mesh([0, 1, 2, 3], [1, 4, 5, 2]);
        // Cyclically shift quad_a by 1 vertex, flipping its fan triangulation diagonal.
        let mesh_b = quad_corner_mesh([1, 2, 3, 0], [1, 4, 5, 2]);

        let (out_a, _) = displaced(&mesh_a, 0.05, None).expect("offset a");
        let (out_b, _) = displaced(&mesh_b, 0.05, None).expect("offset b");
        for (i, (pa, pb)) in out_a.positions.iter().zip(out_b.positions.iter()).enumerate() {
            assert!(
                DVec3::from(pa.map(f64::from)).abs_diff_eq(DVec3::from(pb.map(f64::from)), 1e-6),
                "vertex {i} differed under cyclic quad shift: {pa:?} vs {pb:?}"
            );
        }
    }
}
