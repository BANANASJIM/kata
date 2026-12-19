use super::plan::{Plan, sides};
use crate::project::Projector;
use glam::Vec3;
use kata_model::{Mesh, element_id};
use serde_json::json;
use std::collections::{BTreeMap, BTreeSet};

// Advance both sides whenever possible. Among paths with the fewest triangles,
// minimize squared lengths of the new transverse edges.
pub(super) fn bridge(plan: &mut Plan<'_>, a: &[u32], b: &[u32], closed: bool, parents: &[usize]) {
    let m = a.len() - usize::from(!closed);
    let n = b.len() - usize::from(!closed);
    let mut cost = vec![vec![f32::INFINITY; n + 1]; m + 1];
    let mut path = vec![vec![(0, 0); n + 1]; m + 1];
    let at = |i: usize, j: usize| [a[i % a.len()], b[j % b.len()]];
    cost[0][0] = 0.;
    for i in 0..=m {
        for j in 0..=n {
            for (x, y) in [(1, 1), (usize::from(m > n), usize::from(n > m))] {
                if i < x || j < y || x + y == 0 {
                    continue;
                }
                let [p, q] = at(i, j).map(|k| Vec3::from(plan.positions[k as usize]));
                let v = cost[i - x][j - y] + p.distance_squared(q);
                if v < cost[i][j] {
                    cost[i][j] = v;
                    path[i][j] = (i - x, j - y);
                }
            }
        }
    }
    let (mut i, mut j) = (m, n);
    while i + j > 0 {
        let (x, y) = path[i][j];
        let [p, q] = at(x, y);
        let [r, s] = at(i, j);
        let mut face = vec![p];
        if i != x {
            face.push(r);
        }
        if j != y {
            face.push(s);
        }
        face.push(q);
        plan.add(face, &[parents[x % m]]);
        (i, j) = (x, y);
    }
}

fn boundary(polys: &[Vec<u32>], internal: impl Fn([u32; 2]) -> Result<(), String>) -> Result<Vec<u32>, String> {
    let mut edges = BTreeSet::new();
    for poly in polys {
        for [a, b] in sides(poly) {
            if edges.remove(&[b, a]) {
                internal([a, b])?;
            } else {
                edges.insert([a, b]);
            }
        }
    }
    let mut next: BTreeMap<_, _> = edges.iter().copied().map(Into::into).collect();
    let mut row = vec![*next.keys().next().ok_or("patch has no border")?];
    while let Some(i) = next.remove(row.last().expect("first vertex")) {
        if i == row[0] && edges.len() == row.len() {
            return Ok(row);
        }
        row.push(i);
    }
    Err("give a consistently wound patch with one simple border, clear of UV seams".into())
}

fn selection(plan: &Plan<'_>, ids: &[usize]) -> Result<Vec<Vec<u32>>, String> {
    if ids.is_empty() {
        return Err("select polygons".into());
    }
    ids.iter()
        .map(|&i| {
            plan.faces
                .get(i)
                .map(|p| p.corners.clone())
                .ok_or_else(|| format!("no polygon {i}"))
        })
        .collect()
}

pub fn replace(plan: &mut Plan<'_>, ids: &[usize], points: &[[f32; 3]], faces: &[Vec<u32>]) -> Result<(), String> {
    let old = selection(plan, ids)?;
    let outer = boundary(&old, |edge| plan.check_seam(edge))?;
    if faces
        .iter()
        .any(|f| f.len() < 3 || f.iter().any(|&i| i as usize >= points.len()))
    {
        return Err("invalid template polygon".into());
    }
    let inner = boundary(faces, |_| Ok(()))?;
    let mut source = Mesh {
        positions: plan.old.positions.clone().into(),
        ..Mesh::default()
    };
    let mut owners = Vec::new();
    let mut tris = Vec::new();
    for &i in ids {
        plan.remove(i)?;
        for tri in super::fan(&plan.faces[i].corners) {
            tris.push(tri);
            owners.push(i);
        }
    }
    source.indices = tris.into();
    let proj = Projector::new(&source, None)?;
    let step = element_id(&[plan.step, plan.old.face_ids[ids[0]]]);
    let map: Vec<_> = points
        .iter()
        .enumerate()
        .map(|(i, &p)| {
            let hit = proj.closest(p).anchor;
            let rows = source.indices[hit.face as usize]
                .into_iter()
                .zip(hit.barycentric)
                .collect();
            plan.point(rows, element_id(&[step, i as u64]), p)
        })
        .collect();
    for f in faces {
        let p: Vec3 = f.iter().map(|&i| Vec3::from(points[i as usize])).sum::<Vec3>() / f.len() as f32;
        let parent = owners[proj.closest(p.to_array()).anchor.face as usize];
        plan.add(f.iter().map(|&i| map[i as usize]).collect(), &[parent]);
    }
    let mut rim: Vec<_> = inner.iter().map(|&i| map[i as usize]).collect();
    let start = Vec3::from(plan.positions[outer[0] as usize]);
    let distance = |v: u32| start.distance_squared(plan.positions[v as usize].into());
    let k = (0..rim.len())
        .min_by(|&i, &j| distance(rim[i]).total_cmp(&distance(rim[j])))
        .expect("closed rim");
    rim.rotate_left(k);
    let parents: Vec<_> = sides(&outer)
        .map(|e| {
            *ids.iter()
                .find(|&&i| sides(&plan.faces[i].corners).any(|p| p == e))
                .expect("boundary face")
        })
        .collect();
    bridge(plan, &outer, &rim, true, &parents);
    Ok(())
}

pub fn layer(plan: &mut Plan<'_>, ids: &[usize], offset: [f32; 3]) -> Result<(), String> {
    let polys = selection(plan, ids)?;
    let name = plan.region.as_ref().expect("layer region");
    let step = element_id(&[plan.step, element_id(&name.bytes().map(u64::from).collect::<Vec<_>>())]);
    let mut map = BTreeMap::new();
    let selected: BTreeSet<_> = polys.iter().flatten().copied().collect();
    for i in selected {
        let p = Vec3::from(plan.positions[i as usize]) + Vec3::from(offset);
        let id = element_id(&[step, plan.ids[i as usize]]);
        map.insert(i, plan.point(vec![(i, 1.)], id, p.to_array()));
    }
    for (&i, poly) in ids.iter().zip(&polys) {
        plan.add(poly.iter().map(|v| map[v]).collect(), &[i]);
    }
    plan.details["copies"] = json!(
        map.into_iter()
            .map(|(a, b)| [plan.ids[a as usize], plan.ids[b as usize]])
            .collect::<Vec<_>>()
    );
    Ok(())
}
