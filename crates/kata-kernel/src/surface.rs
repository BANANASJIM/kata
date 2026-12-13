use std::collections::BTreeMap;

use glam::Vec3;
use kata_model::{ANCHOR, Anchor, Attribute, Mesh, OFFSET};
use serde::Serialize;

use crate::field::Axes;
use crate::spec::point;

pub fn frame(mesh: &Mesh, anchor: Anchor) -> Result<(Vec3, Axes), String> {
    let indices = mesh
        .indices
        .get(anchor.face as usize)
        .ok_or_else(|| format!("no attachment face {}", anchor.face))?;
    let [a, b, c] = indices.map(|vertex| Vec3::from(mesh.positions[vertex as usize]));
    let bad = || format!("degenerate attachment face {}", anchor.face);
    let edge = (b - a).try_normalize().ok_or_else(bad)?;
    let across = (c - a).try_normalize().ok_or_else(bad)?;
    let cross = edge.cross(across);
    if cross.length_squared() <= f32::EPSILON.powi(2) {
        return Err(bad());
    }
    let normal = cross.normalize();
    Ok((
        point(mesh, &mesh.positions, anchor),
        Axes([edge, normal.cross(edge), normal]),
    ))
}

pub fn offset(surface: &Mesh, anchor: Anchor, at: Vec3) -> Result<Vec3, String> {
    let (foot, axes) = frame(surface, anchor)?;
    Ok(axes.local(at - foot))
}

pub fn place(surface: &Mesh, anchor: Anchor, offset: Vec3) -> Result<Vec3, String> {
    let (foot, axes) = frame(surface, anchor)?;
    Ok(foot + axes.world(offset))
}

pub fn follow(now: &Mesh, was: &Mesh, anchor: Anchor, offset: Vec3) -> Result<Vec3, String> {
    if now.indices.get(anchor.face as usize) != was.indices.get(anchor.face as usize) {
        return Err(format!("attachment face {} changed topology", anchor.face));
    }
    Ok(place(now, anchor, offset)? - place(was, anchor, offset)?)
}

#[must_use]
pub fn attachments(anchors: &[Anchor], offsets: &[Vec3]) -> [(String, Attribute); 2] {
    #[allow(clippy::cast_precision_loss)]
    let rows: Vec<f32> = anchors
        .iter()
        .flat_map(|anchor| {
            let [a, b, c] = anchor.barycentric;
            [anchor.face as f32, a, b, c]
        })
        .collect();
    [
        (
            ANCHOR.into(),
            Attribute {
                width: 4,
                values: rows.into(),
            },
        ),
        (
            OFFSET.into(),
            Attribute {
                width: 3,
                values: offsets.iter().flat_map(Vec3::to_array).collect(),
            },
        ),
    ]
}

#[must_use]
pub fn anchors(mesh: &Mesh) -> Option<Vec<(Anchor, Vec3)>> {
    let (anchors, offsets) = (mesh.attributes.get(ANCHOR)?, mesh.attributes.get(OFFSET)?);
    if anchors.width != 4 || offsets.width != 3 {
        return None;
    }
    Some(
        anchors
            .values
            .chunks(anchors.width)
            .zip(offsets.values.chunks(offsets.width))
            .map(|(anchor, offset)| {
                #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
                let face = anchor[0] as u32;
                (
                    Anchor {
                        face,
                        barycentric: [anchor[1], anchor[2], anchor[3]],
                    },
                    Vec3::new(offset[0], offset[1], offset[2]),
                )
            })
            .collect(),
    )
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize)]
pub struct Contact {
    pub vertex: u32,
    pub face: u32,
}

fn distance(p: Vec3, [a, b, c]: [Vec3; 3]) -> f32 {
    let (ab, ac, ap) = (b - a, c - a, p - a);
    let (d1, d2) = (ab.dot(ap), ac.dot(ap));
    if d1 <= 0.0 && d2 <= 0.0 {
        return p.distance(a);
    }
    let bp = p - b;
    let (d3, d4) = (ab.dot(bp), ac.dot(bp));
    if d3 >= 0.0 && d4 <= d3 {
        return p.distance(b);
    }
    let cp = p - c;
    let (d5, d6) = (ab.dot(cp), ac.dot(cp));
    if d6 >= 0.0 && d5 <= d6 {
        return p.distance(c);
    }
    let vc = d1.mul_add(d4, -(d3 * d2));
    if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
        return p.distance(a + ab * (d1 / (d1 - d3)));
    }
    let vb = d5.mul_add(d2, -(d1 * d6));
    if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
        return p.distance(a + ac * (d2 / (d2 - d6)));
    }
    let va = d3.mul_add(d6, -(d5 * d4));
    if va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0 {
        return p.distance(b + (c - b) * ((d4 - d3) / ((d4 - d3) + (d5 - d6))));
    }
    let total = va + vb + vc;
    p.distance(a + ab * (vb / total) + ac * (vc / total))
}

fn corners(positions: &[Vec3], face: [u32; 3]) -> [Vec3; 3] {
    face.map(|vertex| positions[vertex as usize])
}

#[must_use]
pub fn gap(mesh: &Mesh, morph: usize, contact: &Contact) -> f32 {
    let target = |v: u32| {
        let i = v as usize;
        Vec3::from(mesh.positions[i]) + Vec3::from(mesh.morphs[morph].1.positions[i])
    };
    distance(target(contact.vertex), mesh.indices[contact.face as usize].map(target))
}

fn targets(mesh: &Mesh, morph: usize) -> Vec<Vec3> {
    mesh.positions
        .iter()
        .zip(mesh.morphs[morph].1.positions.iter())
        .map(|(&p, &d)| Vec3::from(p) + Vec3::from(d))
        .collect()
}

#[must_use]
pub fn contacts(mesh: &Mesh, morph: usize, within: f32, twins: &[u32]) -> Vec<Contact> {
    let rest: Vec<Vec3> = mesh.positions.iter().copied().map(Vec3::from).collect();
    let targets = targets(mesh, morph);
    let mut used = vec![false; mesh.positions.len()];
    for &v in mesh.indices.as_flattened() {
        used[v as usize] = true;
    }
    let active: Vec<u32> = (0_u32..)
        .zip(mesh.morphs[morph].1.positions.iter())
        .filter(|(v, delta)| used[*v as usize] && Vec3::from(**delta) != Vec3::ZERO)
        .map(|(vertex, _)| vertex)
        .collect();
    if active.is_empty() {
        return Vec::new();
    }
    let (low, high) = active
        .iter()
        .fold((Vec3::INFINITY, Vec3::NEG_INFINITY), |(low, high), &v| {
            (low.min(targets[v as usize]), high.max(targets[v as usize]))
        });
    let bounds = |face: [u32; 3]| {
        let [a, b, c] = corners(&targets, face);
        (a.min(b).min(c) - within, a.max(b).max(c) + within)
    };
    let near: Vec<(u32, (Vec3, Vec3))> = (0_u32..)
        .zip(mesh.indices.iter())
        .map(|(face, &corners)| (face, bounds(corners)))
        .filter(|(_, (min, max))| min.cmple(high).all() && max.cmpge(low).all())
        .collect();
    if near.is_empty() {
        return Vec::new();
    }
    #[allow(clippy::cast_precision_loss)]
    let size = near
        .iter()
        .map(|(_, (min, max))| (*max - *min).max_element())
        .sum::<f32>()
        / near.len() as f32;
    #[allow(clippy::cast_possible_truncation)]
    let cell = |p: Vec3| (p / size).floor().as_ivec3();
    let mut grid: BTreeMap<[i32; 3], Vec<u32>> = BTreeMap::new();
    for &(face, (min, max)) in &near {
        let (from, to) = (cell(min), cell(max));
        for x in from.x..=to.x {
            for y in from.y..=to.y {
                for z in from.z..=to.z {
                    grid.entry([x, y, z]).or_default().push(face);
                }
            }
        }
    }
    active
        .into_iter()
        .filter_map(|vertex| {
            let p = targets[vertex as usize];
            let own = twins[vertex as usize];
            let face = grid.get(&cell(p).to_array())?.iter().copied().find(|&face| {
                let indices = mesh.indices[face as usize];
                !indices.iter().any(|&corner| twins[corner as usize] == own)
                    && distance(p, corners(&targets, indices)) <= within
                    && distance(rest[vertex as usize], corners(&rest, indices)) > within
            })?;
            Some(Contact { vertex, face })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn follow_is_exact_on_unchanged_faces_and_preserves_offset_length() {
        let mesh = Mesh {
            positions: [[0., 0., 0.], [1., 0., 0.], [0., 1., 0.]].into(),
            indices: [[0, 1, 2]].into(),
            ..Mesh::default()
        };
        let anchor = Anchor {
            face: 0,
            barycentric: [0.2, 0.3, 0.5],
        };
        let offset = Vec3::new(0.001, 0.005, 0.003);
        assert_eq!(
            follow(&mesh, &mesh, anchor, offset)
                .expect("unchanged")
                .to_array()
                .map(f32::to_bits),
            [0; 3]
        );
        let stretched = Mesh {
            positions: [[0., 0., 0.], [0., 2., 0.], [-1., 0., 0.]].into(),
            ..mesh.clone()
        };
        let moved = place(&stretched, anchor, offset).expect("stretch");
        assert!(moved.abs_diff_eq(Vec3::new(-0.505, 0.601, 0.003), 1e-6));
        let collapsed = Mesh {
            positions: [[0.; 3]; 3].into(),
            ..mesh.clone()
        };
        assert!(follow(&collapsed, &mesh, anchor, offset).is_err());
    }
}
