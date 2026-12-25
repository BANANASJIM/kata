use glam::DVec3;
use kata_lib::subd::curve::Curve;
use kata_model::{Anchor, Mesh};

use super::{frame::Eye, opening::Opening};

/// A smooth line through points in order.
pub(super) fn arc(points: &[DVec3]) -> Curve {
    let order: Vec<_> = (0..points.len()).map(|i| i.to_string()).collect();
    Curve {
        controls: order.iter().cloned().zip(points.iter().map(DVec3::to_array)).collect(),
        order,
        closed: false,
        linear: false,
        tangents: None,
    }
}

/// Name both lid edges on the face, inner to outer: `eye.L.upper.00`, `eye.L.upper.01` and so on.
pub fn name(face: &mut Mesh, openings: &[Opening]) {
    let mut first = std::collections::HashMap::new();
    for (face, tri) in (0..).zip(face.indices.iter()) {
        for (corner, &v) in tri.iter().enumerate() {
            first.entry(v as usize).or_insert((face, corner));
        }
    }
    for o in openings {
        for (edge, ids) in [("upper", &o.upper), ("lower", &o.lower)] {
            let stem = format!("eye.{}.{edge}.", o.side);
            let numbered = |key: &str| {
                key.strip_prefix(&stem)
                    .is_some_and(|n| n.bytes().all(|b| b.is_ascii_digit()))
            };
            face.landmarks.retain(|key, _| !numbered(key));
            for (i, v) in ids.iter().enumerate() {
                let (face_row, corner) = first[v];
                let mut barycentric = [0.; 3];
                barycentric[corner] = 1.;
                let anchor = Anchor {
                    face: face_row,
                    barycentric,
                };
                face.landmarks.insert(format!("{stem}{i:02}"), anchor);
            }
        }
    }
}

pub fn identify(wall: &mut Mesh, face: &Mesh, openings: &[Opening]) {
    use kata_model::element_id;
    let keys = face.point_keys();
    let mut ids = Vec::new();
    for o in openings {
        let ring = o.ring();
        for row in 0..3 {
            ids.extend(
                ring.iter()
                    .map(|&v| element_id(&[u64::from_le_bytes(*b"lid_wall"), row, keys[v]])),
            );
        }
    }
    wall.face_ids = Some(
        wall.indices
            .iter()
            .map(|triangle| element_id(&triangle.map(|v| ids[v as usize])))
            .collect(),
    );
    wall.point_ids = Some(ids.into());
}

impl Eye<'_> {
    pub(super) fn basis(&self, ids: &[usize], u: &[f64]) -> Vec<Vec<f64>> {
        let curve = arc(&ids.iter().map(|&v| self.xyz[v]).collect::<Vec<_>>());
        let path = curve.path().expect("distinct vertices on a lid arc");
        u.iter()
            .map(|&t| {
                let mut row = vec![0.; ids.len()];
                for (i, w) in path.row(t) {
                    row[i] = w;
                }
                row
            })
            .collect()
    }
}
