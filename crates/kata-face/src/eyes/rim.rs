use glam::DVec3;
use kata_lib::subd::{
    Settings,
    curve::{self, Curve},
};
use kata_model::Mesh;
use serde_json::{Value, json};

use super::{frame::Eye, opening::Opening};
use crate::{Error, input};

fn arc(points: impl Iterator<Item = (String, DVec3)>) -> Curve {
    let mut order = Vec::new();
    let mut controls = std::collections::BTreeMap::new();
    for (name, p) in points {
        controls.insert(name.clone(), p.to_array());
        order.push(name);
    }
    Curve {
        order,
        controls,
        closed: false,
        linear: false,
        tangents: None,
    }
}

#[must_use]
pub fn describe(face: &Mesh, openings: &[Opening]) -> Value {
    let keys = face.point_keys();
    let mut arcs = json!({});
    for o in openings {
        for (edge, ids) in [("upper", &o.upper), ("lower", &o.lower)] {
            let path = arc(ids
                .iter()
                .map(|&v| (keys[v].to_string(), DVec3::from(face.positions[v].map(f64::from)))));
            arcs[format!("eye.{}.{edge}", o.side)] = json!(path);
        }
    }
    arcs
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
        let curve = arc(ids.iter().map(|&v| (v.to_string(), self.xyz[v])));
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

    pub(super) fn fitted(&self, ids: &[usize], upper: bool) -> Result<Vec<DVec3>, Error> {
        let d = self.d;
        let mut points: Vec<_> = ids.iter().map(|&v| self.xyz[v]).collect();
        let t = curve::chord(&points.iter().map(DVec3::to_array).collect::<Vec<_>>(), false).map_err(input)?;
        if let Some(contour) = &d.contour {
            let trace = if upper { &contour.upper } else { &contour.lower };
            let curve = arc(trace
                .iter()
                .enumerate()
                .map(|(i, &[x, y])| (i.to_string(), DVec3::new(x, y, 0.))));
            let path = curve.path().map_err(input)?;
            let table = path.arc(Settings::default().feature_m / self.o.width).map_err(input)?;
            let inner = points[0].z - d.socket_depth;
            let depth = contour.recess.as_ref().map(|r| if upper { &r.upper } else { &r.lower });
            for (p, &s) in points.iter_mut().zip(&t) {
                // The front arc owns correspondence. Changing depth must not slide a control in XY.
                let u = table.parameter(s * table.length()).map_err(input)?;
                let q = path.point(u);
                p.x = q.x;
                p.y = q.y;
                if let Some(z) = depth {
                    p.z = inner - path.row(u).iter().map(|&(i, weight)| z[i] * weight).sum::<f64>();
                }
            }
            if depth.is_some() {
                return Ok(points);
            }
        }
        self.support.fit_rim(&mut points, d, self.o, upper, &t)?;
        Ok(points)
    }
}
