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

pub(super) fn describe(face: &Mesh, openings: &[Opening]) -> Value {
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

pub(super) fn identify(wall: &mut Mesh, face: &Mesh, openings: &[Opening]) {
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

pub(super) fn drivers(mesh: &Mesh, openings: &[Opening]) -> Result<std::collections::BTreeMap<String, String>, Error> {
    use crate::core::structure::{self, Binding};
    let keys = mesh.point_keys();
    let mut drivers = std::collections::BTreeMap::new();
    for (index, step) in mesh
        .recipe
        .iter()
        .enumerate()
        .filter(|(_, step)| step.op == structure::BIND)
    {
        let binding = Binding::read(step)?;
        for o in openings {
            let rim = o
                .ring()
                .into_iter()
                .map(|v| keys[v])
                .collect::<std::collections::BTreeSet<_>>();
            if binding.stations.iter().all(|s| rim.contains(&s.id)) {
                drivers.insert(o.side.to_owned(), step.name(index));
            }
        }
    }
    Ok(drivers)
}

impl Eye<'_> {
    pub fn basis(&self, ids: &[usize], u: &[f64]) -> Vec<Vec<f64>> {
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

    pub fn fitted(&self, ids: &[usize], upper: bool) -> Result<Vec<DVec3>, Error> {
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
        // Fit a common globe to both corners. A tilted socket must not tip
        // the iris just because one lid projects farther forward than the other.
        let a = points[0];
        let b = points[ids.len() - 1];
        let depth = d.corner_recess * self.o.spacing / self.o.width;
        if let Some(shape) = d.anatomy.as_ref().filter(|a| a.cap) {
            let inner = a - DVec3::Z * d.socket_depth;
            let outer = b.truncate().extend(inner.z - depth);
            let cap = super::cap::Cap::through(inner, outer, shape.lid_radius);
            if !cap.center.is_finite() || cap.center.z >= inner.z.min(outer.z) {
                return Err(input("anatomy.lid_radius must cover both corners"));
            }
            for (p, &s) in points.iter_mut().zip(&t) {
                p.z = cap.front(p.truncate(), 0.);
                if upper {
                    p.z += d.lid_overhang * (s * std::f64::consts::PI).sin();
                }
            }
            return Ok(points);
        }
        let chord = b.truncate() - a.truncate();
        let sag = |p: DVec3| {
            d.anatomy.as_ref().map_or_else(
                || self.sag(p.truncate() - glam::DVec2::new(d.iris_out, d.iris_up)),
                |shape| shape.sag(p.truncate()),
            )
        };
        let slope = sag(b) - sag(a) - depth;
        let pole = a.z + sag(a) - d.socket_depth;
        for (p, &s) in points.iter_mut().zip(&t) {
            let along = if d.anatomy.is_some() {
                (p.x - a.x) / chord.x
            } else {
                (p.truncate() - a.truncate()).dot(chord) / chord.length_squared()
            };
            p.z = pole + slope * along - sag(*p);
            if upper {
                p.z += d.lid_overhang * (s * std::f64::consts::PI).sin();
            }
        }
        Ok(points)
    }
}
