//! Plane ordering and mesh selection shared by the CUDA section measurements.
use crate::cuda::triangles::{Triangles, Word, index};
use crate::cuda::{floats, ids, run};
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Planes {
    origin: [f64; 3],
    normal: [f64; 3],
    pub offsets_m: Vec<f64>,
    region: Option<String>,
}

pub struct Sections<'a> {
    pub triangles: Triangles<'a>,
    pub normal: DVec3,
    pub order: Vec<usize>,
    pub data: Vec<u8>,
    pub axes: Vec<DVec3>,
}

#[derive(Clone, Copy)]
pub enum Query {
    Spans,
    Contours(f64),
}

impl Planes {
    pub(crate) fn cut<'a>(&self, mesh: &'a Mesh, query: Query, supplied: &[[f64; 3]]) -> Result<Sections<'a>, String> {
        let direction = DVec3::from(self.normal);
        let normal = direction.try_normalize().ok_or("give a nonzero plane normal")?;
        let axes = supplied
            .iter()
            .map(|&axis| {
                direction
                    .cross(axis.into())
                    .cross(normal)
                    .try_normalize()
                    .ok_or("give each axis a nonzero projection into the plane")
            })
            .collect::<Result<Vec<_>, _>>()?;
        let triangles = Triangles::new(mesh, self.region.as_deref())?;
        let mut order: Vec<_> = (0..self.offsets_m.len()).collect();
        order.sort_unstable_by(|&a, &b| self.offsets_m[a].total_cmp(&self.offsets_m[b]));
        let job = match query {
            Query::Spans => "spans",
            Query::Contours(_) => "contours",
        };
        let data = run(job, |out| {
            if let Query::Contours(distance) = query {
                floats(out, [distance])?;
            }
            ids(out, [mesh.positions.len(), triangles.count(), order.len()])?;
            floats(out, self.origin)?;
            floats(out, normal.to_array())?;
            ids(out, [axes.len()])?;
            floats(out, axes.iter().flat_map(DVec3::to_array))?;
            floats(out, order.iter().map(|&i| self.offsets_m[i]))?;
            triangles.write(out)
        })?;
        Ok(Sections {
            triangles,
            normal,
            order,
            data,
            axes,
        })
    }
}

pub fn anchor(edge: Word, weight: Word, triangles: &Triangles<'_>) -> Anchor {
    let edge = index(edge);
    let corner = edge % 3;
    let mut weights = DVec3::ZERO;
    let t = f64::from_le_bytes(weight);
    weights[corner] = 1. - t;
    weights[(corner + 1) % 3] = t;
    Anchor {
        face: triangles.face(edge / 3),
        barycentric: weights.as_vec3().to_array(),
    }
}

#[derive(Serialize)]
pub struct End {
    at_m: f64,
    anchor: Anchor,
    corner: usize,
    gradient: [f64; 3],
}

fn endpoint([at, edge, weight, slope]: [Word; 4], triangles: &Triangles<'_>, axis: DVec3, normal: DVec3) -> End {
    End {
        at_m: f64::from_le_bytes(at),
        anchor: anchor(edge, weight, triangles),
        corner: index(edge) % 3,
        // At a fixed cut the intersection slides back along the active edge.
        gradient: (axis - normal * f64::from_le_bytes(slope)).to_array(),
    }
}

impl Sections<'_> {
    pub(crate) fn span(&self, [lo, el, wl, sl, hi, eh, wh, sh]: [Word; 8], axis: DVec3) -> [End; 2] {
        let end = |hit| endpoint(hit, &self.triangles, axis, self.normal);
        [end([lo, el, wl, sl]), end([hi, eh, wh, sh])]
    }
}
