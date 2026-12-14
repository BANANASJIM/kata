//! First-hit measurements along fixed directions on the bind mesh.
use crate::cuda::triangles::{Triangles, Word, index};
use crate::cuda::{floats, ids, response, run};
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Rays {
    origins_m: Vec<[f64; 3]>,
    directions: Vec<[f64; 3]>,
    region: Option<String>,
}

#[derive(Serialize)]
pub struct Measurements {
    device: String,
    hits: Vec<Option<Hit>>,
}

#[derive(Serialize)]
struct Hit {
    distance_m: f64,
    anchor: Anchor,
    normal: [f64; 3],
    gradient: [f64; 3],
}

fn decode(triangles: &Triangles<'_>, direction: DVec3, row: &[Word; 8]) -> Option<Hit> {
    let [face, distance, wa, wb, wc, nx, ny, nz] = *row;
    let i = index(face);
    if i == triangles.count() {
        return None;
    }
    let normal = DVec3::from([nx, ny, nz].map(f64::from_le_bytes));
    Some(Hit {
        distance_m: f64::from_le_bytes(distance),
        anchor: Anchor {
            face: triangles.face(i),
            barycentric: DVec3::from([wa, wb, wc].map(f64::from_le_bytes)).as_vec3().to_array(),
        },
        normal: normal.to_array(),
        // A fixed ray can only follow the normal component of the interpolated motion.
        gradient: (normal / normal.dot(direction)).to_array(),
    })
}

impl Rays {
    pub fn measure(&self, mesh: &Mesh) -> Result<Measurements, String> {
        let count = self.origins_m.len();
        if self.directions.len() != count {
            return Err("give one direction per ray origin".into());
        }
        let directions = self
            .directions
            .iter()
            .map(|&v| DVec3::from(v).try_normalize().ok_or("give nonzero ray directions"))
            .collect::<Result<Vec<_>, _>>()?;
        let triangles = Triangles::new(mesh, self.region.as_deref())?;
        let data = run("rays", |out| {
            ids(out, [mesh.positions.len(), triangles.count(), count])?;
            floats(out, self.origins_m.iter().flatten().copied())?;
            floats(out, directions.iter().flat_map(DVec3::to_array))?;
            triangles.write(out)
        })?;
        let (device, bytes) = response(&data)?;
        if triangles.count() == 0 {
            return Ok(Measurements {
                device,
                hits: (0..count).map(|_| None).collect(),
            });
        }
        let (words, tail) = bytes.as_chunks::<8>();
        let (records, rest) = words.as_chunks::<8>();
        if !tail.is_empty() || !rest.is_empty() || records.len() != count {
            return Err("incomplete CUDA ray output".into());
        }
        let hits = records
            .iter()
            .zip(directions)
            .map(|(row, dir)| decode(&triangles, dir, row))
            .collect();
        Ok(Measurements { device, hits })
    }
}
