//! Ordered hit measurements along fixed directions on the bind mesh.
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
    #[serde(default)]
    all_hits: bool,
}

#[derive(Serialize)]
pub struct Measurements {
    device: String,
    hits: Hits,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Hits {
    First(Vec<Option<Hit>>),
    All(Vec<Vec<Hit>>),
}

#[derive(Serialize)]
struct Hit {
    distance_m: f64,
    anchor: Anchor,
    normal: [f64; 3],
    gradient: [f64; 3],
}

fn decode(triangles: &Triangles<'_>, direction: DVec3, row: &[Word; 8]) -> Hit {
    let [face, distance, wa, wb, wc, nx, ny, nz] = *row;
    let i = index(face);
    let normal = DVec3::from([nx, ny, nz].map(f64::from_le_bytes));
    Hit {
        distance_m: f64::from_le_bytes(distance),
        anchor: Anchor {
            face: triangles.face(i),
            barycentric: DVec3::from([wa, wb, wc].map(f64::from_le_bytes)).as_vec3().to_array(),
        },
        normal: normal.to_array(),
        // A fixed ray can only follow the normal component of the interpolated motion.
        gradient: (normal / normal.dot(direction)).to_array(),
    }
}

fn layers(triangles: &Triangles<'_>, directions: &[DVec3], words: &[Word]) -> Result<Hits, String> {
    let mut rays: Vec<Vec<Hit>> = (0..directions.len()).map(|_| Vec::new()).collect();
    let (records, rest) = words.as_chunks::<9>();
    if !rest.is_empty() {
        return Err("incomplete CUDA ray layers".into());
    }
    for &[ray, row @ ..] in records {
        let i = index(ray);
        rays[i].push(decode(triangles, directions[i], &row));
    }
    Ok(Hits::All(rays))
}

fn nearest(triangles: &Triangles<'_>, directions: &[DVec3], words: &[Word]) -> Result<Hits, String> {
    if triangles.count() == 0 {
        return Ok(Hits::First((0..directions.len()).map(|_| None).collect()));
    }
    let (records, rest) = words.as_chunks::<8>();
    if !rest.is_empty() || records.len() != directions.len() {
        return Err("incomplete CUDA ray output".into());
    }
    let hits = records
        .iter()
        .zip(directions)
        .map(|(row, &dir)| (index(row[0]) != triangles.count()).then(|| decode(triangles, dir, row)))
        .collect();
    Ok(Hits::First(hits))
}

pub(crate) fn normalized(directions: &[[f64; 3]]) -> Result<Vec<DVec3>, String> {
    directions
        .iter()
        .map(|&v| {
            DVec3::from(v)
                .try_normalize()
                .ok_or_else(|| "give nonzero ray directions".to_owned())
        })
        .collect()
}

impl Rays {
    pub fn measure(&self, mesh: &Mesh) -> Result<Measurements, String> {
        let count = self.origins_m.len();
        if self.directions.len() != count {
            return Err("give one direction per ray origin".into());
        }
        let directions = normalized(&self.directions)?;
        let triangles = Triangles::new(mesh, self.region.as_deref())?;
        let job = if self.all_hits { "ray_layers" } else { "rays" };
        let data = run(job, |out| {
            ids(out, [mesh.positions.len(), triangles.count(), count])?;
            floats(out, self.origins_m.iter().flatten().copied())?;
            floats(out, directions.iter().flat_map(DVec3::to_array))?;
            triangles.write(out)
        })?;
        let (device, bytes) = response(&data)?;
        let (words, tail) = bytes.as_chunks::<8>();
        if !tail.is_empty() {
            return Err("incomplete CUDA ray output".into());
        }
        let read = if self.all_hits { layers } else { nearest };
        let hits = read(&triangles, &directions, words)?;
        Ok(Measurements { device, hits })
    }
}
