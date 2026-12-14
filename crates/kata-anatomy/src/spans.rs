//! Project parallel mesh sections onto one measurement axis.
use crate::cuda::{floats, ids, response, run};
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuts {
    origin: [f64; 3],
    normal: [f64; 3],
    axis: [f64; 3],
    offsets_m: Vec<f64>,
    region: Option<String>,
}

#[derive(Serialize)]
pub struct Profile {
    device: String,
    normal: [f64; 3],
    axis: [f64; 3],
    rows: Vec<Row>,
}

#[derive(Serialize)]
struct Row {
    offset_m: f64,
    spans: Vec<[End; 2]>,
}

#[derive(Serialize)]
struct End {
    at_m: f64,
    anchor: Anchor,
    corner: usize,
}

type Word = [u8; 8];

fn index(word: Word) -> usize {
    usize::try_from(u64::from_le_bytes(word)).expect("index into input array")
}

fn endpoint([at, edge, weight]: [Word; 3], selected: Option<&[u32]>) -> End {
    let edge = index(edge);
    let corner = edge % 3;
    let face = selected.map_or_else(|| u32::try_from(edge / 3).expect("mesh index"), |s| s[edge / 3]);
    let mut weights = DVec3::ZERO;
    let t = f64::from_le_bytes(weight);
    weights[corner] = 1. - t;
    weights[(corner + 1) % 3] = t;
    End {
        at_m: f64::from_le_bytes(at),
        anchor: Anchor {
            face,
            barycentric: weights.as_vec3().to_array(),
        },
        corner,
    }
}

impl Cuts {
    pub fn measure(&self, mesh: &Mesh) -> Result<Profile, String> {
        let direction = DVec3::from(self.normal);
        let normal = direction.try_normalize().ok_or("give a nonzero plane normal")?;
        let axis = direction
            .cross(self.axis.into())
            .cross(normal)
            .try_normalize()
            .ok_or("give an axis with a nonzero projection into the plane")?;
        let selected = self
            .region
            .as_ref()
            .map(|name| {
                mesh.regions
                    .get(name)
                    .map(|r| &r[..])
                    .ok_or_else(|| format!("no region {name}"))
            })
            .transpose()?;
        let mut order: Vec<_> = (0..self.offsets_m.len()).collect();
        order.sort_unstable_by(|&a, &b| self.offsets_m[a].total_cmp(&self.offsets_m[b]));
        let data = run("spans", |out| {
            let count = selected.map_or(mesh.indices.len(), <[u32]>::len);
            ids(out, [mesh.positions.len(), count, order.len()])?;
            floats(out, self.origin)?;
            floats(out, normal.to_array())?;
            floats(out, axis.to_array())?;
            floats(out, order.iter().map(|&i| self.offsets_m[i]))?;
            floats(out, mesh.positions.iter().flatten().copied().map(f64::from))?;
            ids(
                out,
                (0..count).flat_map(|i| mesh.indices[selected.map_or(i, |s| s[i] as usize)].map(|x| x as usize)),
            )
        })?;
        let (device, bytes) = response(&data)?;
        let (words, tail) = bytes.as_chunks::<8>();
        let (records, rest) = words.as_chunks::<7>();
        if !tail.is_empty() || !rest.is_empty() {
            return Err("incomplete CUDA section output".into());
        }
        let mut rows: Vec<_> = self
            .offsets_m
            .iter()
            .map(|&offset_m| Row {
                offset_m,
                spans: Vec::new(),
            })
            .collect();
        for &[row, a, b, c, d, e, f] in records {
            let i = order[index(row)];
            rows[i]
                .spans
                .push([endpoint([a, b, c], selected), endpoint([d, e, f], selected)]);
        }
        Ok(Profile {
            device,
            normal: normal.to_array(),
            axis: axis.to_array(),
            rows,
        })
    }
}
