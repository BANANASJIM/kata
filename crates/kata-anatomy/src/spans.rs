//! Project parallel mesh sections onto transverse measurement axes.
use crate::cuda::response;
use crate::cuda::triangles::{Triangles, Word, index};
use crate::sections::{Planes, anchor};
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuts {
    #[serde(flatten)]
    plane: Planes,
    axis: Option<[f64; 3]>,
    axes: Option<Vec<[f64; 3]>>,
}

#[derive(Serialize)]
pub struct Profile {
    device: String,
    normal: [f64; 3],
    #[serde(flatten)]
    views: Views,
}

#[derive(Serialize)]
#[serde(untagged)]
enum Views {
    One(Projection),
    Many { profiles: Vec<Projection> },
}

#[derive(Serialize)]
struct Projection {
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

impl Cuts {
    pub fn measure(&self, mesh: &Mesh) -> Result<Profile, String> {
        let supplied = match (&self.axis, &self.axes) {
            (Some(axis), None) => std::slice::from_ref(axis),
            (None, Some(axes)) if !axes.is_empty() => axes.as_slice(),
            _ => return Err("give either axis or a nonempty list of axes".into()),
        };
        let cuts = self.plane.cut(mesh, "spans", supplied)?;
        let axes = &cuts.axes;
        let normal = cuts.normal;
        let order = &cuts.order;
        let (device, bytes) = response(&cuts.data)?;
        let (words, tail) = bytes.as_chunks::<8>();
        let (records, rest) = words.as_chunks::<9>();
        if !tail.is_empty() || !rest.is_empty() {
            return Err("incomplete CUDA section output".into());
        }
        let mut profiles: Vec<_> = axes
            .iter()
            .map(|axis| Projection {
                axis: axis.to_array(),
                rows: self
                    .plane
                    .offsets_m
                    .iter()
                    .map(|&offset_m| Row {
                        offset_m,
                        spans: Vec::new(),
                    })
                    .collect(),
            })
            .collect();
        for &[row, a, b, c, d, e, f, g, h] in records {
            let slot = index(row);
            let view = slot / order.len();
            let i = order[slot % order.len()];
            let end = |hit| endpoint(hit, &cuts.triangles, axes[view], normal);
            profiles[view].rows[i]
                .spans
                .push([end([a, b, c, d]), end([e, f, g, h])]);
        }
        let views = if self.axis.is_some() {
            Views::One(profiles.remove(0))
        } else {
            Views::Many { profiles }
        };
        Ok(Profile {
            device,
            normal: normal.to_array(),
            views,
        })
    }
}
