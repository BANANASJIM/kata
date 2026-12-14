//! Ordered paths along oriented mesh sections.
use crate::cuda::response;
use crate::cuda::triangles::index;
pub use crate::sections::Planes;
use crate::sections::anchor;
use kata_model::{Anchor, Mesh};
use serde::Serialize;

#[derive(Serialize)]
pub struct Report {
    device: String,
    normal: [f64; 3],
    rows: Vec<Row>,
}

#[derive(Serialize)]
struct Row {
    offset_m: f64,
    contours: Vec<Contour>,
}

#[derive(Serialize)]
struct Contour {
    closed: bool,
    length_m: f64,
    signed_area_m2: Option<f64>,
    points_m: Vec<[f64; 3]>,
    anchors: Vec<Anchor>,
}

impl Planes {
    pub fn contours(&self, mesh: &Mesh) -> Result<Report, String> {
        let cuts = self.cut(mesh, "contours", &[])?;
        let (device, bytes) = response(&cuts.data)?;
        let (words, tail) = bytes.as_chunks::<8>();
        let (mut records, rest) = words.as_chunks::<10>();
        if !tail.is_empty() || !rest.is_empty() {
            return Err("incomplete CUDA contour output".into());
        }
        let mut rows: Vec<_> = self
            .offsets_m
            .iter()
            .map(|&offset_m| Row {
                offset_m,
                contours: Vec::new(),
            })
            .collect();
        while let Some(&[row, count, cycle, length, area, ..]) = records.first() {
            let (path, more) = records.split_at(index(count));
            let closed = index(cycle) != 0;
            let (points_m, anchors) = path
                .iter()
                .map(|&[_, _, _, _, _, x, y, z, corner, weight]| {
                    (
                        [x, y, z].map(f64::from_le_bytes),
                        anchor(corner, weight, &cuts.triangles),
                    )
                })
                .unzip();
            rows[cuts.order[index(row)]].contours.push(Contour {
                closed,
                length_m: f64::from_le_bytes(length),
                signed_area_m2: closed.then(|| f64::from_le_bytes(area)),
                points_m,
                anchors,
            });
            records = more;
        }
        Ok(Report {
            device,
            normal: cuts.normal.to_array(),
            rows,
        })
    }
}
