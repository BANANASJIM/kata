//! Ordered paths along oriented mesh sections.
use crate::cuda::response;
use crate::cuda::triangles::index;
use crate::sections::{End, Planes, Query, anchor};
use glam::DVec3;
use kata_model::{Anchor, Mesh};
use serde::{Deserialize, Serialize};

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Cuts {
    #[serde(flatten)]
    plane: Planes,
    #[serde(default)]
    axes: Vec<[f64; 3]>,
    turn_m: Option<f64>,
}

#[derive(Serialize)]
pub struct Report {
    device: String,
    normal: [f64; 3],
    #[serde(skip_serializing_if = "Vec::is_empty")]
    axes: Vec<[f64; 3]>,
    #[serde(skip_serializing_if = "Option::is_none")]
    turn_m: Option<f64>,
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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    spans: Vec<[End; 2]>,
    #[serde(skip_serializing_if = "Vec::is_empty")]
    turns_rad: Vec<Option<f64>>,
}

impl Cuts {
    pub fn contours(&self, mesh: &Mesh) -> Result<Report, String> {
        if self.turn_m.is_some_and(|s| s <= 0.0) {
            return Err("give a positive arc distance for turn_m".into());
        }
        let cuts = self
            .plane
            .cut(mesh, Query::Contours(self.turn_m.unwrap_or_default()), &self.axes)?;
        let (device, bytes) = response(&cuts.data)?;
        let (mut words, tail) = bytes.as_chunks::<8>();
        let mut rows: Vec<_> = self
            .plane
            .offsets_m
            .iter()
            .map(|&offset_m| Row {
                offset_m,
                contours: Vec::new(),
            })
            .collect();
        while let &[row, count, cycle, length, area, ..] = words {
            let (path, more) = words.split_at(index(count) * 10);
            let (views, more) = more.split_at(cuts.axes.len() * 8);
            let (angles, more) = more.split_at(if self.turn_m.is_some() { index(count) } else { 0 });
            words = more;
            let (points_m, anchors) = path
                .as_chunks::<10>()
                .0
                .iter()
                .map(|&[_, _, _, _, _, x, y, z, corner, weight]| {
                    (
                        [x, y, z].map(f64::from_le_bytes),
                        anchor(corner, weight, &cuts.triangles),
                    )
                })
                .unzip();
            let spans = views
                .as_chunks::<8>()
                .0
                .iter()
                .zip(&cuts.axes)
                .map(|(&hit, &axis)| cuts.span(hit, axis))
                .collect();
            rows[cuts.order[index(row)]].contours.push(Contour {
                closed: index(cycle) != 0,
                length_m: f64::from_le_bytes(length),
                signed_area_m2: (index(cycle) != 0).then(|| f64::from_le_bytes(area)),
                points_m,
                anchors,
                spans,
                turns_rad: angles
                    .iter()
                    .map(|&word| f64::from_le_bytes(word))
                    .map(|angle| angle.is_finite().then_some(angle))
                    .collect(),
            });
        }
        if !tail.is_empty() || !words.is_empty() {
            return Err("incomplete CUDA contour output".into());
        }
        Ok(Report {
            device,
            normal: cuts.normal.to_array(),
            axes: cuts.axes.iter().map(DVec3::to_array).collect(),
            turn_m: self.turn_m,
            rows,
        })
    }
}
