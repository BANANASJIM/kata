//! Material coordinates are independent of vertex order and texture islands.
use kata_model::{Mesh, SemanticPath, element_id};
use serde::{Deserialize, Serialize};

#[derive(Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Wall {
    Outer,
    Inner,
}

#[derive(Serialize, Deserialize)]
pub struct Station {
    pub name: SemanticPath,
    pub wall: Wall,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub segment: Option<usize>,
    pub u: f32,
    pub v: f32,
}

pub struct Grid {
    pub name: SemanticPath,
    pub wall: Wall,
    pub segments: Option<usize>,
    pub steps: u16,
    pub columns: u16,
}

/// The grid holding a vertex and its row and column there, in a mesh that lists its samples in this order.
#[must_use]
pub fn locate(grids: &[Grid], vertex: usize) -> Option<(&Grid, [usize; 2])> {
    let mut index = vertex;
    for grid in grids {
        let columns = usize::from(grid.columns);
        let count = (grid.segments.unwrap_or(1) * usize::from(grid.steps) + 1) * columns;
        if index < count {
            return Some((grid, [index / columns, index % columns]));
        }
        index -= count;
    }
    None
}

impl Grid {
    /// A rail joint belongs to the next segment, except at the tip.
    pub fn samples(&self) -> impl Iterator<Item = Station> {
        let steps = usize::from(self.steps);
        (0..=self.segments.unwrap_or(1) * steps).flat_map(move |row| {
            let segment = self.segments.map(|n| (row / steps).min(n - 1));
            let within = u16::try_from(row - segment.unwrap_or(0) * steps).expect("one interval");
            (0..self.columns).map(move |col| Station {
                name: self.name.clone(),
                wall: self.wall,
                segment,
                u: f32::from(col) / f32::from(self.columns - 1),
                v: f32::from(within) / f32::from(self.steps),
            })
        })
    }

    /// Test a recorded station without enumerating a proposed grid.
    #[must_use]
    pub fn contains(&self, point: &Station) -> bool {
        let sampled = |value: f32, intervals: u16| {
            let n = f32::from(intervals);
            ((value * n).round() / n).to_bits() == value.to_bits()
        };
        let segment = match (point.segment, self.segments) {
            (None, None) => true,
            (Some(i), Some(n)) => i < n && (point.v < 1. || i + 1 == n),
            _ => false,
        };
        self.name == point.name
            && self.wall == point.wall
            && segment
            && sampled(point.u, self.columns - 1)
            && sampled(point.v, self.steps)
    }
}

#[must_use]
pub fn station_id(name: &str, wall: Wall, segment: Option<usize>, u: f32, v: f32) -> u64 {
    let name = name.bytes().fold(0, |id, b| element_id(&[id, u64::from(b)]));
    element_id(&[
        name,
        u64::from(wall == Wall::Inner),
        segment.map_or(0, |s| s as u64 + 1),
        u64::from(u.to_bits()),
        u64::from(v.to_bits()),
    ])
}

impl Station {
    #[must_use]
    pub fn id(&self) -> u64 {
        station_id(self.name.as_str(), self.wall, self.segment, self.u, self.v)
    }
}

pub fn identify(mesh: &mut Mesh, samples: impl IntoIterator<Item = u64>) {
    let ids: Vec<_> = samples.into_iter().collect();
    let faces: Vec<_> = if mesh.polygon_sizes.is_some() {
        mesh.polygons()
            .into_iter()
            .map(|f| element_id(&f.corners.iter().map(|&i| ids[i as usize]).collect::<Vec<_>>()))
            .collect()
    } else {
        mesh.indices
            .iter()
            .map(|f| element_id(&f.map(|i| ids[i as usize])))
            .collect()
    };
    mesh.point_ids = Some(ids.into());
    mesh.face_ids = Some(faces.into());
}
