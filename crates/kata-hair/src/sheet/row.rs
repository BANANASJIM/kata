//! Rows of wall points and the faces between two of them.

use glam::DVec3;

use crate::builder::{CardBuilder, PolyCorner};
use crate::diag::Event;
use crate::report::Zone;
use crate::section::{SectionProfile, Wall};
use crate::uv::map_u;

/// Smooth groups along one wall row.
#[derive(Clone, Copy)]
pub enum RowGroups<'a> {
    Shared(u32),
    PerStrip(&'a [u32]),
}

/// Points along one wall at one station, walked so that `u_s` grows from 0 to 1.
#[derive(Clone, Copy)]
pub struct WallRow<'a> {
    pub points: &'a [u64],
    pub u_s: &'a [f64],
    pub groups: RowGroups<'a>,
    pub u0_range: [f64; 2],
    pub u1_range: [f64; 2],
    pub v0: f32,
    pub v1: f32,
    /// Direction in which `u_s` grows.
    pub across: DVec3,
    pub t: DVec3,
}

impl WallRow<'_> {
    /// Corner `idx` as part of wall strip `strip`.
    pub fn corner(&self, idx: usize, strip: usize) -> PolyCorner {
        PolyCorner {
            point_id: self.points[idx],
            smooth_group: match self.groups {
                RowGroups::Shared(group) => group,
                RowGroups::PerStrip(groups) => groups[strip],
            },
            uv0: [map_u(self.u0_range, self.u_s[idx]), self.v0],
            uv1: [map_u(self.u1_range, self.u_s[idx]), self.v1],
            tangent_u: self.across,
            tangent_v: -self.t,
            flow: [0.0, -1.0],
        }
    }
}

/// What the faces between two rows of one wall have in common.
pub struct WallSpan<'a> {
    pub section: &'a SectionProfile,
    pub wall: Wall,
    pub strand: i32,
    pub regions: &'a [usize],
    pub zone: Zone,
    /// The seam or fork that opens beside the left and right half of the lobe.
    pub events: [Option<Event>; 2],
}

impl WallSpan<'_> {
    /// Tags the next faces as part of strip `strip`.
    fn mark(&self, builder: &mut CardBuilder, strip: usize) {
        let vertices = &self.section.vertices;
        let column = self.section.wall_vertex(self.wall, strip);
        let x_sum = vertices[column].x + vertices[self.section.wall_vertex(self.wall, strip + 1)].x;
        builder.set_zone(self.zone, self.events[usize::from(x_sum >= 0.0)]);
        builder.set_column(column);
    }

    fn is_outer(&self) -> bool {
        self.wall == Wall::Outer
    }

    /// One quad per section strip between two rows with the same columns.
    pub fn bridge(&self, builder: &mut CardBuilder, top: &WallRow<'_>, bottom: &WallRow<'_>) {
        for j in 0..(top.points.len() - 1) {
            self.mark(builder, j);
            builder.push_quad(
                [
                    top.corner(j, j),
                    bottom.corner(j, j),
                    bottom.corner(j + 1, j),
                    top.corner(j + 1, j),
                ],
                self.regions,
                self.is_outer(),
                self.strand,
            );
        }
    }

    /// Triangles between two rows with different columns, advancing whichever row is behind in `u_s`.
    ///
    /// A pinned end belongs to a point pair shared with another strip: its first triangle must lie along `bottom`,
    /// or both strips would draw the same diagonal.
    pub fn zip(&self, builder: &mut CardBuilder, top: &WallRow<'_>, bottom: &WallRow<'_>, pinned: [bool; 2]) {
        let (end_a, end_b) = (top.points.len() - 1, bottom.points.len() - 1);
        let columns = self.section.wall_u(self.wall);
        let (mut a, mut b) = (0, 0);
        while a < end_a || b < end_b {
            let along_bottom = if a == end_a || b == end_b {
                a == end_a
            } else if pinned[0] && b == 0 {
                true
            } else if pinned[1] && b + 1 == end_b {
                false
            } else {
                bottom.u_s[b + 1] <= top.u_s[a + 1]
            };
            let (row, from) = if along_bottom { (bottom, b) } else { (top, a) };
            let middle = f64::midpoint(row.u_s[from], row.u_s[from + 1]);
            let strip = (1..columns.len() - 1).take_while(|&k| columns[k] <= middle).count();
            let corners = [
                top.corner(a, strip),
                bottom.corner(b, strip),
                row.corner(from + 1, strip),
            ];
            if along_bottom {
                b += 1;
            } else {
                a += 1;
            }
            self.mark(builder, strip);
            builder.push_tri(corners, self.regions, self.is_outer(), self.strand);
        }
    }
}
