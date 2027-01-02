//! The ring of one lobe between its welded and its free shape, and the faces between two such rings.

use glam::DVec3;

use super::cleft::{RimRow, side_wall};
use super::row::{WallRow, WallSpan};
use crate::builder::{CardBuilder, map_v0};
use crate::section::{SectionProfile, Wall};
use crate::station::SampledStation;
use crate::uv::bands::CleftSlot;

/// `W`: one lobe while it is part of the sheet, at the station of its ring.
pub trait WeldedShape {
    /// Position of section vertex `j` on `wall`; a side rim lies on both walls.
    fn point(&self, j: usize, wall: Wall) -> DVec3;
}

/// Positions of one lobe's wall points, each wall in its walking direction.
pub struct LobePoints {
    pub outer: Vec<DVec3>,
    /// Empty for open sections.
    pub inner: Vec<DVec3>,
}

impl LobePoints {
    /// Outer and inner rim point of one side.
    pub fn rim(&self, side: usize) -> [DVec3; 2] {
        rim(&self.outer, &self.inner, side)
    }
}

/// Outer and inner end of `side`: the inner wall walks from right to left.
fn rim<T: Copy>(outer: &[T], inner: &[T], side: usize) -> [T; 2] {
    let ends = |wall: &[T]| [wall[0], wall[wall.len() - 1]];
    let out = ends(outer)[side];
    [out, if inner.is_empty() { out } else { ends(inner)[1 - side] }]
}

/// `P = (1 - omega) * W + omega * N` for every section vertex; `opening` is `omega`.
pub fn lobe_points(
    section: &SectionProfile,
    welded: &impl WeldedShape,
    native: &SampledStation,
    opening: f64,
) -> LobePoints {
    let wall = |wall: Wall| -> Vec<DVec3> {
        (0..=section.wall_strips(wall))
            .map(|k| {
                let j = section.wall_vertex(wall, k);
                welded.point(j, wall) * (1.0 - opening) + native.section_point(section.vertices[j]) * opening
            })
            .collect()
    };
    LobePoints {
        outer: wall(Wall::Outer),
        inner: if section.closed { wall(Wall::Inner) } else { Vec::new() },
    }
}

/// How the outer and inner rim point of one side are held.
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum RimState {
    /// The neighbor uses the same two points.
    Shared([u64; 2]),
    /// The lobe has its own two points with a cleft wall between them.
    Pair,
    /// Both walls meet in one point.
    Merged,
}

/// Emitted ring of one lobe.
pub struct LobeRing {
    pub u: f64,
    /// `R + 1` points from the left to the right rim.
    pub outer: Vec<u64>,
    /// `M - R + 1` points from the right to the left rim, empty for open sections.
    pub inner: Vec<u64>,
    pub rims: [RimState; 2],
    pub s: DVec3,
    pub t: DVec3,
}

impl LobeRing {
    /// Outer and inner rim point of one side.
    pub fn rim(&self, side: usize) -> [u64; 2] {
        rim(&self.outer, &self.inner, side)
    }

    /// Distance between both outer rim points.
    pub fn width(&self, builder: &CardBuilder) -> f64 {
        builder.point(self.rim(0)[0]).distance(builder.point(self.rim(1)[0]))
    }

    /// The points once around the section, for a ring whose rims are merged.
    pub fn closed_loop(&self) -> Vec<u64> {
        let inner = self
            .inner
            .get(1..self.inner.len().saturating_sub(1))
            .unwrap_or_default();
        [self.outer.as_slice(), inner].concat()
    }
}

/// Emits a lobe's ring.
pub fn lobe_ring(
    builder: &mut CardBuilder,
    points: &LobePoints,
    native: &SampledStation,
    u: f64,
    rims: [RimState; 2],
) -> LobeRing {
    builder.set_active_root_uv(native.root_uv);
    let [left, right] = [0, 1].map(|side| {
        let [out, inn] = points.rim(side);
        let mut alloc = |pos| builder.alloc_point(pos, u, &native.morphs);
        match rims[side] {
            RimState::Shared(ids) => ids,
            RimState::Pair => {
                let out = alloc(out);
                [out, if points.inner.is_empty() { out } else { alloc(inn) }]
            }
            RimState::Merged => [alloc(out); 2],
        }
    });
    let mut wall = |from: u64, points: &[DVec3], to: u64| -> Vec<u64> {
        let mut ids = vec![from];
        ids.extend(
            points[1..(points.len() - 1)]
                .iter()
                .map(|&p| builder.alloc_point(p, u, &native.morphs)),
        );
        ids.push(to);
        ids
    };
    let outer = wall(left[0], &points.outer, right[0]);
    let inner = if points.inner.is_empty() {
        Vec::new()
    } else {
        wall(right[1], &points.inner, left[1])
    };
    LobeRing {
        u,
        outer,
        inner,
        rims,
        s: native.s,
        t: native.t,
    }
}

/// UV layout of one lobe's walls, with the V intervals of `u` in `[0, 1]`.
#[derive(Clone, Copy)]
pub struct LobeUv {
    pub u0: [f64; 2],
    pub v0: [f64; 2],
    /// Outer and inner wall.
    pub u1: [[f64; 2]; 2],
    pub v1: [[f64; 2]; 2],
}

/// One end of a lobe's interval: the ring with its UV layout and the smooth groups of its outer and inner strips.
pub struct LobeEnd<'a> {
    pub ring: &'a LobeRing,
    pub uv: LobeUv,
    pub groups: [&'a [u32]; 2],
}

impl LobeEnd<'_> {
    fn rim_row(&self, builder: &CardBuilder, side: usize) -> RimRow {
        let ring = self.ring;
        RimRow {
            rim: ring.rim(side),
            width: ring.width(builder),
            u0_range: self.uv.u0,
            v0: map_v0(self.uv.v0, ring.u),
            at: ring.u,
            s: ring.s,
            t: ring.t,
        }
    }

    fn row<'r>(&'r self, wall: Wall, wall_u: &'r [Vec<f64>; 2]) -> WallRow<'r> {
        let (ring, uv, k) = (self.ring, &self.uv, wall as usize);
        let (points, across) = match wall {
            Wall::Outer => (&ring.outer, ring.s),
            Wall::Inner => (&ring.inner, -ring.s),
        };
        WallRow {
            points,
            u_s: &wall_u[k],
            groups: self.groups[k],
            u0_range: uv.u0,
            u1_range: uv.u1[k],
            v0: map_v0(uv.v0, ring.u),
            v1: map_v0(uv.v1[k], ring.u),
            across,
            t: ring.t,
        }
    }
}

/// Emits the outer strip, the inner strip and the side walls of open clefts between two rings of one lobe.
///
/// `span` is read for everything but its wall; `clefts` holds the UV1 slot of the left and right side wall.
pub fn bridge_lobe(
    builder: &mut CardBuilder,
    span: &WallSpan<'_>,
    [a, b]: [&LobeEnd<'_>; 2],
    wall_u: &[Vec<f64>; 2],
    clefts: [Option<&CleftSlot>; 2],
) {
    for &wall in span.section.walls() {
        WallSpan { wall, ..*span }.bridge(builder, &a.row(wall, wall_u), &b.row(wall, wall_u));
    }
    for (side, slot) in clefts.into_iter().enumerate() {
        let [out, inn] = a.ring.rim(side);
        // Without a slot the side has no seam, and between two shared rims the seam is still welded.
        if let Some(slot) = slot
            && out != inn
            && !matches!(b.ring.rims[side], RimState::Shared(_))
        {
            let rows = [a, b].map(|end| end.rim_row(builder, side));
            side_wall(builder, span, rows.each_ref(), side, slot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A slab that differs from every native section.
    struct Slab;

    impl WeldedShape for Slab {
        fn point(&self, j: usize, wall: Wall) -> DVec3 {
            #[allow(clippy::cast_precision_loss)]
            DVec3::new(j as f64, 7.0, if wall == Wall::Outer { 2.0 } else { -2.0 })
        }
    }

    fn station() -> SampledStation {
        SampledStation {
            u: 0.5,
            pos: DVec3::new(0.1, 0.2, 0.3),
            t: DVec3::NEG_Y,
            r: DVec3::Z,
            s: DVec3::X,
            hw: 0.02,
            hth: 0.006,
            morphs: Vec::new(),
            root_uv: [0.0; 2],
        }
    }

    #[test]
    fn a_closed_seam_gives_the_welded_shape_and_an_open_one_the_native_ring() {
        for name in ["flat", "crescent", "diamond", "blade", "m_ridge", "wedge"] {
            let section = SectionProfile::resolve(name, None, true, None, 0, 0.5, 0.5).expect("section");
            let st = station();
            let mut builder = CardBuilder::new(Vec::new(), Vec::new(), Vec::new());
            let native = builder.emit_ring(&section, st.pos, st.s, st.r, st.hw, st.hth, 0.5, &[]);
            let welded = lobe_points(&section, &Slab, &st, 0.0);
            let free = lobe_points(&section, &Slab, &st, 1.0);
            for (wall, welded, free) in [
                (Wall::Outer, &welded.outer, &free.outer),
                (Wall::Inner, &welded.inner, &free.inner),
            ] {
                for (k, (w, n)) in welded.iter().zip(free).enumerate() {
                    let j = section.wall_vertex(wall, k);
                    assert!(w.distance(Slab.point(j, wall)) < 1e-12);
                    assert!(n.distance(builder.point(native[j])) < 1e-12);
                }
            }
        }
    }

    #[test]
    fn the_rim_pair_closes_as_the_seam_opens() {
        let section = SectionProfile::resolve("crescent", None, true, None, 0, 0.5, 0.5).expect("section");
        let gaps: Vec<f64> = (0..=20)
            .map(|i| {
                let points = lobe_points(&section, &Slab, &station(), f64::from(i) / 20.0);
                let [out, inn] = points.rim(1);
                out.distance(inn)
            })
            .collect();
        assert!(gaps.windows(2).all(|pair| pair[1] < pair[0]));
        assert!(gaps[20] < 1e-12);
    }
}
