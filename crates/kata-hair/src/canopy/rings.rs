//! Rings of the shell: the welded dome, and the faces between two stations.

use glam::DVec3;

use super::Shell;
use crate::blend::{cosine_flute_weight, hermite_dome_point};
use crate::builder::CardBuilder;
use crate::diag::Event;
use crate::report::Zone;
use crate::section::{SectionProfile, Wall};
use crate::sheet::ring::{
    Carry, LobeEnd, LobePoints, LobeRing, LobeUv, RimState, WeldedShape, bridge_lobe, lobe_points, lobe_ring,
};
use crate::sheet::row::{RowGroups, WallSpan};
use crate::station::{SampledStation, edge_regions, sample_segment, segment_edge_at_u};

fn lerp(a: f64, b: f64, t: f64) -> f64 {
    (b - a).mul_add(t, a)
}

fn lerp_carry(a: &Carry, b: &Carry, t: f64) -> Carry {
    let mix = |x: f32, y: f32| kata_lib::curve::to_f32(lerp(f64::from(x), f64::from(y), t));
    Carry {
        morphs: a
            .morphs
            .iter()
            .zip(&b.morphs)
            .map(|(x, y)| [0, 1, 2].map(|k| mix(x[k], y[k])))
            .collect(),
        root_uv: [0, 1].map(|k| mix(a.root_uv[k], b.root_uv[k])),
    }
}

/// Where the dome of one strand ends on one side, and the groove there.
struct DomeSide {
    anchor: DVec3,
    normal: DVec3,
    hth: f64,
    flute: f64,
    nativeness: f64,
}

/// `W` of a canopy strand: a Hermite dome arc from its guide to both seams, fluted toward them.
///
/// Each side's anchor moves from the seam to the strand's own rim as that seam opens. A side without a seam is open
/// from the root on and has the section's own profile.
struct Dome<'a> {
    section: &'a SectionProfile,
    station: &'a SampledStation,
    heights: [f64; 2],
    rim_y: f64,
    sides: [DomeSide; 2],
}

impl WeldedShape for Dome<'_> {
    fn point(&self, j: usize, wall: Wall) -> DVec3 {
        let xi = self.section.lateral(j);
        let [left, right] = &self.sides;
        let side = if xi < 0.0 { left } else { right };
        let (reach, across) = (xi.abs(), f64::midpoint(xi, 1.0));
        let st = self.station;
        let base = hermite_dome_point(st.pos, st.r, side.anchor, side.normal, reach);
        let normal = st.r.lerp(side.normal, reach).try_normalize().unwrap_or(st.r);
        let flute = lerp(left.flute, right.flute, across);
        let nativeness = lerp(left.nativeness, right.nativeness, across);
        // Neighbors meet at one height even where their thickness or the section's two rims differ.
        let (native_y, hth) = if j == 0 || j == self.section.right_edge {
            (self.rim_y, side.hth)
        } else {
            (self.section.vertices[j].y, st.hth)
        };
        let crest = self.heights[wall as usize];
        let groove = match wall {
            Wall::Outer => lerp(crest * cosine_flute_weight(xi), native_y, nativeness),
            Wall::Inner => native_y,
        };
        base + normal * (lerp(crest, groove, flute) * hth)
    }
}

/// All strand rings at one curve parameter.
pub struct Station {
    /// Ring index within every strand, counted from the first crown row.
    pub index: u32,
    pub u: f64,
    pub samples: Vec<SampledStation>,
    /// Rings of the strands that have not been handed off.
    pub rings: Vec<Option<LobeRing>>,
}

impl Shell<'_> {
    /// `omega` of the left and right side of strand `i`; a side without a seam is always open.
    pub fn openings(&self, i: usize, u: f64) -> [f64; 2] {
        self.strands[i]
            .seams
            .map(|seam| seam.map_or(1.0, |s| self.seams[s].schedule.opening(u)))
    }

    pub fn sample(&self, u: f64) -> Vec<SampledStation> {
        self.strands
            .iter()
            .map(|strand| sample_segment(self.ctx, strand.segment, u))
            .collect()
    }

    fn dome_side(&self, samples: &[SampledStation], i: usize, side: usize, u: f64) -> DomeSide {
        let st = &samples[i];
        let section = &self.ctx.section;
        let rim_x = section.vertices[side * section.right_edge].x;
        let own = st.pos + st.s * (rim_x * st.hw);
        let Some(seam) = self.strands[i].seams[side].map(|s| &self.seams[s]) else {
            return DomeSide {
                anchor: own,
                normal: st.r,
                hth: st.hth,
                flute: 1.0,
                nativeness: 1.0,
            };
        };
        let (l, r) = (&samples[seam.left], &samples[seam.right]);
        let mid = hermite_dome_point(l.pos, l.r, r.pos, r.r, 0.5);
        let mid_normal = (l.r + r.r).try_normalize().unwrap_or(l.r);
        let opening = seam.schedule.opening(u);
        DomeSide {
            anchor: mid.lerp(own, opening),
            normal: mid_normal.lerp(st.r, opening).try_normalize().unwrap_or(st.r),
            hth: lerp(f64::midpoint(l.hth, r.hth), st.hth, opening),
            flute: seam.schedule.flute_depth(u),
            nativeness: seam.schedule.nativeness(u),
        }
    }

    /// Wall positions of strand `i` at the station `samples` were taken at.
    pub fn strand_points(&self, samples: &[SampledStation], i: usize, u: f64) -> LobePoints {
        let section = &self.ctx.section;
        let dome = Dome {
            section,
            station: &samples[i],
            heights: [self.max_outer_y, self.min_inner_y],
            rim_y: f64::midpoint(section.vertices[0].y, section.vertices[section.right_edge].y),
            sides: [0, 1].map(|side| self.dome_side(samples, i, side, u)),
        };
        lobe_points(section, &dome, &samples[i], self.openings(i, u))
    }

    /// Emits the rings at `u` for every strand not yet handed off.
    pub fn station(&self, builder: &mut CardBuilder, u: f64, index: u32, handed_off: &[bool]) -> Station {
        let samples = self.sample(u);
        builder.begin_ring(index);
        let points: Vec<LobePoints> = (0..samples.len()).map(|i| self.strand_points(&samples, i, u)).collect();
        let own: Vec<Carry> = samples.iter().map(SampledStation::carry).collect();
        let seams: Vec<(RimState, [Carry; 2])> = self
            .seams
            .iter()
            .map(|seam| {
                let opening = seam.schedule.opening(u);
                let mean = lerp_carry(&own[seam.left], &own[seam.right], 0.5);
                let state = if opening <= 0.0 {
                    builder.set_active_root_uv(mean.root_uv);
                    let [out, inn] = points[seam.left].rim(1);
                    let out = builder.alloc_point(out, u, &mean.morphs);
                    let closed = self.ctx.section.closed;
                    RimState::Shared([
                        out,
                        if closed {
                            builder.alloc_point(inn, u, &mean.morphs)
                        } else {
                            out
                        },
                    ])
                } else if opening < 1.0 {
                    RimState::Pair
                } else {
                    RimState::Merged
                };
                (
                    state,
                    [seam.left, seam.right].map(|i| lerp_carry(&mean, &own[i], opening)),
                )
            })
            .collect();
        let rings = (0..samples.len())
            .map(|i| {
                if handed_off[i] {
                    return None;
                }
                let sides = self.strands[i].seams;
                let rims = sides.map(|seam| seam.map_or(RimState::Merged, |s| seams[s].0));
                // The strand is the right neighbor of its left seam and the left one of its right seam.
                let carry = [0, 1].map(|side| sides[side].map_or(&own[i], |s| &seams[s].1[1 - side]));
                Some(lobe_ring(builder, &points[i], &samples[i], u, rims, carry))
            })
            .collect();
        Station {
            index,
            u,
            samples,
            rings,
        }
    }

    /// Bridges each strand that is still part of the shell between two stations.
    pub fn bridge(&self, builder: &mut CardBuilder, previous: &Station, current: &Station, handed_off: &[bool]) {
        let ctx = self.ctx;
        for (i, strand) in self.strands.iter().enumerate() {
            let (Some(a), Some(b)) = (&previous.rings[i], &current.rings[i]) else {
                continue;
            };
            if handed_off[i] {
                continue;
            }
            let u_mid = f64::midpoint(previous.u, current.u);
            let regions = edge_regions(ctx, segment_edge_at_u(ctx, strand.segment, u_mid));
            builder.set_active_int_attrs(strand.ints.clone());
            let opening = strand.seams.map(|seam| {
                seam.map(|s| &self.seams[s])
                    .filter(|seam| seam.schedule.releasing(previous.u))
                    .map(|seam| Event::Seam(seam.id))
            });
            let events = [opening[0].or(opening[1]), opening[1].or(opening[0])];
            let span = WallSpan {
                section: &ctx.section,
                wall: Wall::Outer,
                strand: strand.id,
                regions: &regions,
                zone: if events[0].is_some() { Zone::Release } else { Zone::Body },
                events,
            };
            let uv = LobeUv {
                u0: strand.uv.u0_range,
                v0: strand.uv.v0_body_range,
                u1: [strand.uv.uv1_outer_u, strand.uv.uv1_inner_u],
                v1: [strand.uv.uv1_outer_body_v, strand.uv.uv1_inner_body_v],
            };
            let shell_groups = [self.outer_group, self.inner_group].map(RowGroups::Shared);
            let lock_groups: [&[u32]; 2] = strand.lock_groups.split_at(ctx.section.right_edge).into();
            let bottom_groups = if b.is_free() {
                lock_groups.map(RowGroups::PerStrip)
            } else {
                shell_groups
            };
            let ends = [
                &LobeEnd {
                    ring: a,
                    uv,
                    groups: shell_groups,
                },
                &LobeEnd {
                    ring: b,
                    uv,
                    groups: bottom_groups,
                },
            ];
            bridge_lobe(
                builder,
                &span,
                ends,
                &ctx.wall_u,
                strand.clefts.each_ref().map(Option::as_ref),
            );
        }
    }
}
