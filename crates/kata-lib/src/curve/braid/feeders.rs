//! Tapered lateral pairs that join a French or Dutch weave.

use std::f64::consts::PI;

use glam::DVec3;

use super::{
    BraidSpec, Chain, CurveGraph, MIN_STRAND_SIZE_M, SampledSpine, StrandBuilder, sample_spine, structure_ids,
};
use crate::curve::{cusp_scale, discrete_turn_curvature, smoothstep, to_f32};
use crate::signed_surface::SignedSurface;

/// A closed shell has an outside even if the guide faces inward. An open sheet uses the guide's side.
#[allow(clippy::cast_precision_loss)]
fn project_feeder(
    pts: &mut [DVec3],
    normals: &mut [DVec3],
    thickness: &[f32],
    seat_clearance_m: f64,
    surface: &SignedSurface,
) -> bool {
    let mut seated = false;
    let last = pts.len() - 1;
    for i in 0..last {
        let weight = 1.0 - smoothstep(0.0, 1.0, i as f64 / last as f64);
        let Some((distance, foot, normal, closed)) = surface.component_clearance(pts[i]) else {
            continue;
        };
        seated |= i == 0;
        let aligned = if normal.dot(normals[i]) < 0.0 { -normal } else { normal };
        let (outward, height) = if closed {
            (normal, distance)
        } else {
            (aligned, (pts[i] - foot).dot(aligned))
        };
        let offset = 0.5_f64.mul_add(f64::from(thickness[i]), seat_clearance_m);
        let target = foot + outward * offset;
        pts[i] = if height < offset {
            target
        } else {
            pts[i].lerp(target, weight)
        };
        normals[i] = normals[i].lerp(aligned, weight).normalize();
    }
    seated
}

const FEED_REACH: f64 = 1.9;
const FEED_ROOT_SHARE: f64 = 0.2;
const MIN_FEED_SPANS: usize = 4;

#[allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_sign_loss
)]
pub(super) fn grid(
    graph: &CurveGraph,
    chain: &Chain,
    spine: &SampledSpine,
    spec: &BraidSpec,
    ramp: f64,
) -> Result<(SampledSpine, usize, usize), String> {
    // A separate grid keeps the pairs distinct without changing the core weave or rounding past the cutoff.
    let limit = spec
        .feed_end_u
        .unwrap_or(spec.end_u)
        .min(0.5_f64.mul_add(-ramp, spec.end_u));
    let step = (limit - spec.start_u) / spec.feed_pairs as f64;
    let spans = ((step * (spine.positions.len() - 1) as f64).ceil() as usize).max(MIN_FEED_SPANS);
    let count = spec
        .feed_pairs
        .checked_mul(spans)
        .and_then(|n| n.checked_add(1))
        .filter(|&n| u32::try_from(n).is_ok())
        .ok_or_else(|| "feed_pairs produces too many samples".to_owned())?;
    let first = spine.u_vals.partition_point(|&u| u < spec.start_u);
    let feed = sample_spine(
        graph,
        chain,
        count,
        spec.start_u,
        limit,
        Some(spine.frames[first].normal),
    )?;
    let lead = ((1.15_f64.min(0.28 / step) * spans as f64).round() as usize).max(MIN_FEED_SPANS);
    Ok((feed, spans, lead))
}

/// Hold a single safe reach over the feeder. Only bends along its lateral offset can make that offset turn back.
fn feeder_scale(spine: &SampledSpine, reach: &[f64], start: usize, end: usize) -> f64 {
    (start + 1..end)
        .filter_map(|i| {
            let [a, b, c] = [i - 1, i, i + 1].map(|j| spine.positions[j]);
            let (kappa, _, _, prev, next) = discrete_turn_curvature(a, b, c)?;
            let lateral = (next - prev).normalize_or_zero().dot(spine.frames[i].binormal).abs();
            Some(cusp_scale(kappa * lateral, FEED_REACH * reach[i]))
        })
        .fold(1.0, f64::min)
}

pub(super) struct Feeders<'a> {
    pub spine: &'a SampledSpine,
    pub width_override: Option<f64>,
    pub lateral: &'a [f64],
    pub depth: &'a [f64],
    pub width_scale: f64,
    pub seat_clearance_m: f64,
    pub surface: Option<&'a SignedSurface>,
    pub core: &'a [Vec<DVec3>],
    pub dutch: bool,
}

impl Feeders<'_> {
    /// Land on the actual core edge, even when the entire feeding interval fits between two core samples.
    #[allow(
        clippy::cast_precision_loss,
        clippy::cast_possible_truncation,
        clippy::cast_sign_loss
    )]
    fn landing(&self, end: usize, side: f64) -> DVec3 {
        let spine = self.spine;
        let last = self.core[0].len() - 1;
        let at = spine.u_vals[end] * last as f64;
        let i = (at as usize).min(last - 1);
        let axis = side * spine.frames[end].binormal;
        self.core
            .iter()
            .map(|strand| strand[i].lerp(strand[i + 1], at - i as f64))
            .max_by(|a, b| a.dot(axis).total_cmp(&b.dot(axis)))
            .expect("three core strands")
    }

    #[allow(clippy::cast_precision_loss)]
    pub(super) fn push_pair(
        &self,
        builder: &mut StrandBuilder,
        graph: &CurveGraph,
        start: usize,
        end: usize,
        structure_id: i32,
    ) {
        let spine = self.spine;
        let scale = feeder_scale(spine, self.lateral, start, end);
        let len = end - start + 1;
        let mut widths = Vec::with_capacity(len);
        let mut thickness = Vec::with_capacity(len);
        let t = |i: usize| (i - start) as f64 / (end - start) as f64;
        for i in start..=end {
            let root = (1.0 - FEED_ROOT_SHARE).mul_add(smoothstep(0.0, 0.35, t(i)), FEED_ROOT_SHARE);
            let tip = 0.45_f64.mul_add(-smoothstep(0.65, 1.0, t(i)), 1.0);
            let width = self.width_scale * 0.72 * 0.25_f64.mul_add(-spine.u_vals[i], 1.0);
            let base_w = self.width_override.unwrap_or_else(|| f64::from(spine.widths[i]));
            widths.push(to_f32((base_w * width * root * tip).max(MIN_STRAND_SIZE_M)));
            thickness.push(to_f32(
                (f64::from(spine.thicknesses[i]) * 0.48 * root * tip).max(MIN_STRAND_SIZE_M),
            ));
        }
        for side in [-1.0, 1.0] {
            let target = self.landing(end, side);
            let offset = target - spine.positions[end];
            let lateral = offset.dot(spine.frames[end].binormal);
            let height = offset.dot(spine.frames[end].normal);
            let forward = offset.dot(spine.frames[end].tangent);
            let mut pts = Vec::with_capacity(len);
            let mut normals = Vec::with_capacity(len);
            for i in start..=end {
                let frame = spine.frames[i];
                let merge = smoothstep(0.0, 1.0, t(i));
                let entry = side * FEED_REACH * self.lateral[i] * scale;
                let arc = if self.dutch { -0.15 } else { 0.35 } * self.depth[i] * (PI * t(i)).sin();
                let x = (lateral - entry).mul_add(merge, entry);
                let y = (height - arc).mul_add(merge, arc);
                pts.push(
                    spine.positions[i] + frame.binormal * x + frame.normal * y + frame.tangent * (forward * merge),
                );
                normals.push(frame.normal);
            }
            if let Some(surface) = self.surface
                && !project_feeder(&mut pts, &mut normals, &thickness, self.seat_clearance_m, surface)
            {
                let structure = graph
                    .extra_edge_attrs
                    .get("curve_structure")
                    .and_then(|attr| structure_ids(attr.width, &attr.values))
                    .map_or(structure_id, |ids| ids[spine.src_edges[start]]);
                builder.warnings.push(format!(
                    "curve_structure {structure}, curve_member {} has an unseated feeder root beyond the open rim. \
                     To seat it, extend the surface or reduce lateral reach with a smaller width_m",
                    builder.strand_count
                ));
            }
            builder.push_strand(
                graph,
                &pts,
                &widths,
                &thickness,
                &spine.twists[start..=end],
                &normals,
                &spine.src_interp[start..=end],
                &spine.src_edges[start..end],
                structure_id,
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use kata_model::Mesh;

    use super::*;

    #[test]
    fn an_interior_hit_cannot_seat_a_root_beyond_the_rim() {
        let sheet = Mesh {
            positions: vec![[-1., -1., 0.], [1., -1., 0.], [1., 1., 0.], [-1., 1., 0.]].into(),
            indices: vec![[0, 1, 2], [0, 2, 3]].into(),
            ..Mesh::default()
        };
        let surface = SignedSurface::from_region(&sheet, None).expect("open sheet").surface;
        let inside = DVec3::new(0.0, 0.0, 0.1);
        let outside = DVec3::new(1.5, 0.0, 0.1);
        for (root, middle, seated) in [(outside, inside, false), (inside, outside, true)] {
            let mut points = [root, middle, DVec3::ZERO];
            assert_eq!(
                project_feeder(&mut points, &mut [DVec3::Z; 3], &[0.01; 3], 0.0, &surface),
                seated
            );
            assert_eq!(points[2], DVec3::ZERO);
            if seated {
                assert!(points[0].z < root.z);
                assert_eq!(points[1], outside);
            } else {
                assert_eq!(points[0], outside);
                assert!(points[1].z < middle.z);
            }
        }
    }
}
