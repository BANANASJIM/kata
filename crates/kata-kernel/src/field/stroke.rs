//! Curve-guided surface sculpting with radius-bounded geodesic or Euclidean falloff.

use glam::Vec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::geodesic::{SegmentSeed, SurfaceGraph, closest_on_offset_segment, included_vertices};
use super::sculpt::{normals, smooth_offsets, tangential_pinch};
use super::{FieldError, mirror, smootherstep};

const MAX_SAMPLES: usize = 65_536;
const MIN_STEP_M: f32 = 1e-7;
const SEG_EPS: f32 = 1e-9;

const fn default_brush() -> StrokeBrush {
    StrokeBrush::Crease
}

const fn default_pinch() -> f32 {
    0.5
}

const fn default_strength() -> f32 {
    1.0
}

const fn default_iterations() -> usize {
    1
}

const fn default_falloff() -> [f32; 2] {
    [0.0, 1.0]
}

const fn default_distance() -> StrokeDistance {
    StrokeDistance::Geodesic
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeBrush {
    Crease,
    Pinch,
    Inflate,
    Flatten,
    Smooth,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Deserialize, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum StrokeDistance {
    Geodesic,
    Euclidean,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct StrokeSpec {
    pub curve: Vec<[f32; 3]>,
    #[serde(default = "default_brush")]
    pub brush: StrokeBrush,
    pub radius_m: f32,
    #[serde(default)]
    pub depth_m: f32,
    #[serde(default = "default_pinch")]
    pub pinch: f32,
    #[serde(default = "default_strength")]
    pub strength: f32,
    #[serde(default = "default_iterations")]
    pub iterations: usize,
    #[serde(default = "default_falloff")]
    pub falloff: [f32; 2],
    #[serde(default)]
    pub taper: [f32; 2],
    #[serde(default)]
    pub closed: bool,
    #[serde(default = "default_distance")]
    pub distance: StrokeDistance,
    #[serde(default)]
    pub mirror: bool,
}

#[derive(Clone, Copy, Debug)]
pub struct SurfaceHit {
    pub face: u32,
    pub point: Vec3,
    pub barycentric: [f32; 3],
}

#[derive(Clone, Debug)]
pub struct StrokeResult {
    pub deltas: Vec<[f32; 3]>,
    pub curve_length_m: f32,
    pub active_vertices: usize,
}

#[derive(Clone, Copy)]
struct SampleTag {
    point: Vec3,
    normal: Vec3,
    arc_s: f32,
}

#[derive(Clone, Copy)]
struct VertexField {
    weight: f32,
    curve_point: Vec3,
    curve_normal: Vec3,
}

impl Default for VertexField {
    fn default() -> Self {
        Self {
            weight: 0.0,
            curve_point: Vec3::ZERO,
            curve_normal: Vec3::ZERO,
        }
    }
}

fn validate_spec(
    spec: &StrokeSpec,
    pin_free: &[f32],
    n_verts: usize,
    n_faces: usize,
    region_faces: Option<&[u32]>,
) -> Result<(), FieldError> {
    if spec.curve.len() < 2 {
        return Err(FieldError("stroke curve requires at least 2 points".into()));
    }
    if spec.curve.iter().any(|&p| !Vec3::from(p).is_finite()) {
        return Err(FieldError("stroke curve points must be finite".into()));
    }
    if !spec.radius_m.is_finite() || spec.radius_m <= 0.0 {
        return Err(FieldError("stroke radius_m must be finite and positive".into()));
    }
    if !spec.depth_m.is_finite() || !spec.pinch.is_finite() || !spec.strength.is_finite() {
        return Err(FieldError("stroke depth_m, pinch, and strength must be finite".into()));
    }
    let [low, high] = spec.falloff;
    if !low.is_finite() || !high.is_finite() || low < 0.0 || high > 1.0 || low >= high {
        return Err(FieldError(
            "stroke falloff needs finite endpoints with 0 <= low < high <= 1".into(),
        ));
    }
    let [t0, t1] = spec.taper;
    if !t0.is_finite() || !t1.is_finite() || !(0.0..=0.5).contains(&t0) || !(0.0..=0.5).contains(&t1) {
        return Err(FieldError(
            "stroke taper fractions must be finite and in [0, 0.5]".into(),
        ));
    }
    if pin_free.len() != n_verts {
        return Err(FieldError(format!(
            "pin_free length ({}) must match vertex count ({n_verts})",
            pin_free.len()
        )));
    }
    if pin_free.iter().any(|&w| !w.is_finite() || w < 0.0) {
        return Err(FieldError("pin_free values must be finite and non-negative".into()));
    }
    if let Some(faces) = region_faces
        && faces.iter().any(|&f| f as usize >= n_faces)
    {
        return Err(FieldError(format!("region face index out of range 0..{n_faces}")));
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct Segment {
    start: Vec3,
    end: Vec3,
    len: f32,
}

fn polyline_segments(curve: &[[f32; 3]], closed: bool) -> Result<(Vec<Segment>, f32), FieldError> {
    let mut segs = Vec::with_capacity(curve.len());
    let mut total = 0.0_f64;
    for pair in curve.windows(2) {
        let start = Vec3::from(pair[0]);
        let end = Vec3::from(pair[1]);
        let len = start.distance(end);
        if len > SEG_EPS {
            segs.push(Segment { start, end, len });
            total += f64::from(len);
        }
    }
    if closed && let (Some(&last), Some(&first)) = (curve.last(), curve.first()) {
        let start = Vec3::from(last);
        let end = Vec3::from(first);
        let len = start.distance(end);
        if len > SEG_EPS {
            segs.push(Segment { start, end, len });
            total += f64::from(len);
        }
    }
    #[allow(clippy::cast_possible_truncation)]
    let total_f32 = total as f32;
    if segs.is_empty() || !(total_f32.is_finite() && total_f32 > SEG_EPS) {
        return Err(FieldError("stroke curve must have positive total length".into()));
    }
    Ok((segs, total_f32))
}

fn mean_edge_length(mesh: &Mesh, region_faces: Option<&[u32]>, fallback: f32) -> f32 {
    let mut sum = 0.0_f64;
    let mut count = 0_u64;
    let mut accumulate = |face: [u32; 3]| {
        let pts = face.map(|v| Vec3::from(mesh.positions[v as usize]));
        for (a, b) in [(0, 1), (1, 2), (2, 0)] {
            let len = pts[a].distance(pts[b]);
            if len > 0.0 && len.is_finite() {
                sum += f64::from(len);
                count += 1;
            }
        }
    };
    if let Some(faces) = region_faces {
        for &f in faces {
            accumulate(mesh.indices[f as usize]);
        }
    } else {
        for &face in mesh.indices.iter() {
            accumulate(face);
        }
    }
    if count == 0 {
        fallback
    } else {
        #[allow(clippy::cast_precision_loss, clippy::cast_possible_truncation)]
        {
            (sum / count as f64) as f32
        }
    }
}

fn sample_count(segs: &[Segment], step: f32, closed: bool) -> Option<usize> {
    if !(step.is_finite() && step > 0.0) {
        return None;
    }
    let mut total = usize::from(!closed);
    let step_f64 = f64::from(step);
    #[allow(clippy::cast_precision_loss)]
    let max_f64 = MAX_SAMPLES as f64;
    for seg in segs {
        let raw = (f64::from(seg.len) / step_f64).ceil().max(1.0);
        if !raw.is_finite() || raw > max_f64 {
            return None;
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = raw as usize;
        total = total.checked_add(steps)?;
        if total > MAX_SAMPLES {
            return None;
        }
    }
    Some(total)
}

fn choose_step(
    segs: &[Segment],
    total_len: f32,
    mean_edge: f32,
    radius_m: f32,
    closed: bool,
) -> Result<f32, FieldError> {
    let max_allowed_step = (0.5 * radius_m).max(f32::MIN_POSITIVE);
    if sample_count(segs, max_allowed_step, closed).is_none() {
        return Err(FieldError(format!(
            "stroke curve requires more than {MAX_SAMPLES} samples at radius_m={radius_m}; \
             split the curve or increase radius_m"
        )));
    }
    let ideal_step = (0.25 * mean_edge)
        .min(0.15 * radius_m)
        .max(MIN_STEP_M.min(max_allowed_step));
    if sample_count(segs, ideal_step, closed).is_some() {
        return Ok(ideal_step);
    }
    let min_samples = segs.len() + usize::from(!closed);
    let extra_budget = MAX_SAMPLES.saturating_sub(min_samples);
    if extra_budget == 0 {
        return Ok(max_allowed_step);
    }
    #[allow(clippy::cast_precision_loss)]
    let relaxed = (total_len / extra_budget as f32).clamp(ideal_step, max_allowed_step);
    if sample_count(segs, relaxed, closed).is_some() {
        Ok(relaxed)
    } else {
        Ok(max_allowed_step)
    }
}

fn densify_curve(segs: &[Segment], total_len: f32, step: f32, closed: bool) -> Result<Vec<(Vec3, f32)>, FieldError> {
    let expected = sample_count(segs, step, closed).ok_or_else(|| {
        FieldError(format!(
            "stroke curve exceeds maximum {MAX_SAMPLES} samples; split the curve or increase radius_m"
        ))
    })?;
    let mut out = Vec::with_capacity(expected);
    let mut acc = 0.0_f64;
    let inv_total = 1.0 / f64::from(total_len);
    for seg in segs {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (f64::from(seg.len) / f64::from(step)).ceil().max(1.0) as usize;
        for j in 0..steps {
            #[allow(clippy::cast_precision_loss)]
            let frac = j as f32 / steps as f32;
            #[allow(clippy::cast_possible_truncation)]
            let arc_s = (f64::from(frac).mul_add(f64::from(seg.len), acc) * inv_total).clamp(0.0, 1.0) as f32;
            out.push((seg.start.lerp(seg.end, frac), arc_s));
        }
        acc += f64::from(seg.len);
    }
    if !closed && let Some(last) = segs.last() {
        out.push((last.end, 1.0));
    }
    Ok(out)
}

fn taper_factor(s: f32, taper: [f32; 2], closed: bool) -> f32 {
    if closed {
        return 1.0;
    }
    let mut factor = 1.0_f32;
    if taper[0] > 0.0 {
        let u = (s / taper[0]).clamp(0.0, 1.0);
        factor *= u * u * 2.0_f32.mul_add(-u, 3.0);
    }
    if taper[1] > 0.0 {
        let u = ((1.0 - s) / taper[1]).clamp(0.0, 1.0);
        factor *= u * u * 2.0_f32.mul_add(-u, 3.0);
    }
    factor
}

fn face_normal(mesh: &Mesh, face_idx: u32) -> Vec3 {
    let tri = mesh.indices[face_idx as usize];
    let a = Vec3::from(mesh.positions[tri[0] as usize]);
    let b = Vec3::from(mesh.positions[tri[1] as usize]);
    let c = Vec3::from(mesh.positions[tri[2] as usize]);
    (b - a).cross(c - a).normalize_or_zero()
}

fn interpolated_normal(mesh: &Mesh, directions: &[Vec3], hit: SurfaceHit) -> Vec3 {
    let face = mesh.indices[hit.face as usize];
    let n = directions[face[0] as usize] * hit.barycentric[0]
        + directions[face[1] as usize] * hit.barycentric[1]
        + directions[face[2] as usize] * hit.barycentric[2];
    if let Some(unit) = n.try_normalize() {
        return unit;
    }
    face_normal(mesh, hit.face)
}

#[derive(Clone, Copy)]
struct ProjectedSample {
    face: u32,
    tag: SampleTag,
    overshoot: f32,
}

#[derive(Clone, Copy)]
struct ClippedSegment {
    face_a: u32,
    face_b: u32,
    start: Vec3,
    end: Vec3,
    start_offset: f32,
    end_offset: f32,
    start_tag: SampleTag,
    end_tag: SampleTag,
}

const fn point_segment(sample: ProjectedSample) -> ClippedSegment {
    ClippedSegment {
        face_a: sample.face,
        face_b: sample.face,
        start: sample.tag.point,
        end: sample.tag.point,
        start_offset: sample.overshoot,
        end_offset: sample.overshoot,
        start_tag: sample.tag,
        end_tag: sample.tag,
    }
}

fn build_segments(samples: &[ProjectedSample], cutoff: f32, max_jump: f32, closed: bool) -> Vec<ClippedSegment> {
    let mut out = Vec::with_capacity(samples.len());
    let seg_count = if closed {
        samples.len()
    } else {
        samples.len().saturating_sub(1)
    };
    if seg_count == 0 {
        if let Some(&first) = samples.first()
            && first.overshoot <= cutoff
        {
            out.push(point_segment(first));
        }
        return out;
    }

    for i in 0..seg_count {
        let j = (i + 1) % samples.len();
        let a = samples[i];
        let mut b = samples[j];
        if closed && j == 0 {
            b.tag.arc_s = 1.0;
        }
        if a.overshoot > cutoff && b.overshoot > cutoff {
            continue;
        }
        if a.tag.point.distance(b.tag.point) > max_jump {
            if a.overshoot <= cutoff {
                out.push(point_segment(a));
            }
            if b.overshoot <= cutoff {
                out.push(point_segment(b));
            }
            continue;
        }
        let (sa, oa, sb, ob) = if a.overshoot <= cutoff && b.overshoot <= cutoff {
            (a.tag, a.overshoot, b.tag, b.overshoot)
        } else if a.overshoot <= cutoff {
            let u = ((cutoff - a.overshoot) / (b.overshoot - a.overshoot)).clamp(0.0, 1.0);
            (a.tag, a.overshoot, lerp_sample(a.tag, b.tag, u), cutoff)
        } else {
            let u = ((a.overshoot - cutoff) / (a.overshoot - b.overshoot)).clamp(0.0, 1.0);
            (lerp_sample(a.tag, b.tag, u), cutoff, b.tag, b.overshoot)
        };
        out.push(ClippedSegment {
            face_a: a.face,
            face_b: b.face,
            start: sa.point,
            end: sb.point,
            start_offset: oa,
            end_offset: ob,
            start_tag: sa,
            end_tag: sb,
        });
    }
    out
}

fn euclidean_nearest(
    mesh: &Mesh,
    included: &[bool],
    segments: &[ClippedSegment],
    cutoff: f32,
) -> Vec<Option<(f32, SampleTag)>> {
    let count = mesh.positions.len();
    let mut result = vec![None; count];
    if segments.is_empty() {
        return result;
    }
    let mut bb_min = Vec3::splat(f32::INFINITY);
    let mut bb_max = Vec3::splat(f32::NEG_INFINITY);
    for seg in segments {
        bb_min = bb_min.min(seg.start).min(seg.end);
        bb_max = bb_max.max(seg.start).max(seg.end);
    }
    let pad = Vec3::splat(cutoff);
    bb_min -= pad;
    bb_max += pad;

    for (vert, &raw) in mesh.positions.iter().enumerate() {
        if !included[vert] {
            continue;
        }
        let pos = Vec3::from(raw);
        if pos.x < bb_min.x
            || pos.x > bb_max.x
            || pos.y < bb_min.y
            || pos.y > bb_max.y
            || pos.z < bb_min.z
            || pos.z > bb_max.z
        {
            continue;
        }
        let mut best_d = f32::INFINITY;
        let mut best_tag = segments[0].start_tag;
        for seg in segments {
            let (dist, t) = closest_on_offset_segment(pos, seg.start, seg.end, seg.start_offset, seg.end_offset);
            if dist < best_d {
                best_d = dist;
                best_tag = lerp_sample(seg.start_tag, seg.end_tag, t);
            }
        }
        if best_d <= cutoff {
            result[vert] = Some((best_d, best_tag));
        }
    }
    result
}

fn lerp_sample(a: SampleTag, b: SampleTag, t: f32) -> SampleTag {
    SampleTag {
        point: a.point.lerp(b.point, t),
        normal: a.normal.lerp(b.normal, t).normalize_or_zero(),
        arc_s: t.mul_add(b.arc_s - a.arc_s, a.arc_s),
    }
}

struct StrokeContext<'a> {
    mesh: &'a Mesh,
    twins: &'a [u32],
    directions: &'a [Vec3],
    pin_free: &'a [f32],
    graph: Option<&'a SurfaceGraph>,
    included: &'a [bool],
    region_bounded: bool,
}

fn evaluate_pass(
    ctx: &StrokeContext<'_>,
    spec: &StrokeSpec,
    curve: &[[f32; 3]],
    step: f32,
    project: &dyn Fn([f32; 3]) -> SurfaceHit,
) -> Result<Vec<VertexField>, FieldError> {
    let (segs, total_len) = polyline_segments(curve, spec.closed)?;
    let dense = densify_curve(&segs, total_len, step, spec.closed)?;
    let mut samples: Vec<ProjectedSample> = Vec::with_capacity(dense.len());
    for (raw_pos, arc_s) in dense {
        let hit = project(raw_pos.to_array());
        let normal = interpolated_normal(ctx.mesh, ctx.directions, hit);
        let overshoot = if ctx.region_bounded {
            let fn_n = face_normal(ctx.mesh, hit.face);
            let offset = raw_pos - hit.point;
            (offset - fn_n * offset.dot(fn_n)).length()
        } else {
            0.0
        };
        samples.push(ProjectedSample {
            face: hit.face,
            tag: SampleTag {
                point: hit.point,
                normal,
                arc_s,
            },
            overshoot,
        });
    }

    let cutoff = spec.radius_m * spec.falloff[1];
    let max_jump = (3.0 * step).max(1e-4);
    let segments = build_segments(&samples, cutoff, max_jump, spec.closed);

    let nearest = match spec.distance {
        StrokeDistance::Geodesic => ctx.graph.map_or_default(|g| {
            let mut seg_seeds = Vec::with_capacity(segments.len() * 2);
            for seg in &segments {
                let seed = SegmentSeed {
                    face: seg.face_a,
                    start: seg.start,
                    end: seg.end,
                    start_offset: seg.start_offset,
                    end_offset: seg.end_offset,
                    start_tag: seg.start_tag,
                    end_tag: seg.end_tag,
                };
                seg_seeds.push(seed);
                if seg.face_b != seg.face_a {
                    seg_seeds.push(SegmentSeed {
                        face: seg.face_b,
                        ..seed
                    });
                }
            }
            let max_dist = 1e-6_f32.mul_add(spec.radius_m, cutoff);
            g.bounded_nearest_segments(ctx.mesh, ctx.twins, max_dist, &seg_seeds, lerp_sample)
        }),
        StrokeDistance::Euclidean => euclidean_nearest(ctx.mesh, ctx.included, &segments, cutoff),
    };

    let mut fields = vec![VertexField::default(); ctx.mesh.positions.len()];
    for (v, hit) in nearest.into_iter().enumerate() {
        let Some((dist, tag)) = hit else {
            continue;
        };
        let radial = (1.0 - smootherstep(spec.falloff, dist / spec.radius_m)).clamp(0.0, 1.0);
        let taper = taper_factor(tag.arc_s, spec.taper, spec.closed);
        let weight = radial * taper * ctx.pin_free[v].clamp(0.0, 1.0);
        if weight > 0.0 {
            fields[v] = VertexField {
                weight,
                curve_point: tag.point,
                curve_normal: tag.normal,
            };
        }
    }
    Ok(fields)
}

fn combine_fields(primary: Vec<VertexField>, mirrored: Vec<VertexField>, directions: &[Vec3]) -> Vec<VertexField> {
    primary
        .into_iter()
        .zip(mirrored)
        .enumerate()
        .map(|(v, (a, b))| {
            let sum = a.weight + b.weight;
            if sum <= 0.0 {
                return VertexField::default();
            }
            let alpha = a.weight / sum;
            let beta = b.weight / sum;
            let curve_normal = (a.curve_normal * alpha + b.curve_normal * beta)
                .try_normalize()
                .unwrap_or(directions[v]);
            VertexField {
                weight: a.weight.max(b.weight),
                curve_point: a.curve_point * alpha + b.curve_point * beta,
                curve_normal,
            }
        })
        .collect()
}

fn apply_stroke_brush(
    positions: &[[f32; 3]],
    welded_faces: &[[u32; 3]],
    twins: &[u32],
    directions: &[Vec3],
    fields: &[VertexField],
    spec: &StrokeSpec,
) -> Vec<Vec3> {
    match spec.brush {
        StrokeBrush::Smooth => {
            let active: Vec<(usize, f32)> = fields
                .iter()
                .enumerate()
                .filter_map(|(v, f)| (f.weight > 0.0).then_some((v, f.weight)))
                .collect();
            smooth_offsets(positions, welded_faces, twins, &active, spec.iterations, spec.strength)
        }
        StrokeBrush::Crease => fields
            .iter()
            .enumerate()
            .map(|(v, f)| {
                if f.weight <= 0.0 {
                    return Vec3::ZERO;
                }
                let pos = Vec3::from(positions[v]);
                let n_v = directions[v];
                let indent = -n_v * (spec.depth_m * spec.strength * f.weight);
                indent + tangential_pinch(pos, n_v, f.curve_point, spec.pinch * spec.strength * f.weight)
            })
            .collect(),
        StrokeBrush::Pinch => fields
            .iter()
            .enumerate()
            .map(|(v, f)| {
                if f.weight <= 0.0 {
                    return Vec3::ZERO;
                }
                tangential_pinch(
                    Vec3::from(positions[v]),
                    directions[v],
                    f.curve_point,
                    spec.pinch * spec.strength * f.weight,
                )
            })
            .collect(),
        StrokeBrush::Inflate => fields
            .iter()
            .enumerate()
            .map(|(v, f)| {
                if f.weight <= 0.0 {
                    Vec3::ZERO
                } else {
                    directions[v] * (spec.depth_m * spec.strength * f.weight)
                }
            })
            .collect(),
        StrokeBrush::Flatten => fields
            .iter()
            .enumerate()
            .map(|(v, f)| {
                if f.weight <= 0.0 {
                    return Vec3::ZERO;
                }
                let pos = Vec3::from(positions[v]);
                let n_q = f.curve_normal.try_normalize().unwrap_or(directions[v]);
                n_q * ((f.curve_point - pos).dot(n_q) * spec.strength * f.weight)
            })
            .collect(),
    }
}

/// Evaluate per-vertex displacements for a curve-guided surface sculpt stroke.
pub fn stroke_offsets(
    mesh: &Mesh,
    twins: &[u32],
    pin_free: &[f32],
    region_faces: Option<&[u32]>,
    spec: &StrokeSpec,
    project: &dyn Fn([f32; 3]) -> SurfaceHit,
) -> Result<StrokeResult, FieldError> {
    let n = mesh.positions.len();
    validate_spec(spec, pin_free, n, mesh.indices.len(), region_faces)?;
    let (segs, curve_length_m) = polyline_segments(&spec.curve, spec.closed)?;

    let has_faces = region_faces.map_or(!mesh.indices.is_empty(), |f| !f.is_empty());
    if n == 0 || !has_faces {
        return Ok(StrokeResult {
            deltas: vec![[0.0; 3]; n],
            curve_length_m,
            active_vertices: 0,
        });
    }

    let mean_edge = mean_edge_length(mesh, region_faces, spec.radius_m);
    let step = choose_step(&segs, curve_length_m, mean_edge, spec.radius_m, spec.closed)?;

    let welded_faces: Vec<_> = mesh.indices.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    let directions = normals(&mesh.positions, &welded_faces, twins);

    let (graph, included) = match spec.distance {
        StrokeDistance::Geodesic => {
            let surface_graph = SurfaceGraph::new(mesh, twins, region_faces);
            let inc = (0..n).map(|v| surface_graph.includes(v)).collect::<Vec<_>>();
            (Some(surface_graph), inc)
        }
        StrokeDistance::Euclidean => (None, included_vertices(mesh, twins, region_faces)),
    };

    let ctx = StrokeContext {
        mesh,
        twins,
        directions: &directions,
        pin_free,
        graph: graph.as_ref(),
        included: &included,
        region_bounded: region_faces.is_some(),
    };

    let primary = evaluate_pass(&ctx, spec, &spec.curve, step, project)?;

    let fields = if spec.mirror {
        let reflected: Vec<[f32; 3]> = spec.curve.iter().map(|&p| mirror(Vec3::from(p)).to_array()).collect();
        let secondary = evaluate_pass(&ctx, spec, &reflected, step, project)?;
        combine_fields(primary, secondary, &directions)
    } else {
        primary
    };

    let active_vertices = fields.iter().filter(|f| f.weight > 0.0).count();
    if active_vertices == 0 || spec.strength == 0.0 {
        return Ok(StrokeResult {
            deltas: vec![[0.0; 3]; n],
            curve_length_m,
            active_vertices,
        });
    }

    let shift = apply_stroke_brush(&mesh.positions, &welded_faces, twins, &directions, &fields, spec);

    Ok(StrokeResult {
        deltas: shift.iter().map(Vec3::to_array).collect(),
        curve_length_m,
        active_vertices,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[allow(clippy::many_single_char_names)]
    fn closest_on_tri(p: Vec3, a: Vec3, b: Vec3, c: Vec3) -> (Vec3, [f32; 3]) {
        let ab = b - a;
        let ac = c - a;
        let ap = p - a;
        let d1 = ab.dot(ap);
        let d2 = ac.dot(ap);
        if d1 <= 0.0 && d2 <= 0.0 {
            return (a, [1.0, 0.0, 0.0]);
        }
        let bp = p - b;
        let d3 = ab.dot(bp);
        let d4 = ac.dot(bp);
        if d3 >= 0.0 && d4 <= d3 {
            return (b, [0.0, 1.0, 0.0]);
        }
        let vc = d1.mul_add(d4, -(d3 * d2));
        if vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0 {
            let v = d1 / (d1 - d3);
            return (a + ab * v, [1.0 - v, v, 0.0]);
        }
        let cp = p - c;
        let d5 = ab.dot(cp);
        let d6 = ac.dot(cp);
        if d6 >= 0.0 && d5 <= d6 {
            return (c, [0.0, 0.0, 1.0]);
        }
        let vb = d5.mul_add(d2, -(d1 * d6));
        if vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0 {
            let w = d2 / (d2 - d6);
            return (a + ac * w, [1.0 - w, 0.0, w]);
        }
        let va = d3.mul_add(d6, -(d5 * d4));
        if va <= 0.0 && (d4 - d3) >= 0.0 && (d5 - d6) >= 0.0 {
            let w = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return (b + (c - b) * w, [0.0, 1.0 - w, w]);
        }
        let denom = 1.0 / (va + vb + vc);
        let v = vb * denom;
        let w = vc * denom;
        let u = 1.0 - v - w;
        (a * u + b * v + c * w, [u, v, w])
    }

    fn brute_project<'a>(mesh: &'a Mesh, allowed: Option<&'a [u32]>) -> impl Fn([f32; 3]) -> SurfaceHit + 'a {
        move |raw| {
            let query = Vec3::from(raw);
            let mut best_d2 = f32::INFINITY;
            let mut best = SurfaceHit {
                face: 0,
                point: Vec3::ZERO,
                barycentric: [1.0, 0.0, 0.0],
            };
            let mut check = |face_idx: u32| {
                let tri = mesh.indices[face_idx as usize];
                let v0 = Vec3::from(mesh.positions[tri[0] as usize]);
                let v1 = Vec3::from(mesh.positions[tri[1] as usize]);
                let v2 = Vec3::from(mesh.positions[tri[2] as usize]);
                let (hit_pt, bary) = closest_on_tri(query, v0, v1, v2);
                let d2 = query.distance_squared(hit_pt);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best = SurfaceHit {
                        face: face_idx,
                        point: hit_pt,
                        barycentric: bary,
                    };
                }
            };
            if let Some(faces) = allowed {
                for &f in faces {
                    check(f);
                }
            } else {
                #[allow(clippy::cast_possible_truncation)]
                for idx in 0..mesh.indices.len() as u32 {
                    check(idx);
                }
            }
            best
        }
    }

    fn plane_grid(nx: usize, ny: usize, step: f32, z: f32, offset_x: f32) -> (Vec<[f32; 3]>, Vec<[u32; 3]>) {
        let mut pts = Vec::with_capacity(nx * ny);
        for y in 0..ny {
            for x in 0..nx {
                #[allow(clippy::cast_precision_loss)]
                pts.push([(x as f32).mul_add(step, offset_x), y as f32 * step, z]);
            }
        }
        let mut tris = Vec::new();
        for y in 0..(ny - 1) {
            for x in 0..(nx - 1) {
                #[allow(clippy::cast_possible_truncation)]
                let a = (y * nx + x) as u32;
                #[allow(clippy::cast_possible_truncation)]
                let s = nx as u32;
                tris.push([a, a + 1, a + s + 1]);
                tris.push([a, a + s + 1, a + s]);
            }
        }
        (pts, tris)
    }

    #[test]
    fn two_sheet_narrow_gap_isolates_geodesic_but_moves_both_in_euclidean() {
        let (mut pts, mut tris) = plane_grid(11, 11, 0.005, 0.0, -0.025);
        let sheet1_n = pts.len();
        let (pts2, tris2) = plane_grid(11, 11, 0.005, 0.002, -0.025);
        pts.extend(pts2);
        #[allow(clippy::cast_possible_truncation)]
        let base = sheet1_n as u32;
        tris.extend(tris2.into_iter().map(|t| t.map(|v| v + base)));
        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let mut spec = StrokeSpec {
            curve: vec![[0.0, 0.01, 0.0], [0.0, 0.04, 0.0]],
            brush: StrokeBrush::Crease,
            radius_m: 0.01,
            depth_m: 0.003,
            pinch: 0.4,
            strength: 1.0,
            iterations: 1,
            falloff: [0.0, 1.0],
            taper: [0.0, 0.0],
            closed: false,
            distance: StrokeDistance::Geodesic,
            mirror: false,
        };
        let proj = brute_project(&mesh, None);
        let geo = stroke_offsets(&mesh, &twins, &pin_free, None, &spec, &proj).expect("geodesic stroke");
        assert!(geo.deltas[..sheet1_n].iter().any(|d| d[2] < -1e-3));
        assert!(
            geo.deltas[sheet1_n..]
                .iter()
                .all(|&d| Vec3::from(d).length_squared() <= 0.0)
        );

        spec.distance = StrokeDistance::Euclidean;
        let euc = stroke_offsets(&mesh, &twins, &pin_free, None, &spec, &proj).expect("euclidean stroke");
        assert!(euc.deltas[sheet1_n..].iter().any(|d| d[2] < -1e-3));
    }

    #[test]
    fn tapered_furrow_and_mirror_centerline_do_not_double() {
        let (pts, tris) = plane_grid(11, 11, 0.01, 0.0, -0.05);
        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let spec = StrokeSpec {
            curve: vec![[0.0, 0.01, 0.0], [0.0, 0.09, 0.0]],
            brush: StrokeBrush::Crease,
            radius_m: 0.02,
            depth_m: 0.005,
            pinch: 0.5,
            strength: 1.0,
            iterations: 1,
            falloff: [0.0, 1.0],
            taper: [0.25, 0.25],
            closed: false,
            distance: StrokeDistance::Geodesic,
            mirror: false,
        };
        let proj = brute_project(&mesh, None);
        let single = stroke_offsets(&mesh, &twins, &pin_free, None, &spec, &proj).expect("single");
        // Endpoints (y=0.01, row 1 col 5; y=0.09, row 9 col 5) have 0 depth; middle (y=0.05, row 5 col 5) has full -0.005.
        assert!(single.deltas[11 + 5][2].abs() < 1e-6);
        assert!(single.deltas[9 * 11 + 5][2].abs() < 1e-6);
        assert!((single.deltas[5 * 11 + 5][2] + 0.005).abs() < 1e-5);

        let mut mirrored_spec = spec;
        mirrored_spec.mirror = true;
        let mirrored = stroke_offsets(&mesh, &twins, &pin_free, None, &mirrored_spec, &proj).expect("mirrored");
        for (a, b) in single.deltas.iter().zip(&mirrored.deltas) {
            assert!((Vec3::from(*a) - Vec3::from(*b)).length() < 1e-6);
        }
    }

    #[test]
    fn region_boundary_keeps_split_seam_twins_locked_and_skips_unreferenced() {
        // Matches Python `_patch()`: unused row 0 at [0,0,0], seam twins (2,4) and (3,6), region=[face 0].
        let mesh = Mesh {
            positions: [
                [0.0, 0.0, 0.0],
                [0.0, 0.0, 0.0],
                [1.0, 0.0, 0.0],
                [0.0, 1.0, 0.0],
                [1.0, 0.0, 0.0],
                [1.0, 1.0, 0.0],
                [0.0, 1.0, 0.0],
                [0.0, 0.0, 0.01],
                [1.0, 0.0, 0.01],
                [0.0, 1.0, 0.01],
            ]
            .into(),
            indices: [[1, 2, 3], [6, 4, 5], [7, 8, 9]].into(),
            ..Mesh::default()
        };
        let twins = [0, 0, 2, 3, 2, 5, 3, 7, 8, 9];
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let region = [0_u32];
        let proj = brute_project(&mesh, Some(&region));

        for distance in [StrokeDistance::Geodesic, StrokeDistance::Euclidean] {
            let spec = StrokeSpec {
                curve: vec![[0.1, 0.1, 0.0], [0.5, 0.5, 0.0]],
                brush: StrokeBrush::Crease,
                radius_m: 1.5,
                depth_m: 0.05,
                pinch: 0.2,
                strength: 1.0,
                iterations: 1,
                falloff: [0.0, 1.0],
                taper: [0.0, 0.0],
                closed: false,
                distance,
                mirror: false,
            };
            let res = stroke_offsets(&mesh, &twins, &pin_free, Some(&region), &spec, &proj).expect("seam stroke");
            assert_eq!(res.deltas[0], [0.0; 3]);
            assert_eq!(res.deltas[5], [0.0; 3]);
            assert_eq!(res.deltas[2], res.deltas[4]);
            assert_eq!(res.deltas[3], res.deltas[6]);
            assert!(res.deltas[2][2] < -1e-3);
            assert!(res.deltas[3][2] < -1e-3);
        }
    }

    #[test]
    fn off_region_and_mirrored_curves_do_not_carve_boundary_trench() {
        // Bilateral mesh x in [-0.05, 0.05], y in [0.0, 0.04]; one-sided region x >= 0.
        let (pts, tris) = plane_grid(21, 9, 0.005, 0.0, -0.05);
        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let left_faces: Vec<u32> = mesh
            .indices
            .iter()
            .enumerate()
            .filter_map(|(idx, tri)| {
                let cx = (mesh.positions[tri[0] as usize][0]
                    + mesh.positions[tri[1] as usize][0]
                    + mesh.positions[tri[2] as usize][0])
                    / 3.0;
                #[allow(clippy::cast_possible_truncation)]
                (cx >= 0.0).then_some(idx as u32)
            })
            .collect();
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let proj = brute_project(&mesh, Some(&left_faces));

        // 1. Curve at x=+0.02, radius=0.01, mirror=true on region x>=0 -> zero phantom trench at x=0.
        for distance in [StrokeDistance::Geodesic, StrokeDistance::Euclidean] {
            let spec = StrokeSpec {
                curve: vec![[0.02, 0.01, 0.0], [0.02, 0.03, 0.0]],
                brush: StrokeBrush::Crease,
                radius_m: 0.01,
                depth_m: 0.004,
                pinch: 0.3,
                strength: 1.0,
                iterations: 1,
                falloff: [0.0, 1.0],
                taper: [0.0, 0.0],
                closed: false,
                distance,
                mirror: true,
            };
            let res = stroke_offsets(&mesh, &twins, &pin_free, Some(&left_faces), &spec, &proj).expect("mirror");
            for (v, &p) in mesh.positions.iter().enumerate() {
                if p[0].abs() < 1e-6 {
                    assert_eq!(res.deltas[v], [0.0; 3], "phantom trench at x=0 for {distance:?}");
                }
            }
            // Primary curve at (0.02, 0.02) still carves full depth.
            let center_v = 4 * 21 + 14;
            assert!((res.deltas[center_v][2] + 0.004).abs() < 1e-5);
        }

        // 2. Off-region curve at x=0.08 with region ending at x=0.03 -> zero movement.
        let sub_faces: Vec<u32> = mesh
            .indices
            .iter()
            .enumerate()
            .filter_map(|(idx, tri)| {
                let cx = (mesh.positions[tri[0] as usize][0]
                    + mesh.positions[tri[1] as usize][0]
                    + mesh.positions[tri[2] as usize][0])
                    / 3.0;
                #[allow(clippy::cast_possible_truncation)]
                (0.0..=0.03).contains(&cx).then_some(idx as u32)
            })
            .collect();
        let sub_proj = brute_project(&mesh, Some(&sub_faces));
        for distance in [StrokeDistance::Geodesic, StrokeDistance::Euclidean] {
            let off_spec = StrokeSpec {
                curve: vec![[0.08, 0.01, 0.0], [0.08, 0.03, 0.0]],
                brush: StrokeBrush::Crease,
                radius_m: 0.01,
                depth_m: 0.004,
                pinch: 0.0,
                strength: 1.0,
                iterations: 1,
                falloff: [0.0, 1.0],
                taper: [0.0, 0.0],
                closed: false,
                distance,
                mirror: false,
            };
            let off = stroke_offsets(&mesh, &twins, &pin_free, Some(&sub_faces), &off_spec, &sub_proj).expect("off");
            assert_eq!(off.active_vertices, 0);
            assert!(off.deltas.iter().all(|&d| Vec3::from(d).length_squared() <= 0.0));

            // 3. Curve just outside border (x=0.035, overshoot=0.005 < radius=0.01) feathers to half depth at x=0.03.
            let near_spec = StrokeSpec {
                curve: vec![[0.035, 0.01, 0.0], [0.035, 0.03, 0.0]],
                ..off_spec
            };
            let near = stroke_offsets(&mesh, &twins, &pin_free, Some(&sub_faces), &near_spec, &sub_proj).expect("near");
            let border_v = 4 * 21 + 16; // x=0.03, y=0.02
            assert!(
                (near.deltas[border_v][2] + 0.002).abs() < 1e-4,
                "got {:?}",
                near.deltas[border_v]
            );

            // 4. Curve floating normally above interior (z=0.05) keeps overshoot ~ 0 and full depth.
            let float_spec = StrokeSpec {
                curve: vec![[0.015, 0.01, 0.05], [0.015, 0.03, 0.05]],
                ..near_spec
            };
            let float =
                stroke_offsets(&mesh, &twins, &pin_free, Some(&sub_faces), &float_spec, &sub_proj).expect("float");
            let inner_v = 4 * 21 + 13; // x=0.015, y=0.02
            assert!((float.deltas[inner_v][2] + 0.004).abs() < 1e-5);
        }
    }

    #[test]
    fn sampling_budget_rejects_under_sampling_and_huge_polylines() {
        let (pts, tris) = plane_grid(3, 3, 0.01, 0.0, 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let proj = brute_project(&mesh, None);

        // 100 m curve at radius_m=0.001 needs 200,001 samples at 0.5 * radius_m (> 65,536) -> explicit error.
        let long_spec = StrokeSpec {
            curve: vec![[0.0, 0.0, 0.0], [100.0, 0.0, 0.0]],
            brush: StrokeBrush::Crease,
            radius_m: 0.001,
            depth_m: 0.001,
            pinch: 0.0,
            strength: 1.0,
            iterations: 1,
            falloff: [0.0, 1.0],
            taper: [0.0, 0.0],
            closed: false,
            distance: StrokeDistance::Geodesic,
            mirror: false,
        };
        let err = stroke_offsets(&mesh, &twins, &pin_free, None, &long_spec, &proj).expect_err("too many samples");
        assert!(err.0.contains("split the curve") || err.0.contains("increase radius_m"));

        // Over-dense input polyline (> MAX_SAMPLES vertices) also returns an explicit error.
        let dense_curve: Vec<[f32; 3]> = (0..=(MAX_SAMPLES + 5))
            .map(|i| {
                #[allow(clippy::cast_precision_loss)]
                [i as f32 * 1e-6, 0.0, 0.0]
            })
            .collect();
        let dense_spec = StrokeSpec {
            curve: dense_curve,
            radius_m: 0.1,
            ..long_spec
        };
        assert!(stroke_offsets(&mesh, &twins, &pin_free, None, &dense_spec, &proj).is_err());

        // 10 m curve at radius_m=0.001 stays within MAX_SAMPLES with step <= 0.5 * radius_m.
        let (segs, total_len) = polyline_segments(&[[0.0, 0.0, 0.0], [10.0, 0.0, 0.0]], false).expect("segs");
        let step = choose_step(&segs, total_len, 0.001, 0.001, false).expect("step");
        assert!(step <= 0.5_f32.mul_add(0.001, 1e-7));
    }

    #[test]
    fn euclidean_respects_max_jump_discontinuity_guard() {
        // Left sheet x in [-0.045, -0.015], right sheet x in [0.015, 0.045] at z=0;
        // middle sheet x in [-0.005, 0.005] at z=+0.006 sits inside radius=0.008 of the chord
        // between (-0.015, y, 0) and (+0.015, y, 0) but farther than 0.008 from either endpoint.
        let (mut pts, mut tris) = plane_grid(7, 5, 0.005, 0.0, -0.045);
        let left_n = pts.len();
        let (r_pts, r_tris) = plane_grid(7, 5, 0.005, 0.0, 0.015);
        #[allow(clippy::cast_possible_truncation)]
        let r_base = left_n as u32;
        pts.extend(r_pts);
        tris.extend(r_tris.into_iter().map(|t| t.map(|v| v + r_base)));

        let mid_start = pts.len();
        let (m_pts, m_tris) = plane_grid(3, 5, 0.005, 0.006, -0.005);
        #[allow(clippy::cast_possible_truncation)]
        let m_base = mid_start as u32;
        pts.extend(m_pts);
        tris.extend(m_tris.into_iter().map(|t| t.map(|v| v + m_base)));

        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let proj = brute_project(&mesh, None);
        // Curve at z=-0.02 always projects to left or right sheet (dist <= 0.025 < 0.026 to middle sheet),
        // creating a 0.030 m projection jump across x=0.
        let spec = StrokeSpec {
            curve: vec![[-0.03, 0.01, -0.02], [0.03, 0.01, -0.02]],
            brush: StrokeBrush::Crease,
            radius_m: 0.008,
            depth_m: 0.004,
            pinch: 0.0,
            strength: 1.0,
            iterations: 1,
            falloff: [0.0, 1.0],
            taper: [0.0, 0.0],
            closed: false,
            distance: StrokeDistance::Euclidean,
            mirror: false,
        };
        let res = stroke_offsets(&mesh, &twins, &pin_free, None, &spec, &proj).expect("euclidean jump");
        assert!(res.deltas[..left_n].iter().any(|d| d[2] < -1e-3));
        assert!(res.deltas[left_n..mid_start].iter().any(|d| d[2] < -1e-3));
        assert!(
            res.deltas[mid_start..]
                .iter()
                .all(|&d| Vec3::from(d).length_squared() <= 0.0),
            "phantom bridge hit middle sheet"
        );
    }

    #[test]
    fn empty_region_and_zero_triangles_return_zero_deltas() {
        let (pts, tris) = plane_grid(3, 3, 0.01, 0.0, 0.0);
        #[allow(clippy::cast_possible_truncation)]
        let twins: Vec<u32> = (0..pts.len() as u32).collect();
        let mesh = Mesh {
            positions: pts.clone().into(),
            indices: tris.into(),
            ..Mesh::default()
        };
        let pin_free = vec![1.0_f32; mesh.positions.len()];
        let spec = StrokeSpec {
            curve: vec![[0.0, 0.0, 0.0], [0.02, 0.0, 0.0]],
            brush: StrokeBrush::Crease,
            radius_m: 0.01,
            depth_m: 0.004,
            pinch: 0.0,
            strength: 1.0,
            iterations: 1,
            falloff: [0.0, 1.0],
            taper: [0.0, 0.0],
            closed: false,
            distance: StrokeDistance::Geodesic,
            mirror: false,
        };
        let dummy_proj = |_: [f32; 3]| SurfaceHit {
            face: 0,
            point: Vec3::ZERO,
            barycentric: [1.0, 0.0, 0.0],
        };
        let empty_reg = stroke_offsets(&mesh, &twins, &pin_free, Some(&[]), &spec, &dummy_proj).expect("empty region");
        assert_eq!(empty_reg.active_vertices, 0);
        assert!(empty_reg.deltas.iter().all(|&d| Vec3::from(d).length_squared() <= 0.0));

        let cloud = Mesh {
            positions: pts.into(),
            indices: Vec::new().into(),
            ..Mesh::default()
        };
        let zero_tri = stroke_offsets(&cloud, &twins, &pin_free, None, &spec, &dummy_proj).expect("zero tris");
        assert_eq!(zero_tri.active_vertices, 0);
        assert!(zero_tri.deltas.iter().all(|&d| Vec3::from(d).length_squared() <= 0.0));
    }
}
