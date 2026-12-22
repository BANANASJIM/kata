//! Curve-guided surface sculpting with radius-bounded geodesic or Euclidean falloff.

use glam::Vec3;
use kata_model::Mesh;
use serde::{Deserialize, Serialize};

use super::geodesic::SurfaceGraph;
use super::sculpt::{normals, smooth_offsets};
use super::{FieldError, mirror, smootherstep};

const MAX_SAMPLES: usize = 4096;
const MIN_STEP_M: f32 = 1e-7;
const GEODESIC_MARGIN: f32 = 1.15;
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

fn densify_curve(segs: &[Segment], total_len: f32, step: f32, closed: bool) -> Vec<(Vec3, f32)> {
    let mut out = Vec::new();
    let mut acc = 0.0_f64;
    let inv_total = 1.0 / f64::from(total_len);
    for seg in segs {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let steps = (seg.len / step).ceil().max(1.0) as usize;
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
    out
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

fn interpolated_normal(mesh: &Mesh, directions: &[Vec3], hit: SurfaceHit) -> Vec3 {
    let face = mesh.indices[hit.face as usize];
    let n = directions[face[0] as usize] * hit.barycentric[0]
        + directions[face[1] as usize] * hit.barycentric[1]
        + directions[face[2] as usize] * hit.barycentric[2];
    if let Some(unit) = n.try_normalize() {
        return unit;
    }
    let pts = face.map(|v| Vec3::from(mesh.positions[v as usize]));
    (pts[1] - pts[0]).cross(pts[2] - pts[0]).normalize_or_zero()
}

fn closest_point_on_segment(point: Vec3, start: Vec3, end: Vec3) -> (f32, Vec3, f32) {
    let edge = end - start;
    let denom = edge.length_squared();
    if denom <= 1e-20 {
        return (point.distance(start), start, 0.0);
    }
    let param = ((point - start).dot(edge) / denom).clamp(0.0, 1.0);
    let closest = start + edge * param;
    (point.distance(closest), closest, param)
}

fn euclidean_nearest(
    mesh: &Mesh,
    included: &[bool],
    samples: &[SampleTag],
    radius_m: f32,
    closed: bool,
) -> Vec<Option<(f32, SampleTag)>> {
    let count = mesh.positions.len();
    let mut result = vec![None; count];
    if samples.is_empty() {
        return result;
    }
    let mut bb_min = Vec3::splat(f32::INFINITY);
    let mut bb_max = Vec3::splat(f32::NEG_INFINITY);
    for sample in samples {
        bb_min = bb_min.min(sample.point);
        bb_max = bb_max.max(sample.point);
    }
    let pad = Vec3::splat(radius_m);
    bb_min -= pad;
    bb_max += pad;

    let seg_count = if closed {
        samples.len()
    } else {
        samples.len().saturating_sub(1)
    };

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
        let mut best_tag = samples[0];
        if seg_count == 0 {
            best_d = pos.distance(samples[0].point);
        } else {
            for idx in 0..seg_count {
                let first_tag = samples[idx];
                let second_tag = samples[(idx + 1) % samples.len()];
                let (dist, closest, param) = closest_point_on_segment(pos, first_tag.point, second_tag.point);
                if dist < best_d {
                    best_d = dist;
                    let arc_s = if closed && idx + 1 == samples.len() {
                        (1.0 - first_tag.arc_s).mul_add(param, first_tag.arc_s)
                    } else {
                        param.mul_add(second_tag.arc_s - first_tag.arc_s, first_tag.arc_s)
                    };
                    let n_q = first_tag.normal.lerp(second_tag.normal, param).normalize_or_zero();
                    best_tag = SampleTag {
                        point: closest,
                        normal: n_q,
                        arc_s,
                    };
                }
            }
        }
        if best_d <= radius_m {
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

#[allow(clippy::too_many_arguments)]
fn evaluate_pass(
    mesh: &Mesh,
    twins: &[u32],
    directions: &[Vec3],
    pin_free: &[f32],
    spec: &StrokeSpec,
    curve: &[[f32; 3]],
    step: f32,
    graph: Option<&SurfaceGraph>,
    included: &[bool],
    project: &dyn Fn([f32; 3]) -> SurfaceHit,
) -> Result<Vec<VertexField>, FieldError> {
    let (segs, total_len) = polyline_segments(curve, spec.closed)?;
    let dense = densify_curve(&segs, total_len, step, spec.closed);
    let mut faces: Vec<u32> = Vec::with_capacity(dense.len());
    let mut tags: Vec<SampleTag> = Vec::with_capacity(dense.len());
    for (raw_pos, arc_s) in dense {
        let hit = project(raw_pos.to_array());
        let normal = interpolated_normal(mesh, directions, hit);
        faces.push(hit.face);
        tags.push(SampleTag {
            point: hit.point,
            normal,
            arc_s,
        });
    }

    let nearest = match spec.distance {
        StrokeDistance::Geodesic => graph.map_or_default(|g| {
            let mut seg_seeds: Vec<(u32, Vec3, Vec3, SampleTag, SampleTag)> = Vec::with_capacity(tags.len() * 2);
            let seg_count = if spec.closed {
                tags.len()
            } else {
                tags.len().saturating_sub(1)
            };
            let max_jump = (3.0 * step).max(1e-4);
            if seg_count == 0 {
                if let (Some(&f), Some(&t)) = (faces.first(), tags.first()) {
                    seg_seeds.push((f, t.point, t.point, t, t));
                }
            } else {
                for i in 0..seg_count {
                    let j = (i + 1) % tags.len();
                    let a = tags[i];
                    let b = if spec.closed && j == 0 {
                        SampleTag { arc_s: 1.0, ..tags[0] }
                    } else {
                        tags[j]
                    };
                    let fa = faces[i];
                    let fb = faces[j];
                    if a.point.distance(b.point) <= max_jump {
                        seg_seeds.push((fa, a.point, b.point, a, b));
                        if fb != fa {
                            seg_seeds.push((fb, a.point, b.point, a, b));
                        }
                    } else {
                        seg_seeds.push((fa, a.point, a.point, a, a));
                        seg_seeds.push((fb, b.point, b.point, b, b));
                    }
                }
            }
            g.bounded_nearest_segments(mesh, twins, spec.radius_m * GEODESIC_MARGIN, &seg_seeds, lerp_sample)
        }),
        StrokeDistance::Euclidean => euclidean_nearest(mesh, included, &tags, spec.radius_m, spec.closed),
    };

    let mut fields = vec![VertexField::default(); mesh.positions.len()];
    for (v, hit) in nearest.into_iter().enumerate() {
        let Some((dist, tag)) = hit else {
            continue;
        };
        let radial = (1.0 - smootherstep(spec.falloff, dist / spec.radius_m)).clamp(0.0, 1.0);
        let taper = taper_factor(tag.arc_s, spec.taper, spec.closed);
        let weight = radial * taper * pin_free[v].clamp(0.0, 1.0);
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
                let to_curve = f.curve_point - pos;
                let tangent = to_curve - n_v * to_curve.dot(n_v);
                let raw_pinch = spec.pinch * spec.strength * f.weight;
                let factor = if raw_pinch > 0.0 { raw_pinch.min(1.0) } else { raw_pinch };
                indent + tangent * factor
            })
            .collect(),
        StrokeBrush::Pinch => fields
            .iter()
            .enumerate()
            .map(|(v, f)| {
                if f.weight <= 0.0 {
                    return Vec3::ZERO;
                }
                let pos = Vec3::from(positions[v]);
                let n_v = directions[v];
                let to_curve = f.curve_point - pos;
                let tangent = to_curve - n_v * to_curve.dot(n_v);
                let raw_pinch = spec.pinch * spec.strength * f.weight;
                let factor = if raw_pinch > 0.0 { raw_pinch.min(1.0) } else { raw_pinch };
                tangent * factor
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
    let (_, curve_length_m) = polyline_segments(&spec.curve, spec.closed)?;

    let has_faces = region_faces.map_or(!mesh.indices.is_empty(), |f| !f.is_empty());
    if n == 0 || !has_faces {
        return Ok(StrokeResult {
            deltas: vec![[0.0; 3]; n],
            curve_length_m,
            active_vertices: 0,
        });
    }

    let mean_edge = mean_edge_length(mesh, region_faces, spec.radius_m);
    #[allow(clippy::cast_precision_loss)]
    let cap_step = curve_length_m / MAX_SAMPLES as f32;
    let step = (0.25 * mean_edge)
        .min(0.15 * spec.radius_m)
        .max(cap_step)
        .max(MIN_STEP_M);

    let welded_faces: Vec<_> = mesh.indices.iter().map(|f| f.map(|v| twins[v as usize])).collect();
    let directions = normals(&mesh.positions, &welded_faces, twins);

    let (graph, included) = match spec.distance {
        StrokeDistance::Geodesic => {
            let surface_graph = SurfaceGraph::new(mesh, twins, region_faces);
            let inc = (0..n).map(|v| surface_graph.includes(v)).collect::<Vec<_>>();
            (Some(surface_graph), inc)
        }
        StrokeDistance::Euclidean => {
            let mut inc = vec![false; n];
            if let Some(faces) = region_faces {
                for &f in faces {
                    for v in mesh.indices[f as usize] {
                        inc[v as usize] = true;
                    }
                }
            } else {
                for &face in mesh.indices.iter() {
                    for v in face {
                        inc[v as usize] = true;
                    }
                }
            }
            (None, inc)
        }
    };

    let primary = evaluate_pass(
        mesh,
        twins,
        &directions,
        pin_free,
        spec,
        &spec.curve,
        step,
        graph.as_ref(),
        &included,
        project,
    )?;

    let fields = if spec.mirror {
        let reflected: Vec<[f32; 3]> = spec.curve.iter().map(|&p| mirror(Vec3::from(p)).to_array()).collect();
        let secondary = evaluate_pass(
            mesh,
            twins,
            &directions,
            pin_free,
            spec,
            &reflected,
            step,
            graph.as_ref(),
            &included,
            project,
        )?;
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
}
