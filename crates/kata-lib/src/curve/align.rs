//! BVH surface-normal alignment with RMF blending and optional nested-shell corridor clamping.

use glam::DVec3;
use kata_model::{Attribute, Carry, Level, Mesh, Values};
use serde::{Deserialize, Serialize};

use crate::signed_surface::SignedSurface;

use super::rmf::{double_reflection_step, polyline_tangents, transport_normal_across_tangent};
use super::{CurveGraph, stable_orthogonal, to_f32};

const MIN_VEC_SQ: f64 = 1e-20;

fn default_align_profile() -> Vec<[f64; 2]> {
    vec![[0.0, 1.0], [0.35, 1.0], [0.6, 0.3], [1.0, 0.0]]
}

/// Parameters for [`curve_align_normal`].
#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct AlignNormalSpec {
    #[serde(default = "default_align_profile")]
    pub align_profile: Vec<[f64; 2]>,
    #[serde(default)]
    pub min_inner_clearance_m: Option<f64>,
    #[serde(default)]
    pub max_outer_clearance_m: Option<f64>,
}

impl Default for AlignNormalSpec {
    fn default() -> Self {
        Self {
            align_profile: default_align_profile(),
            min_inner_clearance_m: None,
            max_outer_clearance_m: None,
        }
    }
}

/// Summary report returned by [`curve_align_normal`].
#[derive(Clone, Debug, Serialize)]
pub struct AlignNormalReport {
    pub vertices: usize,
    pub segments: usize,
    pub inner_clamped: usize,
    pub outer_clamped: usize,
    pub max_clamp_move_m: f64,
    pub mean_root_alignment_dot: f64,
}

fn validate_profile(profile: &[[f64; 2]]) -> Result<Vec<[f64; 2]>, String> {
    if profile.is_empty() {
        return Err("align_profile must contain at least one (u, weight) pair".into());
    }
    let mut sorted = profile.to_vec();
    for &[u, w] in &sorted {
        if !u.is_finite() || !(0.0..=1.0).contains(&u) {
            return Err(format!("align_profile u must be in [0, 1], got {u}"));
        }
        if !w.is_finite() || !(0.0..=1.0).contains(&w) {
            return Err(format!("align_profile weight must be in [0, 1], got {w}"));
        }
    }
    sorted.sort_by(|a, b| a[0].total_cmp(&b[0]));
    Ok(sorted)
}

fn eval_profile(profile: &[[f64; 2]], u: f64) -> f64 {
    let uc = u.clamp(0.0, 1.0);
    if profile.len() == 1 || uc <= profile[0][0] {
        return profile[0][1];
    }
    let last = profile.len() - 1;
    if uc >= profile[last][0] {
        return profile[last][1];
    }
    let idx = profile.partition_point(|p| p[0] < uc).saturating_sub(1).min(last - 1);
    let [u0, w0] = profile[idx];
    let [u1, w1] = profile[idx + 1];
    let alpha = if (u1 - u0) > 1e-12 {
        ((uc - u0) / (u1 - u0)).clamp(0.0, 1.0)
    } else {
        0.0
    };
    (w1 - w0).mul_add(alpha, w0)
}

/// Blends unit vector `from` toward `target` within the plane perpendicular to unit `tangent` by `weight in [0, 1]`.
fn blend_normal_in_plane(from: DVec3, target: DVec3, tangent: DVec3, weight: f64) -> DVec3 {
    if weight <= 0.0 {
        return from;
    }
    if weight >= 1.0 {
        return target;
    }
    let cos_a = from.dot(target).clamp(-1.0, 1.0);
    let sin_a = tangent.dot(from.cross(target));
    let angle = sin_a.atan2(cos_a) * weight;
    let b = tangent.cross(from);
    let blended = from * angle.cos() + b * angle.sin();
    let ortho = blended - tangent * blended.dot(tangent);
    ortho.try_normalize().unwrap_or(target)
}

/// Aligns `point["curve_normal"]` to `surface` outward normals blended along `curve_u` into Wang 2008 RMF,
/// with optional nested-shell corridor clamping between `surface` and `outer_shell`.
#[allow(clippy::too_many_lines)]
pub fn curve_align_normal(
    curves: &Mesh,
    surface: &Mesh,
    outer_shell: Option<&Mesh>,
    spec: &AlignNormalSpec,
) -> Result<(Mesh, AlignNormalReport), String> {
    let profile = validate_profile(&spec.align_profile)?;
    if let Some(d) = spec.min_inner_clearance_m
        && (!d.is_finite() || d < 0.0)
    {
        return Err(format!("min_inner_clearance_m must be finite and nonnegative, got {d}"));
    }
    if let Some(d) = spec.max_outer_clearance_m
        && (!d.is_finite() || d < 0.0)
    {
        return Err(format!("max_outer_clearance_m must be finite and nonnegative, got {d}"));
    }
    if outer_shell.is_none()
        && let (Some(lo), Some(hi)) = (spec.min_inner_clearance_m, spec.max_outer_clearance_m)
        && hi < lo
    {
        return Err(format!(
            "max_outer_clearance_m ({hi}) must be >= min_inner_clearance_m ({lo}) when outer_shell is omitted"
        ));
    }

    let mut graph = CurveGraph::from_mesh(curves)?;
    let inner_surf = SignedSurface::from_region(surface, None)?.surface;
    let outer_surf = outer_shell
        .map(|m| SignedSurface::from_region(m, None).map(|r| r.surface))
        .transpose()?;

    // Step 1: Optional nested-shell corridor clamping.
    let mut inner_clamped = 0_usize;
    let mut outer_clamped = 0_usize;
    let mut max_clamp_move_m = 0.0_f64;

    let clamp_inner = spec.min_inner_clearance_m;
    let clamp_outer = if outer_surf.is_some() {
        Some(spec.max_outer_clearance_m.unwrap_or(0.0))
    } else {
        spec.max_outer_clearance_m
    };

    if clamp_inner.is_some() || clamp_outer.is_some() {
        for (v, p) in graph.positions.iter_mut().enumerate() {
            let orig = *p;
            let is_root = graph.in_deg[v] == 0;
            let mut moved_inner = false;
            let mut moved_outer = false;

            if let Some(min_in) = clamp_inner
                && let Some((sd, foot, n_s)) = inner_surf.signed_clearance(*p)
                && sd < min_in
            {
                *p = foot + n_s * min_in;
                moved_inner = true;
            }

            if !is_root && let Some(outer_limit) = clamp_outer {
                if let Some(outer) = &outer_surf {
                    let (foot_in, n_in) = inner_surf.project_target(p.as_vec3().to_array(), 0.0);
                    let encloses_inner =
                        !outer.is_closed() || outer.signed_clearance(foot_in).is_some_and(|(sd_f, _, _)| sd_f < 0.0);
                    // Only clamp against an enclosing outer canopy whose outward normal agrees with `surface`,
                    // never sucking corridor points or roots into external solid strand tubes.
                    if encloses_inner
                        && let Some((sd_out, foot_out, n_out)) = outer.signed_clearance(*p)
                        && n_out.dot(n_in) > 0.25
                        && (foot_out - foot_in).dot(n_in) > 0.0
                        && sd_out > -outer_limit
                    {
                        *p = foot_out - n_out * outer_limit;
                        moved_outer = true;
                    }
                } else if let Some((sd_in, foot_in, n_in)) = inner_surf.signed_clearance(*p)
                    && sd_in > outer_limit
                {
                    *p = foot_in + n_in * outer_limit;
                    moved_outer = true;
                }
            }

            // Re-enforce inner clearance if outer clamp pushed the point back inside the inner shell.
            if moved_outer
                && let Some(min_in) = clamp_inner
                && let Some((sd, foot, n_s)) = inner_surf.signed_clearance(*p)
                && sd < min_in
            {
                *p = foot + n_s * min_in;
                moved_inner = true;
            }

            if moved_inner {
                inner_clamped += 1;
            }
            if moved_outer {
                outer_clamped += 1;
            }
            if moved_inner || moved_outer {
                max_clamp_move_m = max_clamp_move_m.max(p.distance(orig));
            }
        }
    }

    // Step 2: Forward-propagating surface-aligned RMF along every maximal segment.
    let (_, u_norm) = graph.vertex_arc_parameters();
    let segments = graph.segments();
    let mut seg_end_frames: Vec<(DVec3, DVec3)> = Vec::with_capacity(segments.len());
    let mut assigned = vec![false; graph.positions.len()];

    let mut root_dot_sum = 0.0_f64;
    let mut root_dot_count = 0_usize;

    for seg in &segments {
        let pts: Vec<DVec3> = seg.vertices.iter().map(|&v| graph.positions[v]).collect();
        let tangents = polyline_tangents(&pts);
        let n_seg = seg.vertices.len();

        let v0 = seg.vertices[0];
        let t0 = tangents[0];
        let base_n0 = if let Some(parent_idx) = seg.parent_segment {
            let (parent_t, parent_n) = seg_end_frames[parent_idx];
            transport_normal_across_tangent(parent_t, parent_n, t0)
        } else if graph.has_normals && graph.normals[v0].length_squared() > MIN_VEC_SQ {
            let n = graph.normals[v0];
            (n - t0 * n.dot(t0))
                .try_normalize()
                .unwrap_or_else(|| stable_orthogonal(t0))
        } else {
            stable_orthogonal(t0)
        };

        let (_, root_surf_n) = inner_surf.project_target(pts[0].as_vec3().to_array(), 0.0);
        let w0 = eval_profile(&profile, u_norm[v0]);
        let mut cur_n = (root_surf_n - t0 * root_surf_n.dot(t0))
            .try_normalize()
            .map_or(base_n0, |target0| blend_normal_in_plane(base_n0, target0, t0, w0));

        if seg.parent_segment.is_none()
            && let Some(target0) = (root_surf_n - t0 * root_surf_n.dot(t0)).try_normalize()
        {
            root_dot_sum += cur_n.dot(target0);
            root_dot_count += 1;
        }

        if !assigned[v0] {
            graph.normals[v0] = cur_n;
            assigned[v0] = true;
        }

        for k in 1..n_seg {
            let vk = seg.vertices[k];
            let tk = tangents[k];
            let rmf_n = double_reflection_step(pts[k - 1], tangents[k - 1], cur_n, pts[k], tk);
            let wk = eval_profile(&profile, u_norm[vk]);
            cur_n = if wk > 0.0 {
                let (_, station_surf_n) = inner_surf.project_target(pts[k].as_vec3().to_array(), 0.0);
                (station_surf_n - tk * station_surf_n.dot(tk))
                    .try_normalize()
                    .map_or(rmf_n, |target_k| blend_normal_in_plane(rmf_n, target_k, tk, wk))
            } else {
                rmf_n
            };
            if !assigned[vk] {
                graph.normals[vk] = cur_n;
                assigned[vk] = true;
            }
        }
        seg_end_frames.push((tangents[n_seg - 1], cur_n));
    }

    graph.has_normals = true;
    let curve_u_f32: Vec<f32> = u_norm.iter().map(|&u| to_f32(u)).collect();
    graph.extra_point_attrs.insert(
        "curve_u".to_owned(),
        Attribute {
            level: Level::Point,
            carry: Carry::Linear,
            width: 1,
            values: Values::F32(curve_u_f32.into()),
            edges: None,
        },
    );

    #[allow(clippy::cast_precision_loss)]
    let mean_root_alignment_dot = if root_dot_count > 0 {
        root_dot_sum / (root_dot_count as f64)
    } else {
        1.0
    };

    let mesh = graph.to_mesh()?;
    let report = AlignNormalReport {
        vertices: graph.positions.len(),
        segments: segments.len(),
        inner_clamped,
        outer_clamped,
        max_clamp_move_m,
        mean_root_alignment_dot,
    };
    Ok((mesh, report))
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use super::*;

    fn plane_sheet(z: f32) -> Mesh {
        Mesh {
            positions: vec![[-1.0, -1.0, z], [1.0, -1.0, z], [1.0, 1.0, z], [-1.0, 1.0, z]].into(),
            indices: vec![[0, 1, 2], [0, 2, 3]].into(),
            ..Mesh::default()
        }
    }

    fn single_chain(pts: &[[f32; 3]], init_normal: [f32; 3]) -> Mesh {
        let n = pts.len();
        let mut edges = Vec::new();
        let mut edge_ids = Vec::new();
        for k in 0..(n - 1) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_possible_wrap)]
            edges.extend_from_slice(&[k as i32, (k + 1) as i32]);
            edge_ids.push([k as u64, (k + 1) as u64]);
        }
        let mut normals = Vec::with_capacity(n * 3);
        for _ in 0..n {
            normals.extend_from_slice(&init_normal);
        }
        let mut attrs = BTreeMap::new();
        attrs.insert(
            "point".to_owned(),
            Attribute {
                level: Level::Edge,
                carry: Carry::Topology,
                width: 2,
                values: Values::I32(edges.into()),
                edges: Some(edge_ids.into()),
            },
        );
        attrs.insert(
            "curve_normal".to_owned(),
            Attribute {
                level: Level::Point,
                carry: Carry::Linear,
                width: 3,
                values: Values::F32(normals.into()),
                edges: None,
            },
        );
        Mesh {
            positions: pts.to_vec().into(),
            attributes: attrs,
            ..Mesh::default()
        }
    }

    #[test]
    fn align_normal_locks_root_to_surface_and_clamps_nested_shell_corridor() {
        let inner = plane_sheet(0.0); // outward normal +Z
        let outer = plane_sheet(0.05); // outward normal +Z at z = 0.05
        // Curve runs along -Y, starting inside inner shell (z = -0.02) and piercing past outer shell (z = 0.09).
        let pts = [
            [0.0, 0.5, -0.02],
            [0.0, 0.25, 0.02],
            [0.0, 0.0, 0.03],
            [0.0, -0.25, 0.09],
            [0.0, -0.5, 0.08],
        ];
        // Deliberately sideways initial normal (+X instead of +Z).
        let curves = single_chain(&pts, [1.0, 0.0, 0.0]);
        let spec = AlignNormalSpec {
            min_inner_clearance_m: Some(0.005),
            max_outer_clearance_m: Some(0.005),
            ..AlignNormalSpec::default()
        };
        let (out, rep) = curve_align_normal(&curves, &inner, Some(&outer), &spec).expect("align_normal");
        assert!(rep.inner_clamped >= 1);
        assert!(rep.outer_clamped >= 2);
        assert!(rep.mean_root_alignment_dot > 0.999);

        // All vertices must lie strictly within the [0.005, 0.045] Z corridor.
        for p in out.positions.iter() {
            assert!(
                p[2] >= 0.005 - 1e-5 && p[2] <= 0.045 + 1e-5,
                "corridor violated at {p:?}"
            );
        }

        // Root normal must point along +Z (surface outward normal).
        let nrms = out.attributes["curve_normal"].as_floats().expect("curve_normal");
        assert!(nrms[2] > 0.99, "root normal not aligned to +Z: {:?}", &nrms[0..3]);
    }
}
