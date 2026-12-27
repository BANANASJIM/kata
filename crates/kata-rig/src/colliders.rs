//! Part-agnostic VRM 1.0 sphere and capsule collider fitting in joint-local frames.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DMat4, DVec3};
use kata_kernel::{matrix, world_matrices};
use kata_model::{Collider, ColliderShape, Skeleton, SpringBones};

use crate::Error;

const MIN_CAPSULE_AXIS_LEN: f64 = 1e-4;
const SPHERE_REFINE_ITERS: usize = 64;
const JACOBI_MAX_ITERS: usize = 32;
const SPLIT_VOLUME_GAIN: f64 = 0.85;

#[allow(clippy::cast_precision_loss)]
const fn usize_to_f64(value: usize) -> f64 {
    value as f64
}

#[allow(clippy::cast_possible_truncation)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

const fn to_f32_3(v: DVec3) -> [f32; 3] {
    [to_f32(v.x), to_f32(v.y), to_f32(v.z)]
}

/// Requested shape fitting policy for [`fit_colliders`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FitKind {
    Sphere,
    Capsule,
    Auto,
}

impl FitKind {
    pub fn parse(raw: &str) -> Result<Self, Error> {
        match raw {
            "sphere" => Ok(Self::Sphere),
            "capsule" => Ok(Self::Capsule),
            "auto" => Ok(Self::Auto),
            other => Err(Error(format!(
                "unknown collider kind {other:?}; expected 'sphere', 'capsule', or 'auto'"
            ))),
        }
    }
}

/// Per-collider diagnostic summary.
#[derive(Clone, Debug)]
pub struct ColliderFitStats {
    pub joint: String,
    pub kind: String,
    pub points: usize,
    pub radius_m: f64,
    pub length_m: f64,
    pub max_slack_m: f64,
}

/// Output of [`fit_colliders`]: VRM-compatible [`SpringBones`] colliders/groups and per-collider metrics.
#[derive(Clone, Debug)]
pub struct FitCollidersOutput {
    pub spring_bones: SpringBones,
    pub sphere_count: usize,
    pub capsule_count: usize,
    pub joints_fitted: Vec<String>,
    pub per_collider: BTreeMap<String, ColliderFitStats>,
    pub warnings: Vec<String>,
}

fn symmetric_3x3_eigen(mut mat: [[f64; 3]; 3]) -> ([f64; 3], [DVec3; 3]) {
    let mut vecs = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..JACOBI_MAX_ITERS {
        let mut row_i = 0_usize;
        let mut col_j = 1_usize;
        let mut max_off = mat[0][1].abs();
        for (i, j) in [(0, 2), (1, 2)] {
            if mat[i][j].abs() > max_off {
                max_off = mat[i][j].abs();
                row_i = i;
                col_j = j;
            }
        }
        if max_off < 1e-15 {
            break;
        }
        let diff = mat[col_j][col_j] - mat[row_i][row_i];
        let theta = 0.5 * (2.0 * mat[row_i][col_j]).atan2(diff);
        let cos_t = theta.cos();
        let sin_t = theta.sin();
        let cc = cos_t * cos_t;
        let ss = sin_t * sin_t;
        let two_sc = 2.0 * sin_t * cos_t;

        let app = ss.mul_add(
            mat[col_j][col_j],
            two_sc.mul_add(-mat[row_i][col_j], cc * mat[row_i][row_i]),
        );
        let aqq = cc.mul_add(
            mat[col_j][col_j],
            two_sc.mul_add(mat[row_i][col_j], ss * mat[row_i][row_i]),
        );
        mat[row_i][row_i] = app;
        mat[col_j][col_j] = aqq;
        mat[row_i][col_j] = 0.0;
        mat[col_j][row_i] = 0.0;

        for idx in 0..3 {
            if idx == row_i || idx == col_j {
                continue;
            }
            let arp = mat[idx][row_i];
            let arq = mat[idx][col_j];
            mat[idx][row_i] = sin_t.mul_add(-arq, cos_t * arp);
            mat[row_i][idx] = mat[idx][row_i];
            mat[idx][col_j] = cos_t.mul_add(arq, sin_t * arp);
            mat[col_j][idx] = mat[idx][col_j];
        }
        for row in &mut vecs {
            let vrp = row[row_i];
            let vrq = row[col_j];
            row[row_i] = sin_t.mul_add(-vrq, cos_t * vrp);
            row[col_j] = cos_t.mul_add(vrq, sin_t * vrp);
        }
    }

    let mut pairs: Vec<(f64, DVec3)> = (0..3)
        .map(|col| {
            let axis = DVec3::new(vecs[0][col], vecs[1][col], vecs[2][col])
                .try_normalize()
                .unwrap_or(DVec3::Y);
            (mat[col][col], axis)
        })
        .collect();
    pairs.sort_by(|x, y| y.0.total_cmp(&x.0));
    (
        [pairs[0].0, pairs[1].0, pairs[2].0],
        [pairs[0].1, pairs[1].1, pairs[2].1],
    )
}

fn pca_frame(points: &[DVec3]) -> (DVec3, [DVec3; 3], [f64; 3]) {
    let mean = points.iter().copied().sum::<DVec3>() / usize_to_f64(points.len());
    let mut cov = [[0.0_f64; 3]; 3];
    for &p in points {
        let d = (p - mean).to_array();
        for i in 0..3 {
            for j in 0..3 {
                cov[i][j] = d[i].mul_add(d[j], cov[i][j]);
            }
        }
    }
    let inv_n = 1.0 / usize_to_f64(points.len());
    for row in &mut cov {
        for val in row {
            *val *= inv_n;
        }
    }
    let (_, axes) = symmetric_3x3_eigen(cov);
    let mut spans = [0.0_f64; 3];
    for (k, &axis) in axes.iter().enumerate() {
        let (mut lo, mut hi) = (f64::INFINITY, f64::NEG_INFINITY);
        for &p in points {
            let t = (p - mean).dot(axis);
            lo = lo.min(t);
            hi = hi.max(t);
        }
        spans[k] = (hi - lo).max(0.0);
    }
    (mean, axes, spans)
}

fn fit_tight_sphere(points: &[DVec3], margin_local: f64) -> (DVec3, f64, f64) {
    if points.len() == 1 {
        return (points[0], margin_local, 0.0);
    }
    // Ritter initialization.
    let p0 = points[0];
    let pa = *points
        .iter()
        .max_by(|a, b| a.distance_squared(p0).total_cmp(&b.distance_squared(p0)))
        .expect("non-empty");
    let pb = *points
        .iter()
        .max_by(|a, b| a.distance_squared(pa).total_cmp(&b.distance_squared(pa)))
        .expect("non-empty");

    let mut center = (pa + pb) * 0.5;
    let mut radius = pa.distance(pb) * 0.5;
    for &p in points {
        let dist = center.distance(p);
        if dist > radius {
            let new_r = f64::midpoint(radius, dist);
            let dir = (p - center) / dist;
            center += dir * (new_r - radius);
            radius = new_r;
        }
    }

    // Subgradient refinement toward the farthest point shrinks the enclosing ball tightly.
    let mut best_center = center;
    let mut best_r = points.iter().map(|&p| center.distance(p)).fold(0.0_f64, f64::max);
    for iter in 0..SPHERE_REFINE_ITERS {
        let mut far_pt = center;
        let mut far_d = 0.0_f64;
        for &p in points {
            let d = center.distance(p);
            if d > far_d {
                far_d = d;
                far_pt = p;
            }
        }
        if far_d < best_r {
            best_r = far_d;
            best_center = center;
        }
        let step = 1.0 / usize_to_f64(iter + 3);
        center = center.lerp(far_pt, step);
    }

    let exact_r = points.iter().map(|&p| best_center.distance(p)).fold(0.0_f64, f64::max);
    let min_d = points
        .iter()
        .map(|&p| best_center.distance(p))
        .fold(f64::INFINITY, f64::min);
    let slack = (exact_r - min_d).max(0.0);
    (best_center, exact_r + margin_local, slack)
}

fn dist_to_segment(p: DVec3, a: DVec3, b: DVec3) -> f64 {
    let ab = b - a;
    let len2 = ab.length_squared();
    if len2 <= 1e-18 {
        return p.distance(a);
    }
    let t = ((p - a).dot(ab) / len2).clamp(0.0, 1.0);
    p.distance(a + ab * t)
}

fn fit_tight_capsule(points: &[DVec3], margin_local: f64) -> (DVec3, DVec3, f64, f64) {
    let (mean, frame, _) = pca_frame(points);
    let main_dir = frame[0];
    let u_ax = frame[1];
    let v_ax = frame[2];

    // Center the capsule line in the perpendicular plane using the midpoint of min/max projections.
    let (mut u_lo, mut u_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    let (mut v_lo, mut v_hi) = (f64::INFINITY, f64::NEG_INFINITY);
    for &p in points {
        let rel = p - mean;
        let u = rel.dot(u_ax);
        let v = rel.dot(v_ax);
        u_lo = u_lo.min(u);
        u_hi = u_hi.max(u);
        v_lo = v_lo.min(v);
        v_hi = v_hi.max(v);
    }
    let line_origin = mean + u_ax * f64::midpoint(u_lo, u_hi) + v_ax * f64::midpoint(v_lo, v_hi);

    // Exact minimum enclosing segment at radius r_perp: every point (proj, d_perp) requires
    // t_a <= proj + sqrt(r_perp^2 - d_perp^2) and t_b >= proj - sqrt(r_perp^2 - d_perp^2).
    let r_perp = points
        .iter()
        .map(|&p| {
            let rel = p - line_origin;
            (rel - main_dir * rel.dot(main_dir)).length()
        })
        .fold(0.0_f64, f64::max);

    let mut t_a = f64::INFINITY;
    let mut t_b = f64::NEG_INFINITY;
    for &p in points {
        let rel = p - line_origin;
        let proj = rel.dot(main_dir);
        let d_perp = (rel - main_dir * proj).length();
        let cap_reach = r_perp.mul_add(r_perp, -(d_perp * d_perp)).max(0.0).sqrt();
        t_a = t_a.min(proj + cap_reach);
        t_b = t_b.max(proj - cap_reach);
    }
    if t_a > t_b {
        let mid = f64::midpoint(t_a, t_b);
        t_a = mid;
        t_b = mid;
    }

    let a = line_origin + main_dir * t_a;
    let b = line_origin + main_dir * t_b;
    let exact_r = points.iter().map(|&p| dist_to_segment(p, a, b)).fold(0.0_f64, f64::max);
    let min_d = points
        .iter()
        .map(|&p| dist_to_segment(p, a, b))
        .fold(f64::INFINITY, f64::min);
    let slack = (exact_r - min_d).max(0.0);
    (a, b, exact_r + margin_local, slack)
}

fn shape_volume(shape: &ColliderShape) -> f64 {
    let pi = std::f64::consts::PI;
    match *shape {
        ColliderShape::Sphere { radius, .. } => {
            let r = f64::from(radius);
            (4.0 / 3.0) * pi * r * r * r
        }
        ColliderShape::Capsule { offset, radius, tail } => {
            let r = f64::from(radius);
            let len = DVec3::new(f64::from(tail[0]), f64::from(tail[1]), f64::from(tail[2])).distance(DVec3::new(
                f64::from(offset[0]),
                f64::from(offset[1]),
                f64::from(offset[2]),
            ));
            (pi * r * r).mul_add(len, (4.0 / 3.0) * pi * r * r * r)
        }
        ColliderShape::Plane { .. } => f64::INFINITY,
    }
}

fn fit_single_cluster(
    points: &[DVec3],
    kind: FitKind,
    margin_local: f64,
    capsule_aspect: f64,
) -> (ColliderShape, f64, f64) {
    let (_, axes, spans) = pca_frame(points);
    let want_capsule = match kind {
        FitKind::Sphere => false,
        FitKind::Capsule => true,
        FitKind::Auto => {
            spans[0] >= MIN_CAPSULE_AXIS_LEN && (spans[1] <= 1e-6 || (spans[0] / spans[1]) >= capsule_aspect)
        }
    };

    if want_capsule {
        let (a, mut b, radius, slack) = fit_tight_capsule(points, margin_local);
        let seg_len = a.distance(b);
        if seg_len < MIN_CAPSULE_AXIS_LEN {
            if kind == FitKind::Auto {
                let (c, r, s_slack) = fit_tight_sphere(points, margin_local);
                return (
                    ColliderShape::Sphere {
                        offset: to_f32_3(c),
                        radius: to_f32(r),
                    },
                    0.0,
                    s_slack,
                );
            }
            b = a + axes[0] * MIN_CAPSULE_AXIS_LEN;
        }
        (
            ColliderShape::Capsule {
                offset: to_f32_3(a),
                radius: to_f32(radius),
                tail: to_f32_3(b),
            },
            a.distance(b),
            slack,
        )
    } else {
        let (center, radius, slack) = fit_tight_sphere(points, margin_local);
        (
            ColliderShape::Sphere {
                offset: to_f32_3(center),
                radius: to_f32(radius),
            },
            0.0,
            slack,
        )
    }
}

fn partition_along_principal_axis(points: &[DVec3], k: usize) -> Vec<Vec<DVec3>> {
    let (mean, frame, _) = pca_frame(points);
    let main_dir = frame[0];
    let mut ordered: Vec<(f64, DVec3)> = points.iter().map(|&p| ((p - mean).dot(main_dir), p)).collect();
    ordered.sort_by(|a, b| a.0.total_cmp(&b.0));

    let mut buckets = Vec::with_capacity(k);
    let n = ordered.len();
    for b in 0..k {
        let start = b * n / k;
        let end = (b + 1) * n / k;
        if end > start {
            buckets.push(ordered[start..end].iter().map(|&(_, p)| p).collect());
        }
    }
    buckets
}

fn fit_joint_colliders(
    points: &[DVec3],
    kind: FitKind,
    margin_local: f64,
    max_per_joint: usize,
    capsule_aspect: f64,
) -> Vec<(ColliderShape, usize, f64, f64)> {
    let (single_shape, single_len, single_slack) = fit_single_cluster(points, kind, margin_local, capsule_aspect);
    if max_per_joint <= 1 || points.len() < 6 {
        return vec![(single_shape, points.len(), single_len, single_slack)];
    }

    let base_vol = shape_volume(&single_shape);
    let mut best_vol = base_vol;
    let mut best = vec![(single_shape, points.len(), single_len, single_slack)];

    for k in 2..=max_per_joint {
        let buckets = partition_along_principal_axis(points, k);
        if buckets.len() < 2 || buckets.iter().any(|b| b.len() < 3) {
            continue;
        }
        let mut fitted = Vec::with_capacity(buckets.len());
        let mut total_vol = 0.0_f64;
        for bucket in &buckets {
            let (sh, len, slack) = fit_single_cluster(bucket, kind, margin_local, capsule_aspect);
            total_vol += shape_volume(&sh);
            fitted.push((sh, bucket.len(), len, slack));
        }
        if total_vol < best_vol * SPLIT_VOLUME_GAIN {
            best_vol = total_vol;
            best = fitted;
        }
    }
    best
}

fn inverse_joint_frame(world: [[f32; 4]; 4], joint: &str) -> Result<(DMat4, f64), Error> {
    let w = matrix(&world).as_dmat4();
    let linear = DMat3::from_mat4(w);
    let det = linear.determinant();
    if !det.is_finite() || det.abs() <= 1e-24 {
        return Err(Error(format!("joint {joint:?} has singular world transform")));
    }
    let inv = w.inverse();
    if !inv.is_finite() {
        return Err(Error(format!("joint {joint:?} has non-invertible world transform")));
    }
    let sx = linear.x_axis.length();
    let sy = linear.y_axis.length();
    let sz = linear.z_axis.length();
    // VRM 1.0 VRMC_springBone and spring_settle scale collider radii by max(sx, sy, sz).
    let scale = sx.max(sy).max(sz);
    if !scale.is_finite() || scale <= 1e-12 {
        return Err(Error(format!("joint {joint:?} has degenerate world scale")));
    }
    Ok((inv, scale))
}

fn world_shape_to_local(shape: &ColliderShape, inv_w: DMat4, scale: f64) -> ColliderShape {
    match *shape {
        ColliderShape::Sphere { offset, radius } => {
            let center_w = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
            ColliderShape::Sphere {
                offset: to_f32_3(inv_w.transform_point3(center_w)),
                radius: to_f32(f64::from(radius) / scale),
            }
        }
        ColliderShape::Capsule { offset, radius, tail } => {
            let a_w = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
            let b_w = DVec3::new(f64::from(tail[0]), f64::from(tail[1]), f64::from(tail[2]));
            ColliderShape::Capsule {
                offset: to_f32_3(inv_w.transform_point3(a_w)),
                radius: to_f32(f64::from(radius) / scale),
                tail: to_f32_3(inv_w.transform_point3(b_w)),
            }
        }
        ColliderShape::Plane { offset, normal } => {
            let p_w = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
            let n_w = DVec3::new(f64::from(normal[0]), f64::from(normal[1]), f64::from(normal[2]));
            let n_local = (DMat3::from_mat4(inv_w).inverse().transpose() * n_w)
                .try_normalize()
                .unwrap_or(DVec3::Z);
            ColliderShape::Plane {
                offset: to_f32_3(inv_w.transform_point3(p_w)),
                normal: to_f32_3(n_local),
            }
        }
    }
}

/// Fit tight VRM-1.0-compatible sphere and/or capsule colliders in joint-local coordinates
/// for each `(joint_name -> point_indices)` subset.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn fit_colliders(
    positions: &[[f32; 3]],
    skeleton: &Skeleton,
    joint_subsets: &BTreeMap<String, Vec<usize>>,
    kind: FitKind,
    margin_m: f64,
    max_colliders_per_joint: usize,
    capsule_aspect: f64,
    groups: Option<&BTreeMap<String, Vec<String>>>,
) -> Result<FitCollidersOutput, Error> {
    if !margin_m.is_finite() || margin_m < 0.0 {
        return Err(Error(format!("margin_m must be finite and >= 0; got {margin_m}")));
    }
    if max_colliders_per_joint == 0 {
        return Err(Error("max_colliders_per_joint must be >= 1".into()));
    }
    if !capsule_aspect.is_finite() || capsule_aspect <= 1.0 {
        return Err(Error(format!(
            "capsule_aspect must be finite and > 1.0; got {capsule_aspect}"
        )));
    }
    if joint_subsets.is_empty() {
        return Err(Error("fit_colliders requires at least one joint subset".into()));
    }
    for (i, p) in positions.iter().enumerate() {
        if !p.iter().all(|v| v.is_finite()) {
            return Err(Error(format!("position[{i}] contains non-finite coordinates")));
        }
    }

    let worlds = world_matrices(skeleton);
    let mut colliders = BTreeMap::new();
    let mut per_joint_names: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut per_collider = BTreeMap::new();
    let mut joints_fitted = Vec::new();
    let mut warnings = Vec::new();
    let mut sphere_count = 0_usize;
    let mut capsule_count = 0_usize;

    for (joint_name, indices) in joint_subsets {
        let j_idx = skeleton
            .index(joint_name)
            .ok_or_else(|| Error(format!("unknown joint {joint_name:?}")))?;
        if indices.is_empty() {
            warnings.push(format!("joint {joint_name:?}: empty vertex subset; skipped"));
            continue;
        }
        let (inv_w, scale) = inverse_joint_frame(worlds[j_idx], joint_name)?;

        let mut unique_indices = indices.clone();
        unique_indices.sort_unstable();
        unique_indices.dedup();
        let mut world_pts = Vec::with_capacity(unique_indices.len());
        for &idx in &unique_indices {
            if idx >= positions.len() {
                return Err(Error(format!(
                    "joint {joint_name:?} references vertex index {idx} out of range for {} vertices",
                    positions.len()
                )));
            }
            world_pts.push(DVec3::new(
                f64::from(positions[idx][0]),
                f64::from(positions[idx][1]),
                f64::from(positions[idx][2]),
            ));
        }

        // Fit in undistorted world space, then express offsets via inv_w and radius via 1 / max(sx, sy, sz)
        // so VRM 1.0 and spring_settle reconstruct the exact world-space collider under non-uniform scale.
        let fitted = fit_joint_colliders(&world_pts, kind, margin_m, max_colliders_per_joint, capsule_aspect);
        let multi = fitted.len() > 1;
        let mut names_for_joint = Vec::with_capacity(fitted.len());
        for (ci, (world_shape, pt_count, len_world, slack_world)) in fitted.into_iter().enumerate() {
            let cname = if multi {
                format!("{joint_name}_col_{ci:02}")
            } else {
                format!("{joint_name}_col")
            };
            let shape = world_shape_to_local(&world_shape, inv_w, scale);
            let (kind_str, r_local) = match shape {
                ColliderShape::Sphere { radius, .. } => {
                    sphere_count += 1;
                    ("sphere", f64::from(radius))
                }
                ColliderShape::Capsule { radius, .. } => {
                    capsule_count += 1;
                    ("capsule", f64::from(radius))
                }
                ColliderShape::Plane { .. } => ("plane", 0.0),
            };
            colliders.insert(
                cname.clone(),
                Collider {
                    joint: joint_name.clone(),
                    shape,
                },
            );
            per_collider.insert(
                cname.clone(),
                ColliderFitStats {
                    joint: joint_name.clone(),
                    kind: kind_str.to_owned(),
                    points: pt_count,
                    radius_m: r_local * scale,
                    length_m: len_world,
                    max_slack_m: slack_world,
                },
            );
            names_for_joint.push(cname);
        }
        joints_fitted.push(joint_name.clone());
        per_joint_names.insert(joint_name.clone(), names_for_joint);
    }

    if colliders.is_empty() {
        return Err(Error(
            "no non-empty joint subsets were available to fit colliders".into(),
        ));
    }

    let mut collider_groups = BTreeMap::new();
    if let Some(group_map) = groups {
        for (gname, joint_list) in group_map {
            if gname.is_empty() {
                return Err(Error("collider group names must be non-empty".into()));
            }
            let mut members = Vec::new();
            let mut seen = BTreeSet::new();
            for jname in joint_list {
                let Some(cnames) = per_joint_names.get(jname) else {
                    return Err(Error(format!(
                        "collider group {gname:?} references unfitted joint {jname:?}"
                    )));
                };
                for cname in cnames {
                    if seen.insert(cname.clone()) {
                        members.push(cname.clone());
                    }
                }
            }
            collider_groups.insert(gname.clone(), members);
        }
    } else {
        let all_names: Vec<String> = colliders.keys().cloned().collect();
        collider_groups.insert("default".to_owned(), all_names);
    }

    Ok(FitCollidersOutput {
        spring_bones: SpringBones {
            colliders,
            collider_groups,
            springs: Vec::new(),
        },
        sphere_count,
        capsule_count,
        joints_fitted,
        per_collider,
        warnings,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use glam::Quat;

    fn test_skeleton() -> Skeleton {
        let rot = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        let names = vec!["root".into(), "upper".into()];
        let parents = vec![-1, 0];
        let translations = vec![[0.0, 1.0, 0.0], [0.0, 0.5, 0.0]];
        let rotations = vec![[0.0, 0.0, 0.0, 1.0], rot];
        let scales = vec![[1.0; 3]; 2];
        let mut skel = Skeleton {
            names: names.into(),
            parents: parents.into(),
            translations: translations.into(),
            rotations: rotations.into(),
            scales: scales.into(),
            inverse_binds: vec![
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ];
                2
            ]
            .into(),
            bind_reference: None,
        };
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);
        skel
    }

    #[test]
    fn fits_tight_sphere_and_capsule_in_rotated_joint_local_space() {
        let skel = test_skeleton();
        let mut pts = Vec::new();
        // Sphere centered at (0.0, 1.55, 0.02) radius 0.08 around rotated joint "upper" at (0, 1.5, 0).
        let center_w = DVec3::new(0.0, 1.55, 0.02);
        let r_sph = 0.08;
        let mut sph_ids = Vec::new();
        for dx in [-1.0, 0.0, 1.0] {
            for dy in [-1.0, 0.0, 1.0] {
                for dz in [-1.0, 0.0, 1.0] {
                    let v = DVec3::new(dx, dy, dz);
                    if let Some(u) = v.try_normalize() {
                        sph_ids.push(pts.len());
                        pts.push(to_f32_3(center_w + u * r_sph));
                    }
                }
            }
        }
        // Elongated capsule along Y from y=0.9 to y=1.3 with radius 0.06 around "root" at (0, 1.0, 0).
        let mut cap_ids = Vec::new();
        let r_cap = 0.06;
        for yi in 0..=4 {
            let y = 0.1_f64.mul_add(usize_to_f64(yi), 0.9);
            for k in 0..8 {
                let phi = 2.0 * std::f64::consts::PI * usize_to_f64(k) / 8.0;
                cap_ids.push(pts.len());
                pts.push(to_f32_3(DVec3::new(r_cap * phi.cos(), y, r_cap * phi.sin())));
            }
        }

        let mut subsets = BTreeMap::new();
        subsets.insert("upper".into(), sph_ids.clone());
        subsets.insert("root".into(), cap_ids.clone());

        let out = fit_colliders(&pts, &skel, &subsets, FitKind::Auto, 0.005, 1, 1.35, None).expect("fit colliders");
        assert_eq!(out.sphere_count, 1);
        assert_eq!(out.capsule_count, 1);

        let worlds = world_matrices(&skel);
        // Verify sphere encloses every point in world space after transforming back by W[upper].
        let upper_col = &out.spring_bones.colliders["upper_col"];
        let w_upper = matrix(&worlds[1]).as_dmat4();
        let ColliderShape::Sphere { offset, radius } = upper_col.shape else {
            panic!("expected sphere for upper");
        };
        let c_world = w_upper.transform_point3(DVec3::new(
            f64::from(offset[0]),
            f64::from(offset[1]),
            f64::from(offset[2]),
        ));
        assert!(c_world.distance(center_w) < 0.005, "center={c_world:?}");
        assert!((f64::from(radius) - (r_sph + 0.005)).abs() < 0.005, "r={radius}");
        for &idx in &sph_ids {
            let p = DVec3::new(f64::from(pts[idx][0]), f64::from(pts[idx][1]), f64::from(pts[idx][2]));
            assert!(p.distance(c_world) <= f64::from(radius) + 1e-5);
        }

        // Verify capsule encloses every point in world space.
        let root_col = &out.spring_bones.colliders["root_col"];
        let w_root = matrix(&worlds[0]).as_dmat4();
        let ColliderShape::Capsule { offset, radius, tail } = root_col.shape else {
            panic!("expected capsule for root");
        };
        let a_w = w_root.transform_point3(DVec3::new(
            f64::from(offset[0]),
            f64::from(offset[1]),
            f64::from(offset[2]),
        ));
        let b_w = w_root.transform_point3(DVec3::new(f64::from(tail[0]), f64::from(tail[1]), f64::from(tail[2])));
        for &idx in &cap_ids {
            let p = DVec3::new(f64::from(pts[idx][0]), f64::from(pts[idx][1]), f64::from(pts[idx][2]));
            assert!(dist_to_segment(p, a_w, b_w) <= f64::from(radius) + 1e-5);
        }
    }

    #[test]
    fn non_uniform_joint_scale_matches_vrm_max_axis_radius_convention() {
        let mut skel = test_skeleton();
        skel.scales = vec![[2.0, 1.0, 1.0], [1.0, 0.5, 3.0]].into();
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);

        let center_w = DVec3::new(0.1, 1.05, -0.05);
        let r_sph = 0.08;
        let margin = 0.005;
        let mut pts = Vec::new();
        for dx in [-1.0, 0.0, 1.0] {
            for dy in [-1.0, 0.0, 1.0] {
                for dz in [-1.0, 0.0, 1.0] {
                    let v = DVec3::new(dx, dy, dz);
                    if let Some(u) = v.try_normalize() {
                        pts.push(to_f32_3(center_w + u * r_sph));
                    }
                }
            }
        }
        let ids: Vec<usize> = (0..pts.len()).collect();
        let mut subsets = BTreeMap::new();
        subsets.insert("root".into(), ids.clone());

        let out =
            fit_colliders(&pts, &skel, &subsets, FitKind::Auto, margin, 1, 1.35, None).expect("fit non-uniform sphere");
        assert_eq!(out.sphere_count, 1);
        assert_eq!(out.capsule_count, 0);

        let col = &out.spring_bones.colliders["root_col"];
        let ColliderShape::Sphere { offset, radius } = col.shape else {
            panic!("expected sphere under non-uniform scale");
        };
        let worlds = world_matrices(&skel);
        let w_root = matrix(&worlds[0]).as_dmat4();
        let c_world = w_root.transform_point3(DVec3::new(
            f64::from(offset[0]),
            f64::from(offset[1]),
            f64::from(offset[2]),
        ));
        let s_max = 2.0_f64;
        let r_world = f64::from(radius) * s_max;
        assert!(c_world.distance(center_w) < 1e-3, "c_world={c_world:?}");
        assert!(
            (r_world - (r_sph + margin)).abs() < 1e-3,
            "world radius={r_world}, expected={}",
            r_sph + margin
        );
        assert!(
            (out.per_collider["root_col"].radius_m - r_world).abs() < 1e-6,
            "stats radius_m mismatch"
        );
        for &idx in &ids {
            let p = DVec3::new(f64::from(pts[idx][0]), f64::from(pts[idx][1]), f64::from(pts[idx][2]));
            assert!(p.distance(c_world) <= r_world + 1e-5);
        }
    }
}
