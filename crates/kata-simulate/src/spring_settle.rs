//! Deterministic damped Verlet/PBD spring-chain equilibrium solver aligned with `VRMC_springBone` 1.0.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DMat4, DQuat, DVec3};
use kata_kernel::{matrix, world_matrices};
use kata_model::{ColliderShape, JointLimit, Skeleton, SpringBones};
use serde::{Deserialize, Serialize};

const DEFAULT_DT: f64 = 1.0 / 60.0;
const DEFAULT_MAX_STEPS: usize = 240;
const DEFAULT_TOLERANCE_M: f64 = 1e-5;
const MIN_SETTLE_STEPS: usize = 8;
const COLLIDER_SUB_ITERS: usize = 3;
const EPS: f64 = 1e-12;

const fn default_dt() -> f64 {
    DEFAULT_DT
}
const fn default_max_steps() -> usize {
    DEFAULT_MAX_STEPS
}
const fn default_tolerance_m() -> f64 {
    DEFAULT_TOLERANCE_M
}

#[allow(clippy::cast_possible_truncation)]
const fn to_f32(value: f64) -> f32 {
    value as f32
}

/// Solver settings for [`settle_springs`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringSettleSpec {
    #[serde(default = "default_dt")]
    pub dt: f64,
    #[serde(default = "default_max_steps")]
    pub max_steps: usize,
    #[serde(default = "default_tolerance_m")]
    pub tolerance_m: f64,
}

impl Default for SpringSettleSpec {
    fn default() -> Self {
        Self {
            dt: DEFAULT_DT,
            max_steps: DEFAULT_MAX_STEPS,
            tolerance_m: DEFAULT_TOLERANCE_M,
        }
    }
}

/// Convergence and contact summary returned by [`settle_springs`].
#[derive(Clone, Debug, Serialize)]
pub struct SpringSettleReport {
    pub converged: bool,
    pub iterations: usize,
    pub max_displacement_m: f64,
    /// The farthest a joint of each spring has moved, by the name of the spring.
    pub displacement_m: BTreeMap<String, f64>,
    pub final_step_delta_m: f64,
    pub collider_contacts: usize,
    pub total_contact_resolutions: usize,
    pub max_bone_length_error_m: f64,
    pub chains: usize,
    pub joints_settled: usize,
    pub warnings: Vec<String>,
}

/// Settled posed skeleton and convergence receipt.
#[derive(Debug)]
pub struct SpringSettleOutput {
    pub skeleton: Skeleton,
    pub report: SpringSettleReport,
}

#[derive(Clone, Copy)]
enum WorldCollider {
    Sphere { center: DVec3, radius: f64 },
    Capsule { start: DVec3, tail: DVec3, radius: f64 },
    Plane { point: DVec3, normal: DVec3 },
}

impl WorldCollider {
    fn resolve(self, point: DVec3, pivot: DVec3, bone_len: f64, hit_radius: f64, fallback_dir: DVec3) -> Option<DVec3> {
        let (closest, radius) = match self {
            Self::Sphere { center, radius } => (center, radius),
            Self::Capsule { start, tail, radius } => {
                let ab = tail - start;
                let len2 = ab.length_squared();
                let q = if len2 <= EPS {
                    start
                } else {
                    let t = ((point - start).dot(ab) / len2).clamp(0.0, 1.0);
                    start + ab * t
                };
                (q, radius)
            }
            Self::Plane { point: origin, normal } => {
                let signed_dist = (point - origin).dot(normal);
                if signed_dist >= hit_radius {
                    return None;
                }
                let p_plane = point + normal * (hit_radius - signed_dist);
                // Project directly onto the sphere-plane intersection circle so bone-length reprojection
                // does not push the tail back across the plane.
                let pivot_h = (pivot - origin).dot(normal) - hit_radius;
                if pivot_h <= -bone_len {
                    return Some(pivot + normal * bone_len);
                }
                if pivot_h < bone_len {
                    let circle_center = pivot - normal * pivot_h;
                    let circle_r = pivot_h.mul_add(-pivot_h, bone_len * bone_len).max(0.0).sqrt();
                    let radial = p_plane - circle_center;
                    let radial_dir = radial
                        .try_normalize()
                        .or_else(|| (fallback_dir - normal * fallback_dir.dot(normal)).try_normalize())
                        .unwrap_or_else(|| normal.any_orthonormal_vector());
                    return Some(circle_center + radial_dir * circle_r);
                }
                return Some(p_plane);
            }
        };
        let min_dist = radius + hit_radius;
        let diff = point - closest;
        let dist = diff.length();
        if dist < min_dist {
            let dir = if dist > EPS {
                diff / dist
            } else {
                fallback_dir.try_normalize().unwrap_or(DVec3::Y)
            };
            Some(closest + dir * min_dist)
        } else {
            None
        }
    }
}

#[derive(Clone, Copy)]
enum PreparedLimit {
    Cone { axis_and_limit_rot: DQuat, angle: f64 },
    Hinge { axis_and_limit_rot: DQuat, angle: f64 },
}

impl PreparedLimit {
    fn apply(self, world_dir: DVec3, base_world_rot: DQuat) -> DVec3 {
        let (axis_and_limit_rot, is_hinge, angle) = match self {
            Self::Cone {
                axis_and_limit_rot,
                angle,
            } => (axis_and_limit_rot, false, angle),
            Self::Hinge {
                axis_and_limit_rot,
                angle,
            } => (axis_and_limit_rot, true, angle),
        };
        let limit_world_rot = (base_world_rot * axis_and_limit_rot).normalize();
        let local_dir = (limit_world_rot.conjugate() * world_dir).normalize();
        let limit_angle = angle.clamp(0.0, std::f64::consts::PI);
        let cos_a = limit_angle.cos();
        let clamped = if is_hinge {
            let proj_sq = local_dir.y.mul_add(local_dir.y, local_dir.z * local_dir.z);
            if proj_sq <= EPS {
                DVec3::Y
            } else {
                let proj = DVec3::new(0.0, local_dir.y, local_dir.z) / proj_sq.sqrt();
                if proj.y < cos_a {
                    let sin_a = cos_a.mul_add(-cos_a, 1.0).max(0.0).sqrt();
                    let z_sign = if proj.z < 0.0 { -1.0 } else { 1.0 };
                    DVec3::new(0.0, cos_a, sin_a * z_sign)
                } else {
                    proj
                }
            }
        } else if local_dir.y < cos_a {
            let sin_a = cos_a.mul_add(-cos_a, 1.0).max(0.0).sqrt();
            let horiz_sq = local_dir.y.mul_add(-local_dir.y, 1.0).max(0.0);
            if horiz_sq <= EPS {
                DVec3::new(0.0, cos_a, sin_a)
            } else {
                let scale = sin_a / horiz_sq.sqrt();
                DVec3::new(local_dir.x * scale, cos_a, local_dir.z * scale)
            }
        } else {
            local_dir
        };
        (limit_world_rot * clamped).normalize()
    }
}

fn limit_axis_rotation(bone_axis_local: DVec3) -> DQuat {
    let dot = bone_axis_local.y;
    if dot <= -1.0 + 1e-12 {
        DQuat::from_xyzw(1.0, 0.0, 0.0, 0.0)
    } else {
        DQuat::from_xyzw(bone_axis_local.z, 0.0, -bone_axis_local.x, dot + 1.0).normalize()
    }
}

struct ChainSegment {
    joint_idx: usize,
    bone_len: f64,
    bone_axis_local: DVec3,
    init_local_rot: DQuat,
    inter_rot_to_child: DQuat,
    stiffness: f64,
    drag_force: f64,
    gravity_power: f64,
    gravity_dir: DVec3,
    hit_radius: f64,
    limit: Option<PreparedLimit>,
}

struct PreparedChain {
    parent_world_rot: DQuat,
    root_world_pos: DVec3,
    center_to_world: DMat4,
    world_to_center: DMat4,
    segments: Vec<ChainSegment>,
    initial_tails: Vec<DVec3>,
    colliders: Vec<WorldCollider>,
}

fn safe_rotation_arc(from: DVec3, to: DVec3, fallback_dir: DVec3) -> DQuat {
    let dot = from.dot(to);
    if dot > -1.0 + 1e-6 {
        return DQuat::from_rotation_arc(from, to).normalize();
    }
    let axis = from
        .cross(fallback_dir)
        .try_normalize()
        .unwrap_or_else(|| from.any_orthonormal_vector());
    DQuat::from_axis_angle(axis, std::f64::consts::PI).normalize()
}

fn world_rot_of(mat: &DMat4) -> DQuat {
    let m3 = DMat3::from_mat4(*mat);
    let x = m3.x_axis.try_normalize().unwrap_or(DVec3::X);
    let y = (m3.y_axis - x * m3.y_axis.dot(x)).try_normalize().unwrap_or(DVec3::Y);
    let z = x.cross(y).try_normalize().unwrap_or(DVec3::Z);
    DQuat::from_mat3(&DMat3::from_cols(x, y, z)).normalize()
}

fn world_scale_max(mat: &DMat4) -> f64 {
    let m3 = DMat3::from_mat4(*mat);
    m3.x_axis.length().max(m3.y_axis.length()).max(m3.z_axis.length())
}

fn validate_isotropic_world(mat: &DMat4, context: &str) -> Result<(), String> {
    let m3 = DMat3::from_mat4(*mat);
    let sx = m3.x_axis.length();
    let sy = m3.y_axis.length();
    let sz = m3.z_axis.length();
    let max_s = sx.max(sy).max(sz);
    let min_s = sx.min(sy).min(sz);
    if !max_s.is_finite() || min_s <= EPS || m3.determinant() <= 0.0 {
        return Err(format!(
            "{context}: degenerate or reflected world transform (axis scales [{sx:.4}, {sy:.4}, {sz:.4}])"
        ));
    }
    let rel_aniso = (max_s - min_s) / max_s;
    let ux = m3.x_axis / sx;
    let uy = m3.y_axis / sy;
    let uz = m3.z_axis / sz;
    let max_shear = ux.dot(uy).abs().max(uy.dot(uz).abs()).max(uz.dot(ux).abs());
    if rel_aniso > 1e-4 || max_shear > 1e-4 {
        return Err(format!(
            "{context}: non-uniform or sheared ancestor scale [{sx:.4}, {sy:.4}, {sz:.4}] \
             cannot preserve world bone lengths under rigid joint rotation; bake or normalize ancestor scales first"
        ));
    }
    Ok(())
}

fn validate_spec(spec: &SpringSettleSpec) -> Result<(), String> {
    if !spec.dt.is_finite() || spec.dt <= 0.0 {
        return Err(format!("dt must be finite and > 0; got {}", spec.dt));
    }
    if spec.max_steps == 0 {
        return Err("max_steps must be >= 1".into());
    }
    if !spec.tolerance_m.is_finite() || spec.tolerance_m < 0.0 {
        return Err(format!("tolerance_m must be finite and >= 0; got {}", spec.tolerance_m));
    }
    Ok(())
}

fn build_world_colliders(
    skeleton: &Skeleton,
    worlds: &[DMat4],
    spring_bones: &SpringBones,
) -> Result<BTreeMap<String, WorldCollider>, String> {
    let mut out = BTreeMap::new();
    for (name, col) in &spring_bones.colliders {
        let j = skeleton
            .index(&col.joint)
            .ok_or_else(|| format!("collider {name:?} references unknown joint {:?}", col.joint))?;
        let w = worlds[j];
        let s = world_scale_max(&w);
        let wc = match col.shape {
            ColliderShape::Sphere { offset, radius } => {
                if !offset.iter().all(|v| v.is_finite()) {
                    return Err(format!("collider {name:?} offset must contain finite numbers"));
                }
                if !radius.is_finite() || radius < 0.0 {
                    return Err(format!("collider {name:?} radius must be finite and >= 0"));
                }
                let local = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
                WorldCollider::Sphere {
                    center: w.transform_point3(local),
                    radius: f64::from(radius) * s,
                }
            }
            ColliderShape::Capsule { offset, radius, tail } => {
                if !offset.iter().all(|v| v.is_finite()) {
                    return Err(format!("collider {name:?} offset must contain finite numbers"));
                }
                if !tail.iter().all(|v| v.is_finite()) {
                    return Err(format!("collider {name:?} tail must contain finite numbers"));
                }
                if !radius.is_finite() || radius < 0.0 {
                    return Err(format!("collider {name:?} radius must be finite and >= 0"));
                }
                let lo = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
                let lt = DVec3::new(f64::from(tail[0]), f64::from(tail[1]), f64::from(tail[2]));
                WorldCollider::Capsule {
                    start: w.transform_point3(lo),
                    tail: w.transform_point3(lt),
                    radius: f64::from(radius) * s,
                }
            }
            ColliderShape::Plane { offset, normal } => {
                if !offset.iter().all(|v| v.is_finite()) {
                    return Err(format!("collider {name:?} offset must contain finite numbers"));
                }
                if !normal.iter().all(|v| v.is_finite()) {
                    return Err(format!("collider {name:?} normal must contain finite numbers"));
                }
                let ln = DVec3::new(f64::from(normal[0]), f64::from(normal[1]), f64::from(normal[2]));
                if ln.length_squared() <= EPS {
                    return Err(format!("collider {name:?} normal must be non-zero"));
                }
                let m3 = DMat3::from_mat4(w);
                let normal_world = if m3.determinant().abs() > EPS {
                    (m3.inverse().transpose() * ln).try_normalize()
                } else {
                    None
                }
                .ok_or_else(|| format!("collider {name:?} normal could not be transformed to world space"))?;
                let lo = DVec3::new(f64::from(offset[0]), f64::from(offset[1]), f64::from(offset[2]));
                WorldCollider::Plane {
                    point: w.transform_point3(lo),
                    normal: normal_world,
                }
            }
        };
        out.insert(name.clone(), wc);
    }
    Ok(out)
}

fn local_quat(skeleton: &Skeleton, idx: usize) -> DQuat {
    let q = skeleton.rotations[idx];
    DQuat::from_xyzw(f64::from(q[0]), f64::from(q[1]), f64::from(q[2]), f64::from(q[3])).normalize()
}

fn validate_spring_joint_params(sj: &kata_model::SpringJoint) -> Result<DVec3, String> {
    if !sj.stiffness.is_finite() || sj.stiffness < 0.0 {
        return Err(format!("joint {:?} stiffness must be finite and >= 0", sj.joint));
    }
    if !sj.drag_force.is_finite() || !(0.0..=1.0).contains(&sj.drag_force) {
        return Err(format!("joint {:?} drag_force must be finite in [0, 1]", sj.joint));
    }
    if !sj.gravity_power.is_finite() || sj.gravity_power < 0.0 {
        return Err(format!("joint {:?} gravity_power must be finite and >= 0", sj.joint));
    }
    if !sj.hit_radius.is_finite() || sj.hit_radius < 0.0 {
        return Err(format!("joint {:?} hit_radius must be finite and >= 0", sj.joint));
    }
    if !sj.gravity_dir.iter().all(|v| v.is_finite()) {
        return Err(format!("joint {:?} gravity_dir must contain finite numbers", sj.joint));
    }
    let g_raw = DVec3::new(
        f64::from(sj.gravity_dir[0]),
        f64::from(sj.gravity_dir[1]),
        f64::from(sj.gravity_dir[2]),
    );
    if let Some(limit) = &sj.limit {
        let (rotation, angle) = match *limit {
            JointLimit::Cone { rotation, angle } | JointLimit::Hinge { rotation, angle } => (rotation, angle),
        };
        if !angle.is_finite() || !(0.0..=std::f32::consts::PI).contains(&angle) {
            return Err(format!(
                "joint {:?} limit angle must be finite in [0, pi]; got {angle}",
                sj.joint
            ));
        }
        if !rotation.iter().all(|v| v.is_finite()) {
            return Err(format!(
                "joint {:?} limit rotation must contain finite numbers",
                sj.joint
            ));
        }
        let q_len2: f64 = rotation.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
        if q_len2 <= EPS {
            return Err(format!(
                "joint {:?} limit rotation must be a non-zero quaternion",
                sj.joint
            ));
        }
    }
    g_raw
        .try_normalize()
        .ok_or_else(|| format!("joint {:?} gravity_dir must be non-zero", sj.joint))
}

struct ValidatedChain {
    spring_index: usize,
    root_depth: usize,
    joint_indices: Vec<usize>,
    gravity_dirs: Vec<DVec3>,
    inter_rots: Vec<DQuat>,
    center_idx: Option<usize>,
}

#[allow(clippy::too_many_lines)]
fn validate_chains(
    skeleton: &Skeleton,
    worlds: &[DMat4],
    spring_bones: &SpringBones,
    world_colliders: &BTreeMap<String, WorldCollider>,
) -> Result<(Vec<ValidatedChain>, Vec<String>), String> {
    if spring_bones.springs.is_empty() {
        return Err("spring_settle requires at least one spring chain".into());
    }

    let mut validated = Vec::with_capacity(spring_bones.springs.len());
    let mut warnings = Vec::new();
    let mut claimed = BTreeSet::new();

    for (si, spring) in spring_bones.springs.iter().enumerate() {
        if spring.joints.len() < 2 {
            warnings.push(format!("spring[{si}] has fewer than 2 joints; skipped"));
            continue;
        }
        let mut joint_indices = Vec::with_capacity(spring.joints.len());
        let mut gravity_dirs = Vec::with_capacity(spring.joints.len());
        for sj in &spring.joints {
            let idx = skeleton
                .index(&sj.joint)
                .ok_or_else(|| format!("spring[{si}] references unknown joint {:?}", sj.joint))?;
            gravity_dirs.push(validate_spring_joint_params(sj)?);
            joint_indices.push(idx);
        }

        // Validate descendant order, claim all explicit + skipped intermediate joints,
        // and accumulate local rotations of skipped intermediate joints per segment.
        let mut owned = joint_indices.clone();
        let mut inter_rots = Vec::with_capacity(joint_indices.len() - 1);
        for pair in joint_indices.windows(2) {
            let (parent, child) = (pair[0], pair[1]);
            let mut inter_rot = DQuat::IDENTITY;
            let mut found = false;
            for ancestor in skeleton.ancestors(child) {
                if ancestor == parent {
                    found = true;
                    break;
                }
                owned.push(ancestor);
                inter_rot = (local_quat(skeleton, ancestor) * inter_rot).normalize();
            }
            if !found {
                return Err(format!(
                    "spring[{si}]: joint {:?} is not a descendant of {:?}",
                    skeleton.names[child], skeleton.names[parent]
                ));
            }
            inter_rots.push(inter_rot);
        }
        for idx in owned {
            if !claimed.insert(idx) {
                return Err(format!(
                    "joint {:?} is already claimed by another spring chain",
                    skeleton.names[idx]
                ));
            }
        }

        let root_idx = joint_indices[0];
        if let Ok(p) = usize::try_from(skeleton.parents[root_idx]) {
            validate_isotropic_world(
                &worlds[p],
                &format!("spring[{si}] parent joint {:?}", skeleton.names[p]),
            )?;
        }
        for &j_idx in &joint_indices {
            validate_isotropic_world(
                &worlds[j_idx],
                &format!("spring[{si}] joint {:?}", skeleton.names[j_idx]),
            )?;
        }

        let center_idx = if let Some(center_name) = &spring.center {
            let cid = skeleton
                .index(center_name)
                .ok_or_else(|| format!("spring[{si}] center references unknown joint {center_name:?}"))?;
            if cid == root_idx || skeleton.ancestors(cid).any(|ancestor| ancestor == root_idx) {
                return Err(format!(
                    "spring[{si}]: center joint {center_name:?} cannot be the spring root {:?} or its descendant",
                    skeleton.names[root_idx]
                ));
            }
            if worlds[cid].determinant().abs() <= EPS {
                return Err(format!(
                    "spring[{si}]: center joint {center_name:?} has a singular world transform"
                ));
            }
            Some(cid)
        } else {
            None
        };

        for gname in &spring.collider_groups {
            let members = spring_bones
                .collider_groups
                .get(gname)
                .ok_or_else(|| format!("spring[{si}] references unknown collider group {gname:?}"))?;
            for cname in members {
                if !world_colliders.contains_key(cname) {
                    return Err(format!(
                        "collider group {gname:?} references unknown collider {cname:?}"
                    ));
                }
            }
        }

        let root_depth = skeleton.ancestors(root_idx).count();
        validated.push(ValidatedChain {
            spring_index: si,
            root_depth,
            joint_indices,
            gravity_dirs,
            inter_rots,
            center_idx,
        });
    }

    if validated.is_empty() {
        return Err("no valid spring chains with at least 2 joints".into());
    }
    // Settle ancestor chains strictly before descendant chains so downstream chains solve in updated parent frames.
    validated.sort_by_key(|c| (c.root_depth, c.spring_index));
    Ok((validated, warnings))
}

fn prepare_limit(limit: &JointLimit, bone_axis_local: DVec3) -> PreparedLimit {
    let axis_rot = limit_axis_rotation(bone_axis_local);
    match *limit {
        JointLimit::Cone { rotation, angle } => {
            let q = DQuat::from_xyzw(
                f64::from(rotation[0]),
                f64::from(rotation[1]),
                f64::from(rotation[2]),
                f64::from(rotation[3]),
            )
            .normalize();
            PreparedLimit::Cone {
                axis_and_limit_rot: (axis_rot * q).normalize(),
                angle: f64::from(angle),
            }
        }
        JointLimit::Hinge { rotation, angle } => {
            let q = DQuat::from_xyzw(
                f64::from(rotation[0]),
                f64::from(rotation[1]),
                f64::from(rotation[2]),
                f64::from(rotation[3]),
            )
            .normalize();
            PreparedLimit::Hinge {
                axis_and_limit_rot: (axis_rot * q).normalize(),
                angle: f64::from(angle),
            }
        }
    }
}

fn prepare_single_chain(
    skeleton: &Skeleton,
    worlds: &[DMat4],
    spring_bones: &SpringBones,
    world_colliders: &BTreeMap<String, WorldCollider>,
    chain: &ValidatedChain,
) -> Result<PreparedChain, String> {
    let si = chain.spring_index;
    let spring = &spring_bones.springs[si];
    let root_idx = chain.joint_indices[0];

    let (center_to_world, world_to_center) = if let Some(cid) = chain.center_idx {
        let c_world = worlds[cid];
        if c_world.determinant().abs() <= EPS {
            return Err(format!(
                "spring[{si}]: center joint {:?} has a singular world transform",
                skeleton.names[cid]
            ));
        }
        (c_world, c_world.inverse())
    } else {
        (DMat4::IDENTITY, DMat4::IDENTITY)
    };
    let parent_world_rot = usize::try_from(skeleton.parents[root_idx])
        .ok()
        .map_or(DQuat::IDENTITY, |p| world_rot_of(&worlds[p]));
    let root_world_pos = worlds[root_idx].w_axis.truncate();

    let mut segments = Vec::with_capacity(chain.joint_indices.len() - 1);
    let mut initial_tails = Vec::with_capacity(chain.joint_indices.len() - 1);
    for k in 0..(chain.joint_indices.len() - 1) {
        let j_idx = chain.joint_indices[k];
        let c_idx = chain.joint_indices[k + 1];
        let sj = &spring.joints[k];
        let gravity_dir = chain.gravity_dirs[k];

        let pivot_w = worlds[j_idx].w_axis.truncate();
        let tail_w = worlds[c_idx].w_axis.truncate();
        let bone_vec_w = tail_w - pivot_w;
        let bone_len = bone_vec_w.length();
        if bone_len <= 1e-9 {
            return Err(format!(
                "spring[{si}]: zero-length segment between {:?} and {:?}",
                skeleton.names[j_idx], skeleton.names[c_idx]
            ));
        }
        let joint_world_rot = world_rot_of(&worlds[j_idx]);
        let bone_axis_local = (joint_world_rot.conjugate() * (bone_vec_w / bone_len)).normalize();
        let init_local_rot = local_quat(skeleton, j_idx);
        let limit = sj.limit.as_ref().map(|lim| prepare_limit(lim, bone_axis_local));

        segments.push(ChainSegment {
            joint_idx: j_idx,
            bone_len,
            bone_axis_local,
            init_local_rot,
            inter_rot_to_child: chain.inter_rots[k],
            stiffness: f64::from(sj.stiffness),
            drag_force: f64::from(sj.drag_force),
            gravity_power: f64::from(sj.gravity_power),
            gravity_dir,
            hit_radius: f64::from(sj.hit_radius),
            limit,
        });
        initial_tails.push(tail_w);
    }

    let mut active_colliders = Vec::new();
    for gname in &spring.collider_groups {
        if let Some(members) = spring_bones.collider_groups.get(gname) {
            for cname in members {
                if let Some(wc) = world_colliders.get(cname) {
                    active_colliders.push(*wc);
                }
            }
        }
    }

    Ok(PreparedChain {
        parent_world_rot,
        root_world_pos,
        center_to_world,
        world_to_center,
        segments,
        initial_tails,
        colliders: active_colliders,
    })
}

struct ChainResult {
    local_rotations: Vec<(usize, [f32; 4])>,
    converged: bool,
    iterations: usize,
    max_displacement_m: f64,
    final_step_delta_m: f64,
    final_contacts: usize,
    total_resolutions: usize,
}

fn antiparallel_perturbation(seg: &ChainSegment, prev_dir: DVec3, external_disp: DVec3) -> DVec3 {
    // Break unstable 180-degree anti-parallel equilibrium deterministically once when external
    // forces pull opposite to the segment direction; stable stiff chains stay untouched.
    if seg.gravity_power > EPS && prev_dir.dot(seg.gravity_dir) < -1.0 + 1e-6 && external_disp.dot(prev_dir) < -EPS {
        let perp = DVec3::Z
            .cross(seg.gravity_dir)
            .try_normalize()
            .unwrap_or_else(|| DVec3::X.cross(seg.gravity_dir).normalize());
        perp * (2e-3 * seg.bone_len)
    } else {
        DVec3::ZERO
    }
}

#[allow(clippy::too_many_arguments)]
fn project_tail_with_colliders(
    mut candidate: DVec3,
    pivot: DVec3,
    bone_len: f64,
    world_rest_dir: DVec3,
    base_world_rot: DQuat,
    hit_radius: f64,
    limit: Option<PreparedLimit>,
    colliders: &[WorldCollider],
) -> (DVec3, DVec3, usize) {
    let mut dir = (candidate - pivot).try_normalize().unwrap_or(world_rest_dir);
    if let Some(lim) = limit {
        dir = lim.apply(dir, base_world_rot);
    }
    candidate = pivot + dir * bone_len;
    let mut resolutions = 0_usize;
    for _ in 0..COLLIDER_SUB_ITERS {
        let mut pushed = false;
        for &col in colliders {
            if let Some(resolved) = col.resolve(candidate, pivot, bone_len, hit_radius, pivot - candidate) {
                candidate = resolved;
                pushed = true;
                resolutions += 1;
            }
        }
        dir = (candidate - pivot).try_normalize().unwrap_or(world_rest_dir);
        if let Some(lim) = limit {
            dir = lim.apply(dir, base_world_rot);
        }
        candidate = pivot + dir * bone_len;
        if !pushed {
            break;
        }
    }
    (candidate, dir, resolutions)
}

/// Where the tails of a chain are now and were a step ago, in the frame of its center.
struct ChainState {
    cur: Vec<DVec3>,
    prev: Vec<DVec3>,
}

impl ChainState {
    fn still(chain: &PreparedChain, tails: &[DVec3]) -> Self {
        let cur: Vec<DVec3> = tails
            .iter()
            .map(|&p| chain.world_to_center.transform_point3(p))
            .collect();
        Self { prev: cur.clone(), cur }
    }
}

struct StepResult {
    rotations: Vec<DQuat>,
    delta: f64,
    residual: f64,
    contacts: usize,
    resolutions: usize,
}

fn step_chain(chain: &PreparedChain, state: &mut ChainState, dt: f64) -> StepResult {
    let mut out = StepResult {
        rotations: Vec::with_capacity(chain.segments.len()),
        delta: 0.0,
        residual: 0.0,
        contacts: 0,
        resolutions: 0,
    };
    let mut parent_rot = chain.parent_world_rot;
    let mut pivot = chain.root_world_pos;

    for (k, seg) in chain.segments.iter().enumerate() {
        let base_world_rot = (parent_rot * seg.init_local_rot).normalize();
        let world_rest_dir = (base_world_rot * seg.bone_axis_local).normalize();

        let cur_tail_w = chain.center_to_world.transform_point3(state.cur[k]);
        let prev_tail_w = chain.center_to_world.transform_point3(state.prev[k]);
        let prev_dir = (cur_tail_w - pivot).try_normalize().unwrap_or(world_rest_dir);

        let inertia = (cur_tail_w - prev_tail_w) * (1.0 - seg.drag_force);
        let stiffness_disp = world_rest_dir * (seg.stiffness * dt);
        let gravity_disp = seg.gravity_dir * (seg.gravity_power * dt);
        let external_disp = stiffness_disp + gravity_disp;
        let raw_next = cur_tail_w + inertia + external_disp + antiparallel_perturbation(seg, prev_dir, external_disp);

        let (next_tail, dir, res_count) = project_tail_with_colliders(
            raw_next,
            pivot,
            seg.bone_len,
            world_rest_dir,
            base_world_rot,
            seg.hit_radius,
            seg.limit,
            &chain.colliders,
        );
        out.resolutions += res_count;
        out.contacts += usize::from(res_count > 0);

        // Evaluate zero-inertia projected-force residual so turning points of undamped
        // oscillations (where inertia briefly cancels external forces) cannot falsely converge.
        let probe_raw = next_tail + external_disp + antiparallel_perturbation(seg, dir, external_disp);
        let (probe_tail, _, _) = project_tail_with_colliders(
            probe_raw,
            pivot,
            seg.bone_len,
            world_rest_dir,
            base_world_rot,
            seg.hit_radius,
            seg.limit,
            &chain.colliders,
        );
        out.residual = out.residual.max(probe_tail.distance(next_tail));
        out.delta = out.delta.max(next_tail.distance(cur_tail_w));

        state.prev[k] = state.cur[k];
        state.cur[k] = chain.world_to_center.transform_point3(next_tail);

        let delta_rot = safe_rotation_arc(world_rest_dir, dir, prev_dir);
        let world_rot = (delta_rot * base_world_rot).normalize();
        out.rotations.push((parent_rot.conjugate() * world_rot).normalize());

        parent_rot = (world_rot * seg.inter_rot_to_child).normalize();
        pivot = next_tail;
    }
    out
}

fn local_rotations(chain: &PreparedChain, rotations: &[DQuat]) -> Vec<(usize, [f32; 4])> {
    let pairs = chain.segments.iter().zip(rotations);
    pairs.map(|(seg, q)| (seg.joint_idx, q.as_quat().to_array())).collect()
}

fn solve_single_chain(chain: &PreparedChain, spec: &SpringSettleSpec) -> ChainResult {
    let mut state = ChainState::still(chain, &chain.initial_tails);
    let mut last = step_chain(chain, &mut state, spec.dt);
    let mut iterations = 1;
    let mut total_resolutions = last.resolutions;
    let settled = |step: &StepResult| step.delta <= spec.tolerance_m && step.residual <= spec.tolerance_m;
    let mut converged = iterations >= MIN_SETTLE_STEPS.min(spec.max_steps) && settled(&last);
    while !converged && iterations < spec.max_steps {
        last = step_chain(chain, &mut state, spec.dt);
        iterations += 1;
        total_resolutions += last.resolutions;
        converged = iterations >= MIN_SETTLE_STEPS.min(spec.max_steps) && settled(&last);
    }

    let max_displacement_m = state
        .cur
        .iter()
        .zip(chain.initial_tails.iter())
        .map(|(cur_c, init)| chain.center_to_world.transform_point3(*cur_c).distance(*init))
        .fold(0.0_f64, f64::max);

    ChainResult {
        local_rotations: local_rotations(chain, &last.rotations),
        converged,
        iterations,
        max_displacement_m,
        final_step_delta_m: last.delta.max(last.residual),
        final_contacts: last.contacts,
        total_resolutions,
    }
}

/// Settle spring bone chains deterministically to static/damped equilibrium under gravity, stiffness,
/// drag, and sphere/capsule collider repulsion.
pub fn settle_springs(
    skeleton: &Skeleton,
    spring_bones: &SpringBones,
    spec: &SpringSettleSpec,
) -> Result<SpringSettleOutput, String> {
    validate_spec(spec)?;
    if skeleton.names.is_empty() {
        return Err("skeleton must contain at least one joint".into());
    }

    let mut working_skeleton = skeleton.clone();
    let init_worlds_f32 = world_matrices(&working_skeleton);
    let mut worlds: Vec<DMat4> = init_worlds_f32.iter().map(|m| matrix(m).as_dmat4()).collect();
    let mut world_colliders = build_world_colliders(&working_skeleton, &worlds, spring_bones)?;
    let (chains, mut warnings) = validate_chains(&working_skeleton, &worlds, spring_bones, &world_colliders)?;

    let mut segment_rest_lengths = Vec::new();
    for chain in &chains {
        for pair in chain.joint_indices.windows(2) {
            let p_w = worlds[pair[0]].w_axis.truncate();
            let c_w = worlds[pair[1]].w_axis.truncate();
            segment_rest_lengths.push((pair[0], pair[1], c_w.distance(p_w)));
        }
    }

    let mut rotations: Vec<[f32; 4]> = working_skeleton.rotations.to_vec();
    let mut all_converged = true;
    let mut max_iters = 0_usize;
    let mut max_disp = 0.0_f64;
    let mut displacement_m = BTreeMap::new();
    let mut max_final_delta = 0.0_f64;
    let mut collider_contacts = 0_usize;
    let mut total_contact_resolutions = 0_usize;
    let mut joints_settled = 0_usize;

    for (order_idx, vchain) in chains.iter().enumerate() {
        if order_idx > 0 {
            working_skeleton.rotations = rotations.clone().into();
            let refreshed = world_matrices(&working_skeleton);
            worlds = refreshed.iter().map(|m| matrix(m).as_dmat4()).collect();
            world_colliders = build_world_colliders(&working_skeleton, &worlds, spring_bones)?;
        }
        let prepared = prepare_single_chain(&working_skeleton, &worlds, spring_bones, &world_colliders, vchain)?;
        let res = solve_single_chain(&prepared, spec);
        all_converged &= res.converged;
        max_iters = max_iters.max(res.iterations);
        max_disp = max_disp.max(res.max_displacement_m);
        displacement_m.insert(spring_name(spring_bones, vchain.spring_index), res.max_displacement_m);
        max_final_delta = max_final_delta.max(res.final_step_delta_m);
        collider_contacts += res.final_contacts;
        total_contact_resolutions += res.total_resolutions;
        joints_settled += res.local_rotations.len();
        for (j_idx, q) in res.local_rotations {
            rotations[j_idx] = q;
        }
    }

    working_skeleton.rotations = rotations.into();
    let final_worlds_f32 = world_matrices(&working_skeleton);
    let mut max_bone_length_error_m = 0.0_f64;
    for (j_idx, c_idx, init_len) in segment_rest_lengths {
        let p_w = matrix(&final_worlds_f32[j_idx]).as_dmat4().w_axis.truncate();
        let c_w = matrix(&final_worlds_f32[c_idx]).as_dmat4().w_axis.truncate();
        max_bone_length_error_m = max_bone_length_error_m.max((c_w.distance(p_w) - init_len).abs());
    }

    if !all_converged {
        warnings.push(format!(
            "spring_settle reached max_steps ({}) with final step delta {:.6} m > tolerance_m {:.6} m",
            spec.max_steps, max_final_delta, spec.tolerance_m
        ));
    }

    Ok(SpringSettleOutput {
        skeleton: working_skeleton,
        report: SpringSettleReport {
            converged: all_converged,
            iterations: max_iters,
            max_displacement_m: max_disp,
            displacement_m,
            final_step_delta_m: max_final_delta,
            collider_contacts,
            total_contact_resolutions,
            max_bone_length_error_m,
            chains: chains.len(),
            joints_settled,
            warnings,
        },
    })
}

fn spring_name(spring_bones: &SpringBones, index: usize) -> String {
    let name = &spring_bones.springs[index].name;
    name.clone().unwrap_or_else(|| format!("spring[{index}]"))
}

/// Solver settings for [`swing_springs`].
#[derive(Clone, Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringSwingSpec {
    #[serde(default = "default_dt")]
    pub dt: f64,
    /// How long the motion from the first pose to the second one takes, slow at both ends.
    pub over_s: f64,
    /// When to look, counted from the start of the motion.
    pub at_s: f64,
}

/// What the springs did on the way, returned by [`swing_springs`].
#[derive(Clone, Debug, Serialize)]
pub struct SpringSwingReport {
    pub steps: usize,
    /// How far the farthest joint of each spring is from where it would be without the springs.
    pub lag_m: BTreeMap<String, f64>,
    pub collider_contacts: usize,
    pub warnings: Vec<String>,
}

fn turn(pose: &mut Skeleton, rotations: impl IntoIterator<Item = (usize, [f32; 4])>) {
    let mut turned = pose.rotations.to_vec();
    for (joint, rotation) in rotations {
        turned[joint] = rotation;
    }
    pose.rotations = turned.into();
}

fn blended(start: &Skeleton, end: &Skeleton, share: f64) -> Skeleton {
    let share = to_f32(share);
    let mut pose = end.clone();
    let lerp = |a: [f32; 3], b: [f32; 3]| glam::Vec3::from(a).lerp(b.into(), share).to_array();
    pose.translations = std::iter::zip(start.translations.iter(), end.translations.iter())
        .map(|(&a, &b)| lerp(a, b))
        .collect();
    pose.rotations = std::iter::zip(start.rotations.iter(), end.rotations.iter())
        .map(|(&a, &b)| {
            let [a, b] = [a, b].map(|q| glam::Quat::from_array(q).normalize());
            a.slerp(b, share).to_array()
        })
        .collect();
    pose
}

/// Move a skeleton from one pose to another and return it on the way or after, with its springs swinging behind.
///
/// The springs begin where `start` has them, at rest. `end` has their joints as they are without any force.
pub fn swing_springs(
    start: &Skeleton,
    end: &Skeleton,
    spring_bones: &SpringBones,
    spec: &SpringSwingSpec,
) -> Result<(Skeleton, SpringSwingReport), String> {
    if start.names != end.names {
        return Err("start and skeleton must have the same joints".into());
    }
    for (name, value) in [("over_s", spec.over_s), ("at_s", spec.at_s)] {
        if !value.is_finite() || value < 0.0 {
            return Err(format!("{name} must be finite and >= 0; got {value}"));
        }
    }
    if !spec.dt.is_finite() || spec.dt <= 0.0 {
        return Err(format!("dt must be finite and > 0; got {}", spec.dt));
    }
    let worlds_of =
        |pose: &Skeleton| -> Vec<DMat4> { world_matrices(pose).iter().map(|m| matrix(m).as_dmat4()).collect() };
    let first = worlds_of(start);
    let end_worlds = worlds_of(end);
    let (chains, warnings) = validate_chains(
        end,
        &end_worlds,
        spring_bones,
        &build_world_colliders(end, &end_worlds, spring_bones)?,
    )?;

    let free = |chain: &ValidatedChain| -> Vec<(usize, [f32; 4])> {
        let joints = chain.joint_indices.iter();
        joints.map(|&joint| (joint, end.rotations[joint])).collect()
    };
    let mut states: Vec<Option<ChainState>> = chains.iter().map(|_| None).collect();
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let steps = (spec.at_s / spec.dt).round() as usize;
    let mut pose = end.clone();
    let mut collider_contacts = 0;
    for step in 0..=steps {
        #[allow(clippy::cast_precision_loss)]
        let time = step as f64 * spec.dt;
        let t = if spec.over_s > 0.0 {
            (time / spec.over_s).min(1.0)
        } else {
            1.0
        };
        pose = blended(start, end, t * t * 2.0_f64.mul_add(-t, 3.0));
        turn(&mut pose, chains.iter().flat_map(free));
        collider_contacts = 0;
        for (chain, state) in chains.iter().zip(&mut states) {
            let worlds = worlds_of(&pose);
            let colliders = build_world_colliders(&pose, &worlds, spring_bones)?;
            let prepared = prepare_single_chain(&pose, &worlds, spring_bones, &colliders, chain)?;
            let state = state.get_or_insert_with(|| {
                let tails: Vec<DVec3> = chain.joint_indices[1..]
                    .iter()
                    .map(|&joint| first[joint].w_axis.truncate())
                    .collect();
                ChainState::still(&prepared, &tails)
            });
            let made = step_chain(&prepared, state, spec.dt);
            collider_contacts += made.contacts;
            turn(&mut pose, local_rotations(&prepared, &made.rotations));
        }
    }

    let mut stiff = pose.clone();
    turn(&mut stiff, chains.iter().flat_map(free));
    let (swung, stiff) = (worlds_of(&pose), worlds_of(&stiff));
    let lag = |joint: usize| swung[joint].w_axis.truncate().distance(stiff[joint].w_axis.truncate());
    let lag_m = chains
        .iter()
        .map(|chain| {
            let farthest = chain.joint_indices.iter().map(|&joint| lag(joint)).fold(0.0, f64::max);
            (spring_name(spring_bones, chain.spring_index), farthest)
        })
        .collect();
    let report = SpringSwingReport {
        steps,
        lag_m,
        collider_contacts,
        warnings,
    };
    Ok((pose, report))
}

#[cfg(test)]
mod tests {
    use super::*;
    use kata_model::{Collider, Spring, SpringJoint};

    fn horizontal_chain_skeleton() -> Skeleton {
        // root at (0, 1, 0), chain along +X: c0(0,1,0) -> c1(0.1,1,0) -> c2(0.2,1,0) -> c_leaf(0.3,1,0)
        let defs: &[(&str, i32, [f32; 3])] = &[
            ("root", -1, [0.0, 1.0, 0.0]),
            ("c0", 0, [0.0, 0.0, 0.0]),
            ("c1", 1, [0.1, 0.0, 0.0]),
            ("c2", 2, [0.1, 0.0, 0.0]),
            ("c_leaf", 3, [0.1, 0.0, 0.0]),
        ];
        let count = defs.len();
        let mut skel = Skeleton {
            names: defs.iter().map(|&(n, _, _)| n.to_owned()).collect(),
            parents: defs.iter().map(|&(_, p, _)| p).collect(),
            translations: defs.iter().map(|&(_, _, t)| t).collect(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; count].into(),
            scales: vec![[1.0; 3]; count].into(),
            inverse_binds: vec![
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ];
                count
            ]
            .into(),
            bind_reference: None,
        };
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);
        skel
    }

    fn make_spring(stiffness: f32, gravity_power: f32, groups: Vec<String>) -> Spring {
        let joint = |name: &str| SpringJoint {
            joint: name.into(),
            hit_radius: 0.02,
            stiffness,
            gravity_power,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.5,
            limit: None,
        };
        Spring {
            name: Some("chain_0".into()),
            joints: vec![joint("c0"), joint("c1"), joint("c2"), joint("c_leaf")],
            collider_groups: groups,
            center: None,
        }
    }

    #[test]
    fn pure_gravity_settles_downward_and_is_bit_deterministic() {
        let skel = horizontal_chain_skeleton();
        let sb = SpringBones {
            springs: vec![make_spring(0.0, 1.0, vec![])],
            ..SpringBones::default()
        };
        let spec = SpringSettleSpec {
            max_steps: 400,
            tolerance_m: 1e-6,
            ..SpringSettleSpec::default()
        };
        let out_a = settle_springs(&skel, &sb, &spec).expect("settle A");
        let out_b = settle_springs(&skel, &sb, &spec).expect("settle B");
        assert!(out_a.report.converged);
        assert_eq!(out_a.skeleton.rotations, out_b.skeleton.rotations);
        assert!(out_a.report.max_bone_length_error_m < 1e-6);

        let w = world_matrices(&out_a.skeleton);
        let tip = [w[4][0][3], w[4][1][3], w[4][2][3]];
        // Tip should hang straight down below (0, 1, 0) at (0, 0.7, 0).
        assert!(tip[0].abs() < 1e-3, "tip={tip:?}");
        assert!((tip[1] - 0.7).abs() < 1e-3, "tip={tip:?}");
        assert!(tip[2].abs() < 1e-3, "tip={tip:?}");
    }

    #[test]
    fn collider_deflects_chain_with_exact_clearance() {
        let skel = horizontal_chain_skeleton();
        let mut colliders = BTreeMap::new();
        // Place a sphere directly below c0 at (0.04, 0.85, 0.0) with radius 0.12.
        colliders.insert(
            "blocker".into(),
            Collider {
                joint: "root".into(),
                shape: ColliderShape::Sphere {
                    offset: [0.04, -0.15, 0.0],
                    radius: 0.12,
                },
            },
        );
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("g".into(), vec!["blocker".into()]);
        let sb = SpringBones {
            colliders,
            collider_groups,
            springs: vec![make_spring(0.2, 1.0, vec!["g".into()])],
        };
        let spec = SpringSettleSpec {
            max_steps: 400,
            tolerance_m: 1e-6,
            ..SpringSettleSpec::default()
        };
        let out = settle_springs(&skel, &sb, &spec).expect("settle with collider");
        assert!(out.report.converged);
        assert!(out.report.total_contact_resolutions > 0);

        let w = world_matrices(&out.skeleton);
        let center = DVec3::new(0.04, 0.85, 0.0);
        for j in 2..=4 {
            let p = DVec3::new(f64::from(w[j][0][3]), f64::from(w[j][1][3]), f64::from(w[j][2][3]));
            let d = p.distance(center);
            assert!(d >= 0.14 - 1e-4, "joint {j} penetrated collider: dist={d:.5}");
        }
    }

    #[test]
    fn center_reference_frame_validates_and_settles_identically_under_rigid_root() {
        let mut skel = horizontal_chain_skeleton();
        // Rotate root 45 degrees around Y and translate.
        let angle = std::f32::consts::FRAC_PI_4;
        skel.rotations = vec![
            [0.0, (angle * 0.5).sin(), 0.0, (angle * 0.5).cos()],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
            [0.0, 0.0, 0.0, 1.0],
        ]
        .into();
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);

        let mut spring = make_spring(0.2, 1.0, vec![]);
        spring.center = Some("root".into());
        let sb = SpringBones {
            springs: vec![spring],
            ..SpringBones::default()
        };
        let out = settle_springs(&skel, &sb, &SpringSettleSpec::default()).expect("settle with center");
        assert!(out.report.converged);
        assert!(out.report.max_bone_length_error_m < 1e-6);

        // Reject center pointing to root of the spring chain or descendant.
        let mut bad = sb.clone();
        bad.springs[0].center = Some("c0".into());
        assert!(settle_springs(&skel, &bad, &SpringSettleSpec::default()).is_err());

        let mut bad_desc = sb.clone();
        bad_desc.springs[0].center = Some("c1".into());
        assert!(settle_springs(&skel, &bad_desc, &SpringSettleSpec::default()).is_err());

        let mut bad_unknown = sb;
        bad_unknown.springs[0].center = Some("nonexistent".into());
        assert!(settle_springs(&skel, &bad_unknown, &SpringSettleSpec::default()).is_err());
    }

    #[test]
    fn vertical_180_flip_settles_smoothly_without_nans() {
        // Chain pointing straight +Y settling straight down to -Y (180-degree rotation arc).
        let defs: &[(&str, i32, [f32; 3])] = &[
            ("root", -1, [0.0, 1.0, 0.0]),
            ("c0", 0, [0.0, 0.0, 0.0]),
            ("c1", 1, [0.0, 0.1, 0.0]),
            ("c_leaf", 2, [0.0, 0.1, 0.0]),
        ];
        let count = defs.len();
        let mut skel = Skeleton {
            names: defs.iter().map(|&(n, _, _)| n.to_owned()).collect(),
            parents: defs.iter().map(|&(_, p, _)| p).collect(),
            translations: defs.iter().map(|&(_, _, t)| t).collect(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; count].into(),
            scales: vec![[1.0; 3]; count].into(),
            inverse_binds: vec![
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ];
                count
            ]
            .into(),
            bind_reference: None,
        };
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);

        let joint = |name: &str| SpringJoint {
            joint: name.into(),
            hit_radius: 0.01,
            stiffness: 0.0,
            gravity_power: 1.0,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.5,
            limit: None,
        };
        let sb = SpringBones {
            springs: vec![Spring {
                name: Some("up".into()),
                joints: vec![joint("c0"), joint("c1"), joint("c_leaf")],
                collider_groups: vec![],
                center: Some("root".into()),
            }],
            ..SpringBones::default()
        };
        let out = settle_springs(
            &skel,
            &sb,
            &SpringSettleSpec {
                max_steps: 400,
                tolerance_m: 1e-6,
                ..SpringSettleSpec::default()
            },
        )
        .expect("180 flip settle");
        assert!(out.report.converged);
        assert!(out.skeleton.rotations.iter().flatten().all(|v| v.is_finite()));
        assert!(out.report.max_bone_length_error_m < 1e-6);
        assert!(
            out.report.max_displacement_m > 0.35,
            "expected upright chain to fall from +Y to -Y, got max_displacement_m={}",
            out.report.max_displacement_m
        );
        let w = world_matrices(&out.skeleton);
        let tip = [w[3][0][3], w[3][1][3], w[3][2][3]];
        assert!(tip[0].abs() < 1e-3, "tip={tip:?}");
        assert!((tip[1] - 0.8).abs() < 1e-3, "tip={tip:?}");
        assert!(tip[2].abs() < 1e-3, "tip={tip:?}");

        // A stiff upright chain (stiffness >= gravity_power) remains at its stable upright equilibrium.
        let stiff_joint = |name: &str| SpringJoint {
            joint: name.into(),
            hit_radius: 0.01,
            stiffness: 2.0,
            gravity_power: 0.5,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.5,
            limit: None,
        };
        let stiff_sb = SpringBones {
            springs: vec![Spring {
                name: Some("stiff_up".into()),
                joints: vec![stiff_joint("c0"), stiff_joint("c1"), stiff_joint("c_leaf")],
                collider_groups: vec![],
                center: Some("root".into()),
            }],
            ..SpringBones::default()
        };
        let stiff_out = settle_springs(&skel, &stiff_sb, &SpringSettleSpec::default()).expect("stiff upright");
        assert!(stiff_out.report.converged);
        assert!(stiff_out.report.max_displacement_m < 1e-6);
    }

    #[test]
    fn nested_chains_settle_vertically_without_double_rotation() {
        let defs: &[(&str, i32, [f32; 3])] = &[
            ("root", -1, [0.0, 1.0, 0.0]),
            ("A", 0, [0.0, 0.0, 0.0]),
            ("B", 1, [0.1, 0.0, 0.0]),
            ("C", 2, [0.0, 0.0, 0.0]),
            ("D", 3, [0.1, 0.0, 0.0]),
        ];
        let count = defs.len();
        let mut skel = Skeleton {
            names: defs.iter().map(|&(n, _, _)| n.to_owned()).collect(),
            parents: defs.iter().map(|&(_, p, _)| p).collect(),
            translations: defs.iter().map(|&(_, _, t)| t).collect(),
            rotations: vec![[0.0, 0.0, 0.0, 1.0]; count].into(),
            scales: vec![[1.0; 3]; count].into(),
            inverse_binds: vec![
                [
                    [1.0, 0.0, 0.0, 0.0],
                    [0.0, 1.0, 0.0, 0.0],
                    [0.0, 0.0, 1.0, 0.0],
                    [0.0, 0.0, 0.0, 1.0],
                ];
                count
            ]
            .into(),
            bind_reference: None,
        };
        skel.inverse_binds = kata_kernel::inverse_binds(&skel);
        let joint = |name: &str| SpringJoint {
            joint: name.into(),
            hit_radius: 0.01,
            stiffness: 0.0,
            gravity_power: 1.0,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.5,
            limit: None,
        };
        // Deliberately pass child chain CD before parent chain AB to verify hierarchy ordering.
        let sb = SpringBones {
            springs: vec![
                Spring {
                    name: Some("child".into()),
                    joints: vec![joint("C"), joint("D")],
                    collider_groups: vec![],
                    center: None,
                },
                Spring {
                    name: Some("parent".into()),
                    joints: vec![joint("A"), joint("B")],
                    collider_groups: vec![],
                    center: None,
                },
            ],
            ..SpringBones::default()
        };
        let out = settle_springs(
            &skel,
            &sb,
            &SpringSettleSpec {
                max_steps: 400,
                tolerance_m: 1e-6,
                ..SpringSettleSpec::default()
            },
        )
        .expect("nested settle");
        assert!(out.report.converged);
        let w = world_matrices(&out.skeleton);
        let p_c = DVec3::new(f64::from(w[3][0][3]), f64::from(w[3][1][3]), f64::from(w[3][2][3]));
        let p_d = DVec3::new(f64::from(w[4][0][3]), f64::from(w[4][1][3]), f64::from(w[4][2][3]));
        let cd = p_d - p_c;
        assert!(cd.x.abs() < 1e-3, "CD swung sideways: {cd:?}");
        assert!(
            (cd.y + 0.1).abs() < 1e-3,
            "CD should hang vertically [0, -0.1, 0], got {cd:?}"
        );
        assert!(cd.z.abs() < 1e-3, "CD drifted in Z: {cd:?}");
    }

    #[test]
    fn undamped_turning_point_does_not_falsely_converge_and_non_uniform_parent_scale_rejected() {
        let skel = horizontal_chain_skeleton();
        let undamped_joint = |name: &str| SpringJoint {
            joint: name.into(),
            hit_radius: 0.01,
            stiffness: 0.0,
            gravity_power: 1.0,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.0,
            limit: None,
        };
        let undamped = SpringBones {
            springs: vec![Spring {
                name: Some("osc".into()),
                joints: vec![undamped_joint("c0"), undamped_joint("c1")],
                collider_groups: vec![],
                center: None,
            }],
            ..SpringBones::default()
        };
        let out = settle_springs(
            &skel,
            &undamped,
            &SpringSettleSpec {
                max_steps: 60,
                tolerance_m: 1e-4,
                ..SpringSettleSpec::default()
            },
        )
        .expect("undamped settle");
        assert!(
            !out.report.converged,
            "undamped pendulum falsely converged at turning point: {:?}",
            out.report
        );

        let mut scaled = skel;
        let mut s = scaled.scales.to_vec();
        s[0] = [1.0, 0.5, 1.0];
        scaled.scales = s.into();
        let sb = SpringBones {
            springs: vec![make_spring(0.0, 1.0, vec![])],
            ..SpringBones::default()
        };
        assert!(settle_springs(&scaled, &sb, &SpringSettleSpec::default()).is_err());
    }

    #[test]
    fn a_swing_lags_behind_the_turn_and_ends_where_the_springs_settle() {
        let start = horizontal_chain_skeleton();
        let mut end = start.clone();
        let quarter = glam::Quat::from_rotation_y(std::f32::consts::FRAC_PI_2).to_array();
        turn(&mut end, [(0, quarter)]);
        let springs = SpringBones {
            springs: vec![Spring {
                name: Some("strand".into()),
                joints: ["c0", "c1", "c2", "c_leaf"]
                    .into_iter()
                    .map(|joint| SpringJoint {
                        joint: joint.into(),
                        stiffness: 1.0,
                        drag_force: 0.4,
                        gravity_power: 0.0,
                        gravity_dir: [0.0, -1.0, 0.0],
                        hit_radius: 0.0,
                        limit: None,
                    })
                    .collect(),
                collider_groups: Vec::new(),
                center: None,
            }],
            ..SpringBones::default()
        };
        let at = |at_s: f64| {
            let spec = SpringSwingSpec {
                dt: DEFAULT_DT,
                over_s: 0.2,
                at_s,
            };
            let (pose, report) = swing_springs(&start, &end, &springs, &spec).expect("a swing");
            let world = matrix(&world_matrices(&pose)[4]).as_dmat4().w_axis.truncate();
            (world, report.lag_m["strand"])
        };
        let (first, still) = at(0.0);
        assert!(
            first.distance(DVec3::new(0.3, 1.0, 0.0)) < 1e-6 && still < 1e-6,
            "{first} {still}"
        );
        let (_, behind) = at(0.1);
        assert!(behind > 0.05, "halfway through the turn the end trails, by {behind}");
        let (last, left) = at(3.0);
        assert!(
            last.distance(DVec3::new(0.0, 1.0, -0.3)) < 1e-3 && left < 1e-3,
            "{last} {left}"
        );
        // Springs that hang at rest stay there while nothing moves.
        let mut heavy = springs.clone();
        for joint in &mut heavy.springs[0].joints {
            joint.gravity_power = 0.8;
        }
        let hangs = settle_springs(&start, &heavy, &SpringSettleSpec::default())
            .expect("settled")
            .skeleton;
        let spec = SpringSwingSpec {
            dt: DEFAULT_DT,
            over_s: 0.4,
            at_s: 0.1,
        };
        let (held, _) = swing_springs(&hangs, &start, &heavy, &spec).expect("a pose that is held");
        let [there, here] = [&hangs, &held].map(|pose| matrix(&world_matrices(pose)[4]).as_dmat4().w_axis.truncate());
        assert!(there.y < 0.9 && there.distance(here) < 1e-3, "{there} {here}");
        // The same pose as without the detour.
        let settled = settle_springs(&end, &springs, &SpringSettleSpec::default())
            .expect("settled")
            .skeleton;
        let there = matrix(&world_matrices(&settled)[4]).as_dmat4().w_axis.truncate();
        assert!(last.distance(there) < 1e-3, "{last} {there}");
    }

    #[test]
    fn plane_collider_keeps_chain_in_allowed_half_space() {
        let skel = horizontal_chain_skeleton();
        let mut colliders = BTreeMap::new();
        // Horizontal floor plane at y = 0.90 (offset -0.10 from root at y=1.0), normal +Y.
        colliders.insert(
            "floor".into(),
            Collider {
                joint: "root".into(),
                shape: ColliderShape::Plane {
                    offset: [0.0, -0.10, 0.0],
                    normal: [0.0, 1.0, 0.0],
                },
            },
        );
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("g".into(), vec!["floor".into()]);
        let sb = SpringBones {
            colliders,
            collider_groups,
            springs: vec![make_spring(0.1, 1.0, vec!["g".into()])],
        };
        let out = settle_springs(
            &skel,
            &sb,
            &SpringSettleSpec {
                max_steps: 400,
                tolerance_m: 1e-6,
                ..SpringSettleSpec::default()
            },
        )
        .expect("settle against plane");
        assert!(out.report.converged);
        assert!(out.report.total_contact_resolutions > 0);
        let w = world_matrices(&out.skeleton);
        // Every active tail joint (c1..c_leaf) must stay >= plane_y + hit_radius (0.90 + 0.02 = 0.92).
        for j in 2..=4 {
            let y = f64::from(w[j][1][3]);
            assert!(y >= 0.92 - 1e-4, "joint {j} penetrated plane: y={y:.5}");
        }

        // Zero plane normal must be rejected.
        let mut bad = sb;
        bad.colliders.get_mut("floor").expect("floor").shape = ColliderShape::Plane {
            offset: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 0.0],
        };
        assert!(settle_springs(&skel, &bad, &SpringSettleSpec::default()).is_err());
    }

    #[test]
    fn cone_and_hinge_limits_clamp_settled_angles_and_reject_bad_params() {
        let skel = horizontal_chain_skeleton();
        let angle_rad = 30.0_f32.to_radians();
        let mut spring = make_spring(0.0, 1.0, vec![]);
        for j in &mut spring.joints[..3] {
            j.limit = Some(JointLimit::Cone {
                rotation: [0.0, 0.0, 0.0, 1.0],
                angle: angle_rad,
            });
        }
        let sb_cone = SpringBones {
            springs: vec![spring],
            ..SpringBones::default()
        };
        let out_cone = settle_springs(
            &skel,
            &sb_cone,
            &SpringSettleSpec {
                max_steps: 400,
                tolerance_m: 1e-6,
                ..SpringSettleSpec::default()
            },
        )
        .expect("cone settle");
        assert!(out_cone.report.converged);
        let w = world_matrices(&out_cone.skeleton);
        // First segment rest dir is +X; cone limit 30 deg keeps c0->c1 within 30 deg of +X.
        let p0 = DVec3::new(f64::from(w[1][0][3]), f64::from(w[1][1][3]), f64::from(w[1][2][3]));
        let p1 = DVec3::new(f64::from(w[2][0][3]), f64::from(w[2][1][3]), f64::from(w[2][2][3]));
        let dir0 = (p1 - p0).normalize();
        let bend0 = dir0.dot(DVec3::X).clamp(-1.0, 1.0).acos();
        assert!(
            bend0 <= f64::from(angle_rad) + 1e-3 && bend0 >= f64::from(angle_rad) - 1e-2,
            "cone bend={bend0:.4}, expected ~{angle_rad:.4}"
        );

        // Hinge limit with identity rotation on a +X bone aligns +Y -> +X via rotation around Z by -90 deg,
        // so hinge local X (rotation axis) is world +Y (horizontal XZ plane) and gravity -Y is blocked!
        let mut hinge_spring = make_spring(0.0, 1.0, vec![]);
        for j in &mut hinge_spring.joints[..3] {
            j.gravity_dir = [0.0, -0.5, 0.866_025_4]; // diagonal in YZ
            j.limit = Some(JointLimit::Hinge {
                rotation: [0.0, 0.0, 0.0, 1.0],
                angle: 20.0_f32.to_radians(),
            });
        }
        let sb_hinge = SpringBones {
            springs: vec![hinge_spring],
            ..SpringBones::default()
        };
        let out_hinge = settle_springs(
            &skel,
            &sb_hinge,
            &SpringSettleSpec {
                max_steps: 400,
                tolerance_m: 1e-6,
                ..SpringSettleSpec::default()
            },
        )
        .expect("hinge settle");
        assert!(out_hinge.report.converged);
        let wh = world_matrices(&out_hinge.skeleton);
        let hp0 = DVec3::new(f64::from(wh[1][0][3]), f64::from(wh[1][1][3]), f64::from(wh[1][2][3]));
        let hp1 = DVec3::new(f64::from(wh[2][0][3]), f64::from(wh[2][1][3]), f64::from(wh[2][2][3]));
        let hdir = (hp1 - hp0).normalize();
        // Hinge axis is world +Y (since axis_rot maps +Y -> +X via -90 deg around Z, mapping +X -> -Y),
        // so hdir.y must be clamped to ~0 while bending up to 20 deg in XZ.
        assert!(hdir.y.abs() < 1e-3, "hinge allowed out-of-plane Y motion: {hdir:?}");
        let hbend = hdir.dot(DVec3::X).clamp(-1.0, 1.0).acos();
        assert!(
            hbend <= f64::from(20.0_f32.to_radians()) + 1e-3,
            "hinge exceeded angle limit: {hbend:.4}"
        );

        // Out-of-range angle and zero quaternion must be rejected.
        let mut bad_angle = sb_cone.clone();
        bad_angle.springs[0].joints[0].limit = Some(JointLimit::Cone {
            rotation: [0.0, 0.0, 0.0, 1.0],
            angle: 4.0,
        });
        assert!(settle_springs(&skel, &bad_angle, &SpringSettleSpec::default()).is_err());

        let mut bad_quat = sb_cone;
        bad_quat.springs[0].joints[0].limit = Some(JointLimit::Hinge {
            rotation: [0.0, 0.0, 0.0, 0.0],
            angle: 0.5,
        });
        assert!(settle_springs(&skel, &bad_quat, &SpringSettleSpec::default()).is_err());
    }
}
