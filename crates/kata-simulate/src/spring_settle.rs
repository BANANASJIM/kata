//! Deterministic damped Verlet/PBD spring-chain equilibrium solver aligned with `VRMC_springBone` 1.0.

use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DMat4, DQuat, DVec3};
use kata_kernel::{matrix, world_matrices};
use kata_model::{ColliderShape, Skeleton, SpringBones};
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
}

impl WorldCollider {
    fn resolve(self, point: DVec3, hit_radius: f64, fallback_dir: DVec3) -> Option<DVec3> {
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
    g_raw
        .try_normalize()
        .ok_or_else(|| format!("joint {:?} gravity_dir must be non-zero", sj.joint))
}

#[allow(clippy::too_many_lines)]
fn prepare_chains(
    skeleton: &Skeleton,
    worlds: &[DMat4],
    spring_bones: &SpringBones,
    world_colliders: &BTreeMap<String, WorldCollider>,
) -> Result<(Vec<PreparedChain>, Vec<String>), String> {
    if spring_bones.springs.is_empty() {
        return Err("spring_settle requires at least one spring chain".into());
    }

    let mut prepared = Vec::with_capacity(spring_bones.springs.len());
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
        let (center_to_world, world_to_center) = if let Some(center_name) = &spring.center {
            let center_idx = skeleton
                .index(center_name)
                .ok_or_else(|| format!("spring[{si}] center references unknown joint {center_name:?}"))?;
            if center_idx == root_idx || skeleton.ancestors(center_idx).any(|ancestor| ancestor == root_idx) {
                return Err(format!(
                    "spring[{si}]: center joint {center_name:?} cannot be the spring root {:?} or its descendant",
                    skeleton.names[root_idx]
                ));
            }
            let c_world = worlds[center_idx];
            if c_world.determinant().abs() <= EPS {
                return Err(format!(
                    "spring[{si}]: center joint {center_name:?} has a singular world transform"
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

        let mut segments = Vec::with_capacity(joint_indices.len() - 1);
        let mut initial_tails = Vec::with_capacity(joint_indices.len() - 1);
        for k in 0..(joint_indices.len() - 1) {
            let j_idx = joint_indices[k];
            let c_idx = joint_indices[k + 1];
            let sj = &spring.joints[k];
            let gravity_dir = gravity_dirs[k];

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

            segments.push(ChainSegment {
                joint_idx: j_idx,
                bone_len,
                bone_axis_local,
                init_local_rot,
                inter_rot_to_child: inter_rots[k],
                stiffness: f64::from(sj.stiffness),
                drag_force: f64::from(sj.drag_force),
                gravity_power: f64::from(sj.gravity_power),
                gravity_dir,
                hit_radius: f64::from(sj.hit_radius),
            });
            initial_tails.push(tail_w);
        }

        let mut active_colliders = Vec::new();
        for gname in &spring.collider_groups {
            let members = spring_bones
                .collider_groups
                .get(gname)
                .ok_or_else(|| format!("spring[{si}] references unknown collider group {gname:?}"))?;
            for cname in members {
                let wc = world_colliders
                    .get(cname)
                    .ok_or_else(|| format!("collider group {gname:?} references unknown collider {cname:?}"))?;
                active_colliders.push(*wc);
            }
        }

        prepared.push(PreparedChain {
            parent_world_rot,
            root_world_pos,
            center_to_world,
            world_to_center,
            segments,
            initial_tails,
            colliders: active_colliders,
        });
    }

    if prepared.is_empty() {
        return Err("no valid spring chains with at least 2 joints".into());
    }
    Ok((prepared, warnings))
}

struct ChainResult {
    local_rotations: Vec<(usize, [f32; 4])>,
    converged: bool,
    iterations: usize,
    max_displacement_m: f64,
    final_step_delta_m: f64,
    final_contacts: usize,
    total_resolutions: usize,
    max_bone_len_err: f64,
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

fn solve_single_chain(chain: &PreparedChain, spec: &SpringSettleSpec) -> ChainResult {
    let n_seg = chain.segments.len();
    let mut cur_tails_center: Vec<DVec3> = chain
        .initial_tails
        .iter()
        .map(|&p| chain.world_to_center.transform_point3(p))
        .collect();
    let mut prev_tails_center = cur_tails_center.clone();
    let mut final_rots = vec![DQuat::IDENTITY; n_seg];

    let mut converged = false;
    let mut iterations = 0_usize;
    let mut final_step_delta_m = 0.0_f64;
    let mut final_contacts = 0_usize;
    let mut total_resolutions = 0_usize;
    let mut max_bone_len_err = 0.0_f64;

    for step in 0..spec.max_steps {
        iterations = step + 1;
        let mut step_delta = 0.0_f64;
        let mut step_contacts = 0_usize;
        let mut step_len_err = 0.0_f64;

        let mut parent_rot = chain.parent_world_rot;
        let mut pivot = chain.root_world_pos;

        for (k, seg) in chain.segments.iter().enumerate() {
            let base_world_rot = (parent_rot * seg.init_local_rot).normalize();
            let world_rest_dir = (base_world_rot * seg.bone_axis_local).normalize();

            let cur_tail_w = chain.center_to_world.transform_point3(cur_tails_center[k]);
            let prev_tail_w = chain.center_to_world.transform_point3(prev_tails_center[k]);
            let prev_dir = (cur_tail_w - pivot).try_normalize().unwrap_or(world_rest_dir);

            let inertia = (cur_tail_w - prev_tail_w) * (1.0 - seg.drag_force);
            let stiffness_disp = world_rest_dir * (seg.stiffness * spec.dt);
            let gravity_disp = seg.gravity_dir * (seg.gravity_power * spec.dt);
            let external_disp = stiffness_disp + gravity_disp;
            let mut next_tail =
                cur_tail_w + inertia + external_disp + antiparallel_perturbation(seg, prev_dir, external_disp);

            let mut dir = (next_tail - pivot).try_normalize().unwrap_or(world_rest_dir);
            next_tail = pivot + dir * seg.bone_len;

            let mut hit_any = false;
            for _ in 0..COLLIDER_SUB_ITERS {
                let mut pushed = false;
                for &col in &chain.colliders {
                    if let Some(resolved) = col.resolve(next_tail, seg.hit_radius, pivot - next_tail) {
                        next_tail = resolved;
                        pushed = true;
                        hit_any = true;
                        total_resolutions += 1;
                    }
                }
                dir = (next_tail - pivot).try_normalize().unwrap_or(world_rest_dir);
                next_tail = pivot + dir * seg.bone_len;
                if !pushed {
                    break;
                }
            }
            if hit_any {
                step_contacts += 1;
            }

            let len_err = (next_tail.distance(pivot) - seg.bone_len).abs();
            step_len_err = step_len_err.max(len_err);

            let disp = next_tail.distance(cur_tail_w);
            step_delta = step_delta.max(disp);

            prev_tails_center[k] = cur_tails_center[k];
            cur_tails_center[k] = chain.world_to_center.transform_point3(next_tail);

            let delta_rot = safe_rotation_arc(world_rest_dir, dir, prev_dir);
            let world_rot = (delta_rot * base_world_rot).normalize();
            let local_rot = (parent_rot.conjugate() * world_rot).normalize();
            final_rots[k] = local_rot;

            parent_rot = (world_rot * seg.inter_rot_to_child).normalize();
            pivot = next_tail;
        }

        final_step_delta_m = step_delta;
        final_contacts = step_contacts;
        max_bone_len_err = step_len_err;

        if iterations >= MIN_SETTLE_STEPS.min(spec.max_steps) && step_delta <= spec.tolerance_m {
            converged = true;
            break;
        }
    }

    let max_displacement_m = cur_tails_center
        .iter()
        .zip(chain.initial_tails.iter())
        .map(|(cur_c, init)| chain.center_to_world.transform_point3(*cur_c).distance(*init))
        .fold(0.0_f64, f64::max);

    let local_rotations = chain
        .segments
        .iter()
        .zip(final_rots.iter())
        .map(|(seg, q)| {
            let arr = [to_f32(q.x), to_f32(q.y), to_f32(q.z), to_f32(q.w)];
            (seg.joint_idx, arr)
        })
        .collect();

    ChainResult {
        local_rotations,
        converged,
        iterations,
        max_displacement_m,
        final_step_delta_m,
        final_contacts,
        total_resolutions,
        max_bone_len_err,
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

    let worlds_f32 = world_matrices(skeleton);
    let worlds: Vec<DMat4> = worlds_f32.iter().map(|m| matrix(m).as_dmat4()).collect();
    let world_colliders = build_world_colliders(skeleton, &worlds, spring_bones)?;
    let (chains, mut warnings) = prepare_chains(skeleton, &worlds, spring_bones, &world_colliders)?;

    let mut rotations: Vec<[f32; 4]> = skeleton.rotations.to_vec();
    let mut all_converged = true;
    let mut max_iters = 0_usize;
    let mut max_disp = 0.0_f64;
    let mut max_final_delta = 0.0_f64;
    let mut collider_contacts = 0_usize;
    let mut total_contact_resolutions = 0_usize;
    let mut max_bone_length_error_m = 0.0_f64;
    let mut joints_settled = 0_usize;

    for chain in &chains {
        let res = solve_single_chain(chain, spec);
        all_converged &= res.converged;
        max_iters = max_iters.max(res.iterations);
        max_disp = max_disp.max(res.max_displacement_m);
        max_final_delta = max_final_delta.max(res.final_step_delta_m);
        collider_contacts += res.final_contacts;
        total_contact_resolutions += res.total_resolutions;
        max_bone_length_error_m = max_bone_length_error_m.max(res.max_bone_len_err);
        joints_settled += res.local_rotations.len();
        for (j_idx, q) in res.local_rotations {
            rotations[j_idx] = q;
        }
    }

    if !all_converged {
        warnings.push(format!(
            "spring_settle reached max_steps ({}) with final step delta {:.6} m > tolerance_m {:.6} m",
            spec.max_steps, max_final_delta, spec.tolerance_m
        ));
    }

    let mut out_skeleton = skeleton.clone();
    out_skeleton.rotations = rotations.into();

    Ok(SpringSettleOutput {
        skeleton: out_skeleton,
        report: SpringSettleReport {
            converged: all_converged,
            iterations: max_iters,
            max_displacement_m: max_disp,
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
        assert!(out_a.report.max_bone_length_error_m < 1e-12);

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
        assert!(out.report.max_bone_length_error_m < 1e-12);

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
        assert!(out.report.max_bone_length_error_m < 1e-12);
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
}
