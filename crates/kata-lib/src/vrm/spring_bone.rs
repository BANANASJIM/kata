//! `VRMC_springBone` 1.0 encoder, validator, and symmetrical glTF reader.
use std::collections::{BTreeMap, BTreeSet};

use glam::{DMat3, DMat4, DQuat, DVec3};
use kata_model::driver::Driver;
use kata_model::{Collider, ColliderShape, JointLimit, Report, Skeleton, Spring, SpringBones, SpringJoint};
use serde_json::{Map, Value, json};

use crate::import::Names;

pub const NAME: &str = "VRMC_springBone";
pub const EXTENDED_COLLIDER_NAME: &str = "VRMC_springBone_extended_collider";
pub const LIMIT_NAME: &str = "VRMC_springBone_limit";
pub const SPEC_VERSION: &str = "1.0";
const PLANE_FALLBACK_RADIUS: f32 = 1000.0;
const LONG_CHAIN_JOINTS: usize = 4;
const PENETRATION_TOL_M: f64 = 1e-4;
const DEGENERATE_SEGMENT_M: f64 = 1e-6;

/// Read-only diagnostics gathered while validating and encoding `VRMC_springBone` 1.0.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Diagnostics {
    pub spring_count: usize,
    pub active_spring_joints: usize,
    pub collider_count: usize,
    pub collider_group_count: usize,
    pub collision_pairs: usize,
    pub initial_penetrations: usize,
}

#[derive(Clone, Copy)]
enum WorldCollider {
    Sphere { center: DVec3, radius: f64 },
    Capsule { start: DVec3, tail: DVec3, radius: f64 },
    Plane { point: DVec3, normal: DVec3 },
}

impl WorldCollider {
    fn distance(self, point: DVec3) -> (f64, f64) {
        match self {
            Self::Sphere { center, radius } => (point.distance(center), radius),
            Self::Capsule { start, tail, radius } => {
                let ab = tail - start;
                let len2 = ab.length_squared();
                let closest = if len2 <= 1e-12 {
                    start
                } else {
                    let t = ((point - start).dot(ab) / len2).clamp(0.0, 1.0);
                    start + ab * t
                };
                (point.distance(closest), radius)
            }
            Self::Plane { point: origin, normal } => ((point - origin).dot(normal), 0.0),
        }
    }
}

fn skeleton_world_matrices(rig: &Skeleton) -> Vec<DMat4> {
    let n = rig.names.len();
    let local: Vec<DMat4> = (0..n)
        .map(|i| {
            let t = rig.translations[i];
            let r = rig.rotations[i];
            let s = rig.scales[i];
            let quat = DQuat::from_xyzw(f64::from(r[0]), f64::from(r[1]), f64::from(r[2]), f64::from(r[3]));
            let rot = if quat.length_squared() > 0.0 {
                quat.normalize()
            } else {
                DQuat::IDENTITY
            };
            DMat4::from_scale_rotation_translation(
                DVec3::new(f64::from(s[0]), f64::from(s[1]), f64::from(s[2])),
                rot,
                DVec3::new(f64::from(t[0]), f64::from(t[1]), f64::from(t[2])),
            )
        })
        .collect();
    let mut world = vec![DMat4::IDENTITY; n];
    let mut ready = vec![false; n];
    let mut stack = Vec::new();
    for start in 0..n {
        if ready[start] {
            continue;
        }
        let mut cursor = start;
        while !ready[cursor] {
            stack.push(cursor);
            match usize::try_from(rig.parents[cursor]).ok() {
                Some(parent) if parent < n && !ready[parent] => cursor = parent,
                _ => break,
            }
        }
        while let Some(idx) = stack.pop() {
            world[idx] = match usize::try_from(rig.parents[idx]).ok() {
                Some(parent) if parent < n => world[parent] * local[idx],
                _ => local[idx],
            };
            ready[idx] = true;
        }
    }
    world
}

fn world_scale_max(mat: &DMat4) -> f64 {
    let m3 = DMat3::from_mat4(*mat);
    m3.x_axis.length().max(m3.y_axis.length()).max(m3.z_axis.length())
}

fn build_world_colliders(
    rig: &Skeleton,
    worlds: &[DMat4],
    spring_bones: &SpringBones,
) -> BTreeMap<String, WorldCollider> {
    let mut out = BTreeMap::new();
    for (name, collider) in &spring_bones.colliders {
        let Some(j) = rig.index(&collider.joint) else {
            continue;
        };
        let w = worlds[j];
        let scale = world_scale_max(&w);
        let wc = match collider.shape {
            ColliderShape::Sphere { offset, radius } => WorldCollider::Sphere {
                center: w.transform_point3(DVec3::new(
                    f64::from(offset[0]),
                    f64::from(offset[1]),
                    f64::from(offset[2]),
                )),
                radius: f64::from(radius) * scale,
            },
            ColliderShape::Capsule { offset, radius, tail } => WorldCollider::Capsule {
                start: w.transform_point3(DVec3::new(
                    f64::from(offset[0]),
                    f64::from(offset[1]),
                    f64::from(offset[2]),
                )),
                tail: w.transform_point3(DVec3::new(f64::from(tail[0]), f64::from(tail[1]), f64::from(tail[2]))),
                radius: f64::from(radius) * scale,
            },
            ColliderShape::Plane { offset, normal } => {
                let ln = DVec3::new(f64::from(normal[0]), f64::from(normal[1]), f64::from(normal[2]));
                let m3 = DMat3::from_mat4(w);
                let world_n = if m3.determinant().abs() > 1e-12 {
                    (m3.inverse().transpose() * ln).try_normalize()
                } else {
                    None
                }
                .unwrap_or(DVec3::Z);
                WorldCollider::Plane {
                    point: w.transform_point3(DVec3::new(
                        f64::from(offset[0]),
                        f64::from(offset[1]),
                        f64::from(offset[2]),
                    )),
                    normal: world_n,
                }
            }
        };
        out.insert(name.clone(), wc);
    }
    out
}

fn check_vec3(values: [f32; 3], label: &str) -> Result<(), String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{label} must contain finite numbers"));
    }
    Ok(())
}

fn check_unit_vec3(values: [f32; 3], label: &str) -> Result<[f32; 3], String> {
    check_vec3(values, label)?;
    let norm_sq: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 1e-12 {
        return Err(format!("{label} must be non-zero"));
    }
    let norm = norm_sq.sqrt();
    #[allow(clippy::cast_possible_truncation)]
    Ok(values.map(|v| (f64::from(v) / norm) as f32))
}

fn check_unit_quat(values: [f32; 4], label: &str) -> Result<[f32; 4], String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{label} must contain finite numbers"));
    }
    let norm_sq: f64 = values.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 1e-12 {
        return Err(format!("{label} must be a non-zero quaternion"));
    }
    let norm = norm_sq.sqrt();
    #[allow(clippy::cast_possible_truncation)]
    Ok(values.map(|v| (f64::from(v) / norm) as f32))
}

fn validate_joint_limit(limit: &JointLimit, label: &str) -> Result<Value, String> {
    let (key, rotation, angle) = match *limit {
        JointLimit::Cone { rotation, angle } => ("cone", rotation, angle),
        JointLimit::Hinge { rotation, angle } => ("hinge", rotation, angle),
    };
    if !angle.is_finite() || !(0.0..=std::f32::consts::PI).contains(&angle) {
        return Err(format!("{label} limit angle must be finite in [0, pi]; got {angle}"));
    }
    let unit_rot = check_unit_quat(rotation, &format!("{label} limit rotation"))?;
    Ok(json!({
        "specVersion": SPEC_VERSION,
        "limit": {
            key: {
                "angle": angle,
                "rotation": unit_rot,
            }
        }
    }))
}

fn check_nonnegative(value: f32, label: &str) -> Result<(), String> {
    if !value.is_finite() || value < 0.0 {
        return Err(format!("{label} must be finite and >= 0; got {value}"));
    }
    Ok(())
}

fn joint_index(rig: &Skeleton, name: &str, context: &str) -> Result<usize, String> {
    rig.index(name)
        .ok_or_else(|| format!("{context} references unknown joint {name:?}"))
}

fn encode_colliders(
    rig: &Skeleton,
    joint_nodes: &[usize],
    spring_bones: &SpringBones,
) -> Result<(Vec<Value>, BTreeMap<String, usize>), String> {
    let mut encoded = Vec::with_capacity(spring_bones.colliders.len());
    let mut indices = BTreeMap::new();
    for (name, collider) in &spring_bones.colliders {
        let j = joint_index(rig, &collider.joint, &format!("collider {name:?}"))?;
        let item = match collider.shape {
            ColliderShape::Sphere { offset, radius } => {
                check_vec3(offset, &format!("collider {name:?} offset"))?;
                check_nonnegative(radius, &format!("collider {name:?} radius"))?;
                json!({
                    "node": joint_nodes[j],
                    "shape": {"sphere": {"offset": offset, "radius": radius}},
                })
            }
            ColliderShape::Capsule { offset, radius, tail } => {
                check_vec3(offset, &format!("collider {name:?} offset"))?;
                check_vec3(tail, &format!("collider {name:?} tail"))?;
                check_nonnegative(radius, &format!("collider {name:?} radius"))?;
                json!({
                    "node": joint_nodes[j],
                    "shape": {"capsule": {"offset": offset, "radius": radius, "tail": tail}},
                })
            }
            ColliderShape::Plane { offset, normal } => {
                check_vec3(offset, &format!("collider {name:?} offset"))?;
                let unit_normal = check_unit_vec3(normal, &format!("collider {name:?} normal"))?;
                let fallback_offset = [
                    unit_normal[0].mul_add(-PLANE_FALLBACK_RADIUS, offset[0]),
                    unit_normal[1].mul_add(-PLANE_FALLBACK_RADIUS, offset[1]),
                    unit_normal[2].mul_add(-PLANE_FALLBACK_RADIUS, offset[2]),
                ];
                json!({
                    "node": joint_nodes[j],
                    "shape": {"sphere": {"offset": fallback_offset, "radius": PLANE_FALLBACK_RADIUS}},
                    "extensions": {
                        EXTENDED_COLLIDER_NAME: {
                            "specVersion": SPEC_VERSION,
                            "shape": {
                                "plane": {
                                    "offset": offset,
                                    "normal": unit_normal,
                                }
                            }
                        }
                    }
                })
            }
        };
        indices.insert(name.clone(), encoded.len());
        encoded.push(item);
    }
    Ok((encoded, indices))
}

struct EncodedGroups {
    values: Vec<Value>,
    indices: BTreeMap<String, usize>,
    used_colliders: BTreeSet<String>,
}

fn encode_groups(
    spring_bones: &SpringBones,
    collider_indices: &BTreeMap<String, usize>,
) -> Result<EncodedGroups, String> {
    let mut values = Vec::with_capacity(spring_bones.collider_groups.len());
    let mut indices = BTreeMap::new();
    let mut used_colliders = BTreeSet::new();
    for (name, members) in &spring_bones.collider_groups {
        let mut refs = Vec::with_capacity(members.len());
        let mut seen = BTreeSet::new();
        for member in members {
            if !seen.insert(member.as_str()) {
                return Err(format!("collider group {name:?} lists duplicate collider {member:?}"));
            }
            let &index = collider_indices
                .get(member)
                .ok_or_else(|| format!("collider group {name:?} references unknown collider {member:?}"))?;
            used_colliders.insert(member.clone());
            refs.push(index);
        }
        let mut group = Map::new();
        group.insert("name".into(), json!(name));
        group.insert("colliders".into(), json!(refs));
        indices.insert(name.clone(), values.len());
        values.push(Value::Object(group));
    }
    Ok(EncodedGroups {
        values,
        indices,
        used_colliders,
    })
}

fn validate_spring_joint(sj: &SpringJoint, label: &str) -> Result<[f32; 3], String> {
    check_nonnegative(sj.hit_radius, &format!("{label} joint {:?} hit_radius", sj.joint))?;
    check_nonnegative(sj.stiffness, &format!("{label} joint {:?} stiffness", sj.joint))?;
    check_nonnegative(sj.gravity_power, &format!("{label} joint {:?} gravity_power", sj.joint))?;
    if !sj.drag_force.is_finite() || !(0.0..=1.0).contains(&sj.drag_force) {
        return Err(format!(
            "{label} joint {:?} drag_force must be finite in [0, 1]; got {}",
            sj.joint, sj.drag_force
        ));
    }
    check_vec3(sj.gravity_dir, &format!("{label} joint {:?} gravity_dir", sj.joint))?;
    let norm_sq: f64 = sj.gravity_dir.iter().map(|&v| f64::from(v) * f64::from(v)).sum();
    if norm_sq <= 0.0 {
        return Err(format!("{label} joint {:?} gravity_dir must be non-zero", sj.joint));
    }
    let norm = norm_sq.sqrt();
    #[allow(clippy::cast_possible_truncation)]
    Ok(sj.gravity_dir.map(|v| (f64::from(v) / norm) as f32))
}

fn claim_chain(
    rig: &Skeleton,
    indices: &[usize],
    label: &str,
    claimed: &mut BTreeMap<usize, String>,
) -> Result<(), String> {
    let mut owned = Vec::with_capacity(indices.len());
    owned.extend_from_slice(indices);
    for pair in indices.windows(2) {
        let (parent, child) = (pair[0], pair[1]);
        let mut between = Vec::new();
        let mut found = false;
        for ancestor in rig.ancestors(child) {
            if ancestor == parent {
                found = true;
                break;
            }
            between.push(ancestor);
        }
        if !found {
            return Err(format!(
                "{label}: joint {:?} is not a strict descendant of {:?}",
                rig.names[child], rig.names[parent]
            ));
        }
        owned.extend(between);
    }
    for joint in owned {
        if let Some(previous) = claimed.insert(joint, label.to_owned()) {
            return Err(format!(
                "{label}: joint {:?} is already claimed by {previous}",
                rig.names[joint]
            ));
        }
    }
    Ok(())
}

struct SpringPose<'a> {
    positions: BTreeMap<&'a str, DVec3>,
    colliders: BTreeMap<String, WorldCollider>,
}

impl<'a> SpringPose<'a> {
    fn new(rig: &'a Skeleton, springs: &SpringBones) -> Self {
        let worlds = skeleton_world_matrices(rig);
        let colliders = build_world_colliders(rig, &worlds, springs);
        let positions = rig
            .names
            .iter()
            .map(String::as_str)
            .zip(worlds.into_iter().map(|m| m.w_axis.truncate()))
            .collect();
        Self { positions, colliders }
    }

    fn overlaps<'s>(&self, spring: &'s Spring, springs: &'s SpringBones) -> BTreeMap<(&'s str, &'s str), f64> {
        let active: BTreeSet<_> = spring
            .collider_groups
            .iter()
            .filter_map(|group| springs.collider_groups.get(group))
            .flatten()
            .collect();
        let mut hits = BTreeMap::new();
        for [pivot, tail] in spring.joints.array_windows() {
            let (Some(&start), Some(&end)) = (
                self.positions.get(pivot.joint.as_str()),
                self.positions.get(tail.joint.as_str()),
            ) else {
                continue;
            };
            if start.distance(end) <= DEGENERATE_SEGMENT_M {
                continue;
            }
            for &name in &active {
                let Some(collider) = self.colliders.get(name) else {
                    continue;
                };
                let (distance, radius) = collider.distance(end);
                let depth = radius + f64::from(pivot.hit_radius) - distance;
                if depth > PENETRATION_TOL_M {
                    hits.insert((tail.joint.as_str(), name.as_str()), depth);
                }
            }
        }
        hits
    }
}

/// Tail and collider pairs penetrating only after the rest pose changed.
#[must_use]
pub fn introduced_penetrations<'a>(
    before: &Skeleton,
    after: &Skeleton,
    springs: &'a SpringBones,
) -> Vec<(&'a str, &'a str)> {
    let original = SpringPose::new(before, springs);
    let converted = SpringPose::new(after, springs);
    let mut pairs = Vec::new();
    for spring in &springs.springs {
        let prior = original.overlaps(spring, springs);
        pairs.extend(
            converted
                .overlaps(spring, springs)
                .into_keys()
                .filter(|key| !prior.contains_key(key)),
        );
    }
    pairs
}

struct EncodeContext<'a> {
    rig: &'a Skeleton,
    pose: SpringPose<'a>,
    spring_bones: &'a SpringBones,
    joint_nodes: &'a [usize],
    group_indices: &'a BTreeMap<String, usize>,
    drivers: &'a BTreeMap<String, Driver>,
    claimed: BTreeMap<usize, String>,
    used_groups: BTreeSet<String>,
    diagnostics: Diagnostics,
    warnings: Vec<String>,
}

impl EncodeContext<'_> {
    fn encode_spring(&mut self, spring: &Spring, label: &str) -> Result<Value, String> {
        if spring.joints.is_empty() {
            return Err(format!("{label} must list at least one joint"));
        }
        if spring.joints.len() == 1 {
            self.warnings.push(format!(
                "{label} has only 1 joint; spring chains need at least 2 joints to simulate"
            ));
        }
        let mut indices = Vec::with_capacity(spring.joints.len());
        let mut joints_json = Vec::with_capacity(spring.joints.len());
        for (pos, sj) in spring.joints.iter().enumerate() {
            let j = joint_index(self.rig, &sj.joint, label)?;
            let gravity_dir = validate_spring_joint(sj, label)?;
            if pos + 1 < spring.joints.len() && self.drivers.contains_key(&sj.joint) {
                self.warnings.push(format!(
                    "{label}: non-tail joint {:?} is also driven by VRMC_node_constraint",
                    sj.joint
                ));
            }
            indices.push(j);
            let mut joint_obj = Map::new();
            joint_obj.insert("node".into(), json!(self.joint_nodes[j]));
            joint_obj.insert("hitRadius".into(), json!(sj.hit_radius));
            joint_obj.insert("stiffness".into(), json!(sj.stiffness));
            joint_obj.insert("gravityPower".into(), json!(sj.gravity_power));
            joint_obj.insert("gravityDir".into(), json!(gravity_dir));
            joint_obj.insert("dragForce".into(), json!(sj.drag_force));
            if let Some(limit) = &sj.limit {
                let encoded_limit = validate_joint_limit(limit, &format!("{label} joint {:?}", sj.joint))?;
                if pos + 1 < spring.joints.len() {
                    joint_obj.insert("extensions".into(), json!({LIMIT_NAME: encoded_limit}));
                } else {
                    self.warnings.push(format!(
                        "{label}: tail joint {:?} limit omitted (VRMC_springBone_limit forbids limits on the last joint)",
                        sj.joint
                    ));
                }
            }
            joints_json.push(Value::Object(joint_obj));
        }
        claim_chain(self.rig, &indices, label, &mut self.claimed)?;

        let mut groups_json = Vec::with_capacity(spring.collider_groups.len());
        let mut seen_groups = BTreeSet::new();
        let mut group_collider_count = 0_usize;
        for group in &spring.collider_groups {
            if !seen_groups.insert(group.as_str()) {
                return Err(format!("{label} lists duplicate collider group {group:?}"));
            }
            let &index = self
                .group_indices
                .get(group)
                .ok_or_else(|| format!("{label} references unknown collider group {group:?}"))?;
            self.used_groups.insert(group.clone());
            group_collider_count += self.spring_bones.collider_groups.get(group).map_or(0, Vec::len);
            groups_json.push(index);
        }

        let active_joints = spring.joints.len().saturating_sub(1);
        self.diagnostics.active_spring_joints += active_joints;
        self.diagnostics.collision_pairs += active_joints * group_collider_count;
        let hits = self.pose.overlaps(spring, self.spring_bones);
        self.diagnostics.initial_penetrations += hits.len();
        if let Some(((joint, collider), depth)) = hits.into_iter().max_by(|a, b| a.1.total_cmp(&b.1)) {
            self.warnings.push(format!(
                "{label}: rest-pose collider penetration, deepest ({:.1} mm) at tail joint {joint:?} against collider \
                 {collider:?}: an engine pushes it out of the shape it was modelled in",
                depth * 1000.0
            ));
        }

        let mut obj = Map::new();
        if let Some(name) = &spring.name {
            obj.insert("name".into(), json!(name));
        }
        obj.insert("joints".into(), Value::Array(joints_json));
        if !groups_json.is_empty() {
            obj.insert("colliderGroups".into(), json!(groups_json));
        }
        if let Some(center) = &spring.center {
            let c = joint_index(self.rig, center, &format!("{label} center"))?;
            let root = indices[0];
            if c == root || self.rig.ancestors(c).any(|ancestor| ancestor == root) {
                return Err(format!(
                    "{label}: center joint {center:?} cannot be the spring root {:?} or its descendant",
                    self.rig.names[root]
                ));
            }
            obj.insert("center".into(), json!(self.joint_nodes[c]));
        }
        Ok(Value::Object(obj))
    }
}

/// Validate and encode [`SpringBones`] into a `VRMC_springBone` 1.0 JSON object, read-only diagnostics,
/// and suspect warnings.
pub fn encode_with_diagnostics(
    skeleton: Option<&Skeleton>,
    joint_nodes: &[usize],
    spring_bones: &SpringBones,
    drivers: &BTreeMap<String, Driver>,
) -> Result<(Value, Diagnostics, Vec<String>), String> {
    let rig = skeleton.ok_or_else(|| "spring_bones require a skeleton".to_owned())?;
    if joint_nodes.len() != rig.names.len() {
        return Err(format!(
            "joint_nodes length ({}) does not match skeleton joint count ({})",
            joint_nodes.len(),
            rig.names.len()
        ));
    }
    let (colliders_json, collider_indices) = encode_colliders(rig, joint_nodes, spring_bones)?;
    let EncodedGroups {
        values: groups_json,
        indices: group_indices,
        used_colliders,
    } = encode_groups(spring_bones, &collider_indices)?;

    let mut ctx = EncodeContext {
        rig,
        pose: SpringPose::new(rig, spring_bones),
        spring_bones,
        joint_nodes,
        group_indices: &group_indices,
        drivers,
        claimed: BTreeMap::new(),
        used_groups: BTreeSet::new(),
        diagnostics: Diagnostics {
            spring_count: spring_bones.springs.len(),
            active_spring_joints: 0,
            collider_count: spring_bones.colliders.len(),
            collider_group_count: spring_bones.collider_groups.len(),
            collision_pairs: 0,
            initial_penetrations: 0,
        },
        warnings: Vec::new(),
    };
    let mut springs_json = Vec::with_capacity(spring_bones.springs.len());
    for (i, spring) in spring_bones.springs.iter().enumerate() {
        let label = spring
            .name
            .as_deref()
            .map_or_else(|| format!("spring[{i}]"), |name| format!("spring {name:?}"));
        springs_json.push(ctx.encode_spring(spring, &label)?);
    }
    let free = |spring: &&Spring| spring.center.is_none() && spring.joints.len() >= LONG_CHAIN_JOINTS;
    let whipping = spring_bones.springs.iter().filter(free).count();
    if whipping > 0 {
        ctx.warnings.push(format!(
            "{whipping} long springs without a center reference joint: they also swing when the whole character moves, \
             and may whip when it moves fast"
        ));
    }
    for name in spring_bones.colliders.keys() {
        if !used_colliders.contains(name) {
            ctx.warnings.push(format!("unused collider {name:?}"));
        }
    }
    for name in spring_bones.collider_groups.keys() {
        if !ctx.used_groups.contains(name) {
            ctx.warnings.push(format!("unused collider group {name:?}"));
        }
    }

    let mut root = Map::new();
    root.insert("specVersion".into(), json!(SPEC_VERSION));
    if !colliders_json.is_empty() {
        root.insert("colliders".into(), Value::Array(colliders_json));
    }
    if !groups_json.is_empty() {
        root.insert("colliderGroups".into(), Value::Array(groups_json));
    }
    if !springs_json.is_empty() {
        root.insert("springs".into(), Value::Array(springs_json));
    }
    Ok((Value::Object(root), ctx.diagnostics, ctx.warnings))
}

/// Validate and encode [`SpringBones`] into a `VRMC_springBone` 1.0 JSON object and suspect warnings.
pub fn encode(
    skeleton: Option<&Skeleton>,
    joint_nodes: &[usize],
    spring_bones: &SpringBones,
    drivers: &BTreeMap<String, Driver>,
) -> Result<(Value, Vec<String>), String> {
    let (encoded, _, warnings) = encode_with_diagnostics(skeleton, joint_nodes, spring_bones, drivers)?;
    Ok((encoded, warnings))
}

#[allow(clippy::cast_possible_truncation)]
fn f32_field(map: &Value, key: &str, default: f32) -> f32 {
    map.get(key).and_then(Value::as_f64).map_or(default, |v| v as f32)
}

#[allow(clippy::cast_possible_truncation)]
fn vec3_field(map: &Value, key: &str, default: [f32; 3]) -> [f32; 3] {
    let Some(items) = map.get(key).and_then(Value::as_array) else {
        return default;
    };
    if items.len() != 3 {
        return default;
    }
    std::array::from_fn(|i| items[i].as_f64().map_or(default[i], |v| v as f32))
}

#[allow(clippy::cast_possible_truncation)]
fn vec4_field(map: &Value, key: &str, default: [f32; 4]) -> [f32; 4] {
    let Some(items) = map.get(key).and_then(Value::as_array) else {
        return default;
    };
    if items.len() != 4 {
        return default;
    }
    std::array::from_fn(|i| items[i].as_f64().map_or(default[i], |v| v as f32))
}

fn read_extended_collider(item: &Value, index: usize, report: &mut Report) -> Option<ColliderShape> {
    let ext = item.pointer(&format!("/extensions/{EXTENDED_COLLIDER_NAME}"))?;
    if ext.get("specVersion").and_then(Value::as_str) != Some(SPEC_VERSION) {
        report.losses.push(format!(
            "dropped {EXTENDED_COLLIDER_NAME} on collider {index}: only specVersion {SPEC_VERSION} is supported"
        ));
        return None;
    }
    if let Some(plane) = ext.pointer("/shape/plane") {
        return Some(ColliderShape::Plane {
            offset: vec3_field(plane, "offset", [0.0; 3]),
            normal: vec3_field(plane, "normal", [0.0, 0.0, 1.0]),
        });
    }
    report.losses.push(format!(
        "dropped {EXTENDED_COLLIDER_NAME} on collider {index}: only plane shape is supported, using fallback shape"
    ));
    None
}

fn read_joint_limit(
    joint_item: &Value,
    spring_idx: usize,
    joint_idx: usize,
    report: &mut Report,
) -> Option<JointLimit> {
    let ext = joint_item.pointer(&format!("/extensions/{LIMIT_NAME}"))?;
    if ext.get("specVersion").and_then(Value::as_str) != Some(SPEC_VERSION) {
        report.losses.push(format!(
            "dropped {LIMIT_NAME} on spring {spring_idx} joint {joint_idx}: only specVersion {SPEC_VERSION} is supported"
        ));
        return None;
    }
    let Some(limit) = ext.get("limit") else {
        report.losses.push(format!(
            "dropped {LIMIT_NAME} on spring {spring_idx} joint {joint_idx}: missing limit object"
        ));
        return None;
    };
    if let Some(cone) = limit.get("cone") {
        let Some(angle) = cone.get("angle").and_then(Value::as_f64) else {
            report.losses.push(format!(
                "dropped {LIMIT_NAME} on spring {spring_idx} joint {joint_idx}: cone limit missing angle"
            ));
            return None;
        };
        #[allow(clippy::cast_possible_truncation)]
        return Some(JointLimit::Cone {
            rotation: vec4_field(cone, "rotation", [0.0, 0.0, 0.0, 1.0]),
            angle: angle as f32,
        });
    }
    if let Some(hinge) = limit.get("hinge") {
        let Some(angle) = hinge.get("angle").and_then(Value::as_f64) else {
            report.losses.push(format!(
                "dropped {LIMIT_NAME} on spring {spring_idx} joint {joint_idx}: hinge limit missing angle"
            ));
            return None;
        };
        #[allow(clippy::cast_possible_truncation)]
        return Some(JointLimit::Hinge {
            rotation: vec4_field(hinge, "rotation", [0.0, 0.0, 0.0, 1.0]),
            angle: angle as f32,
        });
    }
    report.losses.push(format!(
        "dropped {LIMIT_NAME} on spring {spring_idx} joint {joint_idx}: only cone and hinge limits are supported"
    ));
    None
}

fn read_colliders(
    ext: &Value,
    joints: &BTreeMap<u64, String>,
    spring_bones: &mut SpringBones,
    report: &mut Report,
) -> Vec<Option<String>> {
    let mut names = Vec::new();
    for (i, item) in ext
        .get("colliders")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let Some(joint) = item.get("node").and_then(Value::as_u64).and_then(|n| joints.get(&n)) else {
            report
                .losses
                .push(format!("dropped {NAME} collider {i}: node is not a skin joint"));
            names.push(None);
            continue;
        };
        let shape = if let Some(extended) = read_extended_collider(item, i, report) {
            extended
        } else if let Some(sphere) = item.pointer("/shape/sphere") {
            ColliderShape::Sphere {
                offset: vec3_field(sphere, "offset", [0.0; 3]),
                radius: f32_field(sphere, "radius", 0.0),
            }
        } else if let Some(capsule) = item.pointer("/shape/capsule") {
            ColliderShape::Capsule {
                offset: vec3_field(capsule, "offset", [0.0; 3]),
                radius: f32_field(capsule, "radius", 0.0),
                tail: vec3_field(capsule, "tail", [0.0; 3]),
            }
        } else {
            report
                .losses
                .push(format!("dropped {NAME} collider {i}: unsupported collider shape"));
            names.push(None);
            continue;
        };
        let name = format!("collider_{i}");
        spring_bones.colliders.insert(
            name.clone(),
            Collider {
                joint: joint.clone(),
                shape,
            },
        );
        names.push(Some(name));
    }
    names
}

fn read_groups(
    ext: &Value,
    collider_names: &[Option<String>],
    spring_bones: &mut SpringBones,
    report: &mut Report,
) -> Vec<String> {
    let mut taken = Names::default();
    let mut names = Vec::new();
    for (i, item) in ext
        .get("colliderGroups")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let raw = item.get("name").and_then(Value::as_str).unwrap_or_default();
        let name = taken.unique(raw, "collider_group", i, report);
        let mut members = Vec::new();
        for index in item
            .get("colliders")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
        {
            match usize::try_from(index)
                .ok()
                .and_then(|idx| collider_names.get(idx)?.as_ref())
            {
                Some(collider) => members.push(collider.clone()),
                None => report.losses.push(format!(
                    "{NAME} colliderGroup {name:?}: dropped reference to collider {index}"
                )),
            }
        }
        spring_bones.collider_groups.insert(name.clone(), members);
        names.push(name);
    }
    names
}

pub(crate) fn read(root: &Value, joints: &BTreeMap<u64, String>, spring_bones: &mut SpringBones, report: &mut Report) {
    let Some(ext) = root.get("extensions").and_then(|e| e.get(NAME)) else {
        return;
    };
    if ext.get("specVersion").and_then(Value::as_str) != Some(SPEC_VERSION) {
        report
            .losses
            .push(format!("dropped {NAME}: only specVersion {SPEC_VERSION} is supported"));
        return;
    }
    let collider_names = read_colliders(ext, joints, spring_bones, report);
    let group_names = read_groups(ext, &collider_names, spring_bones, report);
    for (si, item) in ext
        .get("springs")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .enumerate()
    {
        let name = item.get("name").and_then(Value::as_str).map(str::to_owned);
        let raw_joints = item
            .get("joints")
            .and_then(Value::as_array)
            .map_or(&[][..], Vec::as_slice);
        let mut chain = Vec::new();
        for (ji, joint_item) in raw_joints.iter().enumerate() {
            let Some(joint) = joint_item
                .get("node")
                .and_then(Value::as_u64)
                .and_then(|n| joints.get(&n))
            else {
                report.losses.push(format!(
                    "{NAME} spring {si}: dropped joint {ji}, node is not a skin joint"
                ));
                continue;
            };
            let is_last = ji + 1 == raw_joints.len();
            let limit = if is_last {
                None
            } else {
                read_joint_limit(joint_item, si, ji, report)
            };
            chain.push(SpringJoint {
                joint: joint.clone(),
                hit_radius: f32_field(joint_item, "hitRadius", 0.0),
                stiffness: f32_field(joint_item, "stiffness", 1.0),
                gravity_power: f32_field(joint_item, "gravityPower", 0.0),
                gravity_dir: vec3_field(joint_item, "gravityDir", [0.0, -1.0, 0.0]),
                drag_force: f32_field(joint_item, "dragForce", 0.5),
                limit,
            });
        }
        if chain.is_empty() {
            report
                .losses
                .push(format!("dropped {NAME} spring {si}: no valid skin joints"));
            continue;
        }
        let mut groups = Vec::new();
        for index in item
            .get("colliderGroups")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .filter_map(Value::as_u64)
        {
            match usize::try_from(index).ok().and_then(|idx| group_names.get(idx)) {
                Some(group) => groups.push(group.clone()),
                None => report
                    .losses
                    .push(format!("{NAME} spring {si}: dropped unknown colliderGroup {index}")),
            }
        }
        let center = item.get("center").and_then(Value::as_u64).and_then(|node| {
            joints.get(&node).cloned().or_else(|| {
                report.losses.push(format!(
                    "{NAME} spring {si}: dropped center node {node}, not a skin joint"
                ));
                None
            })
        });
        spring_bones.springs.push(Spring {
            name,
            joints: chain,
            collider_groups: groups,
            center,
        });
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use kata_model::driver::Driver;
    use kata_model::{Collider, ColliderShape, Report, Skeleton, Spring, SpringBones, SpringJoint};
    use serde_json::json;

    use super::{NAME, SPEC_VERSION, encode, read};

    fn test_skeleton() -> Skeleton {
        // root(0) -> spine(1) -> chain_a(2) -> chain_b(3) -> chain_c(4)
        //         -> other(5) -> other_tip(6)
        let names = ["root", "spine", "chain_a", "chain_b", "chain_c", "other", "other_tip"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let parents = vec![-1, 0, 1, 2, 3, 1, 5];
        let count = parents.len();
        Skeleton {
            names,
            parents: parents.into(),
            translations: vec![[0.0; 3]; count].into(),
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
        }
    }

    fn spring_joint(joint: &str) -> SpringJoint {
        SpringJoint {
            joint: joint.into(),
            hit_radius: 0.02,
            stiffness: 1.0,
            gravity_power: 0.25,
            gravity_dir: [0.0, -1.0, 0.0],
            drag_force: 0.4,
            limit: None,
        }
    }

    fn valid_spring_bones() -> SpringBones {
        let mut colliders = BTreeMap::new();
        colliders.insert(
            "c_sphere".into(),
            Collider {
                joint: "spine".into(),
                shape: ColliderShape::Sphere {
                    offset: [0.0, 0.1, 0.0],
                    radius: 0.12,
                },
            },
        );
        colliders.insert(
            "c_capsule".into(),
            Collider {
                joint: "root".into(),
                shape: ColliderShape::Capsule {
                    offset: [0.0, 0.0, 0.0],
                    radius: 0.1,
                    tail: [0.0, 0.2, 0.0],
                },
            },
        );
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("body".into(), vec!["c_capsule".into(), "c_sphere".into()]);
        SpringBones {
            colliders,
            collider_groups,
            springs: vec![Spring {
                name: Some("strand".into()),
                joints: vec![
                    spring_joint("chain_a"),
                    spring_joint("chain_b"),
                    spring_joint("chain_c"),
                ],
                collider_groups: vec!["body".into()],
                center: Some("root".into()),
            }],
        }
    }

    #[test]
    fn encodes_and_reads_symmetrically() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let sb = valid_spring_bones();
        let mut drivers = BTreeMap::new();
        // Driving the tail joint is valid and produces no suspect warning.
        drivers.insert(
            "chain_c".into(),
            Driver {
                source: "spine".into(),
                weight: 0.5,
                roll: None,
                aim: None,
            },
        );
        let (encoded, warnings) = encode(Some(&rig), &joint_nodes, &sb, &drivers).expect("valid encode");
        assert!(warnings.is_empty(), "unexpected warnings: {warnings:?}");
        assert_eq!(encoded["specVersion"], SPEC_VERSION);
        assert_eq!(encoded["colliders"].as_array().map(Vec::len), Some(2));
        assert_eq!(encoded["colliderGroups"].as_array().map(Vec::len), Some(1));
        assert_eq!(encoded["springs"][0]["center"], 0);

        let root = json!({"extensions": {NAME: encoded}});
        let node_map: BTreeMap<u64, String> = rig
            .names
            .iter()
            .enumerate()
            .map(|(i, n)| (u64::try_from(i).expect("index fits u64"), n.clone()))
            .collect();
        let mut decoded = SpringBones::default();
        let mut report = Report::default();
        read(&root, &node_map, &mut decoded, &mut report);
        assert!(report.losses.is_empty(), "unexpected losses: {:?}", report.losses);
        assert_eq!(decoded.colliders.len(), 2);
        assert_eq!(decoded.collider_groups.len(), 1);
        assert!(decoded.collider_groups.contains_key("body"));
        assert_eq!(decoded.springs, sb.springs);
    }

    #[test]
    fn omits_empty_optional_arrays() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let sb = SpringBones {
            springs: vec![Spring {
                name: None,
                joints: vec![spring_joint("chain_a"), spring_joint("chain_b")],
                collider_groups: vec![],
                center: None,
            }],
            ..SpringBones::default()
        };
        let (encoded, warnings) = encode(Some(&rig), &joint_nodes, &sb, &BTreeMap::new()).expect("valid encode");
        assert_eq!(warnings, Vec::<String>::new());
        assert!(encoded.get("colliders").is_none());
        assert!(encoded.get("colliderGroups").is_none());
        assert!(encoded["springs"][0].get("colliderGroups").is_none());
        assert!(encoded["springs"][0].get("center").is_none());
        assert!(encoded["springs"][0].get("name").is_none());
    }

    #[test]
    fn emits_empty_collider_group_array_and_normalizes_gravity_dir() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("empty_grp".into(), vec![]);
        let mut j0 = spring_joint("chain_a");
        j0.gravity_dir = [0.0, -2.0, 0.0];
        let sb = SpringBones {
            collider_groups,
            springs: vec![Spring {
                name: Some("s".into()),
                joints: vec![j0, spring_joint("chain_b")],
                collider_groups: vec!["empty_grp".into()],
                center: None,
            }],
            ..SpringBones::default()
        };
        let (encoded, warnings) = encode(Some(&rig), &joint_nodes, &sb, &BTreeMap::new()).expect("valid encode");
        assert_eq!(warnings, Vec::<String>::new());
        assert_eq!(encoded["colliderGroups"][0]["colliders"], json!([]));
        assert_eq!(
            encoded["springs"][0]["joints"][0]["gravityDir"],
            json!([0.0, -1.0, 0.0])
        );
    }

    #[test]
    fn rejects_duplicate_collider_and_group_refs() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let empty_drivers = BTreeMap::new();
        let mut dup_collider = valid_spring_bones();
        dup_collider
            .collider_groups
            .insert("body".into(), vec!["c_sphere".into(), "c_sphere".into()]);
        assert!(encode(Some(&rig), &joint_nodes, &dup_collider, &empty_drivers).is_err());

        let mut dup_group = valid_spring_bones();
        dup_group.springs[0].collider_groups = vec!["body".into(), "body".into()];
        assert!(encode(Some(&rig), &joint_nodes, &dup_group, &empty_drivers).is_err());
    }

    #[test]
    fn rejects_invalid_configurations() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let empty_drivers = BTreeMap::new();
        let base = valid_spring_bones();

        // Missing skeleton.
        assert!(encode(None, &[], &base, &empty_drivers).is_err());

        // Unknown joint in collider.
        let mut bad = base.clone();
        bad.colliders.get_mut("c_sphere").expect("sphere").joint = "missing".into();
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Negative radius.
        let mut bad = base.clone();
        bad.colliders.get_mut("c_sphere").expect("sphere").shape = ColliderShape::Sphere {
            offset: [0.0; 3],
            radius: -0.1,
        };
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // drag_force > 1.
        let mut bad = base.clone();
        bad.springs[0].joints[0].drag_force = 1.5;
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Zero gravity_dir.
        let mut bad = base.clone();
        bad.springs[0].joints[0].gravity_dir = [0.0, 0.0, 0.0];
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Empty spring joints.
        let mut bad = base.clone();
        bad.springs[0].joints.clear();
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Non-ancestor consecutive joints.
        let mut bad = base.clone();
        bad.springs[0].joints = vec![spring_joint("chain_a"), spring_joint("other")];
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Skipped intermediate ancestor exclusivity conflict:
        // spring 0 claims chain_a -> chain_c (skipping chain_b), spring 1 tries to claim chain_b.
        let mut bad = base.clone();
        bad.springs = vec![
            Spring {
                name: Some("outer".into()),
                joints: vec![spring_joint("chain_a"), spring_joint("chain_c")],
                collider_groups: vec![],
                center: None,
            },
            Spring {
                name: Some("inner".into()),
                joints: vec![spring_joint("chain_b")],
                collider_groups: vec![],
                center: None,
            },
        ];
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Center is descendant of joints[0].
        let mut bad = base.clone();
        bad.springs[0].center = Some("chain_b".into());
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());

        // Center equals joints[0].
        let mut bad = base;
        bad.springs[0].center = Some("chain_a".into());
        assert!(encode(Some(&rig), &joint_nodes, &bad, &empty_drivers).is_err());
    }

    #[test]
    fn emits_suspect_warnings() {
        let rig = test_skeleton();
        let joint_nodes: Vec<usize> = (0..rig.names.len()).collect();
        let mut sb = valid_spring_bones();
        sb.colliders.insert(
            "orphan_col".into(),
            Collider {
                joint: "root".into(),
                shape: ColliderShape::Sphere {
                    offset: [0.0; 3],
                    radius: 0.05,
                },
            },
        );
        sb.collider_groups.insert("orphan_grp".into(), vec!["c_sphere".into()]);
        sb.springs.push(Spring {
            name: Some("single".into()),
            joints: vec![spring_joint("other")],
            collider_groups: vec![],
            center: None,
        });
        let mut drivers = BTreeMap::new();
        drivers.insert(
            "chain_a".into(),
            Driver {
                source: "spine".into(),
                weight: 0.5,
                roll: None,
                aim: None,
            },
        );
        let (_, warnings) = encode(Some(&rig), &joint_nodes, &sb, &drivers).expect("valid with warnings");
        assert!(warnings.iter().any(|w| w.contains("only 1 joint")));
        assert!(warnings.iter().any(|w| w.contains("non-tail joint \"chain_a\"")));
        assert!(warnings.iter().any(|w| w.contains("unused collider \"orphan_col\"")));
        assert!(
            warnings
                .iter()
                .any(|w| w.contains("unused collider group \"orphan_grp\""))
        );
    }

    #[test]
    fn reports_diagnostics_long_chain_missing_center_and_initial_penetration() {
        // root(0) -> spine(1) -> c0(2) -> c1(3) -> c2(4) -> c3(5)
        let names = ["root", "spine", "c0", "c1", "c2", "c3"]
            .into_iter()
            .map(str::to_owned)
            .collect();
        let parents = vec![-1, 0, 1, 2, 3, 4];
        let translations = vec![
            [0.0, 1.0, 0.0],
            [0.0, 0.2, 0.0],
            [0.0, 0.0, 0.05],
            [0.0, -0.05, 0.0],
            [0.0, -0.05, 0.0],
            [0.0, -0.05, 0.0],
        ];
        let count = parents.len();
        let rig = Skeleton {
            names,
            parents: parents.into(),
            translations: translations.into(),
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
        let mut colliders = BTreeMap::new();
        // Sphere at spine (0, 1.2, 0) with radius 0.12 encloses c1 at (0, 1.15, 0.05).
        colliders.insert(
            "torso".into(),
            Collider {
                joint: "spine".into(),
                shape: ColliderShape::Sphere {
                    offset: [0.0, 0.0, 0.0],
                    radius: 0.12,
                },
            },
        );
        let mut collider_groups = BTreeMap::new();
        collider_groups.insert("body".into(), vec!["torso".into()]);
        let sb = SpringBones {
            colliders,
            collider_groups,
            springs: vec![Spring {
                name: Some("long_tail".into()),
                joints: vec![
                    spring_joint("c0"),
                    spring_joint("c1"),
                    spring_joint("c2"),
                    spring_joint("c3"),
                ],
                collider_groups: vec!["body".into()],
                center: None,
            }],
        };
        let joint_nodes: Vec<usize> = (0..count).collect();
        let (_, diag, warnings) =
            super::encode_with_diagnostics(Some(&rig), &joint_nodes, &sb, &BTreeMap::new()).expect("encode");
        assert_eq!(diag.spring_count, 1);
        assert_eq!(diag.active_spring_joints, 3);
        assert_eq!(diag.collider_count, 1);
        assert_eq!(diag.collision_pairs, 3);
        assert!(diag.initial_penetrations >= 1);
        assert!(warnings.iter().any(|w| w.contains("without a center reference joint")));
        assert!(warnings.iter().any(|w| w.contains("rest-pose collider penetration")));

        // Sharing the same collider across two collider_groups on one spring must not double-count
        // initial_penetrations or emit duplicate penetration warnings.
        let mut shared_sb = sb;
        shared_sb
            .collider_groups
            .insert("body_dup".into(), vec!["torso".into()]);
        shared_sb.springs[0].collider_groups = vec!["body".into(), "body_dup".into()];
        let (_, shared_diag, shared_warnings) =
            super::encode_with_diagnostics(Some(&rig), &joint_nodes, &shared_sb, &BTreeMap::new())
                .expect("shared encode");
        assert_eq!(shared_diag.initial_penetrations, diag.initial_penetrations);
        assert_eq!(
            shared_warnings
                .iter()
                .filter(|w| w.contains("rest-pose collider penetration"))
                .count(),
            1
        );
    }

    #[test]
    fn encodes_and_reads_plane_collider_and_cone_hinge_limits_symmetrically() {
        use super::{EXTENDED_COLLIDER_NAME, LIMIT_NAME};
        use kata_model::JointLimit;

        let rig = test_skeleton();
        let joint_nodes = [10, 11, 12, 13, 14, 15, 16];
        let mut sb = valid_spring_bones();
        sb.colliders.insert(
            "c_plane".into(),
            Collider {
                joint: "spine".into(),
                shape: ColliderShape::Plane {
                    offset: [0.0, 0.05, 0.0],
                    normal: [0.0, 0.0, 2.0], // non-unit normal normalized on encode
                },
            },
        );
        sb.collider_groups.get_mut("body").expect("body").push("c_plane".into());
        sb.springs[0].joints[0].limit = Some(JointLimit::Cone {
            rotation: [0.0, 0.0, 0.0, 1.0],
            angle: 0.5,
        });
        sb.springs[0].joints[1].limit = Some(JointLimit::Hinge {
            rotation: [0.0, 0.0, 0.0, 1.0],
            angle: 0.75,
        });

        let (encoded, warnings) = encode(Some(&rig), &joint_nodes, &sb, &BTreeMap::new()).expect("encode extended");
        assert!(warnings.is_empty(), "warnings={warnings:?}");

        // Verify fallback sphere + VRMC_springBone_extended_collider on plane collider.
        let plane_col = encoded["colliders"]
            .as_array()
            .expect("colliders")
            .iter()
            .find(|c| c.pointer(&format!("/extensions/{EXTENDED_COLLIDER_NAME}")).is_some())
            .expect("plane collider encoded");
        assert_eq!(plane_col.pointer("/shape/sphere/radius"), Some(&json!(1000.0)));
        assert_eq!(
            plane_col.pointer(&format!("/extensions/{EXTENDED_COLLIDER_NAME}/shape/plane/normal")),
            Some(&json!([0.0, 0.0, 1.0]))
        );

        // Verify VRMC_springBone_limit emitted on joints 0 and 1, absent on tail joint 2.
        let joints_arr = encoded["springs"][0]["joints"].as_array().expect("joints");
        assert!(
            joints_arr[0]
                .pointer(&format!("/extensions/{LIMIT_NAME}/limit/cone"))
                .is_some()
        );
        assert!(
            joints_arr[1]
                .pointer(&format!("/extensions/{LIMIT_NAME}/limit/hinge"))
                .is_some()
        );
        assert!(joints_arr[2].get("extensions").is_none());

        // Round-trip read back.
        let root = json!({"extensions": {NAME: encoded}});
        let node_to_joint: BTreeMap<u64, String> = joint_nodes
            .iter()
            .zip(rig.names.iter())
            .map(|(&n, name)| (n as u64, name.clone()))
            .collect();
        let mut back = SpringBones::default();
        let mut report = Report::default();
        read(&root, &node_to_joint, &mut back, &mut report);
        assert!(report.losses.is_empty(), "losses={:?}", report.losses);
        assert_eq!(back.springs, sb.springs);
        assert!(back.colliders.values().any(|c| matches!(
            c.shape,
            ColliderShape::Plane {
                offset: [0.0, 0.05, 0.0],
                normal: [0.0, 0.0, 1.0]
            }
        )));

        // Reject zero normal and out-of-range limit angle.
        let mut bad_plane = sb.clone();
        bad_plane.colliders.get_mut("c_plane").expect("plane").shape = ColliderShape::Plane {
            offset: [0.0, 0.0, 0.0],
            normal: [0.0, 0.0, 0.0],
        };
        assert!(encode(Some(&rig), &joint_nodes, &bad_plane, &BTreeMap::new()).is_err());

        let mut bad_limit = sb;
        bad_limit.springs[0].joints[0].limit = Some(JointLimit::Cone {
            rotation: [0.0, 0.0, 0.0, 1.0],
            angle: -0.1,
        });
        assert!(encode(Some(&rig), &joint_nodes, &bad_limit, &BTreeMap::new()).is_err());
    }
}
