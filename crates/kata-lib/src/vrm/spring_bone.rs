//! `VRMC_springBone` 1.0 encoder, validator, and symmetrical glTF reader.
use std::collections::{BTreeMap, BTreeSet};

use kata_model::driver::Driver;
use kata_model::{Collider, ColliderShape, Report, Skeleton, Spring, SpringBones, SpringJoint};
use serde_json::{Map, Value, json};

use crate::import::Names;

pub const NAME: &str = "VRMC_springBone";
pub const SPEC_VERSION: &str = "1.0";

fn check_vec3(values: [f32; 3], label: &str) -> Result<(), String> {
    if values.iter().any(|v| !v.is_finite()) {
        return Err(format!("{label} must contain finite numbers"));
    }
    Ok(())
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
        let shape = match collider.shape {
            ColliderShape::Sphere { offset, radius } => {
                check_vec3(offset, &format!("collider {name:?} offset"))?;
                check_nonnegative(radius, &format!("collider {name:?} radius"))?;
                json!({"sphere": {"offset": offset, "radius": radius}})
            }
            ColliderShape::Capsule { offset, radius, tail } => {
                check_vec3(offset, &format!("collider {name:?} offset"))?;
                check_vec3(tail, &format!("collider {name:?} tail"))?;
                check_nonnegative(radius, &format!("collider {name:?} radius"))?;
                json!({"capsule": {"offset": offset, "radius": radius, "tail": tail}})
            }
        };
        indices.insert(name.clone(), encoded.len());
        encoded.push(json!({"node": joint_nodes[j], "shape": shape}));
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

struct EncodeContext<'a> {
    rig: &'a Skeleton,
    joint_nodes: &'a [usize],
    group_indices: &'a BTreeMap<String, usize>,
    drivers: &'a BTreeMap<String, Driver>,
    claimed: BTreeMap<usize, String>,
    used_groups: BTreeSet<String>,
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
            joints_json.push(json!({
                "node": self.joint_nodes[j],
                "hitRadius": sj.hit_radius,
                "stiffness": sj.stiffness,
                "gravityPower": sj.gravity_power,
                "gravityDir": gravity_dir,
                "dragForce": sj.drag_force,
            }));
        }
        claim_chain(self.rig, &indices, label, &mut self.claimed)?;

        let mut groups_json = Vec::with_capacity(spring.collider_groups.len());
        let mut seen_groups = BTreeSet::new();
        for group in &spring.collider_groups {
            if !seen_groups.insert(group.as_str()) {
                return Err(format!("{label} lists duplicate collider group {group:?}"));
            }
            let &index = self
                .group_indices
                .get(group)
                .ok_or_else(|| format!("{label} references unknown collider group {group:?}"))?;
            self.used_groups.insert(group.clone());
            groups_json.push(index);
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

/// Validate and encode [`SpringBones`] into a `VRMC_springBone` 1.0 JSON object and suspect warnings.
pub fn encode(
    skeleton: Option<&Skeleton>,
    joint_nodes: &[usize],
    spring_bones: &SpringBones,
    drivers: &BTreeMap<String, Driver>,
) -> Result<(Value, Vec<String>), String> {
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
        joint_nodes,
        group_indices: &group_indices,
        drivers,
        claimed: BTreeMap::new(),
        used_groups: BTreeSet::new(),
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
    Ok((Value::Object(root), ctx.warnings))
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
        let shape = if let Some(sphere) = item.pointer("/shape/sphere") {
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
        let mut chain = Vec::new();
        for (ji, joint_item) in item
            .get("joints")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
            .enumerate()
        {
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
            chain.push(SpringJoint {
                joint: joint.clone(),
                hit_radius: f32_field(joint_item, "hitRadius", 0.0),
                stiffness: f32_field(joint_item, "stiffness", 1.0),
                gravity_power: f32_field(joint_item, "gravityPower", 0.0),
                gravity_dir: vec3_field(joint_item, "gravityDir", [0.0, -1.0, 0.0]),
                drag_force: f32_field(joint_item, "dragForce", 0.5),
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
}
