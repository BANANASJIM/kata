//! Secondary-motion spring bone chains and colliders (`VRMC_springBone` 1.0 data model).

use std::collections::BTreeMap;

use serde::{Deserialize, Serialize};

const fn default_stiffness() -> f32 {
    1.0
}

const fn default_gravity_dir() -> [f32; 3] {
    [0.0, -1.0, 0.0]
}

const fn default_drag_force() -> f32 {
    0.5
}

const fn default_plane_normal() -> [f32; 3] {
    [0.0, 0.0, 1.0]
}

const fn default_limit_rotation() -> [f32; 4] {
    [0.0, 0.0, 0.0, 1.0]
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringBones {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub colliders: BTreeMap<String, Collider>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub collider_groups: BTreeMap<String, Vec<String>>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub springs: Vec<Spring>,
}

impl SpringBones {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.colliders.is_empty() && self.collider_groups.is_empty() && self.springs.is_empty()
    }

    #[must_use]
    pub fn has_extended_colliders(&self) -> bool {
        self.colliders
            .values()
            .any(|collider| matches!(collider.shape, ColliderShape::Plane { .. }))
    }

    #[must_use]
    pub fn has_joint_limits(&self) -> bool {
        self.springs.iter().any(|spring| {
            spring
                .joints
                .iter()
                .take(spring.joints.len().saturating_sub(1))
                .any(|joint| joint.limit.is_some())
        })
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Collider {
    pub joint: String,
    pub shape: ColliderShape,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum ColliderShape {
    Sphere {
        #[serde(default)]
        offset: [f32; 3],
        #[serde(default)]
        radius: f32,
    },
    Capsule {
        #[serde(default)]
        offset: [f32; 3],
        #[serde(default)]
        radius: f32,
        #[serde(default)]
        tail: [f32; 3],
    },
    Plane {
        #[serde(default)]
        offset: [f32; 3],
        #[serde(default = "default_plane_normal")]
        normal: [f32; 3],
    },
}

/// Angular motion constraint (`VRMC_springBone_limit` 1.0) on a non-tail spring joint.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "lowercase", deny_unknown_fields)]
pub enum JointLimit {
    Cone {
        #[serde(default = "default_limit_rotation")]
        rotation: [f32; 4],
        angle: f32,
    },
    Hinge {
        #[serde(default = "default_limit_rotation")]
        rotation: [f32; 4],
        angle: f32,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Spring {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    pub joints: Vec<SpringJoint>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub collider_groups: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub center: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SpringJoint {
    pub joint: String,
    #[serde(default)]
    pub hit_radius: f32,
    #[serde(default = "default_stiffness")]
    pub stiffness: f32,
    #[serde(default)]
    pub gravity_power: f32,
    #[serde(default = "default_gravity_dir")]
    pub gravity_dir: [f32; 3],
    #[serde(default = "default_drag_force")]
    pub drag_force: f32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub limit: Option<JointLimit>,
}
