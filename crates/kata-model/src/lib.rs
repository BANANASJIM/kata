mod material;
mod path;
pub mod source;
pub mod standard;

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use material::{AlphaMode, IMAGE_MIME_TYPES, Image, MToon, Material, OutlineWidthMode, Pbr, TextureRef};
pub use path::{PathError, SemanticPath, glob};

pub type Column<T> = Arc<[T]>;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Column<[f32; 3]>,
    pub indices: Column<[u32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
    pub uvs: Option<Column<[f32; 2]>>,
    pub joints: Option<Column<[u16; 4]>>,
    pub weights: Option<Column<[f32; 4]>>,
    pub attributes: BTreeMap<String, Attribute>,
    pub morphs: Vec<(String, Morph)>,
    pub regions: BTreeMap<String, Column<u32>>,
    pub landmarks: BTreeMap<String, Anchor>,
    pub material: Option<String>,
    pub layer: Option<i32>,
    pub source: Option<Arc<Source>>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Source {
    pub op: String,
    pub params: serde_json::Value,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attribute {
    pub width: usize,
    pub values: Column<f32>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Morph {
    pub positions: Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    pub face: u32,
    pub barycentric: [f32; 3],
}

#[derive(Clone, Debug, Default)]
pub struct Skeleton {
    pub names: Column<String>,
    pub parents: Column<i32>,
    pub translations: Column<[f32; 3]>,
    pub rotations: Column<[f32; 4]>,
    pub scales: Column<[f32; 3]>,
    pub inverse_binds: Column<[[f32; 4]; 4]>,
    /// Original world times inverse bind, in double precision, per joint.
    pub bind_reference: Option<Column<[[f64; 4]; 4]>>,
}

#[derive(Clone, Debug, Default)]
pub struct PartTree {
    pub parts: BTreeMap<SemanticPath, Mesh>,
    pub skeleton: Option<Skeleton>,
    pub materials: BTreeMap<String, Material>,
    pub images: BTreeMap<String, Image>,
    pub relations: Relations,
    pub mapping: Mapping,
    pub standard: Option<u32>,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Mapping {
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub bones: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub expressions: BTreeMap<String, Vec<MorphBind>>,
}

impl Mapping {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.bones.is_empty() && self.expressions.is_empty()
    }
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct MorphBind {
    pub part: SemanticPath,
    pub morph: String,
    pub weight: f32,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Relations {
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub allowed_contacts: Vec<AllowedContact>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub rigid_attachments: Vec<RigidAttachment>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub attachments: Vec<Attachment>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Attachment {
    pub part: SemanticPath,
    pub surface: SemanticPath,
}

pub const ANCHOR: &str = "_ANCHOR";
pub const OFFSET: &str = "_OFFSET";

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AllowedContact {
    pub a: SemanticPath,
    pub b: SemanticPath,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RigidAttachment {
    pub part: SemanticPath,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub region: Option<String>,
    pub joint: String,
    pub tolerance: f32,
}

#[derive(Clone, Debug, Default, Serialize)]
pub struct Report {
    pub defaults: Vec<String>,
    pub losses: Vec<String>,
}

#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Diff {
    pub created: Vec<String>,
    pub changed: Vec<String>,
    pub removed: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Convention {
    pub unit: &'static str,
    pub up: &'static str,
    pub forward: &'static str,
    pub handedness: &'static str,
    pub angles: &'static str,
    pub quaternion: &'static str,
    pub matrix: &'static str,
    pub part_paths: &'static str,
    pub joint_names: &'static str,
}

pub const CONVENTION: Convention = Convention {
    unit: "meter",
    up: "+Y",
    forward: "+Z (the character faces +Z; its left is +X)",
    handedness: "right",
    angles: "degrees in parameters, counterclockwise about the axis (right hand); stored rotations are quaternions",
    quaternion: "x, y, z, w",
    matrix: "row-major, acting on column vectors (m @ v)",
    part_paths: "dot-separated segments of letters, digits and _, like hair.bangs.L; load derives them from glTF node \
                 names (part_path shows how) and reports each one that differs",
    joint_names: "any strings, unique within the skeleton; load keeps glTF node names as they are; the character's \
                  mapping names them in the Kata standard (default_standard())",
};

pub const LEFT: [f32; 3] = [1.0, 0.0, 0.0];
pub const UP: [f32; 3] = [0.0, 1.0, 0.0];
pub const FORWARD: [f32; 3] = [0.0, 0.0, 1.0];

pub const EXTRAS_SCHEMA: u32 = 1;

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct Extras {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kata: Option<KataExtras>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct KataExtras {
    pub schema: u32,
    pub path: SemanticPath,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub layer: Option<i32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source: Option<Arc<Source>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, Column<u32>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub landmarks: BTreeMap<String, Anchor>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
pub struct FileExtras {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub kata: Option<KataFile>,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct KataFile {
    pub schema: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bind_reference: Option<Column<[[f64; 4]; 4]>>,
    #[serde(default)]
    pub relations: Relations,
    #[serde(default, skip_serializing_if = "Mapping::is_empty")]
    pub mapping: Mapping,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub standard: Option<u32>,
}

#[derive(Debug, Serialize)]
pub struct OpSpec {
    pub name: &'static str,
    pub summary: &'static str,
    pub params: &'static [Param],
    pub footprint: Footprint,
}

#[derive(Debug, Default, Serialize)]
pub struct Footprint {
    pub changes: &'static [&'static str],
    pub knock_on: &'static [&'static str],
    pub side_effects: &'static [&'static str],
}

#[derive(Debug, Serialize)]
pub struct Param {
    pub name: &'static str,
    pub help: &'static str,
    pub default: Option<&'static str>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub defaults: Option<Defaults>,
    pub per_unit: Option<&'static str>,
}

#[derive(Debug)]
pub struct Defaults(pub fn() -> serde_json::Value);

impl Serialize for Defaults {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        (self.0)().serialize(serializer)
    }
}
