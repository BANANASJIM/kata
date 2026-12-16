mod attribute;
mod contract;
pub mod driver;
mod ids;
mod material;
mod normals;
mod path;
pub mod recipe;
mod registry;
mod skin;
pub mod source;
pub mod standard;
mod stats;
pub use skin::{SkinColumns, SkinRows, skin_columns};
mod toon;
mod validate;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::Arc;

use serde::{Deserialize, Serialize};

pub use attribute::{Attribute, Carry, Level, Spec, Values};
pub use contract::{
    CHARACTER_TY, Defaults, EDIT_TY, FACES_TY, Footprint, JSON_TY, OpSpec, POINTS_TY, Param, RECEIPT_TY, Ty,
};
pub use ids::element_id;
pub use material::{
    AlphaMode, IMAGE_MIME_TYPES, Image, MagFilter, Material, MinFilter, Pbr, Sampler, TextureRef, Wrap, compact,
};
pub use normals::{area_normals, area_sums, area_sums_f64};
pub use path::{PathError, SemanticPath, glob, within};
pub use recipe::{Freeze, Recipe, Source, Step, StepFile};
pub use registry::{ChannelDef, ChannelType, ColorSpace, Encoding, Origin, Registry, Resolved, Sampling, registry};
pub use stats::{interpolated_percentile, nearest_rank_quantile};
pub use toon::{
    ChannelValue, Component, Interpolation, MM_PER_M, Outline, OutlineMode, OutlineUnit, Ramp, RampRow, Stop, Toon,
};
pub use validate::Field;

pub type Column<T> = Arc<[T]>;

#[must_use]
pub fn transpose(m: [[f32; 4]; 4]) -> [[f32; 4]; 4] {
    std::array::from_fn(|row| std::array::from_fn(|column| m[column][row]))
}

/// The axis-aligned box `[low, high]` of `points`; inverted and infinite when there are none.
pub fn bounds(points: impl IntoIterator<Item = [f32; 3]>) -> [[f32; 3]; 2] {
    points
        .into_iter()
        .fold([[f32::INFINITY; 3], [f32::NEG_INFINITY; 3]], |[low, high], point| {
            [
                std::array::from_fn(|axis| low[axis].min(point[axis])),
                std::array::from_fn(|axis| high[axis].max(point[axis])),
            ]
        })
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Mesh {
    pub positions: Column<[f32; 3]>,
    pub indices: Column<[u32; 3]>,
    /// Corners of each polygon; polygon `i` is the next `n - 2` triangles, fanned from its first corner.
    pub polygon_sizes: Option<Column<u32>>,
    /// The stable ID of each vertex's point; copies split at seams share one. Derived from row numbers when absent.
    pub point_ids: Option<Column<u64>>,
    /// The stable ID of each polygon. Derived from polygon numbers when absent.
    pub face_ids: Option<Column<u64>>,
    pub normals: Option<Column<[f32; 3]>>,
    pub uvs: Option<Column<[f32; 2]>>,
    pub joints: Option<SkinRows<u16>>,
    pub weights: Option<SkinRows<f32>>,
    pub attributes: BTreeMap<String, Attribute>,
    pub morphs: Vec<(String, Morph)>,
    pub regions: BTreeMap<String, Column<u32>>,
    pub landmarks: BTreeMap<String, Anchor>,
    pub material: Option<String>,
    pub layer: Option<i32>,
    pub recipe: Recipe,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Morph {
    pub positions: Column<[f32; 3]>,
    pub normals: Option<Column<[f32; 3]>>,
}

#[derive(Clone, Copy, Debug, PartialEq, Serialize, Deserialize)]
pub struct Anchor {
    pub face: u32,
    pub barycentric: [f32; 3],
}

impl Anchor {
    pub fn validate_weights(&self) -> Result<(), &'static str> {
        let weights = self.barycentric;
        if weights.iter().any(|&w| !(0.0..=1.).contains(&w)) || (weights.iter().sum::<f32>() - 1.).abs() > f32::EPSILON
        {
            return Err("sample barycentric weights must be nonnegative and sum to one");
        }
        Ok(())
    }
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
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub drivers: BTreeMap<String, driver::Driver>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub couplings: BTreeMap<String, driver::Coupling>,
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
pub const DROPPED_WEIGHT: &str = "_DROPPED_WEIGHT";
pub const HAIR_FLOW: &str = "_HAIR_FLOW";
pub const HAIR_HIGHLIGHT: &str = "_HAIR_HIGHLIGHT";
pub const OUTLINE_NORMAL: &str = "_KATA_OUTLINE_NORMAL";
pub const OUTLINE_WIDTH: &str = "_KATA_OUTLINE_WIDTH";
pub const SHADING_NORMAL: &str = "_KATA_SHADING_NORMAL";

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
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub warnings: Vec<String>,
    pub defaults: Vec<String>,
    pub losses: Vec<String>,
    #[serde(skip_serializing_if = "TextureManifest::is_empty")]
    pub texture_manifest: TextureManifest,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub next: Option<serde_json::Value>,
}

#[derive(Clone, Debug, Default, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct TextureManifest {
    pub images: BTreeMap<String, String>,
    pub bindings: BTreeMap<String, BTreeMap<String, TextureRef>>,
}

impl TextureManifest {
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.images.is_empty() && self.bindings.is_empty()
    }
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
    pub source: Option<Source>,
    /// Steps old files cannot nest in `source`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recipe: Option<Vec<StepFile>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub regions: BTreeMap<String, Column<u32>>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub landmarks: BTreeMap<String, Anchor>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub polygon_sizes: Option<Column<u32>>,
    /// Buffer view of the little-endian u64 point IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub point_ids: Option<usize>,
    /// Buffer view of the little-endian u64 face IDs.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub face_ids: Option<usize>,
    /// Level and carry of attributes that differ from point and linear, and the values of those glTF vertex
    /// attributes cannot hold.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub attributes: BTreeMap<String, AttributeExtras>,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AttributeExtras {
    pub level: Level,
    pub carry: Carry,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub stored: Option<StoredAttribute>,
}

/// Attribute values kept in buffer views, little-endian.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct StoredAttribute {
    #[serde(rename = "type")]
    pub kind: ValueType,
    pub width: usize,
    pub values: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub edges: Option<usize>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ValueType {
    F32,
    I32,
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

impl Skeleton {
    #[must_use]
    pub fn index(&self, name: &str) -> Option<usize> {
        self.names.iter().position(|joint| joint == name)
    }

    pub fn ancestors(&self, joint: usize) -> impl Iterator<Item = usize> + '_ {
        std::iter::successors(usize::try_from(self.parents[joint]).ok(), |&up| {
            usize::try_from(self.parents[up]).ok()
        })
    }
}

/// One polygon: its triangles in `indices` and its corners in winding order.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Polygon {
    pub triangles: std::ops::Range<usize>,
    pub corners: Vec<u32>,
}

impl Mesh {
    /// Every polygon in order; each triangle is its own polygon when `polygon_sizes` is absent.
    #[must_use]
    pub fn polygons(&self) -> Vec<Polygon> {
        let mut start = 0;
        let sizes = self
            .polygon_sizes
            .as_deref()
            .map_or_else(|| std::iter::repeat_n(3, self.indices.len()).collect(), <[u32]>::to_vec);
        sizes
            .into_iter()
            .map(|size| {
                let triangles = start..start + (size as usize).saturating_sub(2);
                start = triangles.end;
                let fan = &self.indices[triangles.clone()];
                let corners = fan
                    .first()
                    .into_iter()
                    .flat_map(|first| first.iter().copied())
                    .chain(fan.iter().skip(1).map(|triangle| triangle[2]))
                    .collect();
                Polygon { triangles, corners }
            })
            .collect()
    }

    #[must_use]
    pub fn face_vertices(&self, faces: &[u32]) -> BTreeSet<u32> {
        faces.iter().flat_map(|&face| self.indices[face as usize]).collect()
    }
}
